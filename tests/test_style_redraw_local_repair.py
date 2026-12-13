"""CPU 검증: 영역 보존, 실패 기록, 실제 diffusers 구성요소 공유. 생성 추론 없음."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from genai_lab.core.style_redraw_local_repair import (
    RepairBudget, build_repair_mask, create_shared_inpaint,
    propose_local_repair, restore_outside_mask, draw_shared_inpaint,
)
import genai_lab.core.style_redraw_repair_model as model_contract
from genai_lab.core.style_redraw_quality import build_contract
from genai_lab.core.style_redraw_arm_evidence import assess_arm_evidence
from genai_lab.core.style_redraw_anatomy import assess_hands, attach_arm_evidence

KINDS = {"blue_eyes": {"kind": "body", "body": 1}, "white_shirt": {"kind": "outfit", "outfit": 1}}
SCORES = {"blue_eyes": .9, "white_shirt": .9}

@pytest.fixture(autouse=True)
def cpu_model_file_contract(monkeypatch):
    import hashlib
    monkeypatch.setattr(model_contract, "CURRENT_STYLE_SHA256", hashlib.sha256(b"cpu-contract-fixture").hexdigest())
    monkeypatch.setattr(model_contract, "CURRENT_STYLE_BYTES", len(b"cpu-contract-fixture"))


def record():
    p = dict(
        state="observed",
        points=[[[50, 10], [50, 30], [30, 30], [20, 50], [10, 70], [70, 30], [80, 50], [90, 70]]],
        scores=[[.9] * 8]
    )
    boxes = [[5, 65, 15, 75], [85, 65, 95, 75]]
    r = attach_arm_evidence(assess_hands(2), assess_arm_evidence(p, boxes, 100, 100))
    r.update(image_size=[100, 100], detections=[dict(box=b, confidence=.9) for b in boxes])
    return r

def mask():
    a = np.zeros((100, 100), dtype=np.uint8)
    a[60:82, 2:22] = 255
    return Image.fromarray(a)

def run(tmp_path, **overrides):
    (tmp_path / "style.safetensors").write_bytes(b"cpu-contract-fixture")
    args = dict(prompt="original prompt", seed=43, strength=.6, style_sha256=model_contract.CURRENT_STYLE_SHA256, style_lora_path=tmp_path / "style.safetensors", style_weight=1.,
              original_scores=SCORES, kinds=KINDS, quality_contract=build_contract(SCORES, None, KINDS),
              draw=lambda **kw:Image.new("RGB", (100, 100), "white"), inspect=lambda im:record(),
              score=lambda im:SCORES.copy(), user_mask=mask())
    args.update(overrides)
    return propose_local_repair(Image.new("RGB", (100, 100)), Image.new("RGB", (100, 100), "blue"),
                                record(), tmp_path / "attempt", **args)

def test_user_region_priority_and_exact_outer_support():
    hard, soft, r = build_repair_mask((100, 100), {}, user_mask=mask(), user_rejected=True)
    assert r["state"] == "ready" and r["source"] == "user"
    np.testing.assert_array_equal(hard, mask())
    assert np.all(np.asarray(soft)[np.asarray(hard) == 0] == 0)
    assert np.any((np.asarray(soft) > 0) & (np.asarray(soft) < 255))

def test_rejected_requires_user_region():
    assert build_repair_mask((100, 100), record(), user_rejected=True)[0] is None

def test_detected_forearm_does_not_invent_unseen_legs():
    hard, _, r = build_repair_mask((100, 100), record())
    assert r["state"] == "ready"
    a = np.asarray(hard)
    assert a[60, 15] and a[70, 10] and a[70, 90]
    assert not a[90:, :].any() and not a[:20, :].any()

@pytest.mark.parametrize("bad", ["empty", "size", "mode", "whole", "protected"])
def test_invalid_masks_block(bad):
    m = mask()
    p = None
    if bad == "empty":
        m = Image.new("L", (100, 100))
    if bad == "size":
        m = Image.new("L", (50, 50), 255)
    if bad == "mode":
        m = m.convert("RGB")
    if bad == "whole":
        m = Image.new("L", (100, 100), 255)
    if bad == "protected":
        p = m.copy()

    assert build_repair_mask((100, 100), record(), user_mask=m, protected_mask=p)[0] is None

@pytest.mark.parametrize("bad", ["nan", "outside", "wrong_size", "unreliable"])
def test_bad_detector_does_not_guess_mask(bad):
    r = record()
    if bad == "nan":
        r["detections"][0]["box"][0] = float("nan")
    if bad == "outside":
        r["detections"][0]["box"][0] = -1
    if bad == "wrong_size":
        r["image_size"] = [200, 200]

    if bad == "unreliable":
        r["detections"] = []
        for arm in r["arm_evidence"]["arms"]:
            for j in arm["joints"].values():
                j["reliable"] = False

    assert build_repair_mask((100, 100), r)[0] is None

def test_outside_pixels_preserved_despite_global_generator_changes():
    before = Image.fromarray(np.random.default_rng(4).integers(0, 256, (100, 100, 3), dtype=np.uint8))
    _, soft, _ = build_repair_mask(before.size, record(), user_mask=mask())
    result, count = restore_outside_mask(before, Image.new("RGB", before.size, "white"), soft)
    outside = np.asarray(soft) == 0
    np.testing.assert_array_equal(np.asarray(result)[outside], np.asarray(before)[outside])
    assert count == 0 and np.any(np.asarray(result) != np.asarray(before))

def test_wrong_size_is_not_resized():
    with pytest.raises(ValueError):
        restore_outside_mask(Image.new("RGB", (100, 100)), Image.new("RGB", (101, 100)), mask())

def test_clean_proposal_keeps_original_and_all_artifacts(tmp_path):
    calls = {}

    def draw(**kw):
        calls.update(kw)
        return Image.new("RGB", (100, 100), "white")

    r = run(tmp_path, draw=draw)
    assert r["state"] == "proposal_review_pending" and not r["use_correction"] and not r["user_quality_approved"]
    assert r["selected_file"] == "candidate-before.png"
    assert calls["seed"] == 43 and calls["prompt"] == "original prompt" and calls["num_inference_steps"] == 4
    assert calls["image"].getpixel((0, 0)) == (0, 0, 0) and calls["image_reference"][0].getpixel((0, 0)) == (0, 0, 255)
    for name in (
        "candidate-before.png",
        "character-reference.png",
        "mask-hard.png",
        "mask-blend.png",
        "proposal-raw.png",
        "proposal-composited.png",
        "repair-result.json"
    ):
        assert (tmp_path / "attempt" / name).exists()

def test_user_rejection_not_cleared_by_two_hands(tmp_path):
    r = run(tmp_path, user_rejected=True)
    assert r["state"] == "repair_attempt_failed" and "user_rejection_not_cleared" in r["reasons"]
    assert (tmp_path / "attempt" / "proposal-composited.png").exists()

def test_no_user_region_no_draw(tmp_path):
    def forbidden(**kw):
        raise AssertionError("그리면 안 됨")

    r = run(tmp_path, user_rejected=True, user_mask=None, draw=forbidden)
    assert r["reasons"] == ["mask_unavailable"] and not r["generated"]

@pytest.mark.parametrize("bad", ["identity", "garment", "contamination", "nan", "empty"])
def test_quality_failure_keeps_candidate_and_proposal(tmp_path, bad):
    after = SCORES.copy()
    if bad == "identity":
        after["blue_eyes"] = .1
    if bad == "garment":
        after["white_shirt"] = .1
    if bad == "contamination":
        after["watermark"] = .9
    if bad == "nan":
        after["blue_eyes"] = float("nan")
    if bad == "empty":
        after = {}

    seq = iter([SCORES, after])
    r = run(tmp_path, score=lambda im:next(seq), with_garment=True, garment_reference=Image.new("RGB", (100, 100), "red"),
          quality_contract=build_contract(SCORES, {"white_shirt": .9}, KINDS, with_garment=True))
    assert r["state"] == "repair_attempt_failed" and not r["use_correction"]
    assert r["selected_file"] == "candidate-before.png" and (tmp_path / "attempt" / "proposal-raw.png").exists()

@pytest.mark.parametrize("bad", ["movement", "missing", "extra"])
def test_geometry_failure_recorded(tmp_path, bad):
    a = record()
    if bad == "movement":
        a["arm_evidence"]["arms"][0]["joints"]["elbow"]["x"] += 20
    if bad == "missing":
        a = {}
    if bad == "extra":
        a["hands"] = 3

    r = run(tmp_path, inspect=lambda im:a)
    assert "anatomy_unassessed_or_changed" in r["reasons"] and not r["use_correction"]

@pytest.mark.parametrize("bad", ["draw", "inspect", "unchanged", "size"])
def test_failure_artifacts_and_no_retry(tmp_path, bad):
    def fail(*a, **kw):
        raise RuntimeError("시험용 실패")

    kw = {}
    if bad == "draw":
        kw["draw"] = fail
    if bad == "inspect":
        kw["inspect"] = fail
    if bad == "unchanged":
        kw["draw"] = lambda **k:k["image"].copy()
    if bad == "size":
        kw["draw"] = lambda **k:Image.new("RGB", (120, 100))

    r = run(tmp_path, **kw)
    assert r == json.loads((tmp_path / "attempt" / "repair-result.json").read_text(encoding="utf-8"))
    assert r["state"] == "repair_attempt_failed"
    if bad != "draw":
        assert (tmp_path / "attempt" / "proposal-raw.png").exists()
    if bad in ("draw", "inspect", "size"):
        assert (tmp_path / "attempt" / "error.txt").exists()

@pytest.mark.parametrize("kw", [{"style_sha256": "B"}, {"seed": True}, {"strength": .3}, {"style_weight": float("nan")}, {"prompt": ""}])
def test_invalid_contract_no_draw(tmp_path, kw):
    r = run(tmp_path, **kw)
    assert not r["generated"] and r["state"] == "repair_attempt_failed"

def test_output_directory_never_overwritten(tmp_path):
    run(tmp_path)
    with pytest.raises(FileExistsError):
        run(tmp_path)

def test_step_boundary_limits():
    now = [0]
    b = RepairBudget(lambda:6.5, clock=lambda:now[0])
    values = {"latents": "same"}
    assert b.callback(None, 0, None, values) is values
    now[0] = 121
    with pytest.raises(TimeoutError):
        b.check()

    with pytest.raises(RuntimeError):
        RepairBudget(lambda:6.51).check()

    with pytest.raises(RuntimeError):
        RepairBudget(lambda:float("nan")).check()

def test_real_installed_diffusers_shares_weights_preserves_distilled_and_clones_scheduler():
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler

    class Vae(torch.nn.Module):
        config = SimpleNamespace(block_out_channels=[1, 1, 1, 1], latent_channels=32)

    components = dict(scheduler=FlowMatchEulerDiscreteScheduler(), vae=Vae(),
                    transformer=torch.nn.Linear(1, 1), text_encoder=torch.nn.Linear(1, 1), tokenizer=type("Tokenizer", (), {})())
    owner = SimpleNamespace(config=SimpleNamespace(is_distilled=True), components=components, **components)
    r = create_shared_inpaint(owner)
    assert r.config.is_distilled is True and r.scheduler is not components["scheduler"]
    for name in ("vae", "transformer", "text_encoder", "tokenizer"):
        assert getattr(r, name) is components[name]

    canvas = torch.full((1, 128, 2, 2), 3.)
    refs = torch.cat([torch.ones((1, 128, 2, 2)), torch.full((1, 128, 2, 2), 2.)])
    with pytest.raises(ValueError, match="참조 캔버스"):
        r.prepare_image_latents([canvas, refs], 1, None, "cpu", torch.float32)

    r.scheduler.timesteps = torch.arange(4)
    assert r.get_timesteps(4, .6, "cpu")[1] == 3 and r.get_timesteps(4, .8, "cpu")[1] == 4

def test_non_distilled_rejected():
    with pytest.raises(ValueError):
        create_shared_inpaint(SimpleNamespace(config=SimpleNamespace(is_distilled=False)))

def test_draw_adapter_long_condition_reference_seed_cleanup(monkeypatch):
    import torch
    import genai_lab.core.style_redraw_local_repair as m
    import genai_lab.core.flux_prompt_delivery as d
    calls = {}

    class Inpaint:
        repair_reference_audit = {"policy": "cpu_stub"}

        def __call__(self, **kw):
            calls.update(kw)
            return SimpleNamespace(images=[Image.new("RGB", (112, 112), "white")])

    owner = SimpleNamespace(maybe_free_model_hooks=lambda:calls.update(cleaned=True))
    monkeypatch.setattr(m, "create_shared_inpaint", lambda p, **kw:Inpaint())
    monkeypatch.setattr(m, "encode_repair_canvas", lambda p, image, mask, generator:image)
    embeds = torch.zeros(1, 300, 1)
    monkeypatch.setattr(
        d, "build_flux_condition", lambda p, text:({"prompt_embeds": embeds, "max_sequence_length": 300}, {})
    )
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda:6 * 2**30)
    ref = Image.new("RGB", (112, 112), "blue")
    draw_shared_inpaint(owner, image=Image.new("RGB", (112, 112)), mask_image=Image.new("L", (112, 112), 255),
                        image_reference=ref, prompt="long", seed=43, strength=.6, width=112, height=112,
                        num_inference_steps=4, guidance_scale=1.0, padding_mask_crop=None)
    assert calls["prompt_embeds"] is embeds and "prompt" not in calls and calls["max_sequence_length"] == 300
    assert calls["image_reference"] is ref and calls["generator"].initial_seed() == 43 and calls["cleaned"]

def test_missing_garment_reference_blocks_before_draw(tmp_path):
    r = run(tmp_path, with_garment=True)
    assert not r["generated"] and r["state"] == "repair_attempt_failed"


def test_legacy_record_without_canvas_size_is_not_silently_bound():
    evidence = record()
    del evidence["image_size"]
    hard, soft, result = build_repair_mask((100, 100), evidence)
    assert hard is None and soft is None
    assert "캔버스 크기가 없습니다" in result["reason"]


def test_local_edit_prompt_reaches_generator_preserves_original_record(tmp_path):
    calls = {}

    def draw(**kw):
        calls.update(kw)
        return Image.new("RGB", (100, 100), "white")

    protected = Image.new("L", (100, 100))
    protected.paste(255, (30, 0, 100, 100))
    r = run(
        tmp_path,
        draw=draw,
        repair_prompt="Repair sleeve boundary only; keep hands.",
        protected_mask=protected,
        user_rejected=True
    )
    request = json.loads((tmp_path / "attempt/request.json").read_text(encoding="utf-8"))
    assert calls["prompt"] == request["prompt"] == "Repair sleeve boundary only; keep hands."
    assert request["original_prompt"] == "original prompt" and request["localized_edit"]
    assert r["protected_changed_pixels"] == 0 and not r["use_correction"]
    final = np.asarray(Image.open(tmp_path / "attempt/proposal-composited.png"))
    assert not final[:, 30:].any()
    assert (tmp_path / "attempt/protected-mask.png").exists()


@pytest.mark.parametrize("value", ["", "  ", 123])
def test_empty_or_invalid_local_edit_prompt_blocks_before_draw(tmp_path, value):
    r = run(tmp_path, repair_prompt=value)
    assert not r["generated"] and r["state"] == "repair_attempt_failed"


@pytest.mark.parametrize("failure_phase", ["score_before", "draw", "score_after", "inspect"])
def test_stage3_failure_is_persisted_without_retry(tmp_path, failure_phase):
    calls = dict(draw=0, inspect=0, score=0)

    def draw(**kwargs):
        calls["draw"] += 1
        if failure_phase == "draw":
            raise RuntimeError("3단계 그리기 실패")

        return Image.new("RGB", (100, 100), "white")

    def score(image):
        calls["score"] += 1
        if (failure_phase, calls["score"]) in [("score_before", 1), ("score_after", 2)]:
            raise RuntimeError("3단계 점수 실패")

        return SCORES.copy()

    def inspect(image):
        calls["inspect"] += 1
        if failure_phase == "inspect":
            raise RuntimeError("3단계 검사 실패")

        return record()

    result = run(tmp_path, draw=draw, score=score, inspect=inspect)
    folder = tmp_path / "attempt"
    assert result["state"] == "repair_attempt_failed"
    assert result["selected_file"] == "candidate-before.png"
    assert not result["use_correction"] and not result["user_quality_approved"]
    assert calls["draw"] == (0 if failure_phase == "score_before" else 1)
    assert calls["inspect"] == (1 if failure_phase == "inspect" else 0)
    assert result == json.loads((folder / "repair-result.json").read_text(encoding="utf-8"))
    assert (folder / "error.txt").exists()
    assert (folder / "proposal-raw.png").exists() == (failure_phase in ("score_after", "inspect"))
    assert Image.open(folder / "candidate-before.png").getbbox() is None


def test_stage3_mutating_callbacks_cannot_overwrite_preserved_inputs(tmp_path):
    def draw(**kwargs):
        kwargs["image"].paste("red", (0, 0, 100, 100))
        kwargs["image_reference"][0].paste("red", (0, 0, 100, 100))
        kwargs["mask_image"].paste(255, (0, 0, 100, 100))
        return Image.new("RGB", (100, 100), "white")

    def inspect(image):
        image.paste("red", (0, 0, 100, 100))
        return record()

    def score(image):
        image.paste("red", (0, 0, 100, 100))
        return SCORES.copy()

    result = run(tmp_path, draw=draw, inspect=inspect, score=score)
    folder = tmp_path / "attempt"
    assert result["state"] == "proposal_review_pending"
    assert result["outside_changed_pixels"] == 0
    assert Image.open(folder / "candidate-before.png").getbbox() is None
    assert Image.open(folder / "character-reference.png").getpixel((0, 0)) == (0, 0, 255)
    np.testing.assert_array_equal(Image.open(folder / "mask-hard.png"), mask())
    proposal = np.asarray(Image.open(folder / "proposal-composited.png"))
    assert not proposal[np.asarray(mask()) == 0].any()


@pytest.mark.parametrize("size", [(96, 64), (64, 96), (96, 96)])
def test_stage3_cropped_canvas_and_protected_region_cannot_expand(size):
    # RGB 무늬는 경계 시험용이다. 생성한 인체 품질의 예가 아니다.
    pixels = np.random.default_rng(31).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    original = Image.fromarray(pixels)
    support = Image.new("L", size)
    support.paste(255, (0, size[1] // 3, size[0] // 4, size[1]))
    protected = Image.new("L", size)
    protected.paste(255, (size[0] // 2, 0, size[0], size[1]))
    hard, soft, report = build_repair_mask(size, {}, user_mask=support, protected_mask=protected)
    assert report["state"] == "ready"
    result, changed = restore_outside_mask(original, Image.new("RGB", size, "white"), soft)
    assert result.size == original.size and changed == 0
    np.testing.assert_array_equal(np.asarray(result)[np.asarray(hard) == 0], pixels[np.asarray(hard) == 0])
    np.testing.assert_array_equal(np.asarray(result)[np.asarray(protected) > 0], pixels[np.asarray(protected) > 0])
    with pytest.raises(ValueError):
        restore_outside_mask(original, Image.new("RGB", (size[0], size[1] * 2)), soft)


@pytest.mark.parametrize("position", [(0, 0), (99, 99), (50, 50)])
def test_stage3_single_pixel_mask_never_spills(position):
    support = Image.new("L", (100, 100))
    support.putpixel(position, 255)
    hard, soft, report = build_repair_mask((100, 100), {}, user_mask=support)
    assert report["state"] == "ready"
    assert not np.asarray(soft)[np.asarray(hard) == 0].any()


def test_stage3_protection_overlap_blocks_before_generator(tmp_path):
    calls = []
    result = run(tmp_path, protected_mask=mask(), draw=lambda **kw: calls.append(kw))
    assert not calls and not result["generated"]
    assert result["mask"]["state"] == "blocked"
    assert result["selected_file"] == "candidate-before.png"
    assert "mask_unavailable" in result["reasons"]


def test_required_hand_plan_blocks_before_draw(tmp_path):
    calls = []
    r = run(tmp_path, require_hand_space=True, draw=lambda **kw:calls.append(kw))
    assert not calls and not r['generated'] and not r['use_correction']
    assert r['mask']['hand_space']['state'] == 'blocked'
    assert r['selected_file'] == 'candidate-before.png'


def test_hand_envelope_outside_mask_never_invokes_draw(tmp_path):
    calls = []
    plan = dict(
        canvas_size=[100, 100],
        targets=[dict(id='hand', visibility='visible', action='reconstruct', box=[15, 65, 30, 75], margin_pixels=1, basis='cpu_test')]
    )
    r = run(tmp_path, require_hand_space=True, hand_space_plan=plan, draw=lambda **kw:calls.append(kw))
    assert not calls and not r['generated'] and r['mask']['hand_space']['state'] == 'blocked'


def test_valid_hand_plan_reaches_single_draw_and_keeps_original_selection(tmp_path):
    calls = []
    plan = dict(
        canvas_size=[100, 100],
        targets=[dict(id='hand', visibility='visible', action='reconstruct', box=[6, 65, 15, 75], margin_pixels=2, basis='cpu_test')]
    )

    def draw(**kw):
        calls.append(kw)
        return Image.new('RGB', (100, 100), 'white')

    r = run(tmp_path, require_hand_space=True, hand_space_plan=plan, draw=draw)
    assert len(calls) == 1 and r['generated']
    assert r['mask']['hand_space']['state'] == 'ready' and r['selected_file'] == 'candidate-before.png'



def required_fist_plan():
    return dict(canvas_size=[100, 100], targets=[dict(id='hand', visibility='visible', action='reconstruct',
        box=[6, 65, 15, 75], margin_pixels=2, basis='cpu_test', pose='closed_fist', location_description='the waist')])


def test_raw_spatial_failure_stops_before_composite_and_preserves_raw(tmp_path, monkeypatch):
    import genai_lab.core.style_redraw_local_repair as m
    after = record()
    after['detections'][0]['box'] = [1, 65, 16, 76]
    calls = []

    def forbidden(*a, **kw):
        raise AssertionError('합성하면 안 됨')

    monkeypatch.setattr(m, 'restore_outside_mask', forbidden)

    def draw(**kw):
        calls.append(kw)
        return Image.new('RGB', (100, 100), 'white')

    r = run(tmp_path, hand_space_plan=required_fist_plan(), require_hand_space=True,
          draw=draw, inspect=lambda im:after)
    assert r['state'] == 'raw_generated_composite_blocked' and len(calls) == 1
    assert 'curled fingertip ends' in calls[0]['prompt']
    folder = tmp_path / 'attempt'
    assert (folder / 'proposal-raw.png').exists() and (folder / 'generated-hand-space.json').exists()
    assert not (folder / 'proposal-composited.png').exists()
    assert r['selected_file'] == 'candidate-before.png' and not r['use_correction']


def test_valid_raw_then_composite_both_inspected_without_quality_approval(tmp_path):
    calls = []

    def inspect(im):
        calls.append(im.copy())
        return record()

    r = run(tmp_path, hand_space_plan=required_fist_plan(), require_hand_space=True, inspect=inspect)
    assert len(calls) == 2 and (tmp_path / 'attempt/proposal-composited.png').exists()
    assert r['generated_hand_space']['state'] == 'space_ready_shape_review_required'
    assert not r['user_quality_approved'] and not r['use_correction']


def test_raw_inspector_failure_keeps_raw_without_composite(tmp_path):
    def fail(im):
        raise RuntimeError('원본 검사를 쓸 수 없음')

    r = run(tmp_path, hand_space_plan=required_fist_plan(), require_hand_space=True, inspect=fail)
    assert r['state'] == 'repair_attempt_failed' and r['generated']
    assert (tmp_path / 'attempt/proposal-raw.png').exists()
    assert not (tmp_path / 'attempt/proposal-composited.png').exists()
