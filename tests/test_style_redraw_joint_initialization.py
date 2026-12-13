"""실제 diffusers 경로, CPU 대역 VAE/transformer. 이미지 품질 검증은 아님."""
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from test_style_redraw_repair_canvas import pipeline, fixtures, invoke
from test_style_redraw_structure_reference import owner_for
from genai_lab.core.style_redraw_local_repair import (
    create_shared_inpaint, encode_repair_canvas, restore_outside_mask, draw_shared_inpaint,
)
from genai_lab.core.style_redraw_joint_hands import build_joint_hand_masks

POLICY = "neutral_joint_region_v1"

@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("GPU 초기화 금지"))


def observe(candidate, mask, policy, strength):
    p = create_shared_inpaint(owner_for(pipeline()), reference_image=candidate,
                            reference_mask=mask, initialization_policy=policy)
    p.set_progress_bar_config(disable=True)
    values = {"transformer": [], "steps": []}
    original = p.prepare_latents

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        values["prepared"] = [x.detach().clone() for x in result]
        return result

    p.prepare_latents = capture
    hook = p.transformer.register_forward_pre_hook(lambda module, args, kw:
        values["transformer"].append(kw["hidden_states"].detach().clone()), with_kwargs=True)
    latent = encode_repair_canvas(p, candidate, mask, torch.Generator().manual_seed(44))

    def callback(pipe, step, timestep, kw):
        values["steps"].append(kw["latents"].detach().clone())
        return kw

    result = p(image=latent, mask_image=mask, image_reference=[Image.new("RGB", (112, 112), "blue")],
        width=mask.width, height=mask.height, prompt_embeds=torch.zeros(1, 3, 8),
        num_inference_steps=4, guidance_scale=1., strength=strength,
        generator=torch.Generator().manual_seed(44), padding_mask_crop=None, callback_on_step_end=callback).images[0]
    hook.remove()
    values.update(pipe=p, result=result)
    return values


@pytest.mark.parametrize("strength", [.6, .8])
@pytest.mark.parametrize("thin", [False, True])
def test_error_pixels_cannot_enter_new_initialization_or_masked_step_restore(strength, thin):
    image, mask = fixtures((112, 128))
    if thin:
        mask = Image.new("L", image.size)
        mask.putpixel((37, 43), 255)

    changed = np.array(image)
    changed[np.asarray(mask) > 0] = 255
    other = Image.fromarray(changed)
    a = observe(image, mask, POLICY, strength)
    b = observe(other, mask, POLICY, strength)
    original = observe(image, mask, "original", strength)
    original_bad = observe(other, mask, "original", strength)

    # 같은 시드와 시점: original restoration/noise/coordinates retained exactly.
    for index in (1, 2, 3, 4):
        torch.testing.assert_close(a["prepared"][index], original["prepared"][index], rtol=0, atol=0)

    torch.testing.assert_close(a["prepared"][0], b["prepared"][0], rtol=0, atol=0)
    if strength == .6:
        assert not torch.equal(original["prepared"][0], original_bad["prepared"][0])
    else:
        # 이 설치판의 4단계/0.8은 첫 sigma=1: 기존 방식도 처음에는 순수 잡음이다.
        torch.testing.assert_close(original["prepared"][0], original_bad["prepared"][0], rtol=0, atol=0)

    assert not torch.equal(a["prepared"][2], b["prepared"][2])  # 원본 되돌리기는 원본 그대로다
    torch.testing.assert_close(a["transformer"][0], b["transformer"][0], rtol=0, atol=0)
    edit = np.asarray(mask) > 0
    tokens = torch.tensor(edit.reshape(8, 16, 7, 16).any(axis=(1, 3)).reshape(-1))
    for first, second in zip(a["steps"], b["steps"]):
        torch.testing.assert_close(first[:, tokens], second[:, tokens], rtol=0, atol=0)

    assert a["pipe"].repair_initialization_audit["excluded_tokens"] == int(tokens.sum())
    result, changed_count = restore_outside_mask(image, a["result"], mask)
    assert changed_count == 0
    np.testing.assert_array_equal(np.array(result)[~edit], np.array(image)[~edit])


@pytest.mark.parametrize("bad", ["unknown", "missing", "empty", "soft", "full"])
def test_invalid_policy_or_region_fails_before_encoding(bad):
    image, mask = fixtures((112, 128))
    policy = POLICY
    if bad == "unknown":
        policy = "guess"
    if bad == "missing":
        image = None
        mask = None
    if bad == "empty":
        mask = Image.new("L", image.size)
    if bad == "soft":
        mask.putpixel((40, 40), 128)
    if bad == "full":
        mask = Image.new("L", image.size, 255)

    base = pipeline()
    with pytest.raises(ValueError):
        create_shared_inpaint(owner_for(base), reference_image=image, reference_mask=mask, initialization_policy=policy)

    assert base.vae.encoded_sizes == []


def test_draw_adapter_delivers_separate_initialization_evidence(monkeypatch):
    import genai_lab.core.flux_prompt_delivery as delivery
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda:0)
    monkeypatch.setattr(delivery, "build_flux_condition", lambda p, text:({"prompt_embeds": torch.zeros(1, 3, 8)}, {}))
    image, mask = fixtures((112, 128))
    result = draw_shared_inpaint(owner_for(pipeline()), image=image, mask_image=mask,
        image_reference=[Image.new("RGB", (112, 112), "blue")], prompt="repair two hands", seed=44, strength=.6,
        width=112, height=128, num_inference_steps=4, guidance_scale=1., padding_mask_crop=None,
        initialization_policy=POLICY)
    assert result.info["repair_initialization_audit"]["restoration_source"] == "original_canvas"
    assert result.info["repair_reference_audit"]["excluded_tokens"] > 0


def masks():
    size = (112, 128)
    allowed = Image.new("L", size)
    ImageDraw.Draw(allowed).rectangle((25, 30, 60, 65), fill=255)
    shared = Image.new("L", size)
    ImageDraw.Draw(shared).rectangle((35, 35, 45, 45), fill=255)
    fixed = Image.new("L", size)
    ImageDraw.Draw(fixed).rectangle((0, 0, 20, 20), fill=255)
    return allowed, allowed.copy(), shared, fixed


def test_joint_region_keeps_shared_boundary_editable_and_other_pixels_fixed():
    allowed, joint, shared, fixed = masks()
    edit, protected, report = build_joint_hand_masks(allowed, joint, shared, fixed)
    assert np.all(np.asarray(edit)[np.asarray(shared) > 0] == 255)
    assert np.all(np.asarray(protected)[np.asarray(shared) > 0] == 0)
    assert np.all(np.asarray(protected)[np.asarray(fixed) > 0] == 255)
    assert np.all((np.asarray(edit) > 0) != (np.asarray(protected) > 0))
    assert not report["automatic_adoption"] and report["hidden_geometry"] is None


@pytest.mark.parametrize("bad", ["anchor_overlap", "outside", "shared_outside", "empty", "soft", "size", "too_large"])
def test_joint_region_rejects_conflict_instead_of_protecting_bad_pixels(bad):
    a, j, s, f = masks()
    if bad == "anchor_overlap":
        f.putpixel((40, 40), 255)
    if bad == "outside":
        j.putpixel((90, 90), 255)
    if bad == "shared_outside":
        s.putpixel((90, 90), 255)
    if bad == "empty":
        s.paste(0, (0, 0, 112, 128))
    if bad == "soft":
        s.putpixel((40, 40), 128)
    if bad == "size":
        f = f.resize((128, 128))
    if bad == "too_large":
        j.paste(255, (0, 0, 112, 128))

    with pytest.raises(ValueError):
        build_joint_hand_masks(a, j, s, f)


def test_changed_runtime_mask_is_rejected():
    image, mask = fixtures((112, 128))
    p = create_shared_inpaint(
        owner_for(pipeline()), reference_image=image, reference_mask=mask, initialization_policy=POLICY
    )
    with pytest.raises(ValueError, match="수정 영역"):
        p.prepare_mask_latents(torch.zeros(1, 1, 128, 112), 1, 1, 128, 112, torch.float32, "cpu")
