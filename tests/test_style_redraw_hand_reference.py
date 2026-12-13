"""손 참조의 최초 생성 연결 및 사용자 거절 후 경로. 모델 생성은 실행하지 않는다."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from genai_lab.app.workers import style_redraw_worker as worker
from genai_lab.core.free_generation import safety_observation
from genai_lab.core.style_redraw_hand_reference import (
    FILENAME, reviewed_hand_reference, freeze_hand_reference, validate_hand_reference,
    attach_hand_reference_prompt, validate_prepared_hand_reference, generation_reference_paths)
from genai_lab.app.style_redraw_pipeline import run_style_redraw, retry_rejected_candidate, REJECTION_INSTRUCTIONS
from genai_lab.core.style_redraw_prompt import corrected_rejection_prompt
from genai_lab.core.style_redraw_results import StyleRedrawResults
from test_style_redraw_pipeline import RUNTIME, fake_run
from test_studio_product import product_window, start


def inputs(tmp_path, garment=False):
    guide = tmp_path / "guide.png"
    Image.new("RGB", (535, 400), "orange").save(guide)
    run = tmp_path / "run"
    run.mkdir()
    scene = "Holding a book."
    record = freeze_hand_reference(reviewed_hand_reference(guide, scene, approved=True), run, scene)
    req = dict(hand_reference=record, scene=scene, garment="outfit.png" if garment else None, adult_confirmed=True)
    prep = dict(state="ready", prompt="Illustrate the original.", prompt_sections={"identity": "Illustrate the original."},
                with_garment=garment, safety={"hand_reference": safety_observation({})})
    prep = attach_hand_reference_prompt(prep, run, req)
    Image.new("RGB", (100, 100), "green").save(run / "character.png")
    if garment:
        Image.new("RGB", (100, 100), "white").save(run / "garment.png")

    return run, req, prep


@pytest.mark.parametrize("garment", [False, True])
def test_order_and_role_survive_feedback(tmp_path, garment):
    run, req, prep = inputs(tmp_path, garment)
    reason = REJECTION_INSTRUCTIONS["손가락 과다·융합·연결 오류"]
    corrected = corrected_rejection_prompt(prep, reason, anatomy=True)
    paths = generation_reference_paths(run, req, corrected)
    assert [role for role, _ in paths] == (
        ["character", "garment", "hand_pose"] if garment else ["character", "hand_pose"]
    )
    assert f"Image {3 if garment else 2} guides" in corrected["prompt"]
    assert "do not expose hidden fingers" in corrected["prompt"]
    assert " ".join(corrected["prompt_sections"].values()) == corrected["prompt"]


@pytest.mark.parametrize("change", ["bytes", "scene", "missing_prompt", "missing_record", "safety"])
def test_bad_reference_stops_before_prompt_or_gpu(tmp_path, monkeypatch, change):
    run, req, prep = inputs(tmp_path)
    if change == "bytes":
        Image.new("RGB", (535, 400), "black").save(run / FILENAME)
    elif change == "scene":
        req["scene"] = "Walking."
    elif change == "missing_prompt":
        prep["prompt"] = "Paint normally."
    elif change == "missing_record":
        req["hand_reference"] = None
    else:
        prep["safety"] = {}

    (run / "prepare.json").write_text(json.dumps(prep))
    monkeypatch.setattr(worker, "prompt_delivery", lambda *a, **k: pytest.fail("잘못된 참조가 토크나이저까지 감"))
    with pytest.raises(ValueError):
        worker.generate_flux(run, req)


def test_unapproved_or_changed_input_never_runs_stage(tmp_path):
    guide = tmp_path / "guide.png"
    Image.new("RGB", (32, 40), "orange").save(guide)
    with pytest.raises(ValueError):
        reviewed_hand_reference(guide, "Holding a book.")

    spec = reviewed_hand_reference(guide, "Holding a book.", approved=True)
    original = guide.read_bytes()
    spec["source_sha256"] = "0" * 64
    calls = []
    outcome = run_style_redraw(guide, tmp_path / "run", RUNTIME, run=fake_run(calls),
        scene="Holding a book.", adult_confirmed=True, hand_reference=spec)
    assert outcome["state"] == "failed" and not calls
    assert guide.read_bytes() == original


def test_no_guide_keeps_existing_prompt_and_inputs(tmp_path):
    prep = dict(prompt="original prompt", with_garment=False)
    assert attach_hand_reference_prompt(prep, tmp_path, {}) is prep
    assert generation_reference_paths(tmp_path, {}, prep) == [("character", tmp_path / "character.png")]


def test_pipeline_freezes_guide_before_prepare(tmp_path):
    guide = tmp_path / "guide.png"
    Image.new("RGB", (535, 400), "orange").save(guide)
    spec = reviewed_hand_reference(guide, "Holding a book.", approved=True)
    calls = []

    def stage(name, directory):
        request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        assert validate_hand_reference(directory, request)["size"] == [535, 400]
        return fake_run(calls)(name, directory)

    out = run_style_redraw(guide, tmp_path / "run", RUNTIME, run=stage,
        scene="Holding a book.", adult_confirmed=True, hand_reference=spec)
    assert out["state"] == "review_pending" and calls == ["pose", "prepare", "generate"]


def test_rejection_keeps_original_refs_seed_and_guide(tmp_path):
    run, req, prep = inputs(tmp_path, garment=True)
    (run / "request.json").write_text(json.dumps(req))
    (run / "prepare.json").write_text(json.dumps(prep))
    (run / "original-masks.npz").write_bytes(b"masks")
    candidate = run / "result-seed43.png"
    Image.new("RGB", (100, 100), "red").save(candidate)
    (run / "generation.json").write_text(json.dumps(dict(candidates=[
        dict(file=candidate.name, seed=43, hands=2, extra_hands=False)])))
    result = StyleRedrawResults(dict(state="review_pending", source="original.png", candidates=[str(candidate)]))

    def stage(name, folder):
        assert name == "generate"
        request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
        prepared = json.loads((folder / "prepare.json").read_text(encoding="utf-8"))
        assert request["user_rejection"]["seed"] == 43
        for _, path in generation_reference_paths(folder, request, prepared):
            assert path.read_bytes() == (run / path.name).read_bytes()
            assert path.read_bytes() != candidate.read_bytes()

        Image.new("RGB", (100, 100), "blue").save(folder / candidate.name)
        (folder / "generation.json").write_text(json.dumps(dict(candidates=[
            dict(file=candidate.name, seed=43, hands=2, extra_hands=False)])))
        return 0

    out = retry_rejected_candidate(result, "손가락 과다·융합·연결 오류", tmp_path / "retry", RUNTIME, run=stage)
    assert out["state"] == "review_pending"
    assert Image.open(candidate).getpixel((0, 0)) == (255, 0, 0)


def test_product_routes_selected_reviewed_hand_reference(product_window, tmp_path, monkeypatch):
    w = product_window
    guide = tmp_path / "guide.png"
    Image.new("RGB", (535, 400), "orange").save(guide)
    flow = w.studio.product
    flow.set_hand_reference(guide)
    flow.scene_input.setText("Holding a book.")
    flow.hand_approved.setChecked(True)
    calls = []
    start(w, tmp_path, monkeypatch, calls)
    assert calls[0]["hand_reference"] is None
    assert flow.hand_pick.parentWidget().isHidden()
    flow.scene_input.setText("Walking.")
    assert not flow.scene_problem()  # 숨긴 시험 입력은 제품 생성을 막지 않는다.



@pytest.mark.parametrize("garment", [False, True])
@pytest.mark.parametrize("blocked", [False, []])
def test_empty_safety_result_reaches_reference_paths(tmp_path, garment, blocked):
    run, req, prep = inputs(tmp_path, garment)
    prep["safety"]["hand_reference"]["blocked"] = blocked
    paths = generation_reference_paths(run, req, prep)
    assert paths[-1] == ("hand_pose", run / FILENAME)


@pytest.mark.parametrize("blocked", [True, ["blocked_reason"], [False], None, 0, "", {}])
def test_blocked_or_unknown_safety_never_reaches_tokenizer(tmp_path, monkeypatch, blocked):
    run, req, prep = inputs(tmp_path)
    prep["safety"]["hand_reference"]["blocked"] = blocked
    (run / "prepare.json").write_text(json.dumps(prep))
    monkeypatch.setattr(worker, "prompt_delivery",
                        lambda *a, **k: pytest.fail("안전하지 않은 참조가 토크나이저까지 감"))
    with pytest.raises(ValueError, match="안전 검사"):
        worker.generate_flux(run, req)


@pytest.mark.parametrize("safety", [None, [], {"hand_reference": None},
                                     {"hand_reference": []}, {"hand_reference": {}}])
def test_missing_or_malformed_safety_is_rejected(tmp_path, safety):
    run, req, prep = inputs(tmp_path)
    prep["safety"] = safety
    with pytest.raises(ValueError, match="안전 검사"):
        validate_prepared_hand_reference(run, req, prep)


def test_tuple_safety_is_rejected_before_serialization(tmp_path):
    run, req, prep = inputs(tmp_path)
    prep["safety"]["hand_reference"]["blocked"] = ()
    with pytest.raises(ValueError, match="안전 검사"):
        validate_prepared_hand_reference(run, req, prep)
