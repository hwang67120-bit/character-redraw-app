"""'인체 확인 필요' 표시(2026-11-26 사용자 계획 1단계)와 자세 문장 비교 도구(2단계)의 CPU 확인."""
import importlib.util
import json
from pathlib import Path

import pytest

from genai_lab.core.style_redraw_anatomy import BODY_CHECK_CATEGORIES, body_check_reasons

ROOT = Path(__file__).resolve().parents[1]


def anatomy_with(*findings):
    return dict(
        review_evidence=dict(findings=[dict(code=code, category=category, message=code) for code, category in findings])
    )


def test_only_detected_problems_are_flagged_not_hidden_hands():
    assert body_check_reasons(None) == [] and body_check_reasons({}) == []

    # 가려짐·구도·검사 실패는 표시하지 않는다(팔짱·뒷짐 같은 정상 자세까지 경고하지 않게)
    assert body_check_reasons(anatomy_with(("hand_visibility_uncertain", "visibility_uncertainty"),
                                           ("arm_chain_unassessed", "visibility_uncertainty"),
                                           ("arm_frame_boundary_risk", "framing_uncertainty"),
                                           ("pose_unavailable", "inspection_failure"))) == []
    for code, category in (("arm_chain_length_imbalance", "projection_uncertainty"), ("hand_pose_disagreement", "detector_disagreement"),
                           ("excess_hand_detections", "detector_suspicion"), ("user_anatomy_rejection_not_cleared", "user_report")):
        assert body_check_reasons(anatomy_with(("hand_visibility_uncertain", "visibility_uncertainty"), (code, category))) == [
            code
        ]

    assert set(BODY_CHECK_CATEGORIES) == {
        "projection_uncertainty", "detector_disagreement", "detector_suspicion", "user_report"
    }


@pytest.fixture
def trial():
    spec = importlib.util.spec_from_file_location(
        "pose_sentence_trial", ROOT / "scripts/style_checks/pose_sentence_trial.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sentence_goes_only_into_the_chosen_section(trial):
    prepared = dict(prompt_sections=dict(style="S.", anatomy="Follow image 1.", scene="Same pose."), prompt="S. Follow image 1. Same pose.",
                    prompt_delivery={"ok": True}, other=1)
    changed = trial.add_sentence(prepared, "Both hands are behind the head with both elbows pointing outward.")
    assert changed["prompt_sections"]["anatomy"] == "Follow image 1. Both hands are behind the head with both elbows pointing outward."
    assert changed["prompt"] == "S. Follow image 1. Both hands are behind the head with both elbows pointing outward. Same pose."
    assert changed["prompt_sections"]["style"] == "S." and changed["other"] == 1 and "prompt_delivery" not in changed
    assert prepared["prompt"] == "S. Follow image 1. Same pose."                       # 원본은 그대로
    with pytest.raises(SystemExit):
        trial.add_sentence(dict(prepared, prompt="다른 문장"), "x")


def test_inputs_copied_but_not_old_results(trial, tmp_path):
    source = tmp_path / "old"
    (source / "anatomy-pose").mkdir(parents=True)
    for name in ("request.json", "prepare.json", "character.png", "original-masks.npz", "pose.json",
                 "result-seed44.png", "result-raw-seed44.png", "generation.json", "outcome.json", "quality-seed44.json"):
        (source / name).write_text("x", encoding="utf-8")

    (source / "anatomy-pose" / "a.json").write_text("x", encoding="utf-8")
    trial.copy_inputs(source, tmp_path / "new")
    names = sorted(p.relative_to(tmp_path / "new").as_posix() for p in (tmp_path / "new").rglob("*") if p.is_file())
    assert names == [
        "anatomy-pose/a.json", "character.png", "original-masks.npz", "pose.json", "prepare.json", "request.json"
    ]


def test_app_verdict_reads_the_saved_records(trial, tmp_path):
    rows = [dict(seed=44, hands=2, anatomy=dict(schema_version=2, hands=2, arm_evidence=dict(state="needs_review", issues=["arm_chain_length_imbalance"]))),
            dict(seed=43, hands=4)]
    (tmp_path / "generation.json").write_text(json.dumps(dict(candidates=rows)), encoding="utf-8")
    assert trial.app_verdict(tmp_path, 44)["verdict"] == "인체 확인 필요"
    assert trial.app_verdict(tmp_path, 43)["verdict"] == "앱 제외"


def test_garment_pose_trial_runs_three_conditions_with_fakes(tmp_path, monkeypatch):
    """의상 자세 시험(11/26): B는 의상 없이 같은 장면 문장으로 정식 진입점, C는 기존 입력 + integrity 문장 하나. GPU 없이 흐름만."""
    import sys
    from PIL import Image
    sys.path.insert(0, str(ROOT / "scripts/style_checks"))
    import garment_pose_trial as g
    import pose_sentence_trial as t
    from genai_lab.app import studio_generation, style_redraw_pipeline

    def fake_results(directory, seeds):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for seed in seeds:
            Image.new("RGB", (8, 8)).save(directory / f"result-seed{seed}.png")
            rows.append(dict(seed=seed, hands=2, file=f"result-seed{seed}.png"))

        (directory / "generation.json").write_text(json.dumps(dict(candidates=rows)), encoding="utf-8")

    run = tmp_path / "run"
    fake_results(run / "flux", (42, 43, 44))
    Image.new("RGB", (8, 8)).save(run / "flux" / "garment.png")
    Image.new("RGB", (8, 8)).save(run / "flux" / "character.png")
    (run / "flux" / "request.json").write_text(
        json.dumps(dict(confirmed_gender=None, confirmed_body_parts=None)), encoding="utf-8"
    )
    (run / "scene.json").write_text(json.dumps(dict(text="leaning against a wall")), encoding="utf-8")
    calls = {}

    def fake_redraw(source, directory, runtime=None, **kw):
        calls["B"] = dict(kw, source=Path(source))
        fake_results(directory, (42, 43, 44))
        return dict(state="review_pending")

    def fake_changed(source, run_dir, seeds, change):
        sections = dict(garment="Image 2 clothes only: shirt; shape/colour/details, not mannequin build.",
                        integrity="Move original arms into one coherent requested pose; replace their old positions.")
        changed = change(dict(prompt_sections=sections, prompt=" ".join(sections.values())))
        calls["C"] = dict(source=Path(source), seeds=tuple(seeds), prompt=changed["prompt"])
        fake_results(run_dir, seeds)
        return {}, changed

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_redraw)
    monkeypatch.setattr(studio_generation.StudioRuntime, "from_environment", classmethod(lambda cls: None))
    monkeypatch.setattr(t, "redraw_changed", fake_changed)
    monkeypatch.setattr(g, "sheet", lambda *a, **k: None)          # 글꼴 없는 환경에서도
    monkeypatch.setattr(sys, "argv", ["x", "--run", str(run), "--out", str(tmp_path / "out")])
    g.main()
    assert "garment_path" not in calls["B"] and calls["B"]["scene"] == "leaning against a wall" and calls["B"]["candidate_count"] == 3
    assert calls["B"]["source"] == run / "flux" / "character.png"                       # 원래 그림 기록이 없으면 맞춘 그림
    assert calls["C"]["source"] == run / "flux" and calls["C"]["seeds"] == (42, 43, 44)
    assert calls["C"]["prompt"] == ("Image 2 clothes only: shirt; shape/colour/details only; ignore the mannequin's build, stance, legs and feet. "
                                    "Move original arms and legs into one coherent requested pose; replace their old positions.")
    record = json.loads((tmp_path / "out" / "garment-pose.json").read_text(encoding="utf-8"))
    assert set(record["verdicts"]) == {"A 기존", "B 의상 없이", "C 의상+한 자세"}
    assert record["verdicts"]["B 의상 없이"]["43"]["verdict"] == "표시 없음"


def test_phrase_replacement_must_hit_exactly_once(trial):
    sections = dict(a="x not mannequin build.", b="y")
    prepared = dict(prompt_sections=sections, prompt="x not mannequin build. y", prompt_delivery={})
    changed = trial.replace_phrases(prepared, [("not mannequin build.", "no mannequin.")])
    assert changed["prompt"] == "x no mannequin. y" and "prompt_delivery" not in changed
    with pytest.raises(SystemExit):
        trial.replace_phrases(prepared, [("missing", "z")])


def test_app_default_runs_official_entry_with_garment_and_scene(tmp_path, monkeypatch):
    """D(3.0 앱 기본): 의상·장면을 넣어 정식 진입점을 지금 코드 그대로 부른다."""
    import sys
    from PIL import Image
    sys.path.insert(0, str(ROOT / "scripts/style_checks"))
    import garment_pose_trial as g
    from genai_lab.app import studio_generation, style_redraw_pipeline
    run = tmp_path / "run"
    (run / "flux").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(run / "flux" / "garment.png")
    Image.new("RGB", (8, 8)).save(run / "flux" / "character.png")
    (run / "flux" / "request.json").write_text(json.dumps(dict(garment=str(tmp_path / "gone.jpg"))), encoding="utf-8")
    (run / "scene.json").write_text(json.dumps(dict(text="leaning")), encoding="utf-8")
    calls = {}

    def fake(source, directory, runtime=None, **kw):
        calls.update(kw)
        Path(directory).mkdir(parents=True)
        (Path(directory) / "prepare.json").write_text(
            json.dumps(dict(one_pose=True, prompt_sections=dict(garment="g"))), encoding="utf-8"
        )
        return dict(state="review_pending")

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake)
    monkeypatch.setattr(studio_generation.StudioRuntime, "from_environment", classmethod(lambda cls: None))
    monkeypatch.setattr(g, "sheet", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["x", "--run", str(run), "--out", str(tmp_path / "out"), "--app-default"])
    g.main()
    assert calls["garment_path"] == run / "flux" / "garment.png" and calls["scene"] == "leaning" and calls["candidate_count"] == 3
    record = json.loads((tmp_path / "out" / "app-default.json").read_text(encoding="utf-8"))
    assert record["one_pose"] is True and record["state"] == "review_pending"


def test_one_pose_cases_new_then_old_with_only_two_phrases_reverted(tmp_path, monkeypatch):
    """여러 사례 확인(11/26): new = 정식 진입점 그대로, old = new 입력 복사 + 두 구절만 2.0으로 되돌려 생성 단계만."""
    import sys
    from PIL import Image
    sys.path.insert(0, str(ROOT / "scripts/style_checks"))
    import one_pose_cases as m
    from genai_lab.app import studio_generation, style_redraw_pipeline
    from genai_lab.core.style_redraw_prompt import compact_flux_prompt
    case, garment, character, _ = m.CASES[0]
    for rel in (garment, character):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(tmp_path / rel)

    plan = compact_flux_prompt([], with_garment=True, scene="Leaning.", garment_words=["shoes"])
    seen = {}

    def results(directory):
        rows = []
        for seed in m.SEEDS:
            Image.new("RGB", (8, 8)).save(Path(directory) / f"result-seed{seed}.png")
            rows.append(dict(seed=seed, hands=2, file=f"result-seed{seed}.png"))

        (Path(directory) / "generation.json").write_text(json.dumps(dict(candidates=rows)), encoding="utf-8")

    def fake_redraw(source, directory, runtime=None, **kw):
        seen["new"] = kw
        Path(directory).mkdir(parents=True)
        for name in ("request.json", "character.png", "garment.png", "pose.json"):
            (Path(directory) / name).write_text("x", encoding="utf-8")

        (Path(directory) / "prepare.json").write_text(json.dumps(dict(
            one_pose=True, prompt=plan["prompt"], prompt_sections=plan["sections"], prompt_delivery={"token_count": 300})), encoding="utf-8")
        results(directory)
        return dict(state="review_pending")

    def fake_run(stage, directory):
        seen["old"] = (stage, json.loads((Path(directory) / "prepare.json").read_text(encoding="utf-8"))["prompt"])
        results(directory)
        return 0

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_redraw)
    monkeypatch.setattr(style_redraw_pipeline, "default_run", lambda runtime, *a, **k: fake_run)
    monkeypatch.setattr(studio_generation.StudioRuntime, "from_environment", classmethod(lambda cls: None))
    monkeypatch.setattr(m, "sheet", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path / "out"), "--root", str(tmp_path), "--only", case])
    m.main()
    assert seen["new"]["garment_path"] == tmp_path / garment and seen["new"]["adult_confirmed"] is True and "scene" in seen["new"]
    stage, old_prompt = seen["old"]
    old_plan = compact_flux_prompt([], with_garment=True, scene="Leaning.", garment_words=["shoes"], one_pose=False)
    assert stage == "generate" and old_prompt == old_plan["prompt"]            # 2.0 문장과 글자까지 같다
    record = json.loads((tmp_path / "out" / "one-pose-cases.json").read_text(encoding="utf-8"))["cases"][case]
    assert record["old"]["exit_code"] == 0 and record["new"]["one_pose"] is True
    assert record["verdicts"]["old"] == {"42": "표시 없음", "43": "표시 없음", "44": "표시 없음"}
