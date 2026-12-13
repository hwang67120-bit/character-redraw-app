"""살아 있는 일러스트(부가 기능) CPU 시험 — 모델 없이 순수 계산만."""
from pathlib import Path

import numpy as np
import pytest

from genai_lab.app.live_illustration import constants as C
from genai_lab.app.live_illustration.eyes import evaluate, match_lid_tone, seam_blend
from genai_lab.app.live_illustration.prepare import output_scale, plan_crop
from genai_lab.app.live_illustration.render import blink_starts, is_closed, loop_seconds


@pytest.mark.parametrize("asked, got", [(3, 5), (5, 5), (7, 5), (8, 10), (10, 10), (15, 15)])
def test_loop_is_whole_five_second_cycles(asked, got):
    assert loop_seconds(asked) == got


def test_five_second_blinks_match_the_approved_video():
    assert blink_starts(5) == (1.40, 3.85)


def test_longer_loops_move_the_blinks_in_each_segment():
    starts = blink_starts(10)
    assert len(starts) == 4
    assert starts[:2] == (1.40, 3.85) and starts[2:] != (6.40, 8.85)
    assert max(starts) + C.BLINK_HOLD_FRAMES / C.FPS < 10       # 끝을 넘어가지 않음(이음매)


def test_each_blink_holds_four_frames():
    starts = blink_starts(5)
    closed = [k for k in range(int(5 * C.FPS)) if is_closed(k / C.FPS, starts)]
    assert len(closed) == 2 * C.BLINK_HOLD_FRAMES
    assert closed[:4] == list(range(closed[0], closed[0] + 4))


@pytest.mark.parametrize("crop_w, scale", [(441, 1.0), (637, 1.0), (727, 1.0), (1024, 864 / 640)])
def test_output_grows_only_when_the_source_has_pixels(crop_w, scale):
    assert output_scale(crop_w) == pytest.approx(scale)


def fake_points(face_cx=500, face_y=400, fw=150, shoulder_w=400):
    pts = np.zeros((134, 2), np.float32)
    pts[2] = (face_cx - shoulder_w / 2, face_y + 2 * fw)
    pts[5] = (face_cx + shoulder_w / 2, face_y + 2 * fw)
    face = np.zeros((68, 2), np.float32)
    face[:17, 0] = np.linspace(face_cx - fw / 2, face_cx + fw / 2, 17)
    face[:17, 1] = face_y + 0.4 * fw
    face[17:27] = (face_cx, face_y - 0.3 * fw)
    face[30] = (face_cx, face_y + 0.1 * fw)
    pts[C.FACE_POINTS:C.FACE_POINTS + 68] = face
    return pts


def test_crop_keeps_canvas_ratio_and_stays_inside():
    alpha = np.zeros((1360, 1024), np.float32)
    alpha[150:, 300:700] = 1.0
    left, top, width, height = plan_crop(fake_points(), (1024, 1360), alpha)
    assert height / width == pytest.approx(C.CH / C.CW)
    assert left >= 0 and top >= 0 and left + width <= 1024 and top + height <= 1360
    assert top <= 150                                            # 정수리가 잘리지 않음
    assert width == pytest.approx(max(4.2 * 150, 2.1 * 400))     # 얼굴 폭 4.2배, 어깨가 넓으면 어깨 폭 2.1배
    narrow = plan_crop(fake_points(shoulder_w=200), (1024, 1360), alpha)
    assert narrow[2] == pytest.approx(4.2 * 150)                 # 어깨가 좁으면 얼굴 기준


def tags(**kw):
    base = dict(closed_eyes=0.95, one_eye_closed=0.0, tears=0.0, crying=0.0, hand_up=0.0)
    base.update(kw)
    return base


@pytest.mark.parametrize("new, face, reason", [
    (tags(), {"^_^": 0.03}, None),
    (tags(closed_eyes=0.2), {}, "덜 감김"),
    (tags(one_eye_closed=0.9, closed_eyes=0.0), {}, "윙크"),
    (tags(tears=0.6), {}, "눈물"),
    (tags(hand_up=0.5), {}, "손"),
    (tags(), {"^_^": 0.13}, "웃는 눈"),
])
def test_closed_eye_check(new, face, reason):
    got = evaluate(tags(closed_eyes=0.0), new, face)
    assert (not got) if reason is None else any(r.startswith(reason) for r in got)


def test_tears_already_in_the_original_are_not_a_failure():
    assert not evaluate(tags(closed_eyes=0.0, tears=0.7), tags(tears=0.75), {})


def test_seam_blend_keeps_original_outside_and_paste_inside():
    rng = np.random.default_rng(0)
    orig, pasted = rng.random((64, 64, 3)).astype(np.float32), rng.random((64, 64, 3)).astype(np.float32)
    assert np.allclose(seam_blend(orig, pasted, np.zeros((64, 64))), orig, atol=1e-5)
    assert np.allclose(seam_blend(orig, pasted, np.ones((64, 64))), pasted, atol=1e-5)


def test_lid_tone_moves_pasted_skin_toward_the_surroundings():
    orig = np.full((120, 160, 3), 0.85, np.float32)
    out = orig.copy()
    out[40:80, 50:110] = 0.70                                    # 붙인 자리가 어두움
    mask = np.zeros((120, 160), np.float32)
    mask[40:80, 50:110] = 1
    plan = dict(eyes=[dict(outer=[50, 60], inner=[110, 60], top=45, bottom=75)])
    fixed = match_lid_tone(orig, out, mask, plan)
    assert abs(fixed[60, 80].mean() - 0.85) < abs(out[60, 80].mean() - 0.85)
    assert np.allclose(fixed[5, 5], orig[5, 5], atol=2 / 255)    # 바깥은 그대로


# ---- 진입점 계약(2026-11-11 코덱스 사전검토): 영상 경로는 작업 폴더 기준 절대 경로, 실패는 0이 아닌 종료 코드 ----

def fake_stages(monkeypatch, tmp_path, *, fail_stage=None, write_video=True, needs_review=False):
    """작업 프로세스 대신 단계별 결과 파일만 쓴다. render는 실제 render.py처럼 파일 '이름'만 기록한다."""
    import json
    from pathlib import Path
    from genai_lab.app.live_illustration import pipeline
    from genai_lab.app import style_redraw_pipeline
    monkeypatch.setattr(pipeline, "build_request", lambda image, runtime, seconds, weight: dict(
        image=str(image), seconds=seconds, style_lora_weight=weight, analysis_python="python"))
    ran = []

    def run_process(command, log, timeout, cancelled, stage, env):
        folder = Path(command[-1])
        ran.append((stage, env.get("CUDA_VISIBLE_DEVICES")))
        if stage == fail_stage:
            (folder / f"{stage}-error.json").write_text(
                json.dumps(dict(user_message="눈을 찾지 못했습니다.", message="detail")), encoding="utf-8"
            )
            return 1

        if stage == "eyes":
            (folder / "eyes.json").write_text(
                json.dumps(dict(needs_review=needs_review, chosen=42, peak_reserved_gib=5.4)), encoding="utf-8"
            )

        if stage == "render":
            if write_video:
                (folder / "live.mp4").write_bytes(b"mp4")
                (folder / "live.gif").write_bytes(b"gif")

            (folder / "render.json").write_text(
                json.dumps(dict(mp4="live.mp4", gif="live.gif", seconds=5.0, size=[640, 676], frames=120)),
                encoding="utf-8"
            )

        return 0

    monkeypatch.setattr(style_redraw_pipeline, "run_process", run_process)
    return pipeline, ran


def test_outcome_files_are_absolute_paths_that_exist_from_any_current_folder(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)         # 시험을 돌리는 쪽이 GPU를 숨겨 두었을 수 있다
    pipeline, ran = fake_stages(monkeypatch, tmp_path)
    work = tmp_path / "work" / "live"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)                                    # 앱처럼 현재 폴더가 작업 폴더와 다르다
    outcome = pipeline.run_live_illustration(tmp_path / "saved.png", work)
    assert outcome["state"] == "done" and [stage for stage, _ in ran] == ["prepare", "render"]      # 깜빡임을 끈 기본(11/13)
    assert [gpu for _, gpu in ran] == ["-1", "-1"]                  # GPU 단계가 없다
    for key in ("mp4", "gif"):
        path = Path(outcome["files"][key])
        assert path.is_absolute() and path.is_file() and path.parent == work.resolve(), key

    assert Path(outcome["files"]["mp4"]).read_bytes() == b"mp4"
    import json
    assert json.loads((work / "outcome.json").read_text(encoding="utf-8"))["files"] == outcome["files"]


def test_missing_video_file_is_a_failure_not_a_done(tmp_path, monkeypatch):
    pipeline, _ = fake_stages(monkeypatch, tmp_path, write_video=False)
    outcome = pipeline.run_live_illustration(tmp_path / "saved.png", tmp_path / "live")
    assert outcome["state"] == "failed" and "영상 파일이 만들어지지 않았습니다" in outcome["message"] and "files" not in outcome


def test_command_line_exit_code_tells_success_from_failure(tmp_path, monkeypatch, capsys):
    pipeline, _ = fake_stages(monkeypatch, tmp_path)
    assert pipeline.main([str(tmp_path / "saved.png"), str(tmp_path / "ok")]) == 0
    pipeline, _ = fake_stages(monkeypatch, tmp_path, fail_stage="render")
    assert pipeline.main([str(tmp_path / "saved.png"), str(tmp_path / "failed")]) == 1
    monkeypatch.setattr(pipeline, "run_live_illustration", lambda *a, **k: dict(state="cancelled"))
    assert pipeline.main(["a.png", "b"]) == 2
    monkeypatch.setattr(pipeline, "run_live_illustration", lambda *a, **k: dict(state="running"))
    assert pipeline.main(["a.png", "b"]) == 3
    assert pipeline.EXIT_CODES == dict(done=0, needs_review=0, failed=1, cancelled=2)
    capsys.readouterr()


def test_blink_is_off_by_default_and_can_be_turned_back_on(tmp_path, monkeypatch):
    """11/13 사용자 결정: 감은 눈을 붙이면 눈 주위에 밝은 경계선이 보여 깜빡임을 기본에서 뺐다. 코드는 남아 있어 설정 하나로 다시 켠다."""
    from genai_lab.app.live_illustration import constants as C
    assert C.CLOSED_EYES is False
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    pipeline, ran = fake_stages(monkeypatch, tmp_path)
    assert [name for name, _, _ in pipeline.stages()] == ["prepare", "render"] and not any(gpu for _, _, gpu in pipeline.stages())
    monkeypatch.setattr(C, "CLOSED_EYES", True)
    assert [name for name, _, _ in pipeline.stages()] == ["prepare", "eyes", "paste", "render"]
    outcome = pipeline.run_live_illustration(tmp_path / "saved.png", tmp_path / "with-blink")
    assert outcome["state"] == "done" and outcome["closed_eye_seed"] == 42
    assert [stage for stage, _ in ran] == ["prepare", "eyes", "paste", "render"] and [gpu for _, gpu in ran] == ["-1", None, "-1", "-1"]


def test_needs_review_only_comes_from_the_closed_eye_check(tmp_path, monkeypatch):
    from genai_lab.app.live_illustration import constants as C
    pipeline, _ = fake_stages(monkeypatch, tmp_path, needs_review=True)
    assert pipeline.run_live_illustration(tmp_path / "saved.png", tmp_path / "off")["state"] == "done"     # 끈 상태에서는 검사 자체가 없다
    monkeypatch.setattr(C, "CLOSED_EYES", True)
    on = pipeline.run_live_illustration(tmp_path / "saved.png", tmp_path / "on")
    assert on["state"] == "needs_review" and pipeline.main([str(tmp_path / "saved.png"), str(tmp_path / "on-cli")]) == 0


def test_build_request_needs_flux_only_with_blink(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from genai_lab.app import style_redraw_pipeline
    from genai_lab.app.live_illustration import constants as C
    from genai_lab.app.live_illustration import pipeline
    present = {
        key: tmp_path / key
        for key in ("model_cache", "head_semantic_repo", "head_semantic_checkpoint", "pose_python", "pose_models")
    }
    for path in present.values():
        path.mkdir()

    monkeypatch.setattr(style_redraw_pipeline, "request_paths", lambda runtime: {k: str(v) for k, v in present.items()})
    runtime = SimpleNamespace(analysis_python="python")
    request = pipeline.build_request(tmp_path / "saved.png", runtime)                # FLUX 경로 없이도 된다
    assert request["seconds"] == 5 and "flux_model" not in request
    monkeypatch.setattr(C, "CLOSED_EYES", True)
    import pytest
    with pytest.raises(FileNotFoundError, match="flux_model"):
        pipeline.build_request(tmp_path / "saved.png", runtime)


def test_render_ignores_a_leftover_closed_eye_picture_when_blink_is_off():
    source = (Path(__file__).resolve().parents[1] / "genai_lab" / "app" / "live_illustration" / "render.py").read_text(
        encoding="utf-8"
    )
    assert "use_closed = C.CLOSED_EYES and closed_path.exists()" in source and "if use_closed else None" in source
