"""사용자 화면 GPU 시험 실행기(D-156, D-222 FLUX 한 경로): 생성만 가짜로 바꾸고 '이미지 생성' → 저장까지 화면 없이 도는지(CPU)."""
import importlib.util
import json
from pathlib import Path

from PIL import Image

from genai_lab.app import style_redraw_pipeline
from genai_lab.ui import studio_free_generation as free_ui
from saved_image import saved_as
from test_studio_product import fake_flux

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "product_flow_run.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("product_flow_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_clicks_generate_and_saves_each_case(tmp_path, monkeypatch):
    monkeypatch.delenv("GENAI_STUDIO_DEVELOPER", raising=False)
    character = tmp_path / "character.png"
    garment = tmp_path / "garment.png"
    Image.new("RGB", (8, 8), (30, 60, 90)).save(character)
    Image.new("RGB", (8, 8), (0, 0, 200)).save(garment)
    from genai_lab.core import model_check
    monkeypatch.setattr(model_check, "require_flux_models", lambda *a, **k: None)
    monkeypatch.setattr(free_ui, "analyze_base", lambda source, runtime: dict(source=str(source), character_scores={},
                                                                              groups=dict(fixed=[], appearance=[], body=[])))
    calls = []
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_flux(calls))
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([dict(case="A1", character=str(character), garment=None),
                                 dict(case="B1", character=str(character), garment=str(garment))]), encoding="utf-8")
    status = load_runner().main([str(cases), str(tmp_path / "out")])
    assert {k: v["state"] for k, v in status["cases"].items()} == dict(A1="ok", B1="ok")
    assert calls[0]["garment_path"] is None and calls[1]["garment_path"] == garment
    assert all(c["scene"] and "head to feet" in c["scene"] for c in calls)                 # 장면 자동 조합
    assert status["cases"]["A1"]["scene"]["source"] == "scene_composer"
    shown = Path(status["cases"]["B1"]["result"])                                           # 처음 보여 준 후보를 저장
    assert saved_as(tmp_path / "out" / "B1-saved.png", shown)


def test_stop_on_failure_skips_later_cases_and_reports_it(tmp_path, monkeypatch):
    """메모리 측정용(2026-11-10): 한 줄이 실패하면 뒤 줄을 돌리지 않고 not_run으로 적는다. 기본값은 예전처럼 계속 돈다."""
    monkeypatch.delenv("GENAI_STUDIO_DEVELOPER", raising=False)
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8), (30, 60, 90)).save(character)
    from genai_lab.core import model_check
    monkeypatch.setattr(model_check, "require_flux_models", lambda *a, **k: None)
    monkeypatch.setattr(free_ui, "analyze_base", lambda source, runtime: dict(source=str(source), character_scores={},
                                                                              groups=dict(fixed=[], appearance=[], body=[])))
    calls = []
    good = fake_flux(calls)

    def failing_first(source, directory, runtime=None, **kw):
        if not calls:
            calls.append("failed")
            raise RuntimeError("GPU 예약 메모리가 한도를 넘음")

        return good(source, directory, runtime, **kw)

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", failing_first)
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps([dict(case=name, character=str(character), garment=None) for name in ("A1", "A2", "A3")]),
        encoding="utf-8"
    )
    status = load_runner().main([str(cases), str(tmp_path / "out"), "--stop-on-failure", "--case-minutes", "5"])
    states = {k: v["state"] for k, v in status["cases"].items()}
    assert states == dict(A1="failed", A2="not_run", A3="not_run") and status["state"] == "stopped" and status["exit_code"] == 1
    assert status["cases"]["A2"]["reason"] == "A1: failed" and calls == ["failed"]
    memory = status["cases"]["A1"]["parent_memory"]                 # 줄이 끝난 직후의 앱 부모 RAM
    assert memory["rss"] > 0 and memory["private"] > 0 and "parent_memory" not in status["cases"]["A2"]
    assert json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["state"] == "stopped"


def test_arguments_keep_the_old_defaults():
    args = load_runner().parse_arguments(["cases.json", "out"])
    assert args.case_minutes == 240 and args.stop_on_failure is False


def test_reserved_memory_over_the_limit_fails_the_case_and_every_case_records_parent_memory(tmp_path, monkeypatch):
    monkeypatch.delenv("GENAI_STUDIO_DEVELOPER", raising=False)
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8), (30, 60, 90)).save(character)
    from genai_lab.core import model_check
    monkeypatch.setattr(model_check, "require_flux_models", lambda *a, **k: None)
    monkeypatch.setattr(free_ui, "analyze_base", lambda source, runtime: dict(source=str(source), character_scores={},
                                                                              groups=dict(fixed=[], appearance=[], body=[])))
    calls = []
    plain = fake_flux(calls)
    peaks = iter((5.4, 6.8, 5.0))

    def with_peak(source, directory, runtime=None, **kw):
        outcome = plain(source, directory, runtime, **kw)
        path = Path(directory) / "generation.json"
        path.write_text(
            json.dumps(dict(json.loads(path.read_text(encoding="utf-8")), peak_reserved_gib=next(peaks))),
            encoding="utf-8"
        )
        return outcome

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", with_peak)
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps([dict(case=name, character=str(character), garment=None) for name in ("A1", "A2", "A3")]),
        encoding="utf-8"
    )
    status = load_runner().main([str(cases), str(tmp_path / "out"), "--stop-on-failure", "--max-reserved-gib", "6.5"])
    states = {k: v["state"] for k, v in status["cases"].items()}
    assert states == dict(A1="ok", A2="memory_over", A3="not_run") and len(calls) == 2
    assert status["cases"]["A1"]["peak_reserved_gib"] == 5.4 and status["cases"]["A2"]["peak_reserved_gib"] == 6.8
    assert all(status["cases"][name]["parent_memory"]["rss"] > 0 for name in ("A1", "A2"))


def test_case_time_limit_marks_timeout_and_ends_the_run_with_124(tmp_path, monkeypatch):
    """건별 시간 상한: 그 줄은 timeout, 뒤 줄은 not_run, 종료 코드 124로 끝낸다(남은 작업 프로세스 정리는 memory_probe 몫)."""
    import threading
    import pytest
    monkeypatch.delenv("GENAI_STUDIO_DEVELOPER", raising=False)
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8), (30, 60, 90)).save(character)
    from genai_lab.core import model_check
    monkeypatch.setattr(model_check, "require_flux_models", lambda *a, **k: None)
    monkeypatch.setattr(free_ui, "analyze_base", lambda source, runtime: dict(source=str(source), character_scores={},
                                                                              groups=dict(fixed=[], appearance=[], body=[])))
    release, calls = threading.Event(), []
    plain = fake_flux(calls)

    def slow(source, directory, runtime=None, **kw):
        release.wait(20)                       # 상한(약 1.2초)보다 오래 걸리는 생성
        return plain(source, directory, runtime, **kw)

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", slow)
    runner = load_runner()

    class Exited(Exception):
        pass

    def fake_exit(code):
        raise Exited(code)

    monkeypatch.setattr(runner, "EXIT", fake_exit)
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps([dict(case=name, character=str(character), garment=None) for name in ("A1", "A2")]), encoding="utf-8"
    )
    try:
        with pytest.raises(Exited) as stopped:
            runner.main([str(cases), str(tmp_path / "out"), "--case-minutes", "0.02", "--stop-on-failure"])
    finally:
        release.set()                          # 남은 가짜 작업을 풀어 준다

    assert stopped.value.args == (124,)
    saved = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert saved["state"] == "stopped" and saved["cases"]["A1"]["state"] == "timeout" and saved["cases"]["A2"]["state"] == "not_run"
    assert "시간 상한" in saved["cases"]["A1"]["errors"][-1] and saved["cases"]["A1"]["parent_memory"]["rss"] > 0
