"""사용자 화면 흐름 그대로 GPU 시험(D-156): 작업실을 사용자 화면(ProductFlow)으로 화면 없이 띄우고,
줄마다 캐릭터(·의상)를 고른 뒤 '이미지 생성'을 누르고, 끝나면 '저장'까지 한다. 장면 칸은 비워 자동 장면 조합을 쓴다.
확인 창이 없는 흐름이라 사람 대신 넘기는 창은 저장 위치 하나뿐이다.

사용: python scripts/product_flow_run.py <줄 목록 json> <출력 폴더> [--case-minutes N] [--stop-on-failure]
  --case-minutes N    한 줄의 시간 상한(기본 240). 넘으면 그 줄을 실패로 적고 실행을 끝낸다(종료 코드 124, 뒤 줄은 "not_run").
  --stop-on-failure   한 줄이 실패하면 뒤 줄을 하지 않는다("not_run"으로 적음, 종료 코드 1).
  --max-reserved-gib N  줄이 끝난 뒤 generation.json의 GPU 예약 최고가 N을 넘으면 그 줄을 실패("memory_over")로 적는다.
줄이 끝날 때마다 이 프로세스(앱 부모)의 RAM을 parent_memory에 적는다(다음 줄을 시작하기 전의 값).
  줄 목록: [{"case": "A1", "character": "...", "garment": null 또는 "..."}, ...]
출력: <출력 폴더>/runs/<run id>/(실행 기록), <출력 폴더>/<case>-saved.png(AI 생성 표시 포함), batch-status.json, summary.json
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("GENAI_STUDIO_DEVELOPER", None)          # 사용자 화면(D-151)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import genai_lab.ui.studio_controller as controller  # noqa: E402

OUT = None
status = dict(state="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), cases={})
errors = []
saved_path = {}


def parent_memory():
    """이 프로세스(앱 부모)의 RAM. 줄이 끝난 직후, 다음 줄을 시작하기 전에 부른다. psutil이 없으면 None."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        return dict(
            pid=os.getpid(),
            rss=info.rss,
            private=getattr(info, "private", info.vms),
            time=time.strftime("%Y-%m-%d %H:%M:%S")
        )
    except Exception:  # noqa: BLE001 — 측정 실패가 실행을 막지 않게
        return None


def reserved_peak(run_directory):
    """앱이 적은 GPU 예약 최고(GiB). 기록이 없으면 None."""
    try:
        return json.loads((Path(run_directory) / "flux" / "generation.json").read_text(encoding="utf-8")).get(
            "peak_reserved_gib"
        )
    except (OSError, ValueError, TypeError):
        return None


def save_status():
    temporary = OUT / "batch-status.tmp"
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, OUT / "batch-status.json")


QMessageBox.exec = lambda self: errors.append(self.text() + " | " + self.detailedText()[-1500:]) or 0
QMessageBox.warning = staticmethod(lambda parent, title, text, *a, **k: errors.append(f"{title}: {text}") or 0)
QMessageBox.information = staticmethod(lambda parent, title, text, *a, **k: errors.append(f"{title}: {text}") or 0)
controller.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(saved_path["next"]), "PNG (*.png)"))


def run_case(window, case, limit_minutes=240, max_reserved_gib=None):
    try:
        _run_case(window, case, limit_minutes, max_reserved_gib)
    finally:
        record = status["cases"].get(case["case"])
        if isinstance(record, dict):
            record["parent_memory"] = parent_memory()
            save_status()


def _run_case(window, case, limit_minutes, max_reserved_gib):
    app = QApplication.instance()
    errors.clear()
    record = status["cases"][case["case"]] = dict(
        state="running", character=case["character"], garment=case.get("garment")
    )
    save_status()
    window.style_path = case["character"]
    window.selected_outfit_path = Path(case["garment"]) if case.get("garment") else None
    window.studio.results = None
    window.update_input_ready_status()
    window.studio.product.scene_input.setText("")          # 장면 칸 비움 = 자동 장면 조합
    window.studio.product.adult_check.setChecked(True)     # 성인 확인(D-227): 시험 줄 목록은 사람이 성인으로 확인한 캐릭터만
    if not window.generate_button.isEnabled():
        record.update(state="failed", errors=["'이미지 생성'이 꺼져 있음: " + window.status_label.text()])
        save_status()
        return

    start = time.monotonic()          # 시간 상한은 단조 시계로 잰다

    # 비교 시험에서만 저장된 장면을 재사용한다. 일반 시험은 앱의 자동 조합을 그대로 사용한다.
    fixed_scene = case.get("fixed_scene")
    if fixed_scene is None:
        window.generate_button.click()
    else:
        from unittest.mock import patch
        with patch.object(window.studio.product, "choose_scene", return_value=fixed_scene.copy()):
            window.generate_button.click()

    finished = False
    while time.monotonic() - start < limit_minutes * 60:
        app.processEvents()
        time.sleep(0.5)
        studio = window.studio
        if studio.task is None and not studio.confirming and (studio.results is not None or errors):
            finished = True
            break
        if int(time.monotonic() - start) % 60 == 0:
            record.update(elapsed_seconds=round(time.monotonic() - start), status_label=window.status_label.text())
            save_status()

    run_directory = window.studio.run_directory
    record.update(
        seconds=round(time.monotonic() - start),
        run=str(run_directory),
        status_label=window.status_label.text(),
        errors=list(errors)
    )
    if not finished:          # 시간 상한: 작업이 아직 돌고 있다. 이 줄을 실패로 적고 부르는 쪽이 실행을 끝낸다.
        record.update(state="timeout", errors=[*errors, f"시간 상한 {limit_minutes}분을 넘었습니다."])
        save_status()
        return

    record["peak_reserved_gib"] = reserved_peak(run_directory) if run_directory else None
    scene = Path(run_directory) / "scene.json"
    if scene.is_file():
        record["scene"] = json.loads(scene.read_text(encoding="utf-8"))

    if fixed_scene is not None and record.get("scene") != fixed_scene:
        record.update(state="failed", errors=[*errors, "기록된 장면이 고정 비교 조건과 다릅니다."])
        save_status()
        return

    if window.studio.results is None:
        record["state"] = "failed"
        save_status()
        return

    record["result"] = str(window.studio.results.current_path)
    saved_path["next"] = OUT / f"{case['case']}-saved.png"
    window.save_candidate_button.click()                   # 사용자 화면 '저장' = 사용 결정 기록 + AI 생성 표시
    record["saved"] = str(saved_path["next"]) if saved_path["next"].exists() else None
    record["state"] = "ok" if record["saved"] and not errors else "failed"
    record["errors"] = list(errors)
    if (
        max_reserved_gib is not None
        and record["peak_reserved_gib"] is not None
        and record["peak_reserved_gib"] > max_reserved_gib
    ):
        record.update(
            state="memory_over",
            errors=[*errors, f"GPU 예약 최고 {record['peak_reserved_gib']}GiB가 상한 {max_reserved_gib}GiB를 넘었습니다."]
        )

    save_status()


EXIT = os._exit          # 시험에서 바꿔 끼운다


def parse_arguments(argv):
    """<줄 목록> <출력 폴더> [--case-minutes N] [--stop-on-failure]"""
    import argparse
    parser = argparse.ArgumentParser(description="사용자 화면 흐름 그대로 실행")
    parser.add_argument("cases")
    parser.add_argument("out")
    parser.add_argument("--case-minutes", type=float, default=240)
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--max-reserved-gib", type=float, default=None)
    return parser.parse_args(argv)


def finish(state):
    status.update(state=state, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    save_status()
    (OUT / "summary.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v.get("state") for k, v in status["cases"].items()}, ensure_ascii=False))


def main(argv=None):
    global OUT
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    cases, OUT = Path(args.cases), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    status.update(state="running", cases={})
    app = QApplication.instance() or QApplication([])
    from gui_main import GenAILabWindow
    window = GenAILabWindow()
    if window.studio.product is None:
        raise SystemExit("사용자 화면이 아닙니다(GENAI_STUDIO_DEVELOPER가 켜져 있음).")

    window.studio.output_root = OUT / "runs"
    rows = json.loads(cases.read_text(encoding="utf-8"))
    for index, case in enumerate(rows):
        try:
            run_case(window, case, limit_minutes=args.case_minutes, max_reserved_gib=args.max_reserved_gib)
        except Exception:  # noqa: BLE001
            status["cases"][case["case"]] = dict(
                state="crashed", traceback=traceback.format_exc()[-3000:], parent_memory=parent_memory()
            )
            save_status()

        state = status["cases"][case["case"]].get("state")
        if state == "timeout" or (args.stop_on_failure and state != "ok"):
            for later in rows[index + 1:]:
                status["cases"][later["case"]] = dict(state="not_run", reason=f"{case['case']}: {state}")

            finish("stopped")
            if state == "timeout":          # 작업이 아직 돌고 있어 창을 닫고 기다릴 수 없다. 남은 작업 프로세스는 부르는 쪽(memory_probe)이 정리한다.
                sys.stdout.flush()
                EXIT(124)

            window.close()
            status["exit_code"] = 1
            return status

    finish("finished")
    window.close()
    return status


if __name__ == "__main__":
    sys.exit(main().get("exit_code", 0))
