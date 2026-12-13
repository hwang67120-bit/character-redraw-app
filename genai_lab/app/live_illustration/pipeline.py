"""진입점: 저장한 그림 한 장 → 2D 라이브(작업 프로세스를 차례로 — 기본은 prepare → render 두 단계).

    from genai_lab.app.live_illustration.pipeline import run_live_illustration
    outcome = run_live_illustration("saved.png", "out/live-1", seconds=5)

앱 화면 연결은 아직 하지 않는다(코덱스 인체 보정 6단계 뒤, docs/LIVE_ILLUSTRATION_DESIGN.md).
GPU는 eyes 단계만 쓴다(FLUX, 상한 6.5GiB). 나머지는 CUDA를 숨긴 CPU 프로세스.
2026-11-13부터 깜빡임(eyes·paste)은 기본에서 빠졌다(constants.CLOSED_EYES = False) — 모든 단계가 CPU다.
"""
import json
import os
import sys
import time
from pathlib import Path

ALL_STAGES = (("prepare", 900, False), ("eyes", 1200, True), ("paste", 300, False), ("render", 900, False))
BLINK_STAGES = ("eyes", "paste")


def stages():
    """지금 설정의 단계. 깜빡임이 꺼져 있으면 감은 눈을 그리고 붙이는 두 단계를 건너뛴다."""
    from genai_lab.app.live_illustration import constants as C
    return tuple(stage for stage in ALL_STAGES if C.CLOSED_EYES or stage[0] not in BLINK_STAGES)


STAGES = stages()
WORKER = Path(__file__).with_name("worker.py")


def build_request(image_path, runtime=None, seconds=5, style_lora_weight=1.0):
    """작업 프로세스용 요청: 앱과 같은 모델 경로(request_paths — 모델 폴더가 정해졌으면 그 배치)."""
    from genai_lab.app.style_redraw_pipeline import request_paths
    from genai_lab.app.studio_generation import StudioRuntime
    runtime = runtime or StudioRuntime.from_environment()
    paths = request_paths(runtime)
    from genai_lab.app.live_illustration import constants as C
    need = (("flux_model", "flux_style_lora") if C.CLOSED_EYES else ()) + (   # FLUX는 감은 눈을 그릴 때만 필요하다
        "model_cache", "head_semantic_repo", "head_semantic_checkpoint", "pose_python", "pose_models")
    missing = [k for k in need if not paths.get(k) or not Path(paths[k]).exists()]
    if missing:
        raise FileNotFoundError("2D 라이브에 필요한 모델·환경이 없습니다: " + ", ".join(missing))

    return dict(paths, image=str(Path(image_path).resolve()), seconds=seconds, style_lora_weight=float(style_lora_weight),
                analysis_python=str(getattr(runtime, "analysis_python", sys.executable)))


def run_live_illustration(
    image_path, directory, runtime=None, seconds=5, style_lora_weight=1.0, cancelled=None, progress=None
):
    """반환: outcome dict(state=done|needs_review|failed|cancelled, files, seconds, ...). outcome.json에도 쓴다.
    style_lora_weight: 그림을 만들 때 쓴 그림체 세기(털 수인이면 0, D-255) — 감은 눈도 같은 세기로 그린다."""
    from genai_lab.infra.child_env import child_environment
    from genai_lab.app.style_redraw_pipeline import run_process
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    started = time.time()
    outcome = dict(state="running", image=str(image_path), stage_seconds={})
    try:
        req = build_request(image_path, runtime, seconds, style_lora_weight)
        (d / "request.json").write_text(json.dumps(req, ensure_ascii=False, indent=1), encoding="utf-8")
        for stage, timeout, gpu in stages():
            if cancelled and cancelled():
                outcome.update(state="cancelled", stage=stage)
                break
            if progress:
                progress(stage)

            env = child_environment()
            if not gpu:
                env["CUDA_VISIBLE_DEVICES"] = "-1"

            t0 = time.time()
            code = run_process([req["analysis_python"], "-X", "utf8", str(WORKER), stage, str(d)], d / f"{stage}.log",
                               timeout, cancelled, stage, env)
            outcome["stage_seconds"][stage] = round(time.time() - t0, 1)
            if code != 0:
                err = d / f"{stage}-error.json"
                info = json.loads(err.read_text(encoding="utf-8")) if err.exists() else {}
                outcome.update(state="failed", stage=stage, message=info.get("user_message") or "2D 라이브를 생성하지 못했습니다.",
                               detail=info.get("message"))
                break
        else:
            eyes_record = d / "eyes.json"                    # 깜빡임을 끈 기본 설정에서는 없다
            check = json.loads(eyes_record.read_text(encoding="utf-8")) if eyes_record.is_file() else {}
            rendered = json.loads((d / "render.json").read_text(encoding="utf-8"))

            # render.json에는 파일 이름만 있다. 부르는 쪽(앱 화면)은 현재 폴더가 다르므로 작업 폴더 기준 절대 경로로 돌려주고, 실제로 있는지 확인한다.
            files = {key: (d / Path(rendered[key]).name).resolve() for key in ("mp4", "gif")}
            missing = [key for key, path in files.items() if not path.is_file() or path.stat().st_size == 0]
            if missing:
                raise FileNotFoundError("영상 파일이 만들어지지 않았습니다: " + ", ".join(missing))

            outcome.update(state="needs_review" if check.get("needs_review") else "done",
                           files={key: str(path) for key, path in files.items()}, size=rendered["size"],
                           loop_seconds=rendered["seconds"], closed_eye_seed=check.get("chosen"),
                           peak_reserved_gib=check.get("peak_reserved_gib"))
            if check.get("needs_review"):
                outcome["message"] = "눈 감는 그림이 자동 검사를 통과하지 못했습니다. 영상을 확인해 주세요."
    except Exception as error:                                    # 요청 준비 실패 등
        name = type(error).__name__
        outcome.update(state="cancelled" if name == "StyleRedrawCancelled" else "failed", message=str(error)[:300])

    outcome["seconds"] = round(time.time() - started, 1)
    (d / "outcome.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=1), encoding="utf-8")
    return outcome


EXIT_CODES = {"done": 0, "needs_review": 0, "failed": 1, "cancelled": 2}          # needs_review는 영상을 만든 것이므로 0


def main(argv=None):
    """명령줄 실행. 종료 코드: 0 = 영상을 만듦(done, needs_review), 1 = 실패, 2 = 취소, 3 = 그 밖의 상태."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        raise SystemExit("사용: python -m genai_lab.app.live_illustration.pipeline <그림.png> <작업 폴더> [초]")

    outcome = run_live_illustration(argv[0], argv[1], seconds=float(argv[2]) if len(argv) > 2 else 5)
    print(json.dumps(outcome, ensure_ascii=False, indent=1))
    return EXIT_CODES.get(outcome.get("state"), 3)


if __name__ == "__main__":
    sys.exit(main())
