"""작업 프로세스: python -m genai_lab.app.live_illustration.worker <prepare|eyes|paste|render> <작업 폴더>
request.json만 읽고 결과를 같은 폴더에 쓴다. 실패하면 <단계>-error.json을 남기고 0이 아닌 코드로 끝난다."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main(stage, folder):
    d = Path(folder)
    started = time.time()
    if stage == "prepare":
        from genai_lab.app.live_illustration.prepare import prepare
        result = dict(plan=prepare(d))
    elif stage == "eyes":
        from genai_lab.app.live_illustration.eyes import draw_closed
        result = draw_closed(d)
    elif stage == "paste":
        from PIL import Image
        from genai_lab.app.live_illustration.eyes import compose_closed
        result = dict(paste_fraction=compose_closed(d, Image.open(d / "closed-full.png")))
    elif stage == "render":
        from genai_lab.app.live_illustration.render import render
        req = json.loads((d / "request.json").read_text(encoding="utf-8"))
        result = render(d, req.get("seconds", 5))
    else:
        raise SystemExit(f"알 수 없는 단계: {stage}")

    result["seconds_taken"] = round(time.time() - started, 1)
    (d / f"{stage}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    stage_name, work = sys.argv[1], sys.argv[2]
    try:
        main(stage_name, work)
    except Exception as error:
        from genai_lab.app.live_illustration.prepare import LiveIllustrationError
        Path(work, f"{stage_name}-error.json").write_text(json.dumps(dict(
            stage=stage_name, error_type=type(error).__name__, message=str(error)[:500],
            user_message=str(error) if isinstance(error, LiveIllustrationError) else None), ensure_ascii=False), encoding="utf-8")
        raise
