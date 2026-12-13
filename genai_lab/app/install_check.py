"""설치 확인(11/11 사용자 결정 "다른 PC에서도 같은 결과가 나와야 하고, 설치 확인 기능으로 잰다", docs/INSTALLER_DESIGN.md 6절).

고정 사례 하나(configs/install_check/case.json: 고정 캐릭터 그림 M007·고정 장면 문장, 옷 그림 없음)를 정식 생성 경로(run_style_redraw)로
그려 후보 3장을, 개발 PC에서 기록한 기준(reference.json + 미리보기 그림)과 비교한다.
- 같음: 최종 그림 SHA-256이 기준과 같다(같은 PC·같은 GPU 계열이면 비트까지 같음, D-223·D-231).
- 허용 범위: SHA는 다르지만 미리보기(256x340)의 평균 차이·바뀐 화소 비율이 기준 이하(다른 GPU·드라이버의 미세한 수치 차이).
- 다름: 그보다 크거나 후보가 빠짐.
생성을 막거나 설정을 바꾸지 않는다. 결과는 보여 주고 report.json·sheet.jpg로 남긴다.

    확인: python -m genai_lab.app.install_check run <결과 폴더>
    기준 기록(개발 PC, GPU): python -m genai_lab.app.install_check record <작업 폴더>   → configs/install_check/reference.json·ref-seed*.png
"""
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP_ROOT = Path(__file__).resolve().parents[2]
CONFIG = APP_ROOT / "configs" / "install_check"
THUMB = (256, 340)                 # 1024x1360의 1/4 — 기준 미리보기 그림은 이 크기로 앱에 넣는다
CHANGED_LEVEL = 16                 # 미리보기에서 0~255 기준 이만큼 넘게 바뀐 화소를 '바뀐 화소'로 센다
SIMILAR_MEAN_ABS = 4.0             # 허용 범위: 평균 차이(0~255) 이하
SIMILAR_CHANGED = 0.08             # 허용 범위: 바뀐 화소 비율 이하
VERDICTS = ("identical", "similar", "different")


class InstallCheckError(Exception):
    pass


def sha256(path):
    """파일의 SHA-256을 구한다(큰 파일도 조금씩 읽는다).

    입력: path — 파일 경로.
    반환: str — 16진수 64자.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def load_case(config=CONFIG):
    """설치 확인에 쓸 고정 사례를 읽는다.

    입력: config — 설정 폴더(case.json과 그림이 있다).
    반환: dict — 사례 내용에 character_path를 더한 것. 그림이 바뀌었으면 InstallCheckError.
    """
    case = json.loads((config / "case.json").read_text(encoding="utf-8"))
    character = config / case["character"]
    if sha256(character) != case["character_sha256"]:
        raise InstallCheckError("설치 확인용 그림이 바뀌었습니다. 다시 설치해 주세요.")

    return dict(case, character_path=character)


def load_reference(config=CONFIG):
    """개발 PC에서 기록해 둔 기준 결과를 읽는다.

    입력: config — 설정 폴더.
    반환: dict. 기준 파일(reference.json)이 없으면 None.
    """
    path = config / "reference.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def thumbnail(path):
    """그림을 비교용 작은 크기로 줄인다.

    입력: path — 그림 경로.
    반환: PIL 그림(RGB).
    """
    with Image.open(path) as image:
        return image.convert("RGB").resize(THUMB, Image.Resampling.LANCZOS)


def difference(now, reference):
    """미리보기 두 장의 차이: 평균 차이(0~255)와 CHANGED_LEVEL 넘게 바뀐 화소 비율."""
    a = np.asarray(now, np.int16)
    b = np.asarray(reference, np.int16)
    d = np.abs(a - b)
    return dict(
        mean_abs=round(float(d.mean()), 3), changed_fraction=round(float((d.max(-1) > CHANGED_LEVEL).mean()), 4)
    )


def verdict(same_sha, diff):
    """결과 그림이 기준과 얼마나 같은지 판정한다.

    입력: same_sha — 파일이 기준과 완전히 같은지, diff — 줄인 그림끼리의 차이(mean_abs·changed_fraction, 없으면 None).
    반환: str — "identical"(완전히 같음), "similar"(차이가 허용 범위 안), "different".
    """
    if same_sha:
        return "identical"
    if diff is not None and diff["mean_abs"] <= SIMILAR_MEAN_ABS and diff["changed_fraction"] <= SIMILAR_CHANGED:
        return "similar"

    return "different"


def overall(rows):
    """가장 나쁜 후보의 판정이 전체 판정."""
    if not rows:
        return "different"

    return max((row["verdict"] for row in rows), key=VERDICTS.index)


def system_info():
    """보고서에 남길 PC 정보(그래픽카드·드라이버·파이썬). 실패해도 확인은 계속한다."""
    info = dict(python=platform.python_version(), windows=platform.platform())
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        info["gpu"] = out[0] if out else None
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None

    release = APP_ROOT.parent / "RELEASE_MANIFEST.json"      # 설치본이면 묶음을 만든 커밋
    if release.is_file():
        info["source_commit"] = json.loads(release.read_text(encoding="utf-8")).get("source_commit")

    return info


def candidates(run_dir):
    """생성 기록의 후보(파일이 있는 것만): seed, 최종 그림, 원래 생성 그림."""
    generation = json.loads((run_dir / "generation.json").read_text(encoding="utf-8"))
    return {c["seed"]: dict(final=run_dir / c["file"], raw=run_dir / c["raw_file"])
            for c in generation.get("candidates", []) if (run_dir / c["file"]).is_file()}


def draw_case(case, run_dir, runtime=None, cancelled=None):
    """고정 사례를 정식 생성 경로로 그린다(화면의 '이미지 생성'과 같은 길, 성인 캐릭터 확인 포함)."""
    from genai_lab.app.style_redraw_pipeline import run_style_redraw
    print("RUN_DIR", run_dir, flush=True)
    return run_style_redraw(
        case["character_path"], run_dir, runtime, scene=case["scene"], adult_confirmed=True, cancelled=cancelled
    )


def contact_sheet(rows, out):
    """기준(왼쪽)과 이번 결과(오른쪽) 미리보기를 후보마다 한 줄로."""
    width, height = THUMB
    sheet = Image.new("RGB", (width * 2 + 220, max(1, len(rows)) * (height + 10)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("malgun.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, row in enumerate(rows):
        y = i * (height + 10)
        for x, key in ((0, "reference_thumb"), (width, "now_thumb")):
            if row.get(key) is not None:
                sheet.paste(row[key], (x, y))

        text = [f"seed {row['seed']}", LABELS[row["verdict"]]]
        if row.get("difference"):
            text += [f"평균 차이 {row['difference']['mean_abs']}", f"바뀐 화소 {row['difference']['changed_fraction']:.2%}"]

        draw.multiline_text((width * 2 + 10, y + 10), "\n".join(text), fill="black", font=font, spacing=6)

    sheet.save(out, quality=90)


LABELS = {"identical": "같음", "similar": "허용 범위", "different": "다름"}


def run_check(out, runtime=None, cancelled=None, *, config=CONFIG, draw=draw_case):
    """설치 확인 한 번. 반환: 보고서(state = done | no_reference | generation_failed, overall = identical | similar | different)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report = dict(kind="install_check", started=datetime.now().isoformat(timespec="seconds"), system=system_info(),
                  thresholds=dict(similar_mean_abs=SIMILAR_MEAN_ABS, similar_changed_fraction=SIMILAR_CHANGED, changed_level=CHANGED_LEVEL))
    case, reference = load_case(config), load_reference(config)
    if reference is None:
        report.update(state="no_reference", message="기준 결과가 아직 없습니다(개발 PC에서 기록 전).")
        return finish(report, out, started)
    if reference.get("case_sha256") != sha256(config / "case.json"):
        report.update(state="no_reference", message="기준 결과가 지금 확인 사례와 맞지 않습니다(사례가 바뀐 뒤 다시 기록하지 않음).")
        return finish(report, out, started)

    outcome = draw(case, out / "run", runtime, cancelled)
    report["generation"] = {k: outcome.get(k) for k in ("state", "code", "stage", "message", "peak_reserved_gib")}
    if outcome.get("state") != "review_pending":
        report.update(state="generation_failed", message=outcome.get("message") or outcome.get("state"))
        return finish(report, out, started)

    found = candidates(out / "run")
    rows = []
    for seed_text, ref in sorted(reference["candidates"].items(), key=lambda item: int(item[0])):
        seed = int(seed_text)
        row = dict(
            seed=seed,
            reference_sha256=ref["final_sha256"],
            reference_thumb=Image.open(config / ref["thumb"]).convert("RGB")
        )
        if seed not in found:
            row.update(verdict="different", note="이번 결과에 이 후보가 없습니다", now_thumb=None, difference=None)
        else:
            now_sha = sha256(found[seed]["final"])
            row["now_thumb"] = thumbnail(found[seed]["final"])
            row["now_sha256"] = now_sha
            row["difference"] = None if now_sha == ref["final_sha256"] else difference(row["now_thumb"], row["reference_thumb"])
            row["verdict"] = verdict(now_sha == ref["final_sha256"], row["difference"])

        rows.append(row)

    contact_sheet(rows, out / "sheet.jpg")
    report.update(state="done", overall=overall(rows), reference_recorded_on=reference.get("system"),
                  candidates=[{k: v for k, v in row.items() if not k.endswith("_thumb")} for row in rows])
    return finish(report, out, started)


def finish(report, out, started):
    """보고서에 걸린 시간을 적고 report.json으로 저장한다.

    입력: report — 보고 내용, out — 결과 폴더, started — 시작 시각(초).
    반환: dict — 저장한 보고서.
    """
    report["seconds"] = round(time.time() - started, 1)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("REPORT", out / "report.json", flush=True)
    return report


def record(work, runtime=None, *, config=CONFIG, draw=draw_case):
    """개발 PC에서 기준을 기록한다: 고정 사례를 그려 최종 그림 SHA와 미리보기(ref-seed*.png)를 configs/install_check에 쓴다."""
    work = Path(work)
    if work.exists() and any(work.iterdir()):
        raise InstallCheckError(f"작업 폴더가 비어 있지 않습니다: {work}")

    work.mkdir(parents=True, exist_ok=True)
    case = load_case(config)
    outcome = draw(case, work / "run", runtime, None)
    if outcome.get("state") != "review_pending":
        raise InstallCheckError(f"기준 그림을 그리지 못했습니다: {outcome.get('state')} {outcome.get('message', '')}")

    rows = {}
    for seed, files in sorted(candidates(work / "run").items()):
        thumb = f"ref-seed{seed}.png"
        thumbnail(files["final"]).save(config / thumb, optimize=True)
        rows[str(seed)] = dict(final_sha256=sha256(files["final"]), raw_sha256=sha256(files["raw"]), thumb=thumb)

    reference = dict(kind="install_check_reference", recorded=datetime.now().isoformat(timespec="seconds"), system=system_info(),
                     case_sha256=sha256(config / "case.json"), candidates=rows, peak_reserved_gib=outcome.get("peak_reserved_gib"))
    (config / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("REFERENCE", config / "reference.json", len(rows), "candidates", flush=True)
    return reference


def main(argv=None):
    """명령줄 시작점. "run 결과폴더"는 설치 확인을, "record 결과폴더"는 기준 기록을 한다.

    입력: argv — 명령줄 값(없으면 sys.argv).
    반환: int — 종료 코드(0 끝남, 1 오류, 2 사용법 틀림, 3 확인이 끝까지 가지 못함).
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or args[0] not in ("run", "record"):
        print(__doc__, file=sys.stderr)
        return 2

    try:
        if args[0] == "record":
            record(args[1])
            return 0

        report = run_check(args[1])
        return 0 if report["state"] == "done" else 3
    except InstallCheckError as error:
        print(f"실패: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
