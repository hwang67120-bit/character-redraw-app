"""남성·중성·여성 체형 분류 자료 사전 검사(2026-11-19, CPU만, 그림 파일을 옮기거나 지우지 않음).

사용자가 폴더 세 개(남성·중성·여성)에 모은 그림을 앱의 태그 분석기(wd-vit-tagger-v3, CPU)로 읽어
쓸 수 있는 그림과 빼야 할 그림을 목록으로 보여 준다. 판단은 보고서로만 남기고, 실제 제외·이동은 사용자가 한다.

빼는 기준(분류 자료는 앱보다 엄격하게, 애매하면 뺀다):
- 일러스트가 아님: realistic·photorealistic ≥ 0.5 (사용자 조건 "오로지 그림 일러스트 한정")
- 어려 보임: child·loli·shota·aged_down ≥ 0.35, chibi ≥ 0.5 (어린 외형은 분류 자료에 넣지 않는다)
- 노출: free_generation.EXPOSURE_TAGS 중 하나 ≥ 0.5 (옷 입은 그림만으로 충분)
- 여러 명: solo < 0.5, multiple_boys·multiple_girls ≥ 0.5, 또는 1boy·1girl 둘 다 ≥ 0.5
- 몸통이 안 보임: portrait·close-up ≥ 0.5 (얼굴만으로는 체형을 판단할 수 없음)
- 너무 작음: 짧은 변 384px 미만
- 같은 그림 중복: 파일 내용 동일, 또는 축소판까지 잡는 16x16 평균 해시 거리 ≤ 6 (다른 폴더에 같은 그림이면 분류 충돌)
확인 필요(빼지는 않음): 남성 폴더인데 1girl이 높음, 여성 폴더인데 1boy가 높음 등 폴더와 태그가 어긋남.

한계: 태그 분석기 점수는 근거일 뿐 정답이 아니다(D-198: 태그만으로 성별을 정하지 않는다). 최종 판단은 사람이 한다.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CLASSES = ("남성", "중성", "여성")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PHOTO_TAGS = ("realistic", "photorealistic")
AGE_TAGS = ("child", "loli", "shota", "aged_down")
AGE_THRESHOLD = 0.35
CHIBI_THRESHOLD = 0.5
TAG_THRESHOLD = 0.5
CLOSE_TAGS = ("portrait", "close-up")
MIN_SHORT_SIDE = 384
HASH_SIZE = 16
NEAR_DUPLICATE = 6
EVIDENCE_TAGS = ("1boy", "1girl", "male_focus", "otoko_no_ko", "androgynous", "crossdressing", "flat_chest",
                 "small_breasts", "medium_breasts", "large_breasts", "upper_body", "cowboy_shot", "full_body")


def judge(scores, size, folder):
    """한 그림의 태그 점수·크기·폴더로 (state, 빼는 이유, 확인 필요 이유)를 정한다. state: usable | excluded."""
    from genai_lab.core.free_generation import EXPOSURE_TAGS
    s = lambda tag: float(scores.get(tag, 0.0))
    reasons, review = [], []
    if any(s(t) >= TAG_THRESHOLD for t in PHOTO_TAGS):
        reasons.append("not_illustration")
    if any(s(t) >= AGE_THRESHOLD for t in AGE_TAGS) or s("chibi") >= CHIBI_THRESHOLD:
        reasons.append("young_looking")
    if any(s(t) >= TAG_THRESHOLD for t in EXPOSURE_TAGS):
        reasons.append("exposure")
    if (s("solo") < TAG_THRESHOLD or s("multiple_boys") >= TAG_THRESHOLD or s("multiple_girls") >= TAG_THRESHOLD
            or (s("1boy") >= TAG_THRESHOLD and s("1girl") >= TAG_THRESHOLD)):
        reasons.append("not_single_person")
    if any(s(t) >= TAG_THRESHOLD for t in CLOSE_TAGS):
        reasons.append("torso_not_visible")
    if min(size) < MIN_SHORT_SIDE:
        reasons.append("too_small")
    if folder == "남성" and s("1girl") >= TAG_THRESHOLD and s("1boy") < TAG_THRESHOLD:
        review.append("male_folder_but_1girl")
    if folder == "여성" and s("1boy") >= TAG_THRESHOLD and s("1girl") < TAG_THRESHOLD:
        review.append("female_folder_but_1boy")
    if folder == "중성" and s("large_breasts") >= TAG_THRESHOLD:
        review.append("androgynous_folder_but_large_breasts")

    return ("excluded" if reasons else "usable"), reasons, review


def average_hash(image, size=HASH_SIZE):
    gray = np.asarray(image.convert("L").resize((size, size)), dtype=np.float32)
    return (gray > gray.mean()).flatten()


def find_duplicates(rows):
    """rows: [{"path", "sha256", "ahash"(bool 배열)}]. 반환: [(앞 파일, 뒤 파일, 종류, 거리)]. 앞 파일을 남기는 기준."""
    pairs = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["sha256"] == b["sha256"]:
                pairs.append((a["path"], b["path"], "identical", 0))
                continue

            distance = int(np.count_nonzero(a["ahash"] != b["ahash"]))
            if distance <= NEAR_DUPLICATE:
                pairs.append((a["path"], b["path"], "near", distance))

    return pairs


def list_images(root):
    root = Path(root)
    found = []
    for folder in CLASSES:
        directory = root / folder
        if directory.is_dir():
            found += [(folder, p) for p in sorted(directory.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES]

    return found


def check_dataset(root, output, tagger=None):
    """폴더 세 개를 검사해 output에 report.csv·summary.json을 쓴다. tagger가 없으면 앱 태그 분석기(CPU)를 연다."""
    from PIL import Image
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    images = list_images(root)
    owns = tagger is None
    if owns:
        from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
        tagger = WdTagSession(ClothingDesignAnalysisSettings(local_files_only=True))

    rows = []
    try:
        for folder, path in images:
            row = dict(folder=folder, path=str(path), file=path.name)
            try:
                data = path.read_bytes()
                with Image.open(path) as opened:
                    image = opened.convert("RGB")

                scores = dict(tagger.analyze(image).raw_general_scores)
                state, reasons, review = judge(scores, image.size, folder)
                row.update(state=state, reasons=reasons, review=review, size=list(image.size),
                           sha256=hashlib.sha256(data).hexdigest(), ahash=average_hash(image),
                           evidence={t: round(float(scores.get(t, 0.0)), 3) for t in EVIDENCE_TAGS})
            except Exception as error:      # 읽지 못하는 파일은 빼고 이유만 남긴다
                row.update(
                    state="excluded", reasons=["unreadable"], review=[], error=f"{type(error).__name__}: {error}"[:200]
                )

            rows.append(row)
    finally:
        if owns and hasattr(tagger, "close"):
            tagger.close()

    readable = [r for r in rows if "ahash" in r]
    duplicates = find_duplicates(readable)
    later = {b for _, b, _, _ in duplicates}
    folder_of = {r["path"]: r["folder"] for r in rows}
    for r in rows:
        if r["path"] in later:
            r["reasons"] = r["reasons"] + ["duplicate"]
            r["state"] = "excluded"

    conflicts = [(a, b) for a, b, _, _ in duplicates if folder_of[a] != folder_of[b]]
    with (output / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["폴더", "파일", "판정", "빼는 이유", "확인 필요", "크기"] + list(EVIDENCE_TAGS))
        for r in rows:
            ev = r.get("evidence", {})
            writer.writerow([r["folder"], r["file"], r["state"], " ".join(r["reasons"]), " ".join(r.get("review", [])),
                             "x".join(map(str, r.get("size", [])))] + [ev.get(t, "") for t in EVIDENCE_TAGS])

    counts = {c: dict(total=sum(r["folder"] == c for r in rows),
                      usable=sum(r["folder"] == c and r["state"] == "usable" for r in rows)) for c in CLASSES}
    reasons = {}
    for r in rows:
        for reason in r["reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1

    summary = dict(root=str(root), counts=counts, excluded_reasons=reasons,
                   review=[dict(file=r["path"], review=r["review"]) for r in rows if r.get("review")],
                   duplicates=[dict(keep=a, drop=b, kind=k, distance=d) for a, b, k, d in duplicates],
                   class_conflicts=[dict(a=a, b=b) for a, b in conflicts],
                   note="판정은 태그 근거일 뿐 정답이 아니다. 파일은 옮기거나 지우지 않았다.")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys
    from datetime import datetime
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else (Path("outputs/body-class-dataset") / datetime.now().strftime("check-%Y%m%d-%H%M%S"))
    result = check_dataset(root, out)
    print(json.dumps(dict(output=str(out), counts=result["counts"], excluded_reasons=result["excluded_reasons"],
                          review=len(result["review"]), duplicates=len(result["duplicates"])), ensure_ascii=False))
