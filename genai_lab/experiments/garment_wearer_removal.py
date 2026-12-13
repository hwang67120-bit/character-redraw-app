"""의상 참조 그림에서 착용자(사람·마네킹)의 몸을 지우고 옷 픽셀만 남긴다(2026-11-18, GPU 효과 확인 전).

근거(direct-outfits-five-20261117): 같은 캐릭터·같은 seed에서 가슴·골반 모양이 얼굴이 아니라 의상 그림 속 착용자 몸을 따라갔다
(가슴 있는 흉상 마네킹 → 여성 가슴, 굴곡 큰 마네킹 → 여성 골반, 밋밋한 드레스폼 → 정상). 착용자 캐릭터의 귀·꼬리·피부색·
내민 손까지 결과에 옮겨왔다. 착용자를 지운 의상 조각판에서는 이 섞임이 사라졌다. 문장("착용자 몸은 쓰지 말라")만으로는 막지 못한다.

규칙(그림별 조정 없음): 부위 분할에서 옷 부위(KEEP_PARTS)만 남기고 나머지(피부·머리·얼굴·귀·꼬리·날개·소품·배경)는 흰색으로 칠한다.
옷 쪽 가장자리는 GUARD 픽셀 보호한다. 옷 면적이 너무 작으면 분할 실패로 보고 원래 그림을 그대로 쓴다.
D-117 전처리(배경 흰색화·머리 제거)와 달리 마네킹 몸통·팔·다리도 지운다.

한계: 옷의 바깥 모양(비키니 컵 모양, 몸에 붙는 옷의 허리선)은 남으므로 몸 윤곽 단서가 완전히 사라지지는 않는다.
늘어진 소매 모양도 남는다(원본의 든 팔 + 늘어진 소매 → 팔 추가 위험은 이 처리로 해결되지 않을 수 있음).
분할 모델은 애니 그림 기준이라 사진·마네킹에서 정확도는 확인 전이다. 결과 겹쳐 보기 그림으로 사람이 확인한다.
"""
from pathlib import Path

import numpy as np

KEEP_PARTS = ("topwear", "bottomwear", "legwear", "footwear", "handwear")
MIN_KEEP_FRACTION = 0.02    # 옷 면적이 그림의 2% 미만이면 분할 실패
GUARD = 2                   # 옷 가장자리를 이만큼 넓혀 보호한다
WHITE = 255
CONTENT_BELOW = 250         # 이보다 어두운 픽셀은 흰 배경이 아닌 내용


def _dilate(mask, radius):
    """정사각 이웃으로 넓힌다(OpenCV 없이, 테두리 밖으로 넘어가지 않게)."""
    if radius <= 0:
        return mask.copy()

    grown = mask.copy()
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue

            src = mask[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            grown[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)] |= src

    return grown


def remove_wearer(rgb, parts, *, guard=GUARD):
    """옷 부위만 남긴 그림과 보고를 반환한다. 옷을 찾지 못하면 원래 배열 그대로(state=skipped)."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("의상 그림은 HxWx3 uint8 RGB여야 합니다.")
    if type(guard) is not int or not 0 <= guard <= 8:
        raise ValueError("guard는 0~8 정수여야 합니다.")

    missing = [name for name in KEEP_PARTS if name not in parts]
    if missing:
        raise ValueError("부위 분할에 옷 부위가 없습니다: " + ", ".join(missing))

    shape = rgb.shape[:2]
    for name in KEEP_PARTS:
        mask = np.asarray(parts[name])
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError(f"부위 '{name}'의 크기·형식이 그림과 다릅니다.")

    keep = np.zeros(shape, bool)
    for name in KEEP_PARTS:
        keep |= np.asarray(parts[name])

    fractions = {name: round(float(np.asarray(parts[name]).mean()), 4) for name in KEEP_PARTS}
    keep_fraction = float(keep.mean())
    if keep_fraction < MIN_KEEP_FRACTION:
        return rgb, dict(state="skipped", reason="garment_not_found", keep_fraction=round(keep_fraction, 4),
                         part_fractions=fractions, changed=False)

    keep = _dilate(keep, guard)
    content = rgb.min(2) < CONTENT_BELOW
    removed = content & ~keep
    result = np.full_like(rgb, WHITE)
    result[keep] = rgb[keep]
    return result, dict(state="applied", keep_fraction=round(float(keep.mean()), 4),
                        removed_fraction=round(float(removed.mean()), 4), part_fractions=fractions,
                        kept_parts=list(KEEP_PARTS), guard=guard, changed=bool(removed.any()),
                        limits=["garment_silhouette_kept", "hanging_sleeve_shape_kept", "segmenter_photo_accuracy_unverified"])


def overlay(rgb, keep_image):
    """사람 확인용: 지운 곳을 붉게 표시한다(지운 곳 = 원래 내용이 있었는데 결과에서 흰색이 된 픽셀)."""
    rgb = np.asarray(rgb).astype(np.float32)
    removed = (np.asarray(rgb).min(2) < CONTENT_BELOW) & (np.asarray(keep_image).min(2) >= WHITE)
    shown = rgb.copy()
    shown[removed] = shown[removed] * 0.45 + np.array([255, 0, 0], np.float32) * 0.55
    return np.clip(shown, 0, 255).astype(np.uint8)


def prepare_wearer_free_reference(garment_path, directory, segmenter, *, trim=True):
    """의상 파일 → 착용자 지운 참조. segmenter는 호출자가 연 HeadSegmenter(GPU)를 넘긴다(여기서 열고 닫지 않음).
    반환: dict(path, report). 실패하거나 옷을 못 찾으면 원래 경로를 그대로 돌려준다."""
    import json
    from PIL import Image
    from genai_lab.app.workers.head_paste_worker import figure_parts
    from genai_lab.app.garment_reference import trim_white
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    with Image.open(garment_path) as source:
        rgb = np.asarray(source.convert("RGB")).copy()

    parts = figure_parts(segmenter, rgb)
    cleaned, report = remove_wearer(rgb, parts)
    path = Path(garment_path)
    if report["state"] == "applied":
        Image.fromarray(overlay(rgb, cleaned)).save(directory / "wearer-removed-overlay.png")
        if trim:
            cleaned, report["trim"] = trim_white(cleaned)

        path = directory / "garment-wearer-free.png"
        Image.fromarray(cleaned).save(path)

    report = dict(report, source=str(garment_path), path=str(path))
    (directory / "wearer_removal.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(path=str(path), report=report)
