"""의상 참조 → 자동 조각판: 옷 안쪽의 무늬·질감 조각만 격자로 모은다(2026-11-18, GPU 효과 확인 전).

왜: 의상 전체 그림을 넣으면 착용자(사람·마네킹)의 가슴·골반·귀·꼬리·손이 결과로 옮겨온다(direct-outfits-five-20261117).
착용자를 지우는 방식은 사진 마네킹에서 분할이 실패했고(garment-wearer-check-20261118), 몸에 붙는 옷은 지워도 옷 바깥 모양이
몸 모양을 그대로 전달한다. 손으로 고른 조각판(chest-countermeasures-20261117의 garment-details.png)에서는 섞임이 사라졌다.
이 모듈은 그 조각판을 그림별 조정 없이 자동으로 만든다. 옷의 모양(길이·트임·소매)은 문장으로 전달해야 한다.

규칙(모든 그림 같음):
1. 옷 후보 영역(mask) 안에 정사각 창을 격자로 놓고, 창이 거의 전부 영역 안에 있는 것만 후보로 둔다(실루엣 경계 제외).
2. 매끈하고 피부색이거나 밝은 무채색인 창은 착용자 몸(피부·마네킹·드레스폼)으로 보고 버린다.
   무늬·글자·단추·뜨개처럼 질감이 있는 창은 색과 관계없이 남긴다.
3. 질감·채도가 높은 순으로, 서로 겹치지 않고 색이 다른 조각을 최대 MAX_PATCHES개 고른다.
4. 흰 바탕에 칸을 띄워 격자로 붙인다(조각이 이어져 몸 모양을 만들지 않게).

한계: 매끈한 흰·베이지 옷감은 착용자로 오인돼 빠질 수 있다(색은 문장으로 보완). 조각 안의 음영이 볼륨을 조금 전달할 수 있다.
옷 영역(mask)이 착용자를 포함해도 되지만, 배경까지 포함하면 배경 무늬가 조각으로 뽑힐 수 있다.
"""
from pathlib import Path

import numpy as np

MAX_PATCHES = 6
MIN_PATCHES = 2
PATCH_FRACTION = 0.2        # 창 한 변 = 옷 영역 상자의 짧은 변 × 이 값
PATCH_RANGE = (40, 220)
INSIDE_MIN = 0.97           # 창의 이 비율 이상이 옷 영역 안
SMOOTH_TEXTURE = 6.0        # 화소 주변 평균 밝기 기울기가 이보다 작으면 매끈함
LOCAL = 9                   # 매끈함을 재는 화소 주변 크기
BODY_FRACTION = 0.2         # 창의 이 비율 이상이 매끈한 피부색(또는 밝은 무채색)이면 착용자 몸으로 본다
NEUTRAL_CHROMA = 12.0       # Cr·Cb가 회색에서 이만큼 안쪽이면 무채색
NEUTRAL_LIGHT_Y = 165.0     # 이보다 밝은 무채색 = 마네킹·드레스폼 후보
COLOUR_DISTANCE = 40.0      # 이미 고른 조각과 평균색이 이만큼 가까우면 같은 색으로 본다
BANDS = 3                   # 옷 영역을 위·가운데·아래로 나눠 각 띠에서 한 조각씩 먼저 고른다
CELL = 240
GAP = 24
COLUMNS = 3


def _integral(a):
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1) + a.shape[2:], np.float64)
    s[1:, 1:] = np.cumsum(np.cumsum(a, 0), 1)
    return s


def _window_sum(s, ys, xs, size):
    return s[ys + size, xs + size] - s[ys, xs + size] - s[ys + size, xs] + s[ys, xs]


def _box_mean(a, k):
    """k×k 상자 평균(가장자리는 안쪽 화소만)."""
    s = _integral(a)
    h, w = a.shape
    r = k // 2
    y0, y1 = np.clip(np.arange(h) - r, 0, h), np.clip(np.arange(h) + r + 1, 0, h)
    x0, x1 = np.clip(np.arange(w) - r, 0, w), np.clip(np.arange(w) + r + 1, 0, w)
    total = s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]
    return total / ((y1 - y0)[:, None] * (x1 - x0)[None, :])


def _ycrcb(rgb):
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 128 + 0.713 * (r - y), 128 + 0.564 * (b - y)


def patch_size(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0

    short = min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
    return int(np.clip(round(short * PATCH_FRACTION), *PATCH_RANGE))


def candidate_patches(rgb, mask, size=None):
    """옷 영역 안의 창 후보와 특징(질감·피부색 비율·무채색 밝기·평균색)을 계산한다."""
    rgb = np.asarray(rgb)
    mask = np.asarray(mask, bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or mask.shape != rgb.shape[:2]:
        raise ValueError("RGB uint8 그림과 같은 크기의 bool 영역이 필요합니다.")

    size = size or patch_size(mask)
    h, w = mask.shape
    if size <= 0 or size > min(h, w):
        return [], size

    y, cr, cb = _ycrcb(rgb)
    gy = np.abs(np.diff(y, axis=0, append=y[-1:]))
    gx = np.abs(np.diff(y, axis=1, append=y[:, -1:]))
    grad = gx + gy

    # 화소 주변(LOCAL×LOCAL)이 매끈한 피부색·밝은 무채색 = 맨살·마네킹 표면. 뜨개 구멍 사이로 보이는 살은 주변이 거칠어 빠지지 않는다.
    local = _box_mean(grad, LOCAL)

    # 피부색 범위는 사진 마네킹의 주황빛 황갈색(Cb 77~81, G03)까지 넓혔다. 매끈한 황갈색 옷감도 함께 빠질 수 있다.
    skin = (cr >= 135) & (cr <= 185) & (cb >= 70) & (cb <= 135) & (y > 60)
    neutral = (np.hypot(cr - 128, cb - 128) < NEUTRAL_CHROMA) & (y > NEUTRAL_LIGHT_Y)
    smooth = local < SMOOTH_TEXTURE
    sums = {name: _integral(a) for name, a in dict(inside=mask.astype(np.float64), grad=grad, skin=(skin & smooth).astype(np.float64),
                                                   neutral=(neutral & smooth).astype(np.float64),
                                                   y=y, cr=cr, cb=cb, rgb=rgb.astype(np.float64)).items()}
    stride = max(4, size // 3)
    ys, xs = np.meshgrid(np.arange(0, h - size + 1, stride), np.arange(0, w - size + 1, stride), indexing="ij")
    ys, xs = ys.ravel(), xs.ravel()
    area = float(size * size)
    inside = _window_sum(sums["inside"], ys, xs, size) / area
    keep = inside >= INSIDE_MIN
    ys, xs, inside = ys[keep], xs[keep], inside[keep]
    feats = {name: _window_sum(sums[name], ys, xs, size) / area for name in ("grad", "skin", "neutral", "cr", "cb")}
    colour = _window_sum(sums["rgb"], ys, xs, size) / area
    chroma = np.hypot(feats["cr"] - 128, feats["cb"] - 128)
    patches = []
    for i in range(len(ys)):
        reason = ("smooth_skin_tone" if feats["skin"][i] >= BODY_FRACTION else
                  "smooth_light_neutral" if feats["neutral"][i] >= BODY_FRACTION else None)
        patches.append(dict(box=[int(xs[i]), int(ys[i]), int(xs[i]) + size, int(ys[i]) + size],
                            texture=round(float(feats["grad"][i]), 2), smooth_skin=round(float(feats["skin"][i]), 3),
                            smooth_neutral=round(float(feats["neutral"][i]), 3),
                            chroma=round(float(chroma[i]), 2), mean_rgb=[round(float(v), 1) for v in colour[i]],
                            rejected=reason))

    return patches, size


def select_patches(patches, size, limit=MAX_PATCHES):
    """질감·채도 순으로, 겹치지 않고 색이 다른 조각을 고른다. 같은 색이 다 차면 겹치지 않는 조각으로 채운다."""
    usable = sorted((p for p in patches if p["rejected"] is None),
                    key=lambda p: (p["texture"] + 0.5 * p["chroma"]), reverse=True)
    picked = []

    def apart(p):
        return all(max(abs(p["box"][0] - q["box"][0]), abs(p["box"][1] - q["box"][1])) >= size for q in picked)

    def new_colour(p):
        return all(np.linalg.norm(np.subtract(p["mean_rgb"], q["mean_rgb"])) >= COLOUR_DISTANCE for q in picked)

    # 같은 색 옷(위아래가 같은 뜨개 등)도 위·가운데·아래에서 한 조각씩 먼저 고른다(한 부위만 뽑히지 않게).
    if usable:
        top = min(p["box"][1] for p in usable)
        span = max(p["box"][3] for p in usable) - top

        def band(p):
            return min(BANDS - 1, int((p["box"][1] + size / 2 - top) * BANDS / max(span, 1)))

        for b in range(BANDS):
            choice = next((p for p in usable if band(p) == b and apart(p)), None)
            if choice is not None and len(picked) < limit:
                picked.append(choice)

    for require_new_colour in (True, False):
        for p in usable:
            if len(picked) >= limit:
                break
            if p not in picked and apart(p) and (new_colour(p) or not require_new_colour):
                picked.append(p)

    return picked


def compose_board(rgb, picked, *, cell=CELL, gap=GAP, columns=COLUMNS):
    """흰 바탕에 조각을 칸마다 띄워 붙인다."""
    from PIL import Image
    rows = -(-len(picked) // columns)
    board = Image.new("RGB", (columns * cell + (columns + 1) * gap, rows * cell + (rows + 1) * gap), "white")
    source = Image.fromarray(np.asarray(rgb))
    for i, p in enumerate(picked):
        tile = source.crop(tuple(p["box"])).resize((cell, cell), Image.Resampling.LANCZOS)
        board.paste(tile, (gap + (i % columns) * (cell + gap), gap + (i // columns) * (cell + gap)))

    return board


def build_fragment_board(rgb, mask, *, size=None):
    """반환: (조각판 PIL 그림 또는 None, 보고). 조각이 MIN_PATCHES 미만이면 None(state=failed) — 원래 그림으로 돌아가지 않는다."""
    patches, size = candidate_patches(rgb, mask, size)
    picked = select_patches(patches, size)
    rejected = {}
    for p in patches:
        if p["rejected"]:
            rejected[p["rejected"]] = rejected.get(p["rejected"], 0) + 1

    report = dict(patch_size=size, candidates=len(patches), rejected=rejected, picked=picked,
                  limits=["shape_and_length_must_come_from_text", "smooth_white_or_beige_fabric_may_be_dropped",
                          "patch_shading_may_carry_some_volume"])
    if len(picked) < MIN_PATCHES:
        return None, dict(report, state="failed", reason="too_few_garment_patches")

    return compose_board(rgb, picked), dict(report, state="applied")


def garment_mask_from_parts(parts):
    from genai_lab.experiments.garment_wearer_removal import KEEP_PARTS
    mask = None
    for name in KEEP_PARTS:
        part = np.asarray(parts[name], bool)
        mask = part if mask is None else mask | part

    return mask


def prepare_fragment_board(garment_path, directory, segmenter):
    """의상 파일 → 조각판. segmenter는 호출자가 연 HeadSegmenter(GPU). 실패하면 path=None(호출자가 중단·안내)."""
    import json
    from PIL import Image
    from genai_lab.app.workers.head_paste_worker import figure_parts
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    with Image.open(garment_path) as source:
        rgb = np.asarray(source.convert("RGB")).copy()

    mask = garment_mask_from_parts(figure_parts(segmenter, rgb))
    board, report = build_fragment_board(rgb, mask)
    path = None
    if board is not None:
        path = directory / "garment-fragments.png"
        board.save(path)
        preview = Image.fromarray(rgb).convert("RGB")
        from PIL import ImageDraw
        draw = ImageDraw.Draw(preview)
        for p in report["picked"]:
            draw.rectangle(p["box"], outline=(255, 0, 0), width=4)

        preview.save(directory / "fragment-sources.png")

    report = dict(report, source=str(garment_path), path=str(path) if path else None)
    (directory / "fragment_board.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(path=str(path) if path else None, report=report)
