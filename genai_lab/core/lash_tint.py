"""속눈썹 색 기운(12/02 사용자 통과, '짙게 + 색 기운' 밝기 올림 0.2). 생성 모델을 쓰지 않는다 — 계산만.

배경(docs/HANDOFF.md 12/02): 앱 결과의 윗속눈썹은 원본 색과 상관없이 거의 검정으로 그려진다. 밝은 한 색으로 칠하거나 다른 모델로 다시 그리면
  속눈썹과 주변의 밝기 차가 46.9 → 4.9로 줄어 눈 윤곽 선이 사라지고 그림 품질이 떨어진다(사용자 판정).
  → 결과 그림이 그린 선·명암·가는 끝은 그대로 두고, 원본 캐릭터 속눈썹 색의 색상·채도만 입힌다. 다섯 그림(레서판다 43·44, 캣보이, 간호사, 메이드)에서 통과.

방법(시험 스크립트 scripts/style_checks/eye_band_redraw_trial.py 규칙 3 + eye_lash_reference_style.py tint를 앱용으로 옮김.
  옮긴 직후에는 그 스크립트와 픽셀 단위로 같았고(캣보이·간호사·메이드 0px), 그 뒤 일반화 확인에서 '머리카락 부위는 칠하지 않기'를 더함):
  1 결과 그림의 두 눈을 정사각형으로 잘라 1024로 키움(눈이 작아 원래 크기에서는 속눈썹이 몇 px뿐).
  2 확대 그림을 다시 부위 분할 → 눈마다 '눈 뜬 영역'(흰자·홍채·눈 안쪽 검정)을 재서 지킬 자리로 둠. 그 안은 한 픽셀도 바꾸지 않는다.
  3 속눈썹 모양 = 결과 그림에서 둘레보다 어두운 선 중 눈 뜬 영역에 닿는 덩어리(윗속눈썹) + 눈 가까이의 가는 어두운 선(아랫속눈썹).
  4 그 자리의 색상·채도를 원본 속눈썹 색(눈 둘의 평균 한 가지)으로. 밝기는 눈에서 멀어질수록 조금만 올림(TINT) — 눈에 붙은 쪽은 그대로.
  5 바뀐 자리만 원래 크기로 줄여 붙임.
안 하는 경우(그림은 그대로, 기록에 이유): 두 눈을 못 찾음, 얼굴이 너무 작음, 눈 뜬 영역을 못 잼, 원본 속눈썹 색을 못 잼, 속눈썹을 못 찾음,
  칠할 자리가 지나치게 넓음, 지킬 자리가 바뀜.
"""
import time

import numpy as np

METHOD = "lash_tint_v1"
SIZE = 1024                              # 눈 확대 한 변(px)
TINT = 0.2                               # 12/02 사용자 '0.2로': 밝기를 원본 색 쪽으로 올리는 정도(0 = 결과 그림 밝기 그대로)
NEEDED_PARTS = ("face", "eyes", "hair")
CROP_EYE_SPAN, CROP_EYE_Y = 0.60, 0.58   # 자르기: 두 눈이 정사각형 가로에서 차지하는 비율, 두 눈 가운데가 놓이는 세로 위치
MIN_SIDE = 120                           # 이보다 작게 잘리는 얼굴(8.5배 넘게 확대)은 하지 않음
BAND_REACH, BAND_GROW = 0.15, 3          # 윗속눈썹 띠: 곡선에서 눈 높이 비, 띠 넓힘(px)
GROW = 6                                 # 띠에서 눈 뜬 영역을 뺀 뒤 넓힘(px)
TOP_JUMP, GROW_EDGE, SAFE = 12, 16, 2    # 눈 뜬 영역: 튄 열 기준, 홍채 테두리로 넓히는 최대 px, 경계 여유 px
SPIKE_WIN, SPIKE_JUMP = 0.6, 15.0        # 눈 뜬 영역 윗변의 기둥 깎기
PEEL_L, PEEL_C, PEEL_MAX = 22.0, 12.0, 40    # 눈 뜬 영역 윗변에 들어온 검은 속눈썹 벗기기
PEEL_SPAN, PEEL_UPPER = 0.4, 0.6
DARK_FLOOR = 25.0                        # 이 밝기(L)면 모양 진하기 1
NEAR, REACH, REACH_UP = 10, 30, 8        # 눈에 닿는 덩어리만(px), 띠에서 옆·아래로 보는 거리, 위로 보는 거리
THIN, THIN_BACK = 7, 12                  # 속눈썹에서 이어져 나온 가는 선(쌍꺼풀 선) 떼기
LOW_REACH, LOW_FADE, LOW_CORE = 20, 5.0, 0.3     # 아랫속눈썹
LOWER, LOWER_FADE = 0.0, 12.0
ROOT_REACH = 14.0                        # 눈에서 이 거리(px)까지는 밝기 올림을 서서히
OVER, OVER_L, OVER_GAP = 31, 8.0, 12.0   # 짙은 머리카락 위에 겹친 속눈썹(눈꼬리 날개 끝)
SMUDGE, SMUDGE_L = 9, 15.0               # 아랫속눈썹에서 넓은 그늘 빼기
MAX_AREA = 0.10                          # 칠할 자리가 확대 그림의 이 비율을 넘으면 속눈썹이 아닌 것을 잡은 것으로 보고 하지 않음
MIN_PX = 200                             # 칠할 자리가 이보다 작으면 속눈썹을 못 찾은 것
HAIR_EYE_NEAR = 4                        # 머리카락 부위라도 눈 부위에서 이 거리(px) 안이면 속눈썹일 수 있음(머리카락 위에 겹쳐 그린 눈꼬리 날개 끝)


def float_lab(rgb):
    import cv2
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def hex_rgb(text):
    text = text.strip().lstrip("#")
    return [int(text[i:i + 2], 16) for i in (0, 2, 4)]


def original_colour(original_rgb, original_parts):
    """원본 캐릭터의 윗속눈썹 색 한 가지 (RGB 목록 또는 None, 눈별 측정 상태). 눈별 값은 Lab 평균 — 한 캐릭터의 속눈썹 색은 하나이고 눈별 차이는 그늘 때문."""
    import cv2
    from genai_lab.core.lash_colour_gate import original_lash_colour
    eyes = original_lash_colour(original_rgb, original_parts)["eyes"]
    states = {side: v.get("state") for side, v in eyes.items()}
    measured = [v for v in eyes.values() if v.get("state") == "measured"]
    if not measured:
        return None, states

    labs = [float_lab(np.asarray(hex_rgb(v["rgb"]), np.uint8).reshape(1, 1, 3)).reshape(3) for v in measured]
    rgb = np.clip(
        cv2.cvtColor(np.mean(labs, axis=0).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(3) * 255.0,
        0,
        255
    )
    return [int(round(v)) for v in rgb], states


def eye_crop(parts, size):
    """원래 크기 그림의 두 눈 → 눈 확대로 자를 정사각형 [왼, 위, 한 변]. 두 눈을 못 찾으면 None."""
    from genai_lab.core import lash_correction as lc
    pieces = lc.eye_pieces(parts["eyes"])
    if len(pieces) < 2:
        return None

    boxes = [p["box"] for p in pieces.values()]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    W, H = size
    side = int(min(W, H, round((x1 - x0) / CROP_EYE_SPAN)))
    left = int(min(max(0, round((x0 + x1) / 2 - side / 2)), W - side))
    top = int(min(max(0, round((y0 + y1) / 2 - CROP_EYE_Y * side)), H - side))
    return [left, top, side]


def crop_picture(rgb, crop):
    from PIL import Image
    left, top, side = crop
    return np.asarray(
        Image.fromarray(rgb).crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS)
    )


def measure_open(lab, member):
    """눈 부위 분할(member, 속눈썹 포함) 안에서 열마다 흰자·홍채가 시작하고 끝나는 높이. 그림 자신의 흰자색·홍채색을 기준으로 잼.
    → dict(cols, tops, bots, iris) 또는 None(기준색을 못 잼·열이 모자람)."""
    from genai_lab.core import lash_correction as lc
    member = np.asarray(member, bool)
    ys, xs = np.nonzero(member)
    h = ys.max() - ys.min() + 1
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    bright = member & (L > 65) & (np.hypot(a, b) < 25)
    iris_ref = lc.iris_colour(lab, member, h)
    if iris_ref is None or bright.sum() < 30:
        return None

    sclera_ref = np.median(lab[bright], axis=0)
    d_s = np.linalg.norm(lab - sclera_ref, axis=-1)
    d_i = np.linalg.norm(lab - np.asarray(iris_ref), axis=-1)
    eye_px = member & ((d_s < 20) | (d_i < 25))
    cols, tops, bots = [], [], []
    for x in range(int(xs.min()), int(xs.max()) + 1):
        yy = np.nonzero(eye_px[:, x])[0]
        if yy.size >= 4:
            cols.append(x)
            tops.append(yy.min())
            bots.append(yy.max())

    if len(cols) < 10:
        return None

    cols, tops, bots = np.array(cols), np.array(tops, float), np.array(bots, float)
    gaps = np.nonzero(np.diff(cols) > 3)[0]                       # 가장 긴 연속 구간만(머리카락·반사로 끊긴 조각 제외)
    keep = max(np.split(np.arange(len(cols)), gaps + 1), key=len)
    return dict(cols=cols[keep], tops=tops[keep], bots=bots[keep], iris=member & (d_i < 25))


def trim_spikes(reg):
    """눈 뜬 영역 윗변에서 위로 삐죽 솟은 기둥을 잘라냄(기둥 양옆의 윗변을 이은 직선 높이로)."""
    xs = np.nonzero(reg.any(axis=0))[0]
    if xs.size < 30:
        return reg

    top = np.array([np.nonzero(reg[:, x])[0].min() for x in xs], float)
    half = max(10, int(SPIKE_WIN * xs.size) // 2)
    spike = np.array(
        [float(np.median(top[max(0, i - half):i + half + 1])) - top[i] > SPIKE_JUMP for i in range(xs.size)]
    )
    if not spike.any():
        return reg

    good = np.nonzero(~spike)[0]
    line = np.interp(np.arange(xs.size), good, top[good]) if good.size else top
    out = reg.copy()
    for i in np.nonzero(spike)[0]:
        out[:int(round(line[i])), xs[i]] = False

    return out


def open_region(lab, e):
    """눈 하나의 뜬 영역(경계 안 전부, bool): 열마다 잰 위·아래 경계 ∪ 홍채 → 가는 줄 지우기 → 가장 큰 덩어리 → 닫기
    → 이어진 보라 계열(홍채 테두리·흰자 그늘)로 넓힘 → 여유 → 구멍 메우기 → 기둥 깎기."""
    import cv2
    shape = lab.shape[:2]
    cols, tops, bots = np.asarray(e["cols"], int), np.asarray(e["tops"], float), np.asarray(e["bots"], float)
    op = np.zeros(shape, bool)
    for i, x in enumerate(cols):
        lo, hi = max(0, i - 10), min(len(cols), i + 11)
        t, b = tops[i], bots[i]
        mt, mb = float(np.median(tops[lo:hi])), float(np.median(bots[lo:hi]))
        t = mt if abs(t - mt) > TOP_JUMP else t
        b = mb if abs(b - mb) > TOP_JUMP else b
        op[int(t):int(b) + 1, x] = True

    op |= np.asarray(e["iris"], bool)
    op = cv2.morphologyEx(op.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    if n < 2:
        return np.zeros(shape, bool)

    op = lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    op = cv2.morphologyEx(op.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    near = cv2.dilate(op.astype(np.uint8), np.ones((2 * GROW_EDGE + 1,) * 2, np.uint8)).astype(bool)
    allow = (B <= -5) & (A >= 5) & ((C >= 18) | (L >= 30)) & near
    reg = op
    for _ in range(GROW_EDGE):
        nxt = (cv2.dilate(reg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & allow) | reg
        if (nxt == reg).all():
            break

        reg = nxt

    reg = cv2.dilate(reg.astype(np.uint8), np.ones((2 * SAFE + 1,) * 2, np.uint8))
    ff = (1 - reg).astype(np.uint8)
    cv2.floodFill(ff, np.zeros((shape[0] + 2, shape[1] + 2), np.uint8), (0, 0), 0)
    return trim_spikes(reg.astype(bool) | ff.astype(bool))


def peel_lash(reg, lab):
    """눈 뜬 영역 윗변에서 아래로 이어진 검은 속눈썹(밝기 < PEEL_L, 채도 < PEEL_C)을 뺌 — 홍채 테두리(짙고 채도 큼)는 남음."""
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    black = (L < PEEL_L) & (C < PEEL_C)
    out = reg.copy()
    for x in np.nonzero(reg.any(axis=0))[0]:
        y = int(np.nonzero(reg[:, x])[0].min())
        end = min(reg.shape[0], y + PEEL_MAX)
        while y < end and reg[y, x] and black[y, x]:
            out[y, x] = False
            y += 1

    return out


def peel_lash_deep(reg, lab):
    """눈 뜬 영역 안에 통째로 들어온 윗속눈썹을 벗김(홍채가 어두우면 검은 속눈썹이 홍채로 재어짐): 위쪽 PEEL_UPPER 안에서 눈 너비의
    PEEL_SPAN 배 넘게 가로지르는 검은 덩어리를 속눈썹으로 보고, 열마다 그 아랫변 위는 모두 뺌."""
    import cv2
    ys, xs = np.nonzero(reg)
    if xs.size < 30:
        return reg

    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    zone = reg.copy()
    zone[int(y0 + PEEL_UPPER * (y1 - y0)):] = False
    n, lbl, st, _ = cv2.connectedComponentsWithStats(
        ((L < PEEL_L) & (C < PEEL_C) & zone).astype(np.uint8), connectivity=8
    )
    wide = [i for i in range(1, n) if st[i, cv2.CC_STAT_WIDTH] >= PEEL_SPAN * (x1 - x0 + 1)]
    if not wide:
        return reg

    lash = np.isin(lbl, wide)
    cols = np.nonzero(lash.any(axis=0))[0]
    bottom = np.array([np.nonzero(lash[:, x])[0].max() for x in cols], float)
    span = np.arange(x0, x1 + 1)
    cut = np.interp(span, cols, bottom).astype(int)
    out = reg.copy()
    for x, c in zip(span, cut):
        out[:c + 1, x] = False

    return out


def fill_inside(reg):
    """눈 안쪽의 검은 부분까지 지킴(12/02 사용자 지적): 흰자와 홍채 사이의 검은 자리는 속눈썹과 같은 검정으로 이어져 있어도 속눈썹이 아님.
    색으로는 가를 수 없어 자리로 가름 — 지킬 자리(홍채·흰자)를 볼록하게 감싼 안쪽 전부."""
    import cv2
    pts = np.argwhere(reg)[:, ::-1].astype(np.int32)
    if len(pts) < 30:
        return reg

    hull = np.zeros(reg.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    return reg | hull.astype(bool)


def band_mask(rgb, parts):
    """윗속눈썹 띠(확대 좌표, bool): 눈 조각 윗면의 속눈썹 곡선 둘레에서 피부와 선의 중간보다 어둡고 홍채색·머리카락이 아닌 픽셀."""
    import cv2
    from genai_lab.core import lash_correction as lc
    lab, skin, prof = lc.eye_profiles(rgb, parts)
    pieces = lc.eye_pieces(parts["eyes"])
    hair = lc.grown(parts["hair"])
    H, W = rgb.shape[:2]
    band = np.zeros((H, W), bool)
    for side, p in prof.items():
        if p.get("state") != "measured":
            continue

        x0, y0, x1, y1 = p["box"]
        h = y1 - y0
        line_l = float(np.median(p["colours"][:, 0]))
        dark_limit = float(skin[0]) - 0.5 * (float(skin[0]) - line_l)
        iris = lc.iris_colour(lab, pieces[side]["member"], h)
        yy, xx = np.mgrid[max(0, y0 - int(0.3 * h)):min(H, y1), max(0, x0 - 4):min(W, x1 + 4)]
        cand = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
        d = np.sqrt(((cand[:, None, :] - p["pts"][None, :, :]) ** 2).sum(-1)).min(1)
        near = d <= BAND_REACH * h
        cx, cy = cand[near, 0].astype(int), cand[near, 1].astype(int)
        px = lab[cy, cx]
        ok = (px[:, 0] < dark_limit) & ~hair[cy, cx]
        if iris is not None:
            ok &= np.linalg.norm(px - np.asarray(iris), axis=1) > 20

        band[cy[ok], cx[ok]] = True

    k = 2 * BAND_GROW + 1
    return cv2.dilate(band.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~hair


def band_and_protect(base, parts):
    """→ (띠, 지킬 자리 합, {눈: 뜬 영역}, None) 또는 (None, None, None, 못 한 이유)."""
    import cv2
    from genai_lab.core import lash_correction as lc
    pieces = lc.eye_pieces(parts["eyes"])
    if len(pieces) < 2:
        return None, None, None, "two_eyes_not_found_in_crop"

    band = band_mask(base, parts)
    lab = lc.to_lab(base)
    regions = {}
    for name, p in pieces.items():
        e = measure_open(lab, p["member"])
        if e is None:
            return None, None, None, "eye_opening_unmeasured"

        regions[name] = fill_inside(peel_lash(peel_lash_deep(open_region(lab, e), lab), lab))

    opening = np.zeros(band.shape, bool)
    for r in regions.values():
        opening |= r

    k = 2 * GROW + 1
    grown = cv2.dilate((band & ~opening).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~opening
    for reg in regions.values():                                # 칠하는 단계의 지킬 자리(눈 안쪽 검정까지) — 눈별 구역은 그대로
        opening = opening | fill_inside(reg)

    return grown, opening, regions, None


def darkness(L0):
    """'검은 선이 덮은 정도'(0~1): 둘레의 밝은 바탕(피부·흰자) 밝기에서 얼마나 어두운지. 둘레에 밝은 바탕이 거의 없는 자리(짙은 머리카락 위에
    겹친 눈꼬리 날개 끝)는 가는 검은 모양을 메운 바탕과 비교 — 아주 검은 픽셀(L < OVER_L)과 그 사이 좁은 틈만."""
    import cv2
    bright = (L0 > 45).astype(np.float32)
    weight = cv2.GaussianBlur(bright, (0, 0), 8.0)
    around = cv2.GaussianBlur(L0 * bright, (0, 0), 8.0) / np.maximum(weight, 1e-4)
    out = np.clip((around - L0 - 3.0) / np.maximum(around - DARK_FLOOR, 10.0), 0.0, 1.0).astype(np.float32)
    back = cv2.morphologyEx(L0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OVER, OVER)))
    alt = np.clip((back - L0 - 3.0) / OVER_GAP, 0.0, 1.0) * (L0 < OVER_L)
    gaps = cv2.morphologyEx(alt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    alt = np.where(L0 < 2 * OVER_L, gaps, alt)
    return np.where(weight < 0.3, np.maximum(out, alt), out).astype(np.float32)


def lash_shape(dark, area, reg, core_at=0.5, drop_thin=False):
    """눈 하나의 속눈썹 모양(0~1)과 덩어리(bool): 어두운 정도 중 눈 뜬 영역(reg)에 닿는 덩어리만(머리카락·주름 같은 다른 어두운 선 제외).
    drop_thin: 속눈썹에서 이어져 나온 가는 선(쌍꺼풀 선)은 떼고 뿌리 쪽 THIN_BACK px만 남김."""
    import cv2
    a = np.where(area, dark, 0.0)
    core = a > core_at
    near = cv2.dilate(reg.astype(np.uint8), np.ones((2 * NEAR + 1, 2 * NEAR + 1), np.uint8)).astype(bool)
    body = core
    if drop_thin:
        body = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (THIN, THIN))).astype(bool)

    n, lbl = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    ids = np.unique(lbl[body & near])
    blob = np.isin(lbl, ids[ids > 0])
    if drop_thin:
        for _ in range(THIN_BACK):
            grown = cv2.dilate(blob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & core
            if (grown == blob).all():
                break

            blob = grown

    soft = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)      # 덩어리 둘레의 부드러운 경계까지
    return np.where(soft, a, 0.0).astype(np.float32), blob


def paint(base, band, opening, regions, colour_rgb, lift=TINT, parts=None):
    """확대 그림(base)의 속눈썹에 색 기운을 입힘 → (바뀐 확대 그림, 바뀔 수 있는 자리 bool, 칠한 눈 이름 목록).
    parts: 확대 그림의 부위 분할. 주면 머리카락 부위는 칠하지 않는다(12/02 일반화 확인: 60장 중 55장에서 칠하는 자리에 머리카락이 300px 넘게 섞였고,
      머리색과 속눈썹 색이 다른 그림에서는 눈꼬리 옆 머리카락에 얼룩으로 보임). 눈 부위에 붙은 자리는 남김 — 머리카락 위에 겹쳐 그린 날개 끝."""
    import cv2
    H, W = band.shape
    keep_hair = np.ones((H, W), np.float32)
    if parts is not None and "hair" in parts and "eyes" in parts:
        k = 2 * HAIR_EYE_NEAR + 1
        near_eye = cv2.dilate(np.asarray(parts["eyes"], np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        hair_only = (np.asarray(parts["hair"], bool) & ~near_eye).astype(np.float32)
        keep_hair = 1.0 - np.clip(cv2.GaussianBlur(hair_only, (0, 0), 1.0) * 1.5, 0.0, 1.0)      # 경계 1~2px는 서서히

    lab_b = float_lab(base)
    L0 = lab_b[..., 0]
    dark = darkness(L0)
    ys = np.arange(H, dtype=np.float32)[:, None]
    shapes = {}
    for name, reg in regions.items():
        near = cv2.dilate(reg.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool)
        mine_band = (band & near).astype(np.uint8)
        zone = cv2.dilate(mine_band, np.ones((2 * REACH + 1, 2 * REACH + 1), np.uint8)).astype(bool) & ~opening

        # 위쪽으로는 띠에서 REACH_UP px까지만(더 보면 속눈썹과 이어진 쌍꺼풀 선·머리카락 그늘이 함께 물듦). 옆·아래는 REACH 그대로
        wide = cv2.dilate(mine_band, np.ones((1, 2 * REACH + 1), np.uint8))
        up = cv2.dilate(wide, np.ones((2 * REACH_UP + 1, 1), np.uint8)).astype(bool)
        top_of = np.where(wide.any(axis=0), np.argmax(wide, axis=0), H)
        zone &= up | (np.arange(H)[:, None] >= (top_of[None, :] - REACH_UP))
        ry = np.nonzero(reg.any(axis=1))[0]
        cut = (ry.min() + ry.max()) / 2.0 + LOWER * (ry.max() - ry.min() + 1)
        fade = np.clip((cut - ys) / LOWER_FADE, 0.0, 1.0) * np.ones(
            (1, W), np.float32
        )  # 눈 가운데 높이 위는 윗속눈썹, 아래로 서서히 아랫속눈썹
        shape, blob = lash_shape(dark, zone & (fade > 0), reg, drop_thin=True)

        # 아랫속눈썹: 눈 뜬 영역에서 LOW_REACH px 안의 어두운 선(아래눈꺼풀 선과 짧은 가닥), 끝 LOW_FADE px는 서서히
        dist = cv2.distanceTransform((~reg).astype(np.uint8), cv2.DIST_L2, 3)
        low, _ = lash_shape(dark, (dist <= LOW_REACH) & ~opening & (fade < 1), reg, LOW_CORE)
        low = low * np.clip((LOW_REACH - dist) / LOW_FADE, 0.0, 1.0)

        # 굵으면서 검지 않은 덩어리는 가닥이 아니라 그늘(눈꼬리 아래 갈색 그늘이 얼룩으로 물드는 것을 막음)
        thick = cv2.morphologyEx((low > LOW_CORE).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SMUDGE, SMUDGE))).astype(bool)
        smudge = cv2.dilate((thick & (L0 > SMUDGE_L)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        low = low * (1.0 - np.clip(cv2.GaussianBlur(smudge, (0, 0), 1.5) * 1.5, 0.0, 1.0))
        if (band & blob & ~opening).sum() < 30:                  # 띠 안에 속눈썹 덩어리가 거의 없음 — 이 눈은 칠하지 않음
            continue

        shapes[name] = (shape * keep_hair, fade, low * keep_hair)

    # 색상·채도 = 칠할 색, 밝기 = 그림 밝기 + lift × (칠할 색 밝기 − 그림 밝기), 올리는 쪽으로만. 눈에 붙은 쪽은 올리지 않고 ROOT_REACH px에 걸쳐 서서히
    #   (고르게 올리면 지킨 눈 안쪽 검정과 밝아진 속눈썹의 경계가 검은 줄로 드러남)
    tgt = float_lab(np.clip(np.asarray(colour_rgb, np.float32), 0, 255).astype(np.uint8).reshape(1, 1, 3)).reshape(3)
    ramp = np.clip(cv2.distanceTransform((~opening).astype(np.uint8), cv2.DIST_L2, 3) / ROOT_REACH, 0.0, 1.0)
    lab_new = lab_b.copy()
    lab_new[..., 0] = L0 + float(lift) * ramp * np.clip(tgt[0] - L0, 0.0, None)
    lab_new[..., 1], lab_new[..., 2] = tgt[1], tgt[2]
    tinted = np.clip(cv2.cvtColor(lab_new.astype(np.float32), cv2.COLOR_LAB2RGB) * 255.0, 0, 255)
    out = base.astype(np.float32)
    touch = np.zeros(band.shape, bool)
    for shape, fade, low in shapes.values():
        weight = np.maximum(shape * fade, low * (1 - fade))                              # 윗속눈썹 + (아랫속눈썹, 윗쪽이 줄어든 줄부터)
        mine = ((shape > 0.02) | (low > 0.02)) & ~opening
        mixed = base.astype(np.float32) * (1 - weight[..., None]) + tinted * weight[..., None]
        keep = np.clip(np.maximum(shape, low) - weight, 0.0, 1.0) * (1 - fade)             # 아래쪽에서 서서히 뺀 만큼은 그림 픽셀로 되돌림
        mixed = mixed * (1 - keep[..., None]) + base * keep[..., None]
        out[mine] = mixed[mine]
        touch |= mine

    res = np.clip(out, 0, 255).astype(np.uint8)
    res[~touch] = base[~touch]
    return res, touch, list(shapes)


def paste(full, crop_rgb, mask, crop):
    """확대 그림에서 바뀐 자리(mask)만 원래 크기 그림에 줄여 붙임."""
    from PIL import Image
    left, top, side = crop
    out = np.asarray(full).copy()
    small = np.asarray(Image.fromarray(crop_rgb).resize((side, side), Image.LANCZOS))
    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((side, side), Image.BILINEAR)).astype(float)[..., None] / 255.0
    region = out[top:top + side, left:left + side].astype(float)
    out[top:top + side, left:left + side] = np.clip(small * m + region * (1 - m), 0, 255).astype(np.uint8)
    return out


def contrast(rgb, touch, opening):
    """속눈썹과 주변(3~12px 고리)의 밝기 차 — 클수록 눈 윤곽 선이 또렷함."""
    import cv2
    L = float_lab(rgb)[..., 0]
    core = cv2.erode(touch.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    core = core if core.sum() >= 30 else touch
    ring = cv2.dilate(touch.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & ~cv2.dilate(touch.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~opening
    if not ring.any():
        return None

    return round(float(L[ring].mean() - L[core].mean()), 1)


def tint_lashes(result_rgb, result_parts, original_rgb, original_parts, parts_of, lift=TINT, colour_rgb=None):
    """결과 그림의 속눈썹에 원본 속눈썹 색 기운을 입힌다. → (바뀐 그림 또는 None, 기록 dict(state=applied|skipped, ...)).
    parts_of: 확대 그림(RGB 배열) → 부위 분할(dict) 함수. 이 모듈은 모델을 직접 부르지 않는다.
    colour_rgb: 칠할 색을 직접 줄 때(없으면 원본 그림에서 잼). 하지 못한 경우 그림은 None, 기록의 reason에 이유."""
    started = time.time()

    def done(state, **extra):
        return dict(state=state, method=METHOD, lift=lift, seconds=round(time.time() - started, 2), **extra)

    result_rgb = np.asarray(result_rgb)
    if not all(name in result_parts for name in NEEDED_PARTS):
        return None, done("skipped", reason="parts_missing")

    if colour_rgb is None:
        if not all(name in original_parts for name in NEEDED_PARTS):
            return None, done("skipped", reason="original_parts_missing")

        colour_rgb, states = original_colour(np.asarray(original_rgb), original_parts)
        if colour_rgb is None:
            return None, done("skipped", reason="original_colour_unmeasured", original_eyes=states)

    colour_rgb = [int(v) for v in colour_rgb]
    colour = "#%02x%02x%02x" % tuple(colour_rgb)
    H, W = result_rgb.shape[:2]
    crop = eye_crop(result_parts, (W, H))
    if crop is None:
        return None, done("skipped", reason="two_eyes_not_found", colour=colour)
    if crop[2] < MIN_SIDE:
        return None, done("skipped", reason="face_too_small", colour=colour, crop=crop)

    base = crop_picture(result_rgb, crop)
    parts = parts_of(base)
    if not all(name in parts for name in NEEDED_PARTS):
        return None, done("skipped", reason="crop_parts_missing", colour=colour, crop=crop)

    band, opening, regions, reason = band_and_protect(base, parts)
    if reason:
        return None, done("skipped", reason=reason, colour=colour, crop=crop)

    res, touch, eyes = paint(base, band, opening, regions, colour_rgb, lift, parts)
    touched = int(touch.sum())
    if touched < MIN_PX:
        return None, done("skipped", reason="lash_not_found", colour=colour, crop=crop, touched_px=touched)
    if touched > MAX_AREA * touch.size:
        return None, done("skipped", reason="area_too_large", colour=colour, crop=crop, touched_px=touched)

    changed = np.any(res != base, axis=2)
    if (changed & opening).any() or (changed & ~touch).any():
        return None, done("skipped", reason="protected_area_changed", colour=colour, crop=crop)

    return paste(result_rgb, res, touch, crop), done(
        "applied", colour=colour, crop=crop, eyes=eyes, touched_px=touched, protected_px=int(opening.sum()),
        contrast_before=contrast(base, touch, opening), contrast_after=contrast(res, touch, opening))
