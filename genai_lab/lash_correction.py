"""속눈썹 색 보정 후보(11/29, 사용자 블라인드 통과 설정). 결과 그림은 바꾸지 않고 '보정 후보'를 따로 만든다.

배경(docs/HANDOFF.md 11/29): 앱 결과 윗 속눈썹은 원본 색(보라·회갈 등)과 상관없이 거의 검정으로 그려진다. 문장·그림체 LoRA·'black' 낱말을
하나씩 꺼도 돌아오지 않음(lash_cause_trial) → 생성 뒤 색 보정만 남음. 시험 도구 scripts/style_checks/lash_profile.py의 곡선 보정을 앱용으로 옮김.

방법(눈마다):
  1 부위 분할(See-through)의 눈 덩어리 → 윗 띠에서 열마다 속눈썹다운 픽셀(피부·흰자·홍채색 제외 후 어두운 절반)의 가운데 y를 이은 곡선,
    눈머리(코 쪽) 0 → 눈꼬리 1. 원본·결과를 같은 비율 위치끼리 맞춘다.
  2 곡선 21점의 색(3×3 중앙값, 머리카락 걸린 점 제외) → 바로 옆 점끼리만 3점 평균 → 선 위에 있지 않은 점(on_line) 빼기.
  3 결과 곡선 둘레(위아래 0.15h) 픽셀마다 가장 가까운 곡선 점의 비율 → 목표 = 원본 같은 위치 색(밝기는 피부 밝기 비로 결과 조명에 맞춤).
    적용량 = 그 픽셀이 '피부 → 선' 사이에서 선 쪽인 정도 × 세기. 밝기 변화는 절반만(LIGHT_GAIN — 원본만큼 밝히면 가닥이 피부색처럼
    옅어져 '지워진 선'으로 보임), 색조 변화는 1.3배(CHROMA_GAIN). 블라인드 11/29: 레서판다 43에서 '색칠되어 보임'으로 이 설정만 골라짐.
안 하는 경우: 눈 조각이 너무 작거나 둥글 때, 곡선 점이 모자랄 때, 원본 속눈썹이 원래 검정 계열일 때(몸통 L < 25), 원본·결과 한쪽 눈만 보일 때 그 눈.
"""
import numpy as np

METHOD = "lash_curve_v2"           # v2(11/29): 선 밖 곡선 점(눈머리 꺾임) 빼기
STRENGTH, CHROMA_GAIN, LIGHT_GAIN = 1.0, 1.3, 0.5
N = 21
STEP_S = 1.0 / (N - 1)
EYE_MIN_PX, EYE_MAX_RATIO = 24, 0.9     # 이보다 좁거나 세로÷가로가 크면 속눈썹 띠를 못 나눔(P1 원본 22×21px)
NEAR_BLACK = 25.0                       # 원본 속눈썹이 이보다 어두우면 결과 검정과 사실상 같음 — 보정 안 함
SIDES = ("왼쪽", "오른쪽")               # 보는 사람 기준. 왼쪽 눈의 눈머리는 오른쪽 끝


def to_lab(rgb):
    import cv2
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, np.uint8), cv2.COLOR_RGB2LAB).astype(np.float64)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab


def from_lab(lab):
    import cv2
    raw = np.stack([lab[..., 0] * 255 / 100, lab[..., 1] + 128, lab[..., 2] + 128], -1)
    return cv2.cvtColor(np.clip(np.round(raw), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def eye_pieces(eyes):
    """눈 마스크 → {왼쪽/오른쪽: dict(box, member)}. 가장 큰 덩어리의 20% 이상인 것 중 큰 순 2개(얼굴 관절 없이 — 앱 결과에는 얼굴 점이 없음)."""
    import cv2
    n, labels, stats, cents = cv2.connectedComponentsWithStats(np.asarray(eyes, np.uint8), connectivity=8)
    if n <= 1:
        return {}

    biggest = int(stats[1:, cv2.CC_STAT_AREA].max())
    comps = [i for i in range(1, n) if stats[i][4] >= max(30, 0.2 * biggest)]
    comps = sorted(comps, key=lambda i: -stats[i][4])[:2]
    pieces = [dict(box=[int(stats[i][0]), int(stats[i][1]), int(stats[i][0] + stats[i][2]), int(stats[i][1] + stats[i][3])],
                   cx=float(cents[i][0]), member=labels == i) for i in comps]
    if len(pieces) != 2:
        return {}       # 한쪽 눈만 보이면 좌우를 확신할 수 없음 — 보정 안 함

    left, right = sorted(pieces, key=lambda p: p["cx"])
    return {"왼쪽": left, "오른쪽": right}


def grown(mask):
    import cv2
    return cv2.dilate(np.asarray(mask, np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def skin_colour(lab, parts):
    face = np.asarray(parts["face"], bool) & ~(np.asarray(parts["eyes"], bool) | np.asarray(parts["hair"], bool))
    if "mouth" in parts:
        face &= ~np.asarray(parts["mouth"], bool)

    return np.median(lab[face], axis=0) if face.sum() >= 50 else None


def iris_colour(lab, member, h):
    """눈 덩어리 안쪽(윗 띠 제외)에서 흰자·어두운 선을 뺀 중앙색. 곡선에서 홍채 윗부분을 빼는 데 쓴다."""
    import cv2
    band = upper_band(member, h)
    core = cv2.erode(member.astype(np.uint8), np.ones((max(3, int(0.15 * h)) | 1,) * 2, np.uint8)).astype(bool) & ~band
    px = lab[core]
    if not len(px):
        return None

    keep = ~((px[:, 0] > 80) & (np.hypot(px[:, 1], px[:, 2]) < 12)) & (px[:, 0] > 25)
    return np.median(px[keep], axis=0) if keep.sum() >= 20 else None


def upper_band(member, h):
    band = np.zeros_like(member)
    for x in np.unique(np.nonzero(member)[1]):
        top = np.nonzero(member[:, x])[0].min()
        band[top:int(top + 0.3 * h), x] = True

    return band & member


def lash_curve(lab, member, box, skin, iris, inner_right):
    """→ (점 [(x, y)] 눈머리→눈꼬리, 길이 비율) 또는 (None, None)."""
    from scipy.ndimage import median_filter
    x0, y0, x1, y1 = box
    h = max(1, y1 - y0)
    cols, ys = [], []
    for x in np.unique(np.nonzero(member)[1]):
        top = np.nonzero(member[:, x])[0].min()
        rng = np.arange(top, min(lab.shape[0], int(top + 0.3 * h)) + 1)
        px = lab[rng, x]
        ok = ~((px[:, 0] > 85) & (np.hypot(px[:, 1], px[:, 2]) < 10))
        if skin is not None:
            ok &= np.linalg.norm(px - skin, axis=-1) > 15
        if iris is not None:
            ok &= np.linalg.norm(px - iris, axis=-1) > 20
        if not ok.any():
            continue

        cand, L = rng[ok], px[ok][:, 0]
        cols.append(x)
        ys.append(float(np.median(cand[L <= np.percentile(L, 50)])))

    if len(cols) < 6:
        return None, None

    cols, ys = np.array(cols, float), median_filter(np.array(ys), size=5, mode="nearest")
    order = np.argsort(cols)[::-1] if inner_right else np.argsort(cols)
    pts = np.stack([cols[order], ys[order]], 1)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return pts, seg / max(seg[-1], 1e-6)


def curve_colours(lab, pts, s, hair):
    """곡선 21점의 색. 머리카락에 걸린 점은 뺀다 → (비율 배열, Lab 배열), 바로 옆 점끼리만 3점 평균."""
    near_hair = grown(hair)
    keep_s, keep_lab = [], []
    for q in np.linspace(0, 1, N):
        x, y = pts[int(np.argmin(np.abs(s - q)))]
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]) or near_hair[yi, xi]:
            continue

        keep_s.append(round(float(q), 2))
        keep_lab.append(np.median(lab[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].reshape(-1, 3), axis=0))

    s_arr, lab_arr = np.array(keep_s, float), np.array(keep_lab, float).reshape(-1, 3)
    smooth = lab_arr.copy()
    for i in range(len(s_arr)):
        nb = [j for j in (i - 1, i, i + 1) if 0 <= j < len(s_arr) and abs(s_arr[j] - s_arr[i]) <= 1.2 * STEP_S]
        smooth[i] = lab_arr[nb].mean(axis=0)

    return s_arr, smooth


def on_line(colours, skin):
    """곡선 점 중 실제 속눈썹 선 위에 있는 점(밝기가 피부와 선 중앙값의 중간보다 어두움).
    11/29 경계 검사: 결과 속눈썹은 눈머리에서 아래로 꺾이는데 곡선(눈 조각 윗면)은 곧게 가서 피부빛 픽셀(L 44~68)을 잼 →
    그 점을 '현재 색'으로 쓰면 목표와의 색 차가 커져 근처 검은 픽셀에 진한 파란 줄이 생겼다. 빠진 구간은 가장 가까운 선 위 점의 색을 쓴다."""
    if skin is None or not len(colours):
        return np.ones(len(colours), bool)

    line_l = float(np.median(colours[:, 0]))
    return colours[:, 0] < float(skin[0]) - 0.5 * (float(skin[0]) - line_l)


def eye_profiles(rgb, parts):
    """→ (lab, 피부색, {눈: dict(box, pts, s, colours) 또는 dict(state=이유)})."""
    lab = to_lab(rgb)
    skin = skin_colour(lab, parts)
    hair = np.asarray(parts["hair"], bool)
    out = {}
    pieces = eye_pieces(parts["eyes"])
    for side in SIDES:
        piece = pieces.get(side)
        if piece is None:
            out[side] = dict(state="eye_not_found")
            continue

        x0, y0, x1, y1 = piece["box"]
        h = max(1, y1 - y0)
        if (x1 - x0) < EYE_MIN_PX or h / max(1, x1 - x0) > EYE_MAX_RATIO:
            out[side] = dict(state="eye_too_small", box=piece["box"])
            continue

        iris = iris_colour(lab, piece["member"], h)
        pts, s = lash_curve(lab, piece["member"], piece["box"], skin, iris, inner_right=(side == "왼쪽"))
        if pts is None:
            out[side] = dict(state="curve_not_found", box=piece["box"])
            continue

        s_arr, colours = curve_colours(lab, pts, s, hair)
        if len(s_arr) < 4:
            out[side] = dict(state="curve_hidden_by_hair", box=piece["box"])
            continue

        keep = on_line(colours, skin)
        if keep.sum() < 4:
            out[side] = dict(state="curve_off_line", box=piece["box"])
            continue

        out[side] = dict(state="measured", box=piece["box"], pts=pts, s=s, curve_s=s_arr[keep], colours=colours[keep],
                         off_line=[float(q) for q in s_arr[~keep]])

    return lab, skin, out


def correct_lashes(result_rgb, result_parts, original_rgb, original_parts):
    """결과 그림의 윗 속눈썹을 원본 색 흐름으로 칠한 보정 후보. → (그림 또는 None(바뀐 눈 없음), 기록)."""
    lab, r_skin, res = eye_profiles(result_rgb, result_parts)
    _, o_skin, orig = eye_profiles(original_rgb, original_parts)
    hair = grown(result_parts["hair"])
    out_lab = lab.copy()
    changed = np.zeros(lab.shape[:2], bool)
    eyes = {}
    for side in SIDES:
        o, r = orig[side], res[side]
        if o["state"] != "measured" or r["state"] != "measured":
            eyes[side] = dict(state="not_corrected", original=o["state"], result=r["state"])
            continue
        if float(np.median(o["colours"][:, 0])) < NEAR_BLACK:
            eyes[side] = dict(state="original_dark", original_L=round(float(np.median(o["colours"][:, 0])), 1))
            continue
        if r_skin is None or o_skin is None:
            eyes[side] = dict(state="skin_not_found")
            continue

        scale = r_skin[0] / o_skin[0]
        x0, y0, x1, y1 = r["box"]
        h = y1 - y0
        pts = r["pts"]
        yy, xx = np.mgrid[max(0, y0 - int(0.3 * h)):min(lab.shape[0], y1), max(0, x0 - 2):min(lab.shape[1], x1 + 2)]
        cand = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
        d2 = ((cand[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        near = d2.argmin(1)
        keep = np.sqrt(d2[np.arange(len(cand)), near]) <= 0.15 * h
        cx, cy, near = cand[keep, 0].astype(int), cand[keep, 1].astype(int), near[keep]
        free = ~hair[cy, cx]
        cx, cy, near = cx[free], cy[free], near[free]
        s_px = r["s"][near]
        target = np.stack([np.interp(s_px, o["curve_s"], o["colours"][:, c]) for c in range(3)], 1) * np.array(
            [scale, 1, 1]
        )
        current = np.stack([np.interp(s_px, r["curve_s"], r["colours"][:, c]) for c in range(3)], 1)
        px = lab[cy, cx]
        w = np.clip((r_skin[0] - px[:, 0]) / np.maximum(r_skin[0] - current[:, 0], 5.0), 0, 1) * STRENGTH
        out_lab[cy, cx] = px + w[:, None] * (target - current) * np.array([LIGHT_GAIN, CHROMA_GAIN, CHROMA_GAIN])
        moved = w > 0.02
        changed[cy[moved], cx[moved]] = True
        eyes[side] = dict(state="corrected", pixels=int(moved.sum()), mean_weight=round(float(w[moved].mean()), 2) if moved.any() else 0.0,
                          off_line_points=dict(original=o["off_line"], result=r["off_line"]),
                          original_curve_L=round(float(np.median(o["colours"][:, 0])), 1), result_curve_L=round(float(np.median(r["colours"][:, 0])), 1))

    record = dict(
        method=METHOD, settings=dict(strength=STRENGTH, chroma_gain=CHROMA_GAIN, light_gain=LIGHT_GAIN), eyes=eyes
    )
    if not changed.any():
        return None, dict(record, state="unchanged")

    fixed = from_lab(out_lab)
    fixed[~changed] = np.asarray(result_rgb)[~changed]
    return fixed, dict(record, state="candidate", changed_pixels=int(changed.sum()))
