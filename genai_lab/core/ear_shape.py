"""동물 귀 모양 측정과 원본 대 결과 비교(12/02 사용자 '귀 검사 보강'). 계산만 한다 — 사람 귀는 대상이 아님.

배경(docs/HANDOFF.md 12/02): 귀 검사(head_close_up.ear_check)는 귀 '종류' 태그 점수만 비교한다. 레서판다의 작고 둥근 귀가 결과 6/6에서 크고 뾰족한 귀로
  나오는데 3장을 놓치고(결과 귀 종류 점수가 낮음), 멀쩡한 G43은 3장을 잘못 경고했다(같은 귀의 점수가 0.35 위아래로 흔들림). 귀 '모양'은 재지 않았다.
부위 분할(See-through)의 '귀'는 사람 귀 위주라 동물 귀에 못 쓴다 → 분할 이름에 기대지 않고 캐릭터 윤곽으로 잰다:
  1 머리 상자를 위·옆으로 넓혀 잘라 1024로 키움(머리 상자는 태그용이라 긴 귀 끝이 잘림).
  2 윤곽의 턱 위쪽을 얼굴 너비만 한 원으로 '열기' = 머리통. 윤곽 − 머리통 중 머리통 가운데보다 위, 얇은 띠를 뺀 것이 튀어나온 부분.
  3 얼굴 가운데의 왼쪽·오른쪽에서 가장 큰 것 하나씩 = 귀(보는 사람 기준). 옆으로 늘어진 귀는 이 방식에 잡히지 않는다('위쪽 귀 없음').
  4 귀마다 축(머리통 가운데 → 귀 무게중심 방향)을 따라 높이·폭·끝 폭 비율(축 75~90% 구간 폭 ÷ 가장 넓은 폭: 작을수록 뾰족)을 잰다. 길이는 얼굴 너비로 나눈다.
판정(compare, 12/02 동물 귀 캐릭터 5명 기준 — 둥근 귀는 레서판다 한 명뿐이라 기준선은 임시):
  같은 쪽 귀끼리 비교한다(화면 왼쪽 ↔ 왼쪽). 한쪽이라도 바뀌면 바뀜, 양쪽 다 비슷해야 유지, 한쪽만 비교할 수 있으면 판정 불가.
  귀 하나가 바뀜 = 더 높고 뾰족해짐(높이 1.25배 이상 + 끝 폭 비율 0.06 이상 감소) 또는 그 반대, 선 귀가 새로 생김·사라짐.
    레서판다 '바뀜' 귀: 높이 1.31~1.85배·끝 폭 −0.02~−0.17 / 눈으로 유지인 귀(G43·K2·캣보이·레서판다 seed 43 시험): 높이 1.30배 이하이면서 끝이 뾰족해지지 않았거나, 1.20배 이하.
  + 붙는 자리(머리 좌표, 양쪽 평균)가 두 눈 사이 거리의 0.45 이상 달라지면 바뀜 — 크게 옮겨 붙은 경우만 잡는 안전망(유지 12장도 0.31까지 달라짐).
    + 끝 모양이 비슷해도 높이가 1.35배 이상(또는 그 반대)이면 바뀜 — 유지 12장의 최대는 1.26배.
  잴 수 없음 = 얼굴·눈을 못 찾음, 귀가 그림 밖으로 잘림. 이때는 판정을 바꾸지 않는다.
"""
import time

import numpy as np

METHOD = "ear_outline_v1"
SIZE = 1024
GROW_UP, GROW_SIDE, GROW_DOWN = 0.45, 0.30, 0.05     # 머리 상자를 넓히는 비율(상자 한 변 기준): 귀 끝까지 들어오게
DOME = 0.95                      # 머리통을 남기는 '열기' 원의 지름 ÷ 얼굴 너비 — 귀 폭보다 크고 머리통보다 작아야 함
THIN = 0.10                      # 머리통에 얇게 붙은 띠(솜털·삐친 머리 윤곽)로 보는 굵기 ÷ 얼굴 너비
MIN_AREA, MIN_HEIGHT = 0.03, 0.18    # 귀로 볼 최소 넓이(÷얼굴 너비²)와 최소 높이(÷얼굴 너비) — 삐친 머리·바보털 제외
POINTED, ROUNDED = 0.40, 0.55    # 끝 폭 비율: 이 아래면 뾰족, 이 위면 둥긂(기록용 낱말, 판정에는 쓰지 않음)
TALLER, TIP_CHANGE = 1.25, 0.06  # 판정(귀 하나 기준): 높이 배율과 끝 폭 비율 변화(임시 기준선). 1차 1.35·0.05는 레서판다 seed 43(1.32배·−0.10)을 놓침,
#   2차 1.20은 귀를 하나씩 비교하자 눈으로 둥근 귀인 Hs seed 43 왼쪽(1.20배·−0.06)이 걸림 → 유지 쪽 최대 1.20과 바뀜 쪽 최소 1.31의 가운데
MOVED = 0.45                     # 귀가 붙는 자리(양쪽 평균)가 두 눈 사이 거리의 이만큼 달라지면 바뀜 — 유지 12장의 최대 0.31, 크게 옮겨 붙은 경우만
MUCH_TALLER = 1.35               # 끝 모양과 상관없이 이만큼 높아지면 바뀜(12/02 문장 시험 B seed 44: 1.44배·끝 폭 −0.03이 '유지'로 나왔는데 눈으로는 여전히 큰 귀)
ROUND_WORD, SMALL_WORD = 0.42, 0.36  # 문장 낱말: 끝 폭 비율이 이 이상이면 'rounded', 거기에 높이가 이 이하면 'small rounded'(임시 — 레서판다 0.49·0.31)
MESSAGE = "귀 모양이 원본과 다를 수 있습니다."


def widen(box):
    """머리 상자 → 귀까지 들어오는 정사각형 상자(그림 밖으로 나가도 됨 — 밖은 흰색으로 채움)."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    cx = (x0 + x1) / 2
    top, bottom = y0 - GROW_UP * side, y1 + GROW_DOWN * side
    new = max(bottom - top, side * (1 + 2 * GROW_SIDE))
    return [int(round(cx - new / 2)), int(round(bottom - new)), int(round(cx + new / 2)), int(round(bottom))]


def head_dome(outline, face, eyes):
    """윤곽에서 머리통(bool)과 얼굴 너비·얼굴 가운데 x·눈높이·머리통 가운데. 얼굴·눈을 못 찾으면 None."""
    import cv2
    if face.sum() < 200 or eyes.sum() < 20:
        return None

    ys, xs = np.nonzero(face)
    s = float(np.percentile(xs, 98) - np.percentile(xs, 2))
    chin = int(np.percentile(ys, 99))
    head = outline.copy()
    head[chin:] = False                                           # 턱 아래(목·어깨·긴 머리)는 보지 않음
    k = max(9, int(DOME * s) | 1)
    dome = cv2.morphologyEx(head.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    n, lbl = cv2.connectedComponents(dome.astype(np.uint8), connectivity=8)
    ids = np.unique(lbl[face & dome])                             # 얼굴이 들어 있는 덩어리만 머리통
    ids = ids[ids > 0]
    if not len(ids):
        return None

    dome = np.isin(lbl, ids)
    dy, dx = np.nonzero(dome)

    # 두 눈 사이 거리(귀가 붙는 자리를 재는 자): 눈 마스크의 큰 덩어리 둘의 가운데 사이. 눈이 하나만 잡히면 None
    n, lbl, st, cen = cv2.connectedComponentsWithStats(eyes.astype(np.uint8), connectivity=8)
    big = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[:2]
    eye_frame = None
    if len(big) == 2 and st[big[1], cv2.CC_STAT_AREA] >= 0.2 * st[big[0], cv2.CC_STAT_AREA]:
        left, right = sorted((np.asarray(cen[big[0]], float), np.asarray(cen[big[1]], float)), key=lambda c: c[0])
        dist = float(np.linalg.norm(right - left))
        if dist > 0.15 * s:
            along = (right - left) / dist                         # 눈을 잇는 선(화면 왼쪽 눈 → 오른쪽 눈)
            up = np.array([along[1], -along[0]])                  # 그 선에 수직인 머리 위쪽 — 고개가 기울어도 머리 기준으로 잼
            eye_frame = dict(mid=((left + right) / 2).tolist(), along=along.tolist(), up=up.tolist(), dist=dist)

    return dict(dome=dome, head=head, s=s, cx=float(np.nonzero(eyes)[1].mean()), eye_y=float(np.nonzero(eyes)[0].mean()),
                centre=[float(dx.mean()), float(dy.mean())], eye_frame=eye_frame)


def find_ears(outline, face, eyes):
    """→ dict(state=measured|no_upright_ears|face_not_found, ears={왼쪽·오른쪽: bool 마스크}, 머리통 정보). 왼쪽·오른쪽은 보는 사람 기준."""
    import cv2
    d = head_dome(np.asarray(outline, bool), np.asarray(face, bool), np.asarray(eyes, bool))
    if d is None:
        return dict(state="face_not_found", ears={})

    s = d["s"]
    out = d["head"] & ~cv2.dilate(d["dome"].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out[int(d["centre"][1]):] = False                             # 귀와 한 덩어리로 붙은 옆머리가 턱까지 딸려 오지 않게, 머리통 가운데보다 위쪽만

    # 머리통 가장자리를 따라 얇게 붙은 띠는 지우고, 남은 몸통에서 같은 거리만큼만 되살림(뾰족한 귀 끝은 돌아오고 긴 띠는 안 돌아옴)
    k = max(5, int(THIN * s) | 1)
    grown = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    for _ in range(k):
        grown = cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & out

    n, lbl, st, cen = cv2.connectedComponentsWithStats(grown.astype(np.uint8), connectivity=8)
    dist = cv2.distanceTransform((~d["dome"]).astype(np.uint8), cv2.DIST_L2, 3)       # 머리통에서의 거리
    found = {}
    for i in range(1, n):
        comp = lbl == i
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA * s * s or float(dist[comp].max()) < MIN_HEIGHT * s:
            continue

        base = comp & (dist <= 8)                                 # 머리통에 붙은 밑동
        if base.sum() < 5 or float(np.nonzero(base)[0].mean()) > d["eye_y"]:
            continue

        side = "왼쪽" if cen[i][0] < d["cx"] else "오른쪽"
        if side not in found or area > found[side][1]:
            found[side] = (comp, area)

    ears = {side: comp for side, (comp, _) in found.items()}
    return dict(state="measured" if ears else "no_upright_ears", ears=ears, **d)


def ear_metrics(mask, dome, s, cx, centre, eye_frame=None):
    """귀 하나의 모양 수치(길이는 얼굴 너비로 나눔). 축 = 머리통 가운데 → 귀 무게중심 방향, 밑동에서 끝까지."""
    import cv2
    dist = cv2.distanceTransform((~dome).astype(np.uint8), cv2.DIST_L2, 3)
    by, bx = np.nonzero(mask & (dist <= 8))
    b = np.array([bx.mean(), by.mean()])
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    axis = pts.mean(axis=0) - np.asarray(centre, float)
    axis /= max(float(np.linalg.norm(axis)), 1e-6)
    perp = np.array([-axis[1], axis[0]])
    t0 = float(np.median((np.stack([bx, by], 1) - b) @ axis))     # 밑동 높이
    t = (pts - b) @ axis - t0
    H = float(np.percentile(t, 99.5))
    if H < 4:
        return None

    keep = t >= 0
    pts, t = pts[keep], t[keep]
    u = (pts - b) @ perp
    bins = np.clip((t / H * 20).astype(int), 0, 19)
    width = np.array([(u[bins == i].max() - u[bins == i].min() + 1) if (bins == i).any() else 0.0 for i in range(20)])
    widest = max(float(width.max()), 1.0)
    ratio = float(np.median(width[15:18])) / widest               # 축의 75~90% 구간
    tilt = float(np.degrees(np.arctan2(axis[0], -axis[1])))       # 곧게 위 = 0°, 화면 오른쪽으로 기울면 +
    tip = b + axis * (t0 + H)

    # 귀가 머리에 붙는 자리(12/02 코덱스 지적): 밑동이 눈높이보다 얼마나 위인지, 얼굴 가운데에서 얼마나 옆인지 — 두 눈 사이 거리로 나눠 확대와 무관하게
    #   기준은 머리 좌표(눈을 잇는 선과 그 수직): 화면 좌표로 재면 고개가 기울어진 그림(G43 원본)에서 좌우 귀의 높이가 크게 달라짐
    place = {}
    if eye_frame:
        rel = b - np.asarray(eye_frame["mid"], float)
        place = dict(root_up=round(float(rel @ np.asarray(eye_frame["up"])) / eye_frame["dist"], 3),
                     root_out=round(float(abs(rel @ np.asarray(eye_frame["along"]))) / eye_frame["dist"], 3))

    return dict(place, height=round(H / s, 3), width=round(widest / s, 3), aspect=round(H / widest, 3), tip_ratio=round(ratio, 3),
                tilt_outward=round(tilt if b[0] >= cx else -tilt, 1), area=round(float(mask.sum()) / (s * s), 3),
                tip="pointed" if ratio < POINTED else ("rounded" if ratio > ROUNDED else "between"),
                base=[round(float(b[0]), 1), round(float(b[1]), 1)], end=[round(float(tip[0]), 1), round(float(tip[1]), 1)])


def measure(rgb, box, outline_of, parts_of, cache=None):
    """그림 한 장과 머리 상자 → (기록 dict(state, box, ears={왼쪽·오른쪽: 수치}), 확대 그림, 찾은 귀·머리통).
    outline_of: 확대 그림 → 캐릭터 윤곽(bool), parts_of: 확대 그림 → 부위 분할(dict, face·eyes 사용). 이 모듈은 모델을 직접 부르지 않는다.
    cache: 윤곽·얼굴·눈 마스크를 저장해 둘 npz 경로(선택)."""
    from PIL import Image
    from genai_lab.core.head_close_up import close_up
    rgb = np.asarray(rgb)
    wide = widen(box)
    head = np.asarray(close_up(rgb, wide).resize((SIZE, SIZE), Image.LANCZOS))
    if cache is not None and cache.is_file():
        data = {k: v.astype(bool) for k, v in np.load(cache).items()}
    else:
        parts = parts_of(head)
        empty = np.zeros(head.shape[:2], bool)
        data = dict(
            fg=np.asarray(outline_of(head), bool),
            face=np.asarray(parts.get("face", empty), bool),
            eyes=np.asarray(parts.get("eyes", empty), bool)
        )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **data)

    found = find_ears(data["fg"], data["face"], data["eyes"])
    rec = dict(state=found["state"], method=METHOD, box=wide, ears={})

    # 그림 밖(흰색으로 채운 자리)이나 그림 가장자리에 닿은 귀는 잘린 것
    H, W = rgb.shape[:2]
    scale = SIZE / (wide[2] - wide[0])
    inside = np.zeros((SIZE, SIZE), bool)
    x0, y0 = int(max(0, -wide[0]) * scale), int(max(0, -wide[1]) * scale)
    x1, y1 = int((min(wide[2], W) - wide[0]) * scale), int((min(wide[3], H) - wide[1]) * scale)
    inside[y0 + 3:y1 - 3, x0 + 3:x1 - 3] = True
    for side, mask in found["ears"].items():
        m = ear_metrics(mask, found["dome"], found["s"], found["cx"], found["centre"], found["eye_frame"])
        if m is not None:
            rec["ears"][side] = dict(m, cut=bool((mask & ~inside).any()))

    return rec, head, found


def shape_words(rec):
    """원본 귀 측정 → 생성 문장에 넣을 모양 낱말(없으면 빈 문자열). 12/02 사용자 '문장에 모양 넣기'.
    둥근 귀만 낱말을 만든다: 모델은 동물 귀를 기본으로 높고 뾰족하게 그리므로(결과 끝 폭 비율 0.21~0.40), 뾰족한 귀 캐릭터는 지금 문장으로도 유지되고
    (G43·K2·캣보이 12장), 낱말을 더하면 잘 되던 그림까지 바뀐다. 잘린 귀·한쪽만 잡힌 귀·선 귀 없음은 낱말 없음."""
    ears = [e for e in (rec.get("ears") or {}).values() if not e.get("cut")]
    if rec.get("state") != "measured" or len(ears) < 2:
        return ""

    tip, height = float(np.mean([e["tip_ratio"] for e in ears])), float(np.mean([e["height"] for e in ears]))
    if tip < ROUND_WORD:
        return ""

    return "small rounded" if height <= SMALL_WORD else "rounded"


def tight_head_box(found, wide, margin=0.08):
    """측정에서 찾은 머리통과 귀를 꼭 맞게 감싸는 정사각형 상자(측정에 쓴 그림 좌표). wide = measure 기록의 넓힌 상자.
    앱 머리 상자는 태그용으로 넉넉해서 그대로 자르면 머리가 그림의 3분의 1뿐이다(12/02 첫 참조 그림)."""
    mask = found["dome"].copy()
    for ear in found.get("ears", {}).values():
        mask |= ear

    ys, xs = np.nonzero(mask)
    scale = (wide[2] - wide[0]) / SIZE
    x0, x1 = wide[0] + xs.min() * scale, wide[0] + (xs.max() + 1) * scale
    y0, y1 = wide[1] + ys.min() * scale, wide[1] + (ys.max() + 1) * scale
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(cx + side / 2)), int(round(cy + side / 2))]


def head_reference(picture, box, size):
    """머리 확대 참조 그림(PIL): 상자(tight_head_box 결과)를 잘라 정사각형 size로. 그림 밖은 흰색. 12/02 시험용(앱 기본 아님)."""
    from PIL import Image
    from genai_lab.core.head_close_up import close_up
    return close_up(picture, box).resize((size, size), Image.LANCZOS)


def canvas_box_to_reference(box, content_box, reference_size):
    """캔버스(character.png) 좌표의 상자 → 원본 참조 그림(character-reference.png) 좌표. content_box = 캔버스 안에서 원본이 놓인 자리."""
    x0, y0, x1, y1 = content_box
    sx, sy = reference_size[0] / (x1 - x0), reference_size[1] / (y1 - y0)
    return [
        int(round((box[0] - x0) * sx)),
        int(round((box[1] - y0) * sy)),
        int(round((box[2] - x0) * sx)),
        int(round((box[3] - y0) * sy))
    ]


def average(rec, key):
    """잘리지 않은 귀들의 평균(없으면 None)."""
    vals = [e[key] for e in (rec.get("ears") or {}).values() if not e.get("cut")]
    return float(np.mean(vals)) if vals else None


def compare_ear(a, b):
    """같은 쪽 귀 하나의 원본(a)·결과(b) 비교 → dict(state=changed|kept, reason, height_ratio, aspect_change, tip_change)."""
    ratio = b["height"] / max(a["height"], 1e-6)
    tip = b["tip_ratio"] - a["tip_ratio"]
    numbers = dict(
        height_ratio=round(ratio, 2), aspect_change=round(b["aspect"] - a["aspect"], 2), tip_change=round(tip, 2)
    )
    if ratio >= TALLER and tip <= -TIP_CHANGE:
        return dict(state="changed", reason="taller_and_more_pointed", **numbers)
    if ratio <= 1 / TALLER and tip >= TIP_CHANGE:
        return dict(state="changed", reason="shorter_and_rounder", **numbers)
    if ratio >= MUCH_TALLER:
        return dict(state="changed", reason="much_taller", **numbers)
    if ratio <= 1 / MUCH_TALLER:
        return dict(state="changed", reason="much_shorter", **numbers)

    return dict(state="kept", reason="similar", **numbers)


def compare(original, result):
    """원본·결과 측정 기록 → dict(state=changed|kept|unmeasured, reason, sides={왼쪽·오른쪽: 귀별 비교}, 수치 평균, message).
    12/02 코덱스 지적으로 고침: 양쪽 귀의 평균끼리 비교하던 것을 **같은 쪽 귀끼리**(화면 왼쪽 ↔ 왼쪽) 비교로.
      평균은 한쪽이 길어지고 다른 쪽이 짧아지면 상쇄되고, 한쪽 귀가 잘려도 남은 귀 하나로 '유지'가 나왔음(G43 seed 45·47·49).
    - 어느 한쪽이라도 바뀜 → changed. 양쪽 다 비교해서 둘 다 비슷 → kept. 한쪽만 비교할 수 있고 그쪽이 비슷 → unmeasured(판정 불가 — 유지라고 하지 않음).
    - 붙는 자리(밑동이 눈을 잇는 선보다 얼마나 위·옆인지, 두 눈 사이 거리 단위): 양쪽 평균이 MOVED 이상 달라지면 changed(ears_moved).
      양쪽 평균을 쓰는 것은 고개가 옆으로 돌면 좌우가 반대로 움직이기 때문. 기준선은 넉넉함 — 유지로 본 12장에서도 그림체·고개 방향 차이로 0.31까지 달라져
      (원본은 머리가 큰 그림체) 작은 차이는 가를 수 없음. 크게 옮겨 붙은 경우만 잡는 안전망."""

    def out(state, reason, **extra):
        return dict(state=state, reason=reason, message=MESSAGE if state == "changed" else "", **extra)

    for rec in (original, result):
        if rec.get("state") not in ("measured", "no_upright_ears"):
            return out("unmeasured", rec.get("state") or "missing")

    whole = lambda rec: {side: e for side, e in (rec.get("ears") or {}).items() if not e.get("cut")}
    o_ears, r_ears = whole(original), whole(result)
    o_has, r_has = original["state"] == "measured", result["state"] == "measured"
    if o_has and not o_ears or r_has and not r_ears:
        return out("unmeasured", "ears_cut")                      # 귀가 있지만 모두 잘려 수치를 못 씀
    if not o_has and not r_has:
        return out("kept", "no_upright_ears_in_both")

    if o_has != r_has:
        # 한쪽 귀만 겨우 잡힌 것(머리 뭉치 등)을 '생김'으로 읽지 않게, 새로 생긴 쪽은 양쪽 귀가 다 있어야 함
        if len(r_ears if r_has else o_ears) < 2:
            return out("unmeasured", "one_ear_only")

        return out("changed", "upright_ears_appeared" if r_has else "upright_ears_gone")

    sides = {}
    for side in ("왼쪽", "오른쪽"):
        a, b = (original.get("ears") or {}).get(side), (result.get("ears") or {}).get(side)
        if a is None and b is None:
            continue

        if a is None or b is None:
            sides[side] = dict(state="unmeasured", reason="missing_in_original" if a is None else "missing_in_result")
        elif a.get("cut") or b.get("cut"):
            sides[side] = dict(state="unmeasured", reason="cut")
        else:
            sides[side] = compare_ear(a, b)

    compared = {side: v for side, v in sides.items() if v["state"] != "unmeasured"}
    numbers = {k: round(float(np.mean([v[k] for v in compared.values()])), 2) for k in ("height_ratio", "aspect_change", "tip_change")} if compared else {}
    changed = [v["reason"] for v in compared.values() if v["state"] == "changed"]
    if changed:
        return out("changed", changed[0], sides=sides, **numbers)
    if len(compared) < 2:
        return out("unmeasured", "one_side_unmeasured" if compared else "no_side_compared", sides=sides, **numbers)

    place = [(original["ears"][side], result["ears"][side]) for side in compared]
    if all("root_up" in a and "root_up" in b for a, b in place):
        up = float(np.mean([b["root_up"] - a["root_up"] for a, b in place]))
        outward = float(np.mean([b["root_out"] - a["root_out"] for a, b in place]))
        numbers.update(root_up_change=round(up, 2), root_out_change=round(outward, 2))
        if abs(up) >= MOVED or abs(outward) >= MOVED:
            return out("changed", "ears_moved", sides=sides, **numbers)

    return out("kept", "similar", sides=sides, **numbers)


def check_candidate(original, rgb, box, outline_of, parts_of, cache=None):
    """후보 한 장의 귀 모양을 재서 원본 기록과 비교 → dict(compare 결과 + result 측정 + seconds)."""
    started = time.time()
    result, _, _ = measure(rgb, box, outline_of, parts_of, cache)
    return dict(compare(original, result), method=METHOD, result=result, seconds=round(time.time() - started, 2))
