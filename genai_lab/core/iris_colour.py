"""원본 홍채 색을 재서 자동 눈 색 태그가 크게 어긋날 때만 측정 색 낱말로 바꾼다(3.2, D-261).

11/27 시험(outputs/feature-prompt-trial-20261127): S 원본 홍채는 연회색(C1~2)인데 자동 태그 'blue eyes'가 문장에 들어가
3.2 결과 3/3이 진한 파랑(C21~27)이었다. 'light grey eyes' + 'Match Image 1's irises: light grey.'로 바꾸자 3/3 회색(C3~4),
머리·뿔·귀·피부는 그대로. 태그와 측정이 같은 색 계열이면(레서판다 보라, P4) 문장을 바꾸지 않는다.
측정 방법은 scripts/style_checks/identity_detail_check.eye_colours와 같다(시험과 앱이 같은 기준).
"""
import math

import numpy as np

# 태그 눈 색 → Lab 색상각(도). 무채색 태그는 None.
TAG_HUES = {"red_eyes": 35, "orange_eyes": 60, "amber_eyes": 70, "brown_eyes": 60, "golden_eyes": 85, "yellow_eyes": 90,
            "green_eyes": 140, "aqua_eyes": 210, "light_blue_eyes": 255, "blue_eyes": 270, "purple_eyes": 310,
            "pink_eyes": 350, "grey_eyes": None, "black_eyes": None, "white_eyes": None}
ACHROMATIC = 6.0       # 홍채 채도가 이보다 낮으면 무채색 이름(회·흰·검)
# 유채색 태그를 무채색으로 바꾸는 건 두 눈 모두 이보다 낮을 때만. S 1.0·1.8 → 바꿈. M007(설치 확인)은 눈으로 푸른 회색인데
# 피부·눈꺼풀이 섞여 4.1·5.8(노란 쪽 색상)로 재져, 6 기준이면 'dark grey'로 잘못 바뀌었다(11/27 CPU 확인).
CLEAR_GREY = 3.0
CHROMATIC = 12.0       # 채도가 이보다 높아야 색상각을 믿는다. 6~12는 애매 → 태그 유지
HUE_APART = 60.0       # 태그와 측정 색상각이 이보다 멀면 다른 색
EYES_APART = 40.0      # 두 눈 측정 색상각이 이보다 다르면(유채색) 원본에서 확인한 한 색으로 보지 않는다
MIN_COMPONENT = 0.25   # 두 번째 눈 덩어리가 가장 큰 것의 이 비율 이상이어야 눈으로 본다


def lch(lab_value):
    L, a, b = (float(v) for v in lab_value)
    return [round(L, 1), round(math.hypot(a, b), 1), round(math.degrees(math.atan2(b, a)) % 360)]


def colour_name(lch_value):
    """측정한 색 → 문장용 영어 색 이름(identity_detail_check.colour_name과 같은 규칙)."""
    L, C, h = lch_value
    if C < ACHROMATIC:
        return "white" if L > 88 else "light grey" if L > 65 else "grey" if L > 48 else "dark grey" if L > 28 else "black"

    if 20 <= h < 75 and C < 30 and L < 60:
        hue = "brown"
    elif h < 20 or h >= 345:
        hue = "pink" if L > 60 else "red"
    elif h < 75:
        hue = "peach" if L > 65 else "orange"
    elif h < 105:
        hue = "yellow"
    elif h < 180:
        hue = "green"
    elif h < 240:
        hue = "teal"
    elif h < 290:
        hue = "blue"
    elif h < 330:
        hue = "lavender" if L > 60 else "purple"
    else:
        hue = "pink"

    light = "pale " if L > 78 else "light " if L > 62 and hue not in ("lavender", "peach") else "dark " if L < 30 else ""
    chroma = "greyish " if C < 12 else "soft " if C < 22 else "vivid " if C > 45 else ""
    return f"{chroma}{light}{hue}".strip()


def iris_of(lab, member):
    """눈 덩어리 하나 → 홍채 대표색(LCh) 또는 None. 윗 속눈썹 띠(열마다 위 0.3h)·흰자(밝고 무채)·검은 선(L≤25)을 뺀다."""
    import cv2
    ys, xs = np.nonzero(member)
    if len(xs) < 30:
        return None

    h = max(1, int(ys.max()) + 1 - int(ys.min()))
    band = np.zeros_like(member)
    for x in np.unique(xs):
        top = ys[xs == x].min()
        band[top:int(top + 0.3 * h), x] = True

    band &= member
    core = cv2.erode(member.astype(np.uint8), np.ones((max(3, int(0.15 * h)) | 1,) * 2, np.uint8)).astype(bool) & ~band
    px = lab[core]
    if len(px) == 0:
        return None

    chroma = np.hypot(px[:, 1], px[:, 2])
    keep = ~((px[:, 0] > 80) & (chroma < 12)) & (px[:, 0] > 25)
    return lch(np.median(px[keep], axis=0)) if keep.sum() >= 20 else None


def measure_iris(image, eyes_mask):
    """원본 RGB와 See-through 눈 마스크 → 두 눈 홍채 색. state: measured(두 눈 모두 재고 서로 같은 색) / unmeasured(이유)."""
    import cv2
    from genai_lab.core.character_features import to_lab
    if eyes_mask is None or not np.asarray(eyes_mask).any():
        return dict(state="unmeasured", reason="눈 영역 없음")

    lab = to_lab(image)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(eyes_mask).astype(np.uint8), connectivity=8
    )
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]
    if len(order) < 2 or stats[order[1], cv2.CC_STAT_AREA] < MIN_COMPONENT * stats[order[0], cv2.CC_STAT_AREA]:
        return dict(state="unmeasured", reason="두 눈이 다 보이지 않음")

    eyes = [iris_of(lab, labels == i) for i in sorted(order, key=lambda i: stats[i, cv2.CC_STAT_LEFT])]
    if any(e is None for e in eyes):
        return dict(state="unmeasured", reason="홍채 픽셀이 부족함(가렸거나 너무 작음)", eyes=eyes)
    if min(e[1] for e in eyes) >= CHROMATIC and hue_gap(eyes[0][2], eyes[1][2]) > EYES_APART:
        return dict(state="unmeasured", reason="두 눈 색이 다름", eyes=eyes)

    mean = lch(np.mean([lab_of(e) for e in eyes], axis=0))
    return dict(state="measured", eyes=eyes, mean=mean, name=colour_name(mean))


def lab_of(lch_value):
    L, C, h = lch_value
    return np.array([L, C * math.cos(math.radians(h)), C * math.sin(math.radians(h))], np.float32)


def hue_gap(a, b):
    d = abs(float(a) - float(b)) % 360
    return min(d, 360 - d)


def tag_disagrees(tags, measured):
    """자동 눈 색 태그가 원본 측정 홍채 색과 다른 계열인지. 확실할 때만 True(애매하면 태그 유지)."""
    if not tags or measured.get("state") != "measured":
        return False

    known = [t for t in tags if t in TAG_HUES]
    if not known or len(known) != len(tags):        # 이색 눈(heterochromia) 등 모르는 태그가 있으면 건드리지 않는다
        return False

    C, h = measured["mean"][1], measured["mean"][2]
    if C < ACHROMATIC:
        eyes = measured.get("eyes") or [measured["mean"]]
        return max(e[1] for e in eyes) < CLEAR_GREY and all(TAG_HUES[t] is not None for t in known)
    if C < CHROMATIC:
        return False

    return all(TAG_HUES[t] is None or hue_gap(TAG_HUES[t], h) > HUE_APART for t in known)


def iris_rewrite(tags, measured):
    """어긋나면 (눈 낱말, 홍채 문장), 아니면 None."""
    if not tag_disagrees(tags, measured):
        return None

    return f"{measured['name']} eyes", f"Match Image 1's irises: {measured['name']}."
