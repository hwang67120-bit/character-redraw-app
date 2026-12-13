"""속눈썹 색 2단계 검사(11/30 사용자: '처음에는 원본 색 RGB 추출, 그다음 생성된 그림의 색을 원본에서 추출한 색과 비교, 같으면 통과 아니면 재생성').

1단계 original_lash_colour: 원본 그림의 윗 속눈썹 색을 눈마다 잰다 — 앱 속눈썹 보정과 같은 측정(lash_correction.eye_profiles:
  눈 조각 윗면을 따라가는 곡선 21점의 색, 선 위가 아닌 점 제외) → 곡선 색의 중앙값. Lab으로 비교하고 RGB(#hex)도 함께 남긴다.
2단계 compare_lash_colour: 생성본을 같은 방법으로 재서 눈마다
  거리 = hypot(색조 a·b 차, 밝기 차) — 밝기는 피부 밝기 비로 결과 조명에 맞춘 뒤 비교(장면 조명이 바뀌어도 같은 색을 같다고 보게).
  유지 ≤ KEEP / 일부 유지 ≤ PART / 불일치. 원본·결과 둘 다 거의 검정(L < NEAR_BLACK)이면 유지.
결정 decide:
  pass        = 잴 수 있는 눈이 모두 '유지'(또는 PASS_PARTIAL이면 '일부 유지'까지)
  regenerate  = 잴 수 있는 눈 중 하나라도 기준 밖
  unmeasurable= 원본이나 결과에서 잴 수 있는 눈이 하나도 없음 — 재생성 근거로 쓰지 않음(측정 못 하는 그림 때문에 끝없이 다시 그리지 않게)
색 공간: RGB 거리는 사람이 보는 차이와 어긋나서(같은 RGB 거리라도 어두운 색끼리는 차이가 커 보임) 비교는 Lab, 기록은 RGB도.
앱 연결(재생성 횟수·seed·마지막에 못 맞추면 '확인 필요' 표시)은 이 모듈 판정을 사용자가 확인한 뒤 따로 — 지금은 판정만.
"""
import numpy as np

KEEP, PART = 12.0, 20.0        # scripts/style_checks/lash_colour.py(11/29 15명 판정)와 같은 기준
NEAR_BLACK = 25.0
PASS_PARTIAL = False
SIDES = ("왼쪽", "오른쪽")


def _rgb_hex(lab):
    from genai_lab.core.lash_correction import from_lab
    px = from_lab(np.array([[lab]], float))[0, 0]
    return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in px))


def original_lash_colour(rgb, parts):
    """1단계: 눈마다 윗 속눈썹 대표색. → dict(skin_lab, eyes={눈: dict(state, lab, rgb, points) 또는 dict(state=이유)})."""
    from genai_lab.core.lash_correction import eye_profiles
    _, skin, prof = eye_profiles(rgb, parts)
    eyes = {}
    for side in SIDES:
        p = prof.get(side) or {}
        if p.get("state") != "measured":
            eyes[side] = dict(state=p.get("state", "eye_not_found"))
            continue

        c = np.median(p["colours"], axis=0)
        eyes[side] = dict(
            state="measured", lab=[round(float(v), 1) for v in c], rgb=_rgb_hex(c), points=int(len(p["colours"]))
        )

    return dict(skin_lab=None if skin is None else [round(float(v), 1) for v in skin], eyes=eyes)


def colour_distance(o_lab, r_lab, o_skin, r_skin):
    """(거리, 색조 차, 피부 비로 맞춘 밝기 차)."""
    tone = float(np.hypot(r_lab[1] - o_lab[1], r_lab[2] - o_lab[2]))
    scale = (r_skin[0] / o_skin[0]) if o_skin and r_skin and o_skin[0] > 0 else 1.0
    dl = float(r_lab[0] - o_lab[0] * scale)
    return float(np.hypot(tone, dl)), tone, dl


def compare_lash_colour(original, result):
    """2단계: 원본 1단계 기록과 결과 1단계 기록 → 눈마다 판정."""
    rows = {}
    for side in SIDES:
        o, r = original["eyes"].get(side) or {}, result["eyes"].get(side) or {}
        if o.get("state") != "measured" or r.get("state") != "measured":
            rows[side] = dict(verdict="확인 불가", original=o.get("state"), result=r.get("state"))
            continue

        d, tone, dl = colour_distance(o["lab"], r["lab"], original["skin_lab"], result["skin_lab"])
        verdict = "유지" if d <= KEEP else "일부 유지" if d <= PART else "불일치"
        if o["lab"][0] < NEAR_BLACK and r["lab"][0] < NEAR_BLACK:
            verdict = "유지"

        rows[side] = dict(verdict=verdict, distance=round(d, 1), tone=round(tone, 1), lightness=round(dl, 1),
                          original=dict(lab=o["lab"], rgb=o["rgb"]), result=dict(lab=r["lab"], rgb=r["rgb"]))

    return rows


def decide(rows, pass_partial=PASS_PARTIAL):
    ok = {"유지", "일부 유지"} if pass_partial else {"유지"}
    measured = {s: v for s, v in rows.items() if v["verdict"] != "확인 불가"}
    if not measured:
        return "unmeasurable"

    return "pass" if all(v["verdict"] in ok for v in measured.values()) else "regenerate"


# 색 이름은 사람이 쓰는 색상환(HSV 색상각) 기준. 11/30 1차는 Lab 색상각으로 나눠 파랑(#0000ff, Lab 306°)·남색까지 'violet'으로 불렀고,
# G43 파란 속눈썹(#4b4f9c)을 'dark violet'으로 문장에 넣어 모델이 보라를 그렸음(사용자 '이 캐릭터는 보라색이 없는데 왜 보라가 나왔나').
HUES = ((15, "red"), (40, "orange-brown"), (65, "yellow"), (90, "yellow-green"), (160, "green"), (200, "teal"), (240, "blue"),
        (262, "indigo blue"), (290, "violet"), (320, "purple"), (345, "magenta"), (360, "red"))


def colour_words(lab):
    """Lab → 영어 색 이름(재생성 문장용, 모델은 숫자보다 색 이름을 따름). 예: #4b4f9c → 'dark muted blue', #514a7a → 'dark muted indigo blue'."""
    import colorsys
    from genai_lab.core.lash_correction import from_lab
    L, a, b = (float(v) for v in lab)
    chroma = float(np.hypot(a, b))
    if chroma < 6:
        return "black" if L < 25 else "dark grey" if L < 45 else "grey" if L < 70 else "light grey"

    rgb = from_lab(np.array([[[L, a, b]]], float))[0, 0] / 255.0
    hue = colorsys.rgb_to_hsv(*(float(v) for v in rgb))[0] * 360
    name = next(n for limit, n in HUES if hue < limit)
    light = "very dark" if L < 25 else "dark" if L < 40 else "medium" if L < 60 else "light"
    sat = "greyish" if chroma < 15 else "muted" if chroma < 30 else ""
    return " ".join(w for w in (light, sat, name) if w)


def lash_colour_gate(original_rgb, original_parts, result_rgb, result_parts, original=None):
    """원본(이미 잰 1단계 기록을 넘기면 다시 재지 않음)·결과 → dict(decision, eyes, original, result)."""
    original = original or original_lash_colour(original_rgb, original_parts)
    result = original_lash_colour(result_rgb, result_parts)
    rows = compare_lash_colour(original, result)
    return dict(decision=decide(rows), eyes=rows, original=original, result=result,
                settings=dict(keep=KEEP, part=PART, near_black=NEAR_BLACK, pass_partial=PASS_PARTIAL))
