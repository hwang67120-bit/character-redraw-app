"""옷 그림에 없는 옷이 결과에 그려졌는지(원래 옷 잔존) — 태그 점수로 하는 계산 층. 12/02 사용자 '원래 옷 잔존부터'.

배경(docs/HANDOFF.md 12/02 3.3.0 현황): 새 옷을 입힐 때 원래 옷이 남는지를 재는 검사가 없었다(기록의 contamination_suspected는 글자·서명 섞임).
  맨눈 확인 21장 — 레서판다 + 소 무늬 수영복 6/9에 원래 겉옷 소매·부츠·다리 끈이 남음, 전신을 덮는 옷 세 조합은 0/9.
  새 옷이 원래 옷보다 덮는 부위가 적으면, 옷 그림이 정하지 않은 부위(팔·다리·발)를 모델이 원래 옷으로 채운다.
방법: 낱개 태그가 아니라 **부위 묶음**(소매·겉옷·다리·신발·손)으로 비교한다. 옷 그림만 찍은 사진은 입은 그림보다 태그가 적게 나와,
  낱개 태그로 비교하면 옷 그림에 있는 흰 셔츠·운동화까지 '새로 생긴 옷'으로 잡힌다(1차 탐색).
  묶음마다 가장 강한 태그 점수를 보고, **옷 그림에는 그 묶음이 없는데(< ABSENT) 결과에는 있으면(≥ PRESENT)** 표시한다.
  원본에 그 묶음이 있었으면 '원래 옷이 남은 것', 없었으면 '새로 생긴 옷'으로 나눠 적는다.
확인(저장된 태그 점수, 21장): 레서판다 9장 중 눈으로 본 6장을 표시(소매 3, 겉옷 1, 신발 4, 다리 1 — 겹침), 다른 조합 12장은 표시 0.
한계: 옷 그림이 덮는 묶음 안에 남은 원래 옷은 못 잡는다(열린 겉옷 안의 원래 운동용 상의 — P4 2/3). 태그가 약하게 나오는 작은 장식(손목 장식)도 놓친다.
  '옷이 피부와 하나로 그려지는 것'은 이 검사의 대상이 아니다. 화면은 표시만 하고 후보를 숨기거나 막지 않는다.
"""

PRESENT = 0.5            # 결과에서 이만큼 확실하면 그 묶음의 옷이 있다고 봄
ABSENT = 0.35            # 옷 그림에서 이 미만이면 그 묶음을 옷 그림이 정하지 않은 것으로 봄
IN_ORIGINAL = 0.35       # 원본에서 이만큼이면 원래 그 묶음의 옷을 입고 있던 것으로 봄
REGIONS = {
    "sleeves": ("sleeves", "sleeve", "arm_warmers"),
    "outerwear": ("jacket", "coat", "hoodie", "cardigan", "cape", "cloak", "blazer", "hood"),
    "legwear": ("socks", "kneehighs", "thighhighs", "pantyhose", "leggings", "leg_warmers", "stockings", "leg_belt", "thigh_strap", "garter",
                "garter_straps", "legwear"),
    "footwear": ("boots", "shoes", "sneakers", "sandals", "loafers", "footwear", "high_heels", "slippers", "mary_janes"),
    "handwear": ("gloves", "wristband", "wrist_cuffs", "bracelet", "mittens"),
}
REGION_KO = dict(sleeves="소매", outerwear="겉옷", legwear="다리(양말·끈)", footwear="신발", handwear="손(장갑·손목)")
NOT_WORN = {
    "sleeveless", "no_shoes", "no_socks", "shoes_removed", "single_shoe", "hood_down", "socks_removed", "boots_removed"
}  # 묶음 낱말이 들어 있지만 '입지 않음'을 뜻하는 태그
MESSAGE = "옷 그림에 없는 옷이 그려졌을 수 있습니다"
# 생성 문장(12/02 사용자 '맨살로 비움'): 옷 그림이 정하지 않은 부위는 원래 옷을 벗기고 맨살로.
CLEARLY_ABSENT = 0.2     # 옷 그림에서 이 미만이어야 '정하지 않은 부위'로 보고 문장을 넣음 — 검사(0.35)보다 엄격하게:
#                          옷 그림만 찍은 사진은 태그가 약하게 나와(K1 운동화 0.40), 실제로는 있는 신발·소매를 벗기라고 잘못 지시하면 옷 자체가 망가짐
REMOVE_WORDS = dict(
    sleeves="sleeves",
    outerwear="jacket",
    legwear="socks or leg straps",
    footwear="shoes",
    handwear="gloves or wristbands"
)
# 2차(12/02 다른 옷 미리 보기): 옷만 찍은 사진은 소매 태그가 아예 안 잡히기도 함(반팔 셔츠 + 멜빵 반바지 → 소매 묶음 없음) → '소매가 없다, 맨팔로'라는 틀린 지시.
#   소매는 옷 그림이 **소매 없는 옷이라는 근거**(수영복·민소매 등)가 있을 때만 '없다'고 본다. 근거가 없으면 소매는 옷 그림에 맡긴다.
#   맨살 낱말도 따로 따짐: 팔 = 소매를 벗기고 겉옷도 없을 때만(긴 소매 옷에 '겉옷이 없으니 맨팔'은 모순), 다리 = 옷 그림이 짧은 아래옷일 때만(긴 바지 옷에 '맨다리'는 모순), 발 = 신발이 없으면 항상.
SLEEVELESS = ("bikini", "swimsuit", "sleeveless", "sleeveless_shirt", "sleeveless_dress", "bare_shoulders", "tank_top", "camisole", "strapless", "tube_top",
              "halterneck", "bra", "sports_bra", "bandeau", "leotard")
SHORT_LOWER = (
    "shorts",
    "short_shorts",
    "skirt",
    "miniskirt",
    "bikini",
    "swimsuit",
    "leotard",
    "bike_shorts",
    "overall_shorts",
    "denim_shorts",
    "bloomers",
    "buruma"
)
LONG_LOWER = ("pants", "jeans", "trousers", "long_skirt", "long_dress", "hakama", "sweatpants", "track_pants")
HINT = 0.35              # 위 근거 태그가 이만큼이면 근거가 있다고 봄
ALWAYS_EXTRA = ("detached_sleeves", "arm_warmers")       # 셔츠의 소매가 아닌 것 — 소매 없는 옷이라는 근거가 없어도, 옷 그림에 없으면 표시
ORDER = (
    "sleeves", "outerwear", "legwear", "footwear"
)  # 문장에 넣는 묶음. 손(장갑·손목 장식)은 작아서 검사에서만 봄 — 문장에 넣으면 잘 나오던 그림이 바뀜(P4)


def region_of(tag):
    """태그가 속한 부위 묶음 이름(없으면 None). 낱말 단위로 맞춘다 — 'black_footwear'·'detached_sleeves'·'open_jacket'."""
    if tag in NOT_WORN:
        return None

    for name, words in REGIONS.items():
        for word in words:
            if tag == word or tag.endswith("_" + word) or tag.startswith(word + "_") or ("_" + word + "_") in tag:
                return name

    return None


def strongest(scores):
    """부위 묶음마다 가장 강한 태그 → {묶음: dict(tag, score)}."""
    out = {}
    for tag, value in (scores or {}).items():
        name = region_of(tag)
        if name and float(value) > out.get(name, dict(score=0.0))["score"]:
            out[name] = dict(tag=tag, score=round(float(value), 3))

    return out


def reference_regions(original_scores, garment_scores):
    """생성 전에 한 번: 원본과 옷 그림의 부위 묶음 + 옷 그림의 근거(소매 없는 옷·짧은 아래옷·긴 아래옷) → 후보 검사와 문장이 쓸 기준(품질 계약에 저장)."""
    top = lambda tags: round(max([float((garment_scores or {}).get(t, 0.0)) for t in tags]), 3)
    return dict(original=strongest(original_scores), garment=strongest(garment_scores),
                garment_hints=dict(sleeveless=top(SLEEVELESS), short_lower=top(SHORT_LOWER), long_lower=top(LONG_LOWER),
                                   detached=top(ALWAYS_EXTRA)))


def sleeves_unspecified(reference):
    """옷 그림에 소매 태그도 없고 소매 없는 옷이라는 근거도 없음 — 소매가 있는지 없는지 태그로는 알 수 없는 경우."""
    hints = reference.get("garment_hints") or {}
    return (
        (reference.get("garment") or {}).get("sleeves", {}).get("score", 0.0) < ABSENT
        and hints.get("sleeveless", 1.0) < HINT
    )


def check(reference, result_scores):
    """후보 한 장: 옷 그림이 정하지 않은 묶음의 옷이 결과에 있는지.
    → dict(state=extra_clothing|clean|not_checked, regions={묶음: dict(tag, score, in_original, original_tag)}, message)."""
    if not reference or "garment" not in reference:
        return dict(state="not_checked", regions={}, message="")

    garment, original = reference.get("garment") or {}, reference.get("original") or {}
    found = {}
    for name, row in strongest(result_scores).items():
        if row["score"] < PRESENT or (garment.get(name) or {}).get("score", 0.0) >= ABSENT:
            continue

        if name == "sleeves" and sleeves_unspecified(reference):
            # 소매를 알 수 없는 옷 그림: 셔츠의 소매일 수 있으니 표시하지 않음. 따로 떨어진 소매·팔 토시만 본다
            extra = max(((float(result_scores.get(t, 0.0)), t) for t in ALWAYS_EXTRA), default=(0.0, ""))
            if extra[0] < PRESENT or (reference.get("garment_hints") or {}).get("detached", 0.0) >= ABSENT:
                continue

            row = dict(tag=extra[1], score=round(extra[0], 3))

        before = original.get(name) or {}
        found[name] = dict(row, in_original=before.get("score", 0.0) >= IN_ORIGINAL, original_tag=before.get("tag"))

    if not found:
        return dict(state="clean", regions={}, message="")

    names = ", ".join(REGION_KO[name] + ("(원래 옷)" if row["in_original"] else "") for name, row in sorted(found.items()))
    return dict(state="extra_clothing", regions=found, message=f"{MESSAGE}: {names}")


def uncovered_regions(reference):
    """원본은 입고 있었는데(≥ IN_ORIGINAL) 옷 그림은 분명히 정하지 않은(< CLEARLY_ABSENT) 부위 묶음 — 원래 옷이 남을 수 있는 자리."""
    if not reference:
        return []

    garment, original = reference.get("garment") or {}, reference.get("original") or {}
    found = [name for name in ORDER if (original.get(name) or {}).get("score", 0.0) >= IN_ORIGINAL
             and (garment.get(name) or {}).get("score", 0.0) < CLEARLY_ABSENT]
    if "sleeves" in found and sleeves_unspecified(reference):
        found.remove("sleeves")                                   # 소매 없는 옷이라는 근거가 없으면 소매는 옷 그림에 맡김

    return found


def bare_parts(reference, regions):
    """맨살로 그리라고 말해도 되는 부위(모순이 없을 때만)."""
    hints = reference.get("garment_hints") or {}
    garment = reference.get("garment") or {}
    parts = []
    if "sleeves" in regions and garment.get("outerwear", {}).get("score", 0.0) < CLEARLY_ABSENT:
        parts.append("arms")
    if "legwear" in regions and hints.get("short_lower", 0.0) >= HINT and hints.get("long_lower", 0.0) < HINT:
        parts.append("legs")
    if "footwear" in regions:
        parts.append("feet")

    return parts


def bare_sentence(reference):
    """옷 문장 뒤에 붙일 지시(없으면 빈 문자열): 옷 그림에 없는 부위의 원래 옷은 벗기고 맨살로.
    원본이 그 부위에 옷을 입고 있을 때만 넣는다 — 남을 것이 없는 부위까지 지시하면 문장만 길어지고, 옷 그림 태그가 빠졌을 때 해가 커진다."""
    regions = uncovered_regions(reference)
    if not regions:
        return ""

    remove = ", ".join(REMOVE_WORDS[name] for name in regions)
    bare = ", ".join(bare_parts(reference, regions))
    return f"Image 2 has no {remove}: take off image 1's" + (f" and show bare {bare}." if bare else ".")
