from genai_lab.core import outfit_remnant as om
from genai_lab.app.workers import style_redraw_worker as worker

ORIGINAL = {"long_sleeves": 0.45, "cropped_jacket": 0.41, "thighhighs": 0.65, "boots": 0.77, "blue_hair": 0.9}
BIKINI = {"bikini": 0.95, "swimsuit": 0.93, "cow_print": 0.9}                       # 소매·겉옷·다리·신발을 정하지 않는 옷 그림
SUIT = {"jacket": 0.8, "long_sleeves": 0.68, "socks": 0.67, "shoes": 0.9, "pants": 0.9}


def test_region_of_matches_whole_words_and_skips_not_worn_tags():
    assert om.region_of("detached_sleeves") == "sleeves" and om.region_of("long_sleeves") == "sleeves"
    assert om.region_of("black_footwear") == "footwear" and om.region_of("boots") == "footwear"
    assert om.region_of("open_jacket") == "outerwear" and om.region_of("red_hoodie") == "outerwear"
    assert om.region_of("thigh_strap") == "legwear" and om.region_of("leg_warmers") == "legwear"
    assert om.region_of("sleeveless") is None and om.region_of("hood_down") is None      # '입지 않음'을 뜻하는 태그
    assert om.region_of("bikini") is None and om.region_of("blue_hair") is None and om.region_of("childhood") is None


def test_flags_original_sleeves_and_boots_left_on_a_garment_that_does_not_cover_them():
    reference = om.reference_regions(ORIGINAL, BIKINI)
    verdict = om.check(reference, {"bikini": 0.9, "detached_sleeves": 0.76, "boots": 0.96, "barefoot": 0.1})
    assert verdict["state"] == "extra_clothing" and sorted(verdict["regions"]) == ["footwear", "sleeves"]
    assert verdict["regions"]["sleeves"]["in_original"] and verdict["regions"]["sleeves"]["original_tag"] == "long_sleeves"
    assert "소매(원래 옷)" in verdict["message"] and "신발(원래 옷)" in verdict["message"]
    clean = om.check(reference, {"bikini": 0.9, "barefoot": 0.88, "detached_sleeves": 0.3})
    assert clean == dict(state="clean", regions={}, message="")                          # 약한 점수는 표시하지 않음


def test_clothing_new_to_both_pictures_is_reported_as_new_not_as_original():
    reference = om.reference_regions({"blue_hair": 0.9}, BIKINI)
    verdict = om.check(reference, {"bikini": 0.9, "gloves": 0.7})
    assert verdict["regions"]["handwear"]["in_original"] is False and "(원래 옷)" not in verdict["message"]


def test_regions_the_garment_covers_are_never_flagged():
    # 옷 그림만 찍은 사진은 태그가 적게 나온다 — 낱개 태그가 달라도(구두 → 운동화, 긴 양말 → 무릎 양말) 같은 묶음이면 표시하지 않음
    reference = om.reference_regions({"red_hoodie": 0.97, "red_footwear": 0.92}, SUIT)
    result = {"black_footwear": 0.8, "sneakers": 0.6, "kneehighs": 0.6, "open_coat": 0.56, "long_sleeves": 0.7}
    assert om.check(reference, result)["state"] == "clean"


def test_runs_without_a_garment_picture_are_not_checked():
    assert om.check(None, {"boots": 0.9})["state"] == "not_checked" and om.check({}, {"boots": 0.9})["state"] == "not_checked"
    assert worker.outfit_extra({}, {"boots": 0.9})["state"] == "not_checked"
    contract = dict(outfit_regions=om.reference_regions(ORIGINAL, BIKINI))
    assert worker.outfit_extra(contract, {"boots": 0.9})["state"] == "extra_clothing"


def test_bare_sentence_names_only_regions_the_original_wore_and_the_garment_clearly_lacks():
    reference = om.reference_regions(ORIGINAL, BIKINI)
    assert om.uncovered_regions(reference) == ["sleeves", "outerwear", "legwear", "footwear"]
    assert om.bare_sentence(reference) == "Image 2 has no sleeves, jacket, socks or leg straps, shoes: take off image 1's and show bare arms, legs, feet."
    assert om.bare_sentence(om.reference_regions(ORIGINAL, SUIT)) == ""                      # 옷 그림이 다 덮으면 지시 없음
    assert om.bare_sentence(om.reference_regions({"blue_hair": 0.9}, BIKINI)) == ""          # 원본이 그 부위에 옷을 입지 않았으면 지시 없음
    weak = dict(
        BIKINI, shoes=0.3, long_sleeves=0.25
    )  # 옷 그림 태그가 약하게라도 잡히면 벗기라고 하지 않음
    assert om.uncovered_regions(om.reference_regions(ORIGINAL, weak)) == ["outerwear", "legwear"]
    wrist = om.reference_regions({"wristband": 0.6, "socks": 0.9}, {"jacket": 0.8, "socks": 0.6})
    assert om.bare_sentence(wrist) == "" and om.check(wrist, {"wristband": 0.7})["state"] == "extra_clothing"    # 손목 장식은 문장에 넣지 않고 검사만


def test_worker_appends_the_bare_sentence_to_the_garment_section_and_skips_child_characters():
    plan = dict(
        sections=dict(style="S.", garment="Image 2 clothes only: bikini.", framing="F."),
        prompt="S. Image 2 clothes only: bikini. F.",
        one_pose=True
    )
    bare = worker.bare_outfit_instruction(ORIGINAL, BIKINI, {})
    assert bare["regions"] == ["sleeves", "outerwear", "legwear", "footwear"]
    out = worker.with_bare_outfit(plan, bare)
    assert out["sections"]["garment"] == "Image 2 clothes only: bikini. " + bare["sentence"]
    assert out["prompt"] == " ".join(out["sections"].values()) and out["one_pose"] is True
    assert worker.with_bare_outfit(plan, None) is plan and worker.with_bare_outfit(plan, dict(sentence="")) is plan
    child = worker.bare_outfit_instruction(ORIGINAL, BIKINI, dict(age_group="child"))
    assert child == dict(
        sentence="", regions=[], skipped="child"
    )  # 아이로 표시된 캐릭터에는 벗기는 지시를 넣지 않음


SHIRT_ONLY = {"shirt": 0.9, "yellow_shirt": 0.7, "overalls": 0.8, "belt": 0.9}          # 옷만 찍은 사진: 반팔 셔츠인데 소매 태그가 전혀 없음
SPORTS = {"shorts": 0.9, "white_shorts": 0.8, "sleeves_past_wrists": 0.64, "long_sleeves": 0.5, "shirt": 0.6}
JEANS = {"jeans": 0.9, "pants": 0.9, "shirt": 0.8, "long_sleeves": 0.5}


def test_sleeves_are_left_to_the_garment_picture_when_tags_cannot_tell():
    # 12/02 다른 옷 미리 보기: 반팔 셔츠 옷 그림에 소매 태그가 없어 '소매가 없다, 맨팔로'라는 틀린 지시가 붙었음
    worn = {"long_sleeves": 0.5, "red_hoodie": 0.97, "red_footwear": 0.92}
    reference = om.reference_regions(worn, SHIRT_ONLY)
    assert om.sleeves_unspecified(reference) and om.uncovered_regions(reference) == ["outerwear", "footwear"]
    assert om.bare_sentence(reference) == "Image 2 has no jacket, shoes: take off image 1's and show bare feet."
    assert om.check(reference, {"short_sleeves": 0.8, "shirt": 0.9})["state"] == "clean"                 # 셔츠의 소매는 표시하지 않음
    extra = om.check(reference, {"detached_sleeves": 0.7, "shirt": 0.9})
    assert extra["state"] == "extra_clothing" and extra["regions"]["sleeves"]["tag"] == "detached_sleeves"   # 따로 떨어진 소매는 표시
    assert not om.sleeves_unspecified(
        om.reference_regions(worn, BIKINI)
    )  # 수영복은 소매 없는 옷이라는 근거가 있음


def test_bare_words_are_used_only_where_they_cannot_contradict_the_garment():
    athlete = {"socks": 0.91, "kneehighs": 0.5, "shoes": 0.91}
    assert om.bare_sentence(om.reference_regions(athlete, SPORTS)) == "Image 2 has no socks or leg straps, shoes: take off image 1's and show bare legs, feet."

    # 긴 바지 옷에는 '맨다리'라고 하지 않음(양말은 벗기되 다리는 바지가 덮음)
    assert om.bare_sentence(om.reference_regions(athlete, JEANS)) == "Image 2 has no socks or leg straps, shoes: take off image 1's and show bare feet."

    # 아래옷 종류를 알 수 없으면 '맨다리'라고 하지 않음
    assert om.bare_sentence(om.reference_regions(athlete, SHIRT_ONLY)) == "Image 2 has no socks or leg straps, shoes: take off image 1's and show bare feet."

    # 긴 소매 옷에 겉옷만 없을 때: 겉옷을 벗기되 '맨팔'이라고 하지 않음
    hooded = {"red_hoodie": 0.97, "long_sleeves": 0.5}
    assert om.bare_sentence(om.reference_regions(hooded, SPORTS)) == "Image 2 has no jacket: take off image 1's."
