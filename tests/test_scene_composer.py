"""장면 자동 조합(D-153, 2판 D-155): 매번 다른 장면, 기존 요청 검사 통과, 배경 있음, 전신, 얼굴이 보이는 자세만,
비율을 망가뜨리는 카메라·번지는 안개 없음, 조명 설계·색 구성(배경과 조명에만)·표정 포함."""
import pytest

from genai_lab.core.free_generation import check_request, free_conditions, mentions_background, request_conflicts
from genai_lab.core.scene_composer import (
    ACTIONS, CAMERA, EXPRESSIONS, LIGHTING, TIME, VERSION, WEATHER, compose_scene, complete_user_scene,
)


def test_same_seed_same_scene_and_many_different_scenes():
    assert compose_scene(7) == compose_scene(7)
    texts = {compose_scene(seed)["text"] for seed in range(300)}
    assert len(texts) >= 280 and compose_scene(1)["version"] == VERSION == 10   # 7판: 빛·색 고정(D-250), 8판: 미소 표정만(D-251), 9판: 무작위 동작 5개


def test_v8_only_smiling_expressions_so_the_mouth_is_drawn():
    """D-251: 무표정은 새 그림체에서 입이 흐린 점으로만 남았다(S70~S73) → 미소 계열만 남긴다."""
    from genai_lab.core.scene_composer import NEUTRAL_EXPRESSIONS_REMOVED
    assert len(EXPRESSIONS) == 6 and all("smile" in e or "grin" in e for e in EXPRESSIONS)
    assert not set(NEUTRAL_EXPRESSIONS_REMOVED) & set(EXPRESSIONS)
    texts = " ".join(compose_scene(s)["text"] for s in range(500))
    for word in ("calm, cool", "relaxed expression", "curious look", "dreamy look"):
        assert word not in texts, word


def test_v3_drops_what_the_user_marked_as_failing():
    """D-232: 앉기·무릎 꿇기·웅크리기, 강한 역광·렌즈 번짐·강한 측광, 진한 색 조합, 교실을 뺐다(사용자 60장 판정)."""
    from genai_lab.core.scene_composer import INDOOR, PALETTES
    texts = " ".join(compose_scene(s)["text"] for s in range(2000))
    for word in (
        "sitting", "kneeling", "crouching", "lens glow", "strong side light", "crimson", "deep blue", "classroom"
    ):
        assert word not in texts, word

    assert not any("sitting" in a or "kneeling" in a or "crouching" in a for a in ACTIONS)
    assert PALETTES == ("muted",) and not any("classroom" in p for p in INDOOR)


@pytest.mark.parametrize("seed", range(0, 400, 3))
def test_every_scene_passes_the_existing_rules(seed):
    scene = compose_scene(seed)
    text = scene["text"]
    assert check_request(text)["ok"], check_request(text)
    assert mentions_background(text)                      # 흰 배경 문장이 붙지 않는다
    assert request_conflicts(text) == {}                  # 눈 감기·뒷모습·손 숨기기·꼬리 가림 없음 → 동일성 확인 가능
    assert "head to feet" in text and "natural body proportions" in text
    assert "Lighting: hard direct light with crisp cast shadows." in text and "muted, desaturated colours" in text
    assert "atmospheric haze" not in text and "no blur or haze" in text                   # 7판(D-250): 안개 없이 선명한 배경
    assert scene["parts"]["expression"] in text
    conditions = free_conditions("", "female", (), text, 42)["conditions"]
    background = next(c for c in conditions if c["key"] == "background")
    assert "white" not in background["text"].lower()
    assert any(c["key"] == "scene_colors" for c in conditions)          # 캐릭터 고유 색 유지 문장이 함께 붙는다


def test_no_face_hiding_actions_no_distorting_camera_no_glowing_mist():
    for action in ACTIONS:
        assert not any(
            word in action
            for word in ("from behind", "back to", "facing away", "covering", "closed", "pocket", "behind the back")
        )

    assert not any(word in " ".join(CAMERA) for word in ("high", "wide"))
    assert not any("mist" in w or "fog" in w for w in WEATHER)
    assert not any("wink" in e for e in EXPRESSIONS)
    assert not any("from behind" in light for lights in LIGHTING.values() for light in lights)


def test_time_and_lighting_match_the_period():
    for seed in range(200):
        parts = compose_scene(seed)["parts"]
        key = ("indoor" if parts["indoor"] else "outdoor", parts["period"])
        assert parts["time"] in TIME[key] and parts["lighting"] in LIGHTING[key]


def test_user_scene_gets_a_setting_only_when_it_has_none():
    with_place = complete_user_scene("비 오는 밤거리에서 우산을 들고 서 있는", 3)
    assert with_place["text"] == "비 오는 밤거리에서 우산을 들고 서 있는" and with_place["source"] == "user"
    bare = complete_user_scene("jumping happily", 3)
    assert bare["text"].startswith("jumping happily. Setting: ") and mentions_background(bare["text"]) and "lighting: " in bare["text"]
    with pytest.raises(ValueError):
        complete_user_scene("  ", 3)


def test_v9_random_actions_are_the_five_judged_ones_without_held_objects():
    """인체 단계 종료(2026-11-10): 무작위는 1·5·6·10·13번만(손에 물건을 든 우산·책·찻잔·쇼핑백은 사용자 결정으로 뺌). 17개 문장은 그대로 남는다(직접 요청·기록 재현용)."""
    from genai_lab.core.scene_composer import RANDOM_ACTION_NUMBERS, RANDOM_ACTIONS
    assert len(ACTIONS) == 17 and RANDOM_ACTION_NUMBERS == (1, 5, 13)
    assert RANDOM_ACTIONS == tuple(ACTIONS[n - 1] for n in RANDOM_ACTION_NUMBERS)
    seen = {compose_scene(seed)["parts"]["action"] for seed in range(600)}
    assert seen == set(RANDOM_ACTIONS)
    for removed in (
        "umbrella",
        "holding",
        "carrying",
        "holding a book",
        "cup of tea",
        "over the shoulder",
        "tiptoes",
        "peace sign",
        "spinning",
        "small wave",
        "shopping bag",
        "hanging branch",
        "hands clasped",
        "walking with a light step"
    ):
        assert not any(removed in action for action in seen), removed


def test_direct_request_warning_tells_but_never_blocks():
    from genai_lab.core.scene_composer import JUDGED_WARNING, UNJUDGED_WARNING, direct_request_warning
    assert direct_request_warning("glancing over the shoulder on a bridge") == JUDGED_WARNING
    assert direct_request_warning("다리 위에서 뒤를 돌아보는") == JUDGED_WARNING
    assert direct_request_warning("공원을 걷는") == JUDGED_WARNING and direct_request_warning("standing on tiptoes") == JUDGED_WARNING
    assert direct_request_warning("giving a peace sign") == UNJUDGED_WARNING and direct_request_warning("쇼핑백을 든") == UNJUDGED_WARNING
    assert direct_request_warning("") == "" and direct_request_warning(None) == ""
    assert direct_request_warning("비 오는 밤거리에서 우산을 들고 서 있는") == ""
    from genai_lab.core.scene_composer import CAUTION_WARNING
    for number in (1, 5, 6, 7, 10):                                               # 남긴 보통 동작과 우산(인체 6/6)은 알림이 없다
        assert direct_request_warning(ACTIONS[number - 1]) == "", number

    for number in (
        8, 9, 13
    ):  # 손이 자주 어긋난 동작(책·찻잔은 무작위에서 뺌, 가리키기는 남김)은 주의 알림
        assert direct_request_warning(ACTIONS[number - 1]) == CAUTION_WARNING, number

    for number in (2, 3, 4, 11, 12, 14, 15, 16, 17):                              # 뺀 동작의 원래 문장은 모두 알림에 걸린다
        assert direct_request_warning(ACTIONS[number - 1]) in (JUDGED_WARNING, UNJUDGED_WARNING), number

    assert direct_request_warning("책을 안고 있는") == CAUTION_WARNING and direct_request_warning("앞을 가리키는") == CAUTION_WARNING
    assert check_request("glancing over the shoulder on a bridge")["ok"]          # 알림은 요청 검사와 별개다


def test_composed_scene_caution_only_for_the_weak_kept_action():
    from genai_lab.core.scene_composer import CAUTION_WARNING, composed_scene_caution
    by_action = {}
    for seed in range(600):
        scene = compose_scene(seed)
        by_action.setdefault(scene["parts"]["action"], scene)

    assert composed_scene_caution(by_action[ACTIONS[12]]) == CAUTION_WARNING
    assert ACTIONS[7] not in by_action and ACTIONS[8] not in by_action                # 책·찻잔은 자동 장면에 나오지 않는다
    for number in (1, 5):
        assert composed_scene_caution(by_action[ACTIONS[number - 1]]) == "", number

    assert ACTIONS[6] not in by_action                                                # 우산도 자동 장면에 나오지 않는다
    typed = dict(by_action[ACTIONS[12]], source="user")
    assert composed_scene_caution(typed) == "" and composed_scene_caution(None) == ""
