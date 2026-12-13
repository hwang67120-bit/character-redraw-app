from genai_lab.core import lash_colour_gate as g


def rec(skin, **eyes):
    return dict(
        skin_lab=skin,
        eyes={
            k: (dict(state="measured", lab=v, rgb="#000000") if isinstance(v, list) else dict(state=v))
            for k, v in eyes.items()
        }
    )


VIOLET = [40.0, 16.0, -26.0]
BLACK = [8.0, 2.0, -3.0]
SKIN = [90.0, 6.0, 8.0]


def test_violet_original_black_result_regenerates():
    rows = g.compare_lash_colour(rec(SKIN, 왼쪽=VIOLET, 오른쪽=VIOLET), rec(SKIN, 왼쪽=BLACK, 오른쪽=BLACK))
    assert rows["왼쪽"]["verdict"] == "불일치" and g.decide(rows) == "regenerate"


def test_same_colour_under_darker_scene_light_passes():
    darker = [70.0, 6.0, 8.0]                         # 장면이 어두워 피부 밝기가 70/90
    res = [VIOLET[0] * 70 / 90, VIOLET[1] + 2, VIOLET[2] - 2]
    rows = g.compare_lash_colour(rec(SKIN, 왼쪽=VIOLET, 오른쪽=VIOLET), rec(darker, 왼쪽=res, 오른쪽=res))
    assert rows["왼쪽"]["verdict"] == "유지" and abs(rows["왼쪽"]["lightness"]) < 0.1
    assert g.decide(rows) == "pass"


def test_black_original_and_black_result_pass():
    rows = g.compare_lash_colour(rec(SKIN, 왼쪽=[12.0, 1.0, 1.0], 오른쪽=[14.0, 0.0, 2.0]), rec(SKIN, 왼쪽=BLACK, 오른쪽=BLACK))
    assert g.decide(rows) == "pass"


def test_unmeasurable_never_asks_to_regenerate():
    rows = g.compare_lash_colour(rec(SKIN, 왼쪽="eye_too_small", 오른쪽="eye_too_small"), rec(SKIN, 왼쪽=BLACK, 오른쪽=BLACK))
    assert g.decide(rows) == "unmeasurable"
    rows = g.compare_lash_colour(rec(SKIN, 왼쪽="eye_too_small", 오른쪽=VIOLET), rec(SKIN, 왼쪽=BLACK, 오른쪽=BLACK))
    assert rows["왼쪽"]["verdict"] == "확인 불가" and g.decide(rows) == "regenerate"   # 잴 수 있는 눈 기준


def test_partial_counts_only_when_allowed():
    near = [VIOLET[0] + 10, VIOLET[1] + 8, VIOLET[2]]   # 거리 ≈ 12.8 → 일부 유지
    rows = g.compare_lash_colour(rec(SKIN, 왼쪽=VIOLET), rec(SKIN, 왼쪽=near))
    assert rows["왼쪽"]["verdict"] == "일부 유지"
    assert g.decide(rows) == "regenerate" and g.decide(rows, pass_partial=True) == "pass"


def test_colour_words():
    # 11/30 2차: 사람 색상환(HSV) 기준 — 1차(Lab 색상각)는 파랑·남색을 'violet'으로 불러 G43 파란 속눈썹을 보라로 그리게 했음
    from genai_lab.core import lash_correction as lc
    import numpy as np

    def lab(rgb):
        return lc.to_lab(np.array([[rgb]], np.uint8))[0, 0]

    assert g.colour_words(lab((0, 0, 255))) == "dark blue"
    assert g.colour_words(lab((0x4b, 0x4f, 0x9c))) == "dark blue"
    assert g.colour_words(lab((143, 0, 255))) == "medium violet"
    assert g.colour_words(lab((128, 0, 128))) == "dark purple"
    assert g.colour_words([1.0, 0.0, 0.0]) == "black"
    assert g.colour_words([27.5, 3.0, 2.0]) == "dark grey"
