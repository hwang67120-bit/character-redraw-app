import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_redraw_prompt_trial as ep  # noqa: E402


def eye(tilt, ratio, wing, lower):
    return dict(state="측정", 눈꼬리_기울기_끝높이차=tilt, 높이_너비=ratio, 눈꼬리_날개=wing, 아랫선_밝기=lower)


def test_shape_tags_follow_measured_base_eyes():
    pos, neg = ep.shape_tags({"왼쪽": eye(0.0, 0.7, 0.42, 60), "오른쪽": eye(-0.05, 0.62, 0.43, 40)})
    assert pos == ["long eyelashes", "lower eyelashes"]
    assert {"tsurime", "tareme", "half-closed eyes"} <= set(neg)
    pos, neg = ep.shape_tags({"왼쪽": eye(0.15, 0.4, 0.0, 90)})
    assert pos == ["tsurime"] and "tareme" in neg and "half-closed eyes" not in neg


def test_failure_kinds_and_score():
    report = {"눈": {"왼쪽": {"판정": "미달: 너비 +4%, 눈꼬리 날개 0.42→0.18"},
                    "오른쪽": {"판정": "미달: 뜬 높이 -13%, 눈꼬리 윗선 올라감 23%, 윗선 휨 -48%"}},
              "오른쪽_왼쪽_비율": {"높이": {"판정": "미달"}, "너비": {"판정": "유지"}},
              "눈두덩이_번짐": {"왼쪽": {"판정": "미달"}, "오른쪽": {"판정": "유지"}},
              "새로_생긴_흠": {"판정": "미달: 덩어리"}, "발색": {"결과_자체분할": {"왼쪽": ["일부 유지"], "오른쪽": ["유지"]}}}
    assert ep.failure_kinds(report) == sorted(["눈꼬리 날개", "뜬 높이 -", "눈꼬리 윗선 올라감", "윗선 휨", "눈두덩이 번짐", "새 흠"])
    assert ep.score(report) == 2 + 3 + 1 + 1 + 1 + 1
    assert ep.score({"눈": {"왼쪽": {"판정": "유지"}}, "종합_판정": "통과"}) == 0


def test_build_dedups_and_keeps_negative_out_of_prompt():
    plan = dict(character_tags=["blue hair", "purple eyes"], shape_pos=["long eyelashes"], shape_neg=["tareme"])
    pos, neg = ep.build(["long eyelashes", "open eyes"], ["half-closed eyes", "open eyes"], plan)
    assert pos.count("long eyelashes") == 1 and "open eyes" in pos and "sky blue eyelashes" in pos
    assert "open eyes" not in neg and "tareme" in neg and "loli" in neg
