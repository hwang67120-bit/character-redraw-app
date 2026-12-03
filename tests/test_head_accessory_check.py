import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import head_accessory_check as ha  # noqa: E402


def _geo():
    region = np.zeros((400, 400), bool)
    region[50:300, 100:300] = True          # 머리·얼굴 영역
    return dict(s=100.0, box=[120, 60, 280, 260], cx=200.0, eye_top=150, chin=240, region=region)


def test_single_window_and_outside_region_do_not_count():
    g = _geo()
    rows = [(200, 160, 200, {}),                                 # 머리 전체 창
            (150, 120, 70, {"hairclip": 0.8}),                   # 영역 안 한 창뿐
            (380, 380, 70, {"hat": 0.9}), (370, 390, 70, {"hat": 0.9})]   # 영역 밖(배경) 두 창
    tags = ha.summarize(rows, g)
    assert tags["hairclip"]["score"] < ha.PRESENT and tags["hairclip"]["single_window"]
    assert "hat" not in tags


def test_cluster_counts_and_side_is_weighted_centre():
    g = _geo()
    rows = [(200, 160, 200, {}), (250, 120, 70, {"hairclip": 0.7}), (270, 130, 70, {"hairclip": 0.9})]
    tags = ha.summarize(rows, g)
    assert tags["hairclip"]["score"] == 0.9 and tags["hairclip"]["side"] == "오른쪽" and tags["hairclip"]["windows"] == 2


def test_compare_kept_lost_new_and_kind_change():
    o = dict(state="ok", tags={"hairclip": dict(score=0.8, side="오른쪽", level="관자놀이", windows=2),
                               "maid_headdress": dict(score=0.7, side="가운데", level="정수리", windows=2)})
    r = dict(state="ok", tags={"hairpin": dict(score=0.7, side="오른쪽", level="관자놀이", windows=2),
                               "glasses": dict(score=0.8, side="가운데", level="눈~귀", windows=2)})
    got = {t: v for _, t, v, _ in ha.compare(o, r)}
    assert got["hairclip"] == "종류 바뀜 가능"
    assert got["maid_headdress"] == "사라짐"
    assert got["glasses"] == "생김"


def test_misc_items_are_not_substitutes():
    o = dict(state="ok", tags={"bandaid_on_nose": dict(score=0.96, side="가운데", level="눈~귀", windows=2),
                               "headphones": dict(score=0.98, side="왼쪽", level="귀~턱", windows=2)})
    r = dict(state="ok", tags={"headphones": dict(score=0.99, side="왼쪽", level="귀~턱", windows=2)})
    got = {t: v for _, t, v, _ in ha.compare(o, r)}
    assert got["bandaid_on_nose"] == "사라짐" and got["headphones"] == "유지"


def test_weak_small_items_are_reference_only_and_new_uses_main_windows():
    o = dict(state="ok", tags={"star_hair_ornament": dict(score=0.41, side="오른쪽", level="관자놀이", windows=2, single_window=False),
                               "hair_bow": dict(score=0.49, side="가운데", level="정수리", windows=0, single_window=True)},
             tags_main={})
    r = dict(state="ok", tags={"star_hair_ornament": dict(score=0.79, side="오른쪽", level="관자놀이", windows=2),
                               "hair_bow": dict(score=0.62, side="오른쪽", level="턱 아래", windows=2)},
             tags_main={"earrings": dict(score=0.77, side="왼쪽", level="귀~턱", windows=2)})
    got = {t: v for _, t, v, _ in ha.compare(o, r)}
    assert got["star_hair_ornament"] == "참고(측정 약함)"
    assert "hair_bow" not in got                       # 한 창뿐인 원본 약한 태그·작은 창에서만 생긴 것은 안 보임
    assert got["earrings"] == "생김"
