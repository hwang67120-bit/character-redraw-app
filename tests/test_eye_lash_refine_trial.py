import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_lash_refine_trial as rf  # noqa: E402


def test_refine_mask_grows_the_painted_area_but_never_into_the_open_eye():
    touch = np.zeros((120, 200), bool)
    touch[40:52, 40:160] = True                      # 칠한 속눈썹 자리
    opening = np.zeros((120, 200), bool)
    opening[52:90, 50:150] = True                    # 바로 아래 눈 뜬 영역
    mask = rf.refine_mask(touch, opening)
    assert mask[touch].all() and mask[37, 100] and not mask[33, 100]      # 위로는 EDGE px만 넓어짐
    assert not (mask & opening).any()                                     # 눈 뜬 영역은 절대 포함하지 않음


def test_paste_back_changes_only_inside_the_mask_outside_the_eye():
    init = np.full((60, 80, 3), 100, np.uint8)
    drawn = np.full((60, 80, 3), 200, np.uint8)
    mask = np.zeros((60, 80), bool)
    mask[20:40, 20:60] = True
    opening = np.zeros((60, 80), bool)
    opening[30:40, 30:50] = True
    out = rf.paste_back(init, drawn, mask, opening)
    assert (out[~mask] == 100).all() and (out[opening] == 100).all()      # 자리 밖·눈 뜬 영역은 출발 그림 그대로
    assert out[24, 40, 0] > 180                                           # 자리 안쪽은 다시 그린 그림
