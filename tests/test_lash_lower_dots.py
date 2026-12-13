import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_lower_dots as ld  # noqa: E402
from genai_lab.core import lash_correction as lc  # noqa: E402


def test_dot_columns_centre_of_each_hanging_run():
    hang = np.array([0, 9, 9, 9, 9, 9, 0, 0, 2, 0, 8, 8, 8, 0])
    cols = ld.dot_columns(hang, min_hang=6, width=3)
    assert np.nonzero(cols)[0].tolist() == [2, 3, 4, 10, 11, 12]


def test_make_dots_shortens_strands_and_only_touches_strand_area():
    H, W = 60, 60
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:] = (232, 214, 206)                              # 피부
    rgb[30:33, 10:50] = (150, 110, 220)                   # 윤곽 바로 밑 보라 띠
    for x in (15, 30, 45):
        rgb[33:48, x:x + 2] = (150, 110, 220)             # 길게 늘어진 가닥

    lab = lc.to_lab(rgb)
    region = np.any(rgb != (232, 214, 206), axis=2)
    skin = lc.skin_colour(
        lab, dict(face=np.ones((H, W), bool), eyes=np.zeros((H, W), bool), hair=np.zeros((H, W), bool))
    )
    top = np.full(W, np.nan)
    top[10:50] = 30
    sk = ~region
    out, rec, keep, erase = ld.make_dots(rgb, lab, region, top, skin, sk, root_px=3)
    changed = np.any(out != rgb, axis=2)
    ring = __import__("cv2").dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    assert not (changed & ~ring).any()                    # 가닥 자리 + 2px 테두리 밖은 그대로
    assert rec["dots"] == 1 and rec["unfilled_px"] == 0   # 10차: 22px 간격 고른 점 — 40px 구간(눈머리 12% 비움)에는 하나
    assert keep.any() and not keep[36:].any()             # 점 = 윤곽 밑 4px까지만
    o = lc.to_lab(out)
    assert np.hypot(o[40, 15, 1] - skin[1], o[40, 15, 2] - skin[2]) < 6     # 긴 몸통은 피부로
    assert o[keep][:, 0].mean() < skin[0] - 25                             # 점은 피부보다 또렷하게 어두움
    assert (np.hypot(o[keep][:, 1], o[keep][:, 2]) < 12).all()             # 무채색 쪽(먹색)
