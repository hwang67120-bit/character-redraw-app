import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_eye_redraw_trial as er  # noqa: E402


def test_eye_square_covers_both_eyes_and_stays_inside():
    boxes = [[100, 200, 160, 240], [220, 200, 280, 240]]
    left, top, side = er.eye_square(boxes, (600, 500, 3))
    assert side == int(1.5 * 180) and left <= 100 and left + side >= 280 and top <= 200 and top + side >= 240
    left, top, side = er.eye_square([[0, 0, 40, 20], [400, 0, 480, 20]], (300, 500, 3))
    assert 0 <= left and left + side <= 500 and 0 <= top and top + side <= 300


def test_paste_changes_only_weighted_eye_area():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    boxes = [[120, 140, 170, 165], [220, 140, 270, 165]]
    left, top, side = er.eye_square(boxes, base.shape)
    weight = er.paste_weight(boxes, base.shape)
    detail = base[top:top + side, left:left + side].copy()
    detail[..., 0] = 255 - detail[..., 0]                     # 다시 그린 그림이 달라졌다고 치고
    out, info = er.paste_eyes(base, detail, left, top, side, weight)
    assert info["pasted"] and info["changed_outside_weight"] == 0
    assert np.any(out[150, 145] != base[150, 145])            # 눈 자리는 바뀜
    assert weight[50, 50] == 0 and np.array_equal(out[50, 50], base[50, 50])
