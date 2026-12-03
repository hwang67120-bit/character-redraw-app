import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_upper_fix as uf  # noqa: E402


def test_row_fill_keeps_horizontal_colour_bands_and_skips_bad_pixels():
    rgb = np.zeros((20, 40, 3), np.uint8)
    rgb[:10] = (240, 240, 245)                    # 위 밝은 하이라이트 띠
    rgb[10:] = (230, 200, 180)                    # 아래 피부 띠
    rgb[2:18, 18:22] = (20, 20, 30)               # 세로로 솟은 검은 끝(두 띠를 가로지름)
    hole = np.zeros((20, 40), bool)
    hole[2:18, 18:22] = True
    bad = hole.copy()
    bad[5, 10:18] = True                          # 줄 5의 왼쪽 이웃은 쓰지 않음(머리카락 등)
    out = uf.row_fill(rgb, hole, bad)
    assert np.allclose(out[4, 20], (240, 240, 245), atol=2)       # 하이라이트 줄은 하이라이트 색으로
    assert np.allclose(out[14, 20], (230, 200, 180), atol=2)      # 피부 줄은 피부 색으로
    assert np.array_equal(out[~hole], rgb[~hole].astype(np.float32))
    assert out[2:18, 18:22, 0].min() > 200                        # 검은 끝은 사라짐
