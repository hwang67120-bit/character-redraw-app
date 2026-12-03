import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_eye_regen_blur as rb  # noqa: E402


def test_boundary_blur_only_inside_line_where_violet_meets_dark():
    rgb = np.full((40, 40, 3), 230, np.uint8)            # 피부
    line = np.zeros((40, 40), bool)
    line[10:20, 5:35] = True                              # 윗선
    violet = np.zeros_like(line)
    violet[10:15, 5:35] = True                            # 위 절반 보라
    dark = np.zeros_like(line)
    dark[15:20, 5:35] = True                              # 아래 절반 짙은 뿌리
    rgb[violet] = (150, 110, 220)
    rgb[dark] = (20, 20, 40)
    out, zone = rb.boundary_blur(rgb, line, violet, dark, sigma=1.2, meet=2)
    changed = np.any(out != rgb, axis=2)
    assert changed.any() and not (changed & ~line).any()             # 피부·홍채 쪽 안 바뀜
    assert not changed[10].any() and not changed[19].any()           # 선 바깥 테두리(가닥 끝·눈 윤곽) 그대로
    assert not changed[:, 5].any() and not changed[:, 34].any()
    assert changed[14, 20] and changed[15, 20]                       # 두 색이 만나는 곳
    assert not changed[11, 20]                                       # 경계에서 먼 보라는 그대로

    # 섞인 색은 보라와 짙음 사이(피부색 230이 안 섞임)
    assert 20 < out[14, 20, 0] < 150 and 40 < out[15, 20, 2] < 220


def test_lower_mask_takes_hanging_strands_and_keeps_contour_above():
    H, W = 120, 120
    violet = np.zeros((H, W), bool)
    upper = np.zeros((H, W), bool)
    upper[10:25, 10:110] = True
    box = [10, 10, 110, 90]                               # 눈 너비 100, 가운데 y 50
    violet[80:83, 20:70] = True                           # 가장자리 바로 아래 보라 띠
    for x in (25, 40, 55):
        violet[83:95, x:x + 2] = True                     # 아래로 늘어진 가닥

    violet[66:69, 60:63] = True                           # 홍채 가장자리 조각(안 늘어짐) — 가닥과 떨어짐
    mask, strands, coltop, xr, kept = rb.lower_mask(violet, upper, box, grow=2)
    assert strands[90, 25] and strands[81, 30]
    assert not strands[67, 61] and not mask[67, 61]
    assert not mask[:80, 20:70].any()                     # 가닥 맨 위보다 위(눈 윤곽)는 안 넣음
    assert mask[96, 26] and not (mask & upper).any()
    assert xr == (10, 88) and not kept.any()


def test_lower_mask_keeps_bright_skin_between_strands_out():
    H, W = 120, 120
    violet = np.zeros((H, W), bool)
    upper = np.zeros((H, W), bool)
    violet[80:83, 20:70] = True
    for x in (25, 40, 55):
        violet[83:95, x:x + 2] = True

    skin = ~violet                                        # 가닥 아닌 곳은 모두 밝은 피부
    skin[85:90, 42:44] = False                            # 가닥(x 40~41) 바로 옆 어두운 얼룩(피부 아님)
    mask, strands, coltop, xr, kept = rb.lower_mask(violet, upper, [10, 10, 110, 90], grow=2, skin=skin)
    assert (mask & strands).sum() == strands.sum()        # 가닥은 전부 마스크
    assert not (mask & skin).any()                        # 밝은 피부는 빨강에 안 들어감
    assert kept[90, 28] and not mask[90, 28]              # 가닥 옆 피부 → 보존
    assert mask[86, 43]                                   # 피부 아닌 자리는 넓힘에 들어감
