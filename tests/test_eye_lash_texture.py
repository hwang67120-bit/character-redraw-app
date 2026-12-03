import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_lash_texture as lt  # noqa: E402


def striped_clump():
    """피부 바탕 + 띠 안의 하늘색 뭉치(가닥마다 흰 줄·어두운 틈) + 뭉치 위 갈색 선(뭉치 아님)."""
    rgb = np.zeros((90, 200, 3), np.uint8)
    rgb[:] = (235, 200, 180)
    band = np.zeros((90, 200), bool)
    band[20:70, 20:180] = True
    rgb[35:60, 30:170] = (90, 150, 225)
    rgb[35:60, 40:170:12] = (235, 245, 255)        # 흰 광택 줄
    rgb[35:60, 46:170:12] = (40, 70, 140)          # 어두운 틈
    rgb[24:27, 30:170] = (120, 70, 50)             # 띠 안이지만 하늘색 아님
    return rgb, band


def test_flatten_smooths_inside_clump_and_touches_nothing_else():
    rgb, band = striped_clump()
    out, region = lt.flatten(rgb, band)
    assert region[40:55, 40:160].all() and not region[24:27].any()              # 뭉치만(갇힌 흰 줄 포함), 갈색 선은 아님
    assert lt.roughness(out, region) < 0.4 * lt.roughness(rgb, region)          # 잔결이 크게 줄어듦
    assert (out[~region] == rgb[~region]).all()                                 # 뭉치 밖은 한 픽셀도 안 바뀜
    px = out[47, 100].astype(int)
    assert px[2] > px[0] + 60                                                   # 여전히 하늘색


def test_flatten_leaves_image_alone_without_blue_lash():
    rgb = np.zeros((60, 80, 3), np.uint8)
    rgb[:] = (235, 200, 180)
    band = np.zeros((60, 80), bool)
    band[10:50, 10:70] = True
    out, region = lt.flatten(rgb, band)
    assert not region.any() and (out == rgb).all()


def jagged_clump():
    """피부 + 눈 뜬 영역(흰자) + 그 위 띠 안의 하늘색 뭉치: 윗변에 뾰족한 돌기, 뭉치와 눈 사이에 갇힌 어두운 구멍."""
    rgb = np.zeros((120, 240, 3), np.uint8)
    rgb[:] = (235, 200, 180)
    opening = np.zeros((120, 240), bool)
    opening[70:100, 40:200] = True
    rgb[opening] = (240, 240, 245)
    band = np.zeros((120, 240), bool)
    band[30:70, 30:210] = True
    rgb[50:70, 40:200] = (90, 150, 225)            # 뭉치 몸통(눈 바로 위)
    for x in range(50, 190, 20):
        rgb[36:50, x:x + 3] = (90, 150, 225)       # 가는 돌기

    rgb[62:70, 100:110] = (25, 22, 35)             # 뭉치와 눈 사이 갇힌 어두운 구멍
    return rgb, band, opening


def test_tidy_outline_shaves_spikes_fills_enclosed_hole_and_keeps_eye():
    rgb, band, opening = jagged_clump()
    out, old, new, touch = lt.tidy_outline(rgb, band, opening)
    assert lt.outline_length(new) < 0.8 * lt.outline_length(old)                # 윤곽이 짧아짐(돌기 깎임)
    assert not new[36:44, 50:190].any()                                         # 돌기 끝은 뭉치가 아님
    px = out[40, 51].astype(int)
    assert px[0] > px[2]                                                        # 돌기 자리는 피부색으로
    assert new[62:70, 100:110].all()                                            # 갇힌 구멍은 뭉치로
    hole = out[66, 105].astype(int)
    assert hole[2] > hole[0] + 60                                               # 구멍 자리는 하늘색
    assert (out[opening] == rgb[opening]).all()                                 # 눈 뜬 영역은 한 픽셀도 안 바뀜
    changed = np.any(out != rgb, axis=2)
    assert not (changed & ~touch).any()                                         # 허용한 자리 밖은 그대로
