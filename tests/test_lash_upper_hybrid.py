import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_upper_hybrid as hy  # noqa: E402


def test_build_masks_takes_erased_tips_and_floating_dark_piece_only():
    H, W = 60, 60
    band = np.zeros((H, W), bool)
    band[30:40, 5:55] = True                       # 띠
    tips = np.zeros((H, W), bool)
    tips[18:28, 20:24] = True                      # 지운 끝 자리
    hair = np.zeros((H, W), bool)
    hair[10:16, 25:32] = True                      # 머리카락으로 잡힌 자리
    dark = np.zeros((H, W), bool)
    dark[12:15, 26:29] = True                      # 그 안의 짙은 조각(떠 있는 꼭지) — 띠와 떨어짐
    dark[27:30, 40:44] = True                      # 띠에 붙은 짙은 윗선 — 넣으면 안 됨
    eyes = np.zeros((H, W), bool)
    eyes[30:55, 5:55] = True
    mask, prot = hy.build_masks(tips, band, hair, eyes, grow=3, dark=dark)
    assert mask[22, 21] and not (mask & band).any() and not (mask & prot).any()
    assert mask[13, 27]                            # 떠 있는 짙은 조각은 머리카락이어도 넣음
    assert not mask[10, 31]                        # 그 밖 머리카락은 안 넣음
    assert not mask[28, 42]                        # 띠에 붙은 짙은 윗선은 안 넣음
    assert prot[35, 30] and prot[50, 30]
