import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import accessory_colour_patches as ap  # noqa: E402


def _scene(clip=True, clip_ab=(45.0, 19.0)):
    lab = np.zeros((200, 200, 3), np.float32)
    lab[...] = (60.0, -10.0, -35.0)                 # 파란 머리
    if clip:
        lab[60:70, 120:135] = (35.0, *clip_ab)      # 빨간 핀

    region = np.zeros((200, 200), bool)
    region[20:180, 40:180] = True
    g = dict(s=100.0, cx=100.0, eye_y=100.0, chin=150.0)
    return lab, region, g


PATCH = dict(colour=[30.6, 45.0, 19.0], name="vivid orange", area=0.012, x=0.27, y=-0.35, low=False, distinct=True)


def test_targeted_finds_same_colour_blob_and_misses_when_gone():
    lab, region, g = _scene(clip=True)
    rows, _ = ap.compare([PATCH], [], lab, region, g, 60.0)
    assert rows[0][2] == "유지"
    lab, region, g = _scene(clip=False)
    rows, _ = ap.compare([PATCH], [], lab, region, g, 60.0)
    assert rows[0][2] == "사라짐"


def test_colour_change_and_achromatic_not_judged():
    lab, region, g = _scene(clip=True, clip_ab=(-20.0, 40.0))     # 같은 자리 초록 핀
    rp = [dict(colour=[35.0, -20.0, 40.0], name="green", area=0.015, x=0.27, y=-0.35, low=False)]
    rows, _ = ap.compare([PATCH], rp, lab, region, g, 60.0)
    assert rows[0][2] == "색 바뀜"
    white = dict(PATCH, colour=[95.0, 0.0, 1.0], name="white", distinct=False)
    rows, _ = ap.compare([white], [], lab, region, g, 60.0)
    assert rows[0][2] == "측정 불가"
