import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_no_violet_word as nv  # noqa: E402

BASE = ("Draw the same close-up of both eyes as in Image 1. Keep the framing and lash shape. A single soft violet stroke forms the upper "
        "edge of each eye, directly touching the iris and the white of the eye. The short lash tips extend from this same stroke in the "
        "same violet. The skin immediately above the stroke keeps its natural skin tone.")


def test_strip_violet_removes_only_colour_words():
    out = nv.strip_violet(BASE)
    assert "violet" not in out.lower()
    assert out == BASE.replace("soft violet stroke", "soft stroke").replace(" in the same violet", "")

    # 나머지 문장은 그대로: 낱말 차이는 'violet' 둘과 'in the same' 셋뿐
    assert len(BASE.split()) - len(out.split()) == 5


def test_strip_violet_refuses_changed_sentence():
    with pytest.raises(ValueError):
        nv.strip_violet(BASE.replace("soft violet stroke", "soft purple stroke"))


def test_colour_classes():
    lab = np.array([[[60, 16, -26], [20, 2, -3], [20, 8, -22], [90, 3, 4]]], float)   # 보라·검정·남색·피부
    violet, black = nv.colour_classes(lab)
    assert violet[0].tolist() == [True, False, False, False]
    assert black[0].tolist() == [False, True, False, False]       # 남색(채도 23)은 검정 아님
