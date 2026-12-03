import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_refcheck_trial as rc  # noqa: E402
from lash_eye_redraw_trial import PROMPT  # noqa: E402


def test_fixed_prompt_only_swaps_image_numbers():
    old = PROMPT.format(colour="very dark greyish blue")
    new = rc.fixed_prompt(old)
    assert new.startswith("Redraw image 2,") and "framing as image 2." in new
    assert "the character shown in image 1." in new and "the eyelashes in image 1," in new
    assert new.replace("image 2", "X").replace("image 1", "image 2").replace("X", "image 1") == old


def test_fixed_prompt_refuses_unexpected_sentence():
    with pytest.raises(ValueError):
        rc.fixed_prompt("Draw the eyes.")
