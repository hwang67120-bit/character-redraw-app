"""머리 모양 측정 문장 시험(11/28) — GPU 없이 문장 규칙만."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import hair_shape_trial as t  # noqa: E402


def test_braid_sentence_uses_measured_side_and_end_only():
    sentence, skipped = t.braid_sentence(dict(state="ok", present=True, side="오른쪽", end_level="귀 옆"))
    assert sentence == "A narrow braided section follows the temple on the viewer's right and ends beside the ear." and skipped is None
    assert t.braid_sentence(dict(state="ok", present=False))[0] is None
    assert t.braid_sentence(dict(state="uncertain", reason="창 하나뿐"))[0] is None
    assert t.braid_sentence(dict(state="ok", present=True, side="가운데", end_level="귀 옆"))[0] is None


def test_undercut_needs_the_close_up_tag_and_adds_colour_only_when_sides_are_darker():
    base = "Undercut: the hair at the sides above the ears is cut very short under the longer top hair"
    assert t.undercut_sentence({"undercut": 0.3}, None)[0] is None
    assert t.undercut_sentence({"undercut": 0.76}, dict(state="ok", top=[68.6, 20.1, 27], side=[68.2, 18.0, 34]))[0] == base + "."
    sentence, _ = t.undercut_sentence({"undercut": 0.76}, dict(state="ok", top=[68, 20, 27], side=[20, 3, 40]))
    assert sentence == base + ", and the short sides are black."


def test_side_hair_colours_split_at_the_eye_line():
    lab = np.zeros((100, 60, 3), np.float32)
    lab[:40] = (70, 15, 10)
    lab[40:] = (20, 1, 1)
    hair = np.zeros((100, 60), bool)
    hair[:40, :] = True
    hair[40:80, :10] = True
    eyes = np.zeros((100, 60), bool)
    eyes[40:45, 20:40] = True
    row = t.side_hair_colours(lab, hair, eyes, chin_y=80)
    assert row["state"] == "ok" and row["top"][0] == 70 and row["side"][0] == 20


def test_change_puts_the_sentence_before_the_keep_sentence():
    sections = dict(style="s.", identity="Adult. Image 1: fair skin; short blue hair. Keep face/colours, torso/limb thickness.",
                    scene="standing.")
    prepared = dict(prompt=" ".join(sections.values()), prompt_sections=sections, prompt_delivery={})
    after = t.change(prepared, "A narrow braid.")
    assert after["prompt_sections"]["identity"] == ("Adult. Image 1: fair skin; short blue hair. A narrow braid. "
                                                     "Keep face/colours, torso/limb thickness.")
    assert after["prompt"] == " ".join(after["prompt_sections"].values())


def test_short_braid_wording_only_when_the_end_is_above_the_chin():
    measured = dict(state="ok", present=True, side="오른쪽", end_level="귀 옆")
    sentence, _ = t.braid_sentence(measured, short=True)
    assert sentence == ("A narrow braided section follows the temple on the viewer's right and is short: "
                        "it ends at ear level, above the jawline, and does not hang down.")
    assert t.braid_sentence(dict(measured, end_level="어깨 아래"), short=True)[0] is None
