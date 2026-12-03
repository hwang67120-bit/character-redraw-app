import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))
import lash_cause_trial as t  # noqa: E402


def prepared():
    sections = dict(style="gnlbq4 style illustration. painterly with soft blended edges and no black outlines anywhere, large eyes.",
                    identity="Adult. Image 1: purple eyes; short blue hair. Keep face/colours, neck/shoulder width.",
                    body="No wings.")
    return dict(prompt=" ".join(sections.values()), prompt_sections=sections, style_lora_weight=1.0)


SENT = "Match Image 1's upper eyelashes: thin purple lash lines."


def test_sent_inserts_before_keep_and_nothing_else():
    p = t.variant(prepared(), SENT, "sent")
    assert p["prompt_sections"]["identity"] == f"Adult. Image 1: purple eyes; short blue hair. {SENT} Keep face/colours, neck/shoulder width."
    assert p["prompt_sections"]["style"] == prepared()["prompt_sections"]["style"]
    assert p["style_lora_weight"] == 1.0
    assert p["prompt"] == " ".join(p["prompt_sections"].values())


def test_nolora_only_changes_weight():
    a, b = t.variant(prepared(), SENT, "sent"), t.variant(prepared(), SENT, "sent_nolora")
    assert b["style_lora_weight"] == 0.0
    assert a["prompt"] == b["prompt"]


def test_noblack_removes_only_phrase():
    p = t.variant(prepared(), SENT, "sent_noblack")
    assert "black" not in p["prompt_sections"]["style"]
    assert p["prompt_sections"]["style"] == "gnlbq4 style illustration. painterly with soft blended edges, large eyes."
    assert p["style_lora_weight"] == 1.0


def test_refuses_when_sentence_already_present():
    p = prepared()
    p["prompt_sections"]["identity"] = p["prompt_sections"]["identity"].replace("Keep", SENT + " Keep")
    p["prompt"] = " ".join(p["prompt_sections"].values())
    with pytest.raises(SystemExit):
        t.variant(p, SENT, "sent")
