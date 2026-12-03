"""머리 확대 태그 시험 도구(11/27) — GPU 없이 낱말 규칙만."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import head_tag_trial as h  # noqa: E402


def test_only_tags_that_the_head_close_up_finds_are_added_and_no_length_colour_expression_or_clothes():
    full = {"short_hair": 0.8, "blue_hair": 0.8, "braid": 0.02, "star_hair_ornament": 0.24, "fang": 0.01, "smile": 0.9}
    head = {"long_hair": 0.7, "pink_hair": 0.6, "braid": 0.64, "crescent_hair_ornament": 0.64, "star_hair_ornament": 0.05,
            "fang": 0.69, "skin_fang": 0.6, "closed_mouth": 0.8, "tank_top": 0.7, "scar": 0.4}
    words, marks = h.gained_words(full, head, "short blue hair")
    assert words == ["braid", "crescent_hair_ornament", "star_hair_ornament"] and marks == ["fang"]
    assert h.rewritten("short blue hair", words, marks) == "short blue hair, braid, crescent hair ornament, star hair ornament; fang"


def test_words_already_in_the_hair_text_are_not_repeated():
    words, marks = h.gained_words({}, {"spiked_hair": 0.9, "undercut": 0.76}, "short pink hair, spiked hair")
    assert words == ["undercut"] and marks == []
    assert h.rewritten("long black hair", [], []) == "long black hair"


def test_side_is_written_only_when_one_half_clearly_has_it():
    sides = h.decide_sides({"braid": 0.0, "fang": 0.14, "undercut": 0.61}, {"braid": 0.70, "fang": 0.01, "undercut": 0.82},
                           ["braid", "fang", "undercut"])
    assert sides == {"braid": "right"}
    assert h.rewritten("short blue hair", ["braid"], ["fang"], sides) == "short blue hair, braid on the viewer's right; fang"
