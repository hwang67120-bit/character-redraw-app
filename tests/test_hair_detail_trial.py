"""머리 상세 문장 시험 도구(11/26) — GPU 없이 문장 규칙만."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import hair_detail_trial as h  # noqa: E402


def test_hair_sentence_keeps_weak_style_tags_and_ornaments_but_not_actions():
    scores = {"short_hair": 0.79, "blue_hair": 0.77, "multicolored_hair": 0.36, "hair_ornament": 0.62, "star_hair_ornament": 0.24,
              "hand_in_own_hair": 0.6, "hair_between_eyes": 0.34, "pubic_hair": 0.9, "hairclip": 0.4}
    sentence, styles, ornaments = h.hair_sentence(scores)
    assert styles == ["short_hair", "blue_hair", "multicolored_hair"] and ornaments == ["hair_ornament", "hairclip"]
    assert sentence.startswith(
        "Hair detail: short hair, blue hair, multicolored hair; ornaments: hair ornament, hairclip. "
    )
    assert sentence.endswith(h.KEEP_STYLE) and "hand in own hair" not in sentence and "pubic" not in sentence


def test_no_hair_tags_still_asks_to_keep_the_exact_hairstyle():
    assert h.hair_sentence({"1girl": 0.9})[0] == h.KEEP_STYLE
