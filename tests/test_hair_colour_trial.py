"""머리색·귀·장식 바꿔 쓰기 시험 도구(11/27) — GPU 없이 낱말 규칙만."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import hair_colour_trial as h  # noqa: E402


def test_colour_names_follow_measured_lightness_saturation_and_hue():
    assert h.hue_name(212 / 360, 0.73, 0.54) == "light sky-blue"
    assert h.hue_name(241 / 360, 0.74, 0.45) == "light lavender-blue"
    assert h.hue_name(4 / 360, 0.70, 0.39) == "soft light salmon-pink"
    assert h.hue_name(21 / 360, 0.87, 0.26) == "warm cream-white"
    assert h.hue_name(0.6, 0.20, 0.05) == "black" and h.hue_name(0.6, 0.92, 0.05) == "white"


def test_tips_are_named_only_when_the_hue_really_changes():
    rgb = np.zeros((90, 10, 3), np.uint8)
    rgb[:60] = (149, 183, 223)          # 하늘색(위·가운데)
    rgb[60:] = (159, 158, 218)          # 라벤더(끝)
    phrase, _ = h.measured_colour(rgb, np.ones((90, 10), bool))
    assert phrase == "light sky-blue hair fading to light lavender-blue at the tips"
    rgb[60:] = (120, 150, 190)          # 같은 색조, 어두운 그림자뿐
    assert h.measured_colour(rgb, np.ones((90, 10), bool))[0].endswith("sky-blue hair")


def test_rewrite_keeps_length_and_style_words_and_adds_ornament_kind():
    assert h.rewritten_hair("short pink hair, spiked hair", "soft light salmon-pink hair", []) == \
        "short soft light salmon-pink hair, spiked hair"
    assert h.rewritten_hair("short blue hair", "light sky-blue hair", ["star_hair_ornament"]) == "short light sky-blue hair, star hair ornament"
    assert h.rewritten_hair("long black hair", None, []) == "long black hair"
    assert h.ornament_kinds({"star_hair_ornament": 0.24, "hair_ornament": 0.62, "x_hair_ornament": 0.1}) == [
        "star_hair_ornament"
    ]
