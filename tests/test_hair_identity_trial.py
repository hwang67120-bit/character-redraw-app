"""머리색·머리 결 측정 문장 시험(11/28) — GPU 없이 문장 규칙만."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import hair_identity_trial as t  # noqa: E402


def band(name, rel):
    return dict(state="ok", colour_name=name, rel_l=rel)


def test_colour_sentence_names_three_bands_and_marks_the_darkest_and_lightest():
    bands = dict(bands=[band("blue", -40), band("soft pale blue", -12), band("lavender", -25)])
    sentence, skipped = t.colour_sentence(bands)
    assert sentence == ("Match Image 1's hair colours from crown to tips: deep blue at the crown, soft pale blue in the middle, "
                        "lavender toward the tips.") and skipped is None
    same = dict(bands=[band("light grey", -2), band("light grey", -4), band("light grey", -8)])
    assert t.colour_sentence(same)[0] == "Match Image 1's hair colour: light grey from crown to tips."
    assert t.colour_sentence(dict(bands=[band("blue", -40), dict(state="not_measurable")]))[0] is None


def test_texture_sentence_only_from_strong_tags():
    sentence, _ = t.texture_sentence(dict(scores=dict(curly_hair=0.87, afro=0.16)))
    assert sentence == "Match Image 1's hair texture: clearly curly hair with defined curls, not loose waves."
    assert t.texture_sentence(dict(scores=dict(messy_hair=0.4)))[0] is None


def test_base_word_is_the_widest_band_and_only_the_colour_word_changes():
    bands = dict(bands=[dict(state="ok", colour_name="blue", pixels=2980), dict(state="ok", colour_name="soft pale blue", pixels=5376),
                        dict(state="ok", colour_name="lavender", pixels=2023)])
    assert t.base_word(bands) == "soft pale blue"
    prepared = dict(traits=[dict(name="hair", text="short blue hair, crescent hair ornament; fang")])
    assert t.base_phrase(prepared, "soft pale blue") == ("short blue hair", "short soft pale blue hair")
    assert t.base_phrase(dict(traits=[dict(name="hair", text="blue hair")]), "blue") is None


def _strand(name_mid, bright_level, tip, tip_hue, start_level, crown=-71.0, state="lower_bound"):
    return {"state": "ok", "정수리": {"색": "soft dark purple", "L_rel": crown},
            "가장밝은점": {"색": name_mid, "L_rel": -8.0, "level": bright_level, "위치": "중간"},
            "끝": {"색": tip}, "전환2_가장밝은점_끝": {"state": "ok", "색상각": tip_hue},
            "끝색구간": {"state": state, "시작_level": start_level}}


def test_path_sentence_uses_measured_names_and_levels():
    paths = {"앞머리": _strand("soft pale blue", "관자놀이", "soft light blue", 18.0, "관자놀이", state="ok"),
             "왼쪽": _strand("soft pale blue", "관자놀이", "lavender", 44.0, "눈~귀"),
             "오른쪽": _strand("soft pale blue", "관자놀이", "purple", 51.0, "귀~턱")}
    text, why = t.path_sentence(paths)
    assert why is None
    assert "crown are soft dark purple, much darker than the rest" in text
    assert "by temple level the hair becomes soft pale blue" in text
    assert "bangs stay soft light blue" in text
    assert "lavender on the viewer's left from eye level and purple on the viewer's right from ear level" in text


def test_path_sentence_skips_without_side_tip_shift():
    paths = {"왼쪽": _strand("soft pale blue", "관자놀이", "blue", 3.0, "귀~턱")}
    assert t.path_sentence(paths) == (None, "옆머리 끝색 이동이 없음")
