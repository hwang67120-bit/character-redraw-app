"""원본 땋은 머리 측정 → 짧은 땋은 머리 문장(D-262) — GPU 없이."""
from genai_lab.core.braid_shape import braid_sentence, locate
from genai_lab.core.style_redraw_inputs import trait_rows
from genai_lab.core.style_redraw_prompt import compact_flux_prompt

SHORT = ("A narrow braided section follows the temple on the viewer's right and is short: "
         "it ends at ear level, above the jawline, and does not hang down.")


def test_cluster_on_one_side_above_the_chin_is_a_short_braid():
    rows = [(150, 100, 0.7), (155, 120, 0.8), (40, 300, 0.6), (100, 100, 0.1)]       # 오른쪽 두 창 + 떨어진 한 창
    braid = locate(rows, s=50, centre_x=100, chin_y=180, shoulder_y=240)
    assert braid["state"] == "ok" and braid["present"] and braid["side"] == "right" and braid["end_level"] == "ear"
    assert braid_sentence(braid) == (SHORT, None)


def test_long_middle_or_lonely_braids_get_no_sentence():
    long_one = locate(
        [(150, 210, 0.7), (155, 230, 0.8), (160, 250, 0.7)], s=50, centre_x=100, chin_y=180, shoulder_y=240
    )
    assert long_one["end_level"] == "below_shoulder" and braid_sentence(long_one)[0] is None
    middle = locate([(100, 100, 0.7), (105, 120, 0.8)], s=50, centre_x=100, chin_y=180, shoulder_y=240)
    assert middle["state"] == "uncertain" and braid_sentence(middle)[0] is None
    lonely = locate([(150, 100, 0.9), (40, 300, 0.1)], s=50, centre_x=100, chin_y=180, shoulder_y=240)
    assert lonely["present"] is False and lonely["state"] == "uncertain" and braid_sentence(lonely)[0] is None
    assert braid_sentence(dict(state="skipped", reason="머리 확대 braid 0.02"))[0] is None


def test_sentence_goes_after_the_hair_words_like_the_trial():
    features = dict(items=dict(hair_length=dict(state="measured", value="short_hair"),
                               hair_color=dict(state="measured", tags=["blue_hair"])))
    braid = dict(state="ok", present=True, side="right", end_level="ear")
    rows = trait_rows(features, {}, None, braid=braid)
    identity = compact_flux_prompt(rows)["sections"]["identity"]
    assert identity == f"Adult. Image 1: short blue hair. {SHORT} Keep face/colours, neck/shoulder width, torso/limb thickness."
    hair = next(r for r in rows if r["name"] == "hair")
    assert hair["braid"]["side"] == "right" and hair["braid"]["sentence_reason"] is None
    plain = trait_rows(features, {}, None, braid=dict(state="skipped", reason="0.02"))
    assert "braided" not in compact_flux_prompt(plain)["prompt"]
