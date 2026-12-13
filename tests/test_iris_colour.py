"""원본 홍채 측정으로 자동 눈 색 태그 바꾸기(D-261) — GPU 없이."""
import numpy as np

from genai_lab.core.iris_colour import colour_name, iris_rewrite, measure_iris, tag_disagrees
from genai_lab.core.style_redraw_inputs import trait_rows
from genai_lab.core.style_redraw_prompt import compact_flux_prompt

S = dict(state="measured", eyes=[[66.5, 1.8, 56], [69.0, 1.0, 0]], mean=[67.8, 1.3, 37], name="light grey")
PANDA = dict(state="measured", eyes=[[67.8, 23.0, 304], [65.7, 24.1, 304]], mean=[66.8, 23.5, 304], name="lavender")


def features(eye_tags):
    return dict(items=dict(eye_color=dict(state="measured", tags=eye_tags)))


def test_grey_iris_replaces_a_chromatic_tag_and_adds_the_sentence():
    rows = {r["name"]: r for r in trait_rows(features(["blue_eyes"]), {}, None, iris=S)}
    assert rows["eyes"]["text"] == "light grey eyes" and rows["eyes"]["replaced_tags"] == ["blue_eyes"]
    identity = compact_flux_prompt(list(rows.values()))["sections"]["identity"]
    assert identity == ("Adult. Image 1: light grey eyes. Match Image 1's irises: light grey. "
                        "Keep face/colours, neck/shoulder width, torso/limb thickness.")
    assert identity.endswith(
        ". Match Image 1's irises: light grey. Keep face/colours, neck/shoulder width, torso/limb thickness."
    )


def test_same_colour_family_or_unclear_measurement_keeps_the_tag():
    assert iris_rewrite(["purple_eyes"], PANDA) is None
    assert iris_rewrite(["blue_eyes"], dict(state="measured", mean=[50, 9, 30], name="greyish brown")) is None   # 채도 애매
    assert iris_rewrite([], S) is None                                    # 태그 없음(P4)
    assert iris_rewrite(["blue_eyes"], dict(state="unmeasured")) is None
    assert iris_rewrite(["heterochromia", "blue_eyes"], S) is None
    m007 = dict(state="measured", eyes=[[43.9, 5.8, 59], [41.6, 4.1, 76]], mean=[42.8, 4.9, 66], name="dark grey")
    assert iris_rewrite(["blue_eyes"], m007) is None                      # 푸른 회색인데 피부가 섞여 옅게 재짐 → 그대로
    rows = {r["name"]: r for r in trait_rows(features(["purple_eyes"]), {}, None, iris=PANDA)}
    assert rows["eyes"]["text"] == "purple eyes" and "sentence" not in rows["eyes"]
    assert "Match Image 1's irises" not in compact_flux_prompt(list(rows.values()))["prompt"]


def test_far_hue_disagrees_and_grey_tag_disagrees_with_a_coloured_iris():
    assert tag_disagrees(["blue_eyes"], dict(state="measured", mean=[50, 30, 40]))       # 측정 갈색·주황
    assert tag_disagrees(["grey_eyes"], dict(state="measured", mean=[50, 30, 270]))
    assert not tag_disagrees(["light_blue_eyes"], dict(state="measured", mean=[60, 25, 265]))


def test_colour_names():
    assert colour_name([67.8, 1.3, 37]) == "light grey"
    assert colour_name([66.8, 23.5, 304]) == "lavender"
    assert colour_name([45, 30, 270]) == "blue"


def test_measure_iris_needs_both_eyes():
    rgb = np.full((80, 120, 3), 230, np.uint8)
    mask = np.zeros((80, 120), bool)
    mask[30:50, 20:45] = True
    rgb[38:50, 25:40] = (150, 150, 155)          # 회색 홍채
    assert measure_iris(rgb, mask)["state"] == "unmeasured"
    mask[30:50, 75:100] = True
    rgb[38:50, 80:95] = (150, 150, 155)
    found = measure_iris(rgb, mask)
    assert found["state"] == "measured" and found["mean"][1] < 6 and found["name"].endswith("grey")
