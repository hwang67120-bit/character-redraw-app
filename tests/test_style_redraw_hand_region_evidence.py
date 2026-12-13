import copy
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_ownership import image_digest
from genai_lab.core.style_redraw_hand_region_evidence import assess_hand_region_coordinates

def fixture():
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    digest = image_digest(rgb)
    nodes = [dict(index=i, xy_pixels=xy, digit_hypothesis="thumb", role_hypothesis="tip")
           for i, xy in enumerate(([10, 20], [30, 20], [20, 20], [1, 1]))]
    graph = dict(image_sha256=digest, model_hands=[dict(person_index=0, model_hand_slot="s", nodes=nodes,
                                                   edges=[dict(start=0, end=1)])])
    regions = [dict(id="a", box=[0, 0, 40, 40], person_index=0, slot="s")]
    mask = np.zeros((3, 40, 40), dtype=bool)
    mask[:, :, 4:20] = True
    provenance = dict(image_sha256=digest, coordinate_space="original_image_pixels", checkpoint_sha256="a" * 64)
    return rgb, graph, regions, {"a": mask}, provenance

def test_interior_outside_boundary_and_missing_region_are_separate():
    result = assess_hand_region_coordinates(*fixture())
    states = [n["evidence"]["state"] for n in result["hands"][0]["nodes"]]
    assert states == ["hand_interior_hypothesis", "outside_hand_hypothesis", "uncertain_boundary", "unassessed"]
    assert not result["automatic_repair_trigger"] and result["observed_finger_count"] is None
    assert result["hands"][0]["nodes"][1]["evidence"]["object_class"] is None

def test_empty_model_mask_does_not_prove_nonhand():
    args = list(fixture())
    args[3]["a"][1] = False
    result = assess_hand_region_coordinates(*args)
    assert result["hands"][0]["nodes"][0]["evidence"]["state"] == "unassessed"

def test_pass_disagreement_is_not_adopted():
    args = list(fixture())
    args[3]["a"][1, :, 25:35] = True
    result = assess_hand_region_coordinates(*args)
    assert result["hands"][0]["nodes"][1]["evidence"]["state"] == "uncertain_boundary"

def test_overlapping_hands_not_forced_to_one_owner():
    args = list(fixture())
    args[2].append(dict(id="b", box=[0, 0, 40, 40], person_index=0, slot="other"))
    args[3]["b"] = args[3]["a"].copy()
    result = assess_hand_region_coordinates(*args)
    assert result["hands"][0]["nodes"][0]["evidence"]["state"] == "overlapping_hand_hypotheses"

@pytest.mark.parametrize("field", ["sha", "shape", "dtype", "passes", "coords"])
def test_invalid_inputs_rejected(field):
    args = list(fixture())
    if field == "sha":
        args[4]["image_sha256"] = "b" * 64
    if field == "shape":
        args[3]["a"] = np.zeros((3, 20, 20), bool)
    if field == "dtype":
        args[3]["a"] = args[3]["a"].astype(float)
    if field == "passes":
        args[3]["a"] = args[3]["a"][:1]
    if field == "coords":
        args[1]["model_hands"][0]["nodes"][0]["xy_pixels"] = [float("nan"), 0]

    with pytest.raises(ValueError):
        assess_hand_region_coordinates(*args)

def test_no_region_is_unassessed_and_input_unchanged():
    rgb, graph, _, _, p = fixture()
    before = copy.deepcopy(graph)
    result = assess_hand_region_coordinates(rgb, graph, [], {}, p)
    assert all(n["evidence"]["state"] == "unassessed" for n in result["hands"][0]["nodes"])
    assert graph == before

def test_segment_does_not_claim_anatomical_path():
    result = assess_hand_region_coordinates(*fixture())
    segment = result["hands"][0]["template_segments"][0]
    assert len(segment["samples"]) == 9 and not segment["anatomical_connection_verified"]
