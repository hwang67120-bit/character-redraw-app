import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_ownership import image_digest
from genai_lab.core.style_redraw_hand_segmentation_links import (
    validate_prompt_points, compare_mask_and_links, measure_probe_support,
)

def sample():
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    hand = dict(nodes=[dict(index=i, xy_pixels=xy, digit_hypothesis="index")
                     for i, xy in enumerate(([2, 8], [16, 8]))],
              edges=[dict(start=0, end=1, digit_hypothesis="index")])
    masks = np.ones((3, 20, 20), dtype=bool)
    return rgb, hand, [], masks, dict(image_sha256=image_digest(rgb))

def test_connected_mask_does_not_confirm_anatomy():
    r = compare_mask_and_links(*sample())
    e = r["template_segments"][0]
    assert e["same_stable_component"] and not e["anatomical_connection_verified"]
    assert not r["automatic_repair_trigger"]

def test_object_barrier_flags_link_without_inventing_hidden_path():
    args = list(sample())
    args[3][:, :, 9:11] = False
    r = compare_mask_and_links(*args)
    e = r["template_segments"][0]
    assert e["state"] == "mask_conflict_or_uncertain"
    assert e["outside_fraction"] > 0 and not e["same_stable_component"]

def test_detour_connectivity_does_not_erase_straight_path_conflict():
    args = list(sample())
    args[3][:, 6:11, 9:11] = False
    e = compare_mask_and_links(*args)["template_segments"][0]
    assert e["same_stable_component"]
    assert e["state"] == "mask_conflict_or_uncertain"

def test_empty_mask_is_execution_evidence_failure():
    args = list(sample())
    args[3][0] = False
    r = compare_mask_and_links(*args)
    assert r["empty_prediction_passes"] == 1
    assert r["template_segments"][0]["state"] == "unassessed"

def test_all_candidates_retained_no_five_finger_limit():
    args = list(sample())
    args[2] = [dict(id=str(i), tip_xy=[4, 4]) for i in range(12)]
    r = compare_mask_and_links(*args)
    assert len(r["boundary_candidates"]) == 12
    assert all(c["retained"] and not c["ownership_verified"] for c in r["boundary_candidates"])

def test_uncertain_masks_not_hand_truth():
    args = list(sample())
    args[3][0, 8, 2] = False
    assert compare_mask_and_links(*args)["nodes"][0]["state"] == "uncertain_boundary"

def test_sha_mismatch_fails():
    args = list(sample())
    args[4]["image_sha256"] = "invalid"
    with pytest.raises(ValueError):
        compare_mask_and_links(*args)

@pytest.mark.parametrize("xy", [[-1, 2], [20, 2], [float("nan"), 2]])
def test_prompt_outside_or_invalid_fails(xy):
    with pytest.raises(ValueError):
        validate_prompt_points([dict(xy=xy, label=1)], (20, 20))

def test_prompt_contradiction_fails():
    with pytest.raises(ValueError):
        validate_prompt_points([dict(xy=[1, 1], label=1), dict(xy=[1, 1], label=0)], (20, 20))

def test_zero_masks_probe_is_not_success():
    r = measure_probe_support(np.zeros((3, 20, 20), bool), [dict(xy=[8, 8], label=1)])
    assert r[0]["support_max"] == 0

def test_coordinates_not_clamped_or_changed():
    args = list(sample())
    args[1]["nodes"][0]["xy_pixels"] = [-2, 8]
    r = compare_mask_and_links(*args)
    assert r["nodes"][0]["state"] == "out_of_frame"
    assert r["nodes"][0]["xy_pixels"] == [-2, 8]

def test_ignored_exclusion_point_blocks_connection_evidence():
    args = list(sample())
    args[4]["points"] = [dict(xy=[5, 5], label=0)]
    r = compare_mask_and_links(*args)
    assert r["prompt_adherence"]["state"] == "prompt_conflict"
    assert not r["region_evidence_consistent"]
    assert r["template_segments"][0]["combined_state"] == "withheld_due_to_region_evidence_conflict"
    assert args[3].all()  # 예측을 조작하여 제외점을 만족시키지 않는다.

def test_missing_inclusion_point_blocks_connection_evidence():
    args = list(sample())
    args[3][:, 5, 5] = False
    args[4]["points"] = [dict(xy=[5, 5], label=1)]
    r = compare_mask_and_links(*args)
    assert not r["region_evidence_consistent"]

def test_consistent_prompt_is_not_anatomy_proof():
    args = list(sample())
    args[4]["points"] = [dict(xy=[5, 5], label=1)]
    r = compare_mask_and_links(*args)
    assert r["prompt_adherence"]["state"] == "prompt_consistent_only"
    assert not r["anatomy_verified"]
