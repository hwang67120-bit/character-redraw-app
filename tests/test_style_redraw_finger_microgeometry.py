
import copy, json
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_microgeometry import section_profile, _sample_shape, refine_finger_details
from genai_lab.core.style_redraw_finger_ownership import image_digest

def fixture():
    mask = np.zeros((90, 90), bool)
    mask[20:75, 26:35] = True
    rgb = np.full((90, 90, 3), 25, np.uint8)
    rgb[mask] = 200
    paths = [[[30, 20], [29, 20], [28, 20], [27, 20], [26, 21], [26, 25], [26, 30], [26, 35], [26, 40]],
           [[30, 20], [31, 20], [32, 20], [33, 20], [34, 21], [34, 25], [34, 30], [34, 35], [34, 40]]]
    obs = dict(source="pixel_boundary_candidates", schema_version=1, image_sha256=image_digest(rgb),
        regions=[dict(id="r", box=[0, 0, 90, 90], candidates=[dict(id="c", tip_xy=[30, 20], boundary_paths=paths)])])
    masks = {"a": np.stack([mask] * 3)}
    prov = dict(image_sha256=image_digest(rgb), coordinate_space="original_image_pixels", checkpoint_sha256="fixture")
    return rgb, obs, masks, prov

def test_terminal_strip_is_shape_not_identity():
    mask = fixture()[2]["a"][0]
    r = _sample_shape(mask, np.array([30., 20.]), np.array([0., 1.]), 6)
    assert r["state"] == "terminal_strip_hypothesis" and r["widths_pixels"] == [8., 8., 8.]

def test_broad_protrusion_separate():
    mask = np.zeros((90, 90), bool)
    mask[20:70, 14:47] = True
    assert _sample_shape(mask, np.array([30., 20.]), np.array([0., 1.]), 6)["state"] == "broad_or_changing_protrusion"

def test_hidden_or_missing_section_not_filled():
    mask = fixture()[2]["a"][0].copy()
    mask[31:34, :] = False
    assert _sample_shape(mask, np.array([30., 20.]), np.array([0., 1.]), 6)["state"] == "unassessed"

def test_foreground_ahead_not_terminal():
    mask = fixture()[2]["a"][0].copy()
    mask[0:20, 26:35] = True
    assert _sample_shape(mask, np.array([30., 20.]), np.array([0., 1.]), 6)["reason"] == "terminal_end_not_separated"

def test_cropped_section_not_background():
    mask = np.ones((30, 30), bool)
    assert section_profile(mask, [1, 15], [1, 0], 10)["reason"] == "section_outside_image"

def test_unbounded_width_unknown():
    mask = np.ones((50, 50), bool)
    assert section_profile(mask, [25, 25], [1, 0], 10)["state"] == "unbounded"

def test_disconnected_neighbor_not_merged_into_width():
    mask = np.zeros((50, 50), bool)
    mask[:, 20:24] = True
    mask[:, 27:40] = True
    assert section_profile(mask, [22, 25], [1, 0], 15)["width_pixels"] == 3

def test_thin_evidence_abstains():
    mask = np.zeros((90, 90), bool)
    mask[20:70, 30] = True
    assert _sample_shape(mask, np.array([30., 20.]), np.array([0., 1.]), 6)["reason"] == "too_few_original_pixels"

def test_rotation_preserves_synthetic_shape():
    mask = fixture()[2]["a"][0]
    r = _sample_shape(mask.T, np.array([20., 30.]), np.array([1., 0.]), 6)
    assert r["state"] == "terminal_strip_hypothesis"

def test_no_confirmation_and_inputs_unchanged():
    args = fixture()
    old = copy.deepcopy(args)
    r = refine_finger_details(*args)
    assert r["observed_finger_count"] is None and not r["automatic_repair_trigger"]
    assert not r["regions"][0]["candidates"][0]["confirmed_finger"]
    assert args[1] == old[1] and np.array_equal(args[2]["a"], old[2]["a"])
    json.dumps(r, allow_nan=False)

def test_overlap_does_not_assign_anatomy():
    args = list(fixture())
    args[2]["b"] = args[2]["a"].copy()
    row = refine_finger_details(*args)["regions"][0]["candidates"][0]
    assert row["state"] == "unassessed" and row["owner_hand_id"] is None

@pytest.mark.parametrize("bad", ["image", "coord", "model", "mask", "id", "path"])
def test_invalid_evidence_rejected(bad):
    args = list(fixture())
    if bad == "image":
        args[1]["image_sha256"] = "bad"
    if bad == "coord":
        args[3]["coordinate_space"] = "crop"
    if bad == "model":
        args[3]["checkpoint_sha256"] = ""
    if bad == "mask":
        args[2]["a"] = args[2]["a"].astype(np.uint8)
    if bad == "id":
        args[1]["regions"][0]["candidates"][0]["id"] = ""
    if bad == "path":
        args[1]["regions"][0]["candidates"][0]["boundary_paths"][0][2] = [-1, 0]

    with pytest.raises(ValueError):
        refine_finger_details(*args)

def test_candidates_not_capped_or_deduplicated_as_fingers():
    args = list(fixture())
    c = args[1]["regions"][0]["candidates"][0]
    args[1]["regions"][0]["candidates"] = [dict(copy.deepcopy(c), id=str(i)) for i in range(9)]
    r = refine_finger_details(*args)
    assert len(r["regions"][0]["candidates"]) == 9
    assert all(not c["count_eligible"] for c in r["regions"][0]["candidates"])

def test_flat_rgb_cannot_support_detailed_contour():
    args = list(fixture())
    args[0][:] = 100
    digest = image_digest(args[0])
    args[1]["image_sha256"] = digest
    args[3]["image_sha256"] = digest
    row = refine_finger_details(*args)["regions"][0]["candidates"][0]
    assert row["state"] == "unassessed"


def test_conflicting_masks_still_measure_original_edges():
    args = list(fixture())
    args[2]["b"] = args[2]["a"].copy()
    row = refine_finger_details(*args)["regions"][0]["candidates"][0]
    assert row["edge_evidence"]["original_resolution"]
    assert len(row["edge_evidence"]["passes"]) == 3
    assert row["owner_hand_id"] is None and not row["count_eligible"]
