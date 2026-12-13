"""손 표면 가설이 손가락 확정·자동 보정으로 승격되지 않는지 검증한다."""
import copy
import json
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_surface import assess_tip_surface_evidence
from genai_lab.core.style_redraw_finger_ownership import image_digest


def fixture():
    rgb = np.zeros((100, 100, 3), np.uint8)
    tip = [50., 50.]
    paths = [[[50. + side * i, 50. + i] for i in range(15)] for side in (-1, 1)]
    obs = dict(schema_version=1, source="pixel_boundary_candidates", image_sha256=image_digest(rgb),
             regions=[dict(id="r", box=[0, 0, 100, 100], candidates=[dict(id="r:0", tip_xy=tip, boundary_paths=paths)])])
    mask = np.indices((100, 100))[0] >= 50
    masks = {"h": np.stack([mask] * 3)}
    provenance = dict(
        image_sha256=image_digest(rgb), coordinate_space="original_image_pixels", checkpoint_sha256="fixture"
    )
    return rgb, obs, masks, provenance


def candidate(result):
    return result["regions"][0]["candidates"][0]


@pytest.mark.parametrize("kind,expected", [
    ("convex", "protrusion_anatomy_unknown"), ("concave", "gap_boundary_hypothesis"),
    ("inside", "internal_surface_hypothesis"), ("outside", "outside_predicted_hands")])
def test_surface_classes_never_certify_anatomy(kind, expected):
    rgb, obs, masks, p = fixture()
    if kind == "concave":
        masks["h"] = ~masks["h"]
    if kind == "inside":
        masks["h"][:] = True
    if kind == "outside":
        masks["h"][:] = False

    result = assess_tip_surface_evidence(rgb, obs, masks, p)
    c = candidate(result)
    assert c["state"] == expected
    assert not c["confirmed_finger"] and not c["count_eligible"]
    assert c["owner_hand_id"] is None and c["root_xy"] is None
    assert result["observed_finger_count"] is None and not result["automatic_repair_trigger"]


def test_convex_knuckle_cannot_become_confirmed_fingertip():
    rgb, obs, masks, p = fixture()
    c = candidate(assess_tip_surface_evidence(rgb, obs, masks, p))
    assert c["anatomical_kind"] == "unknown" and not c["confirmed_finger"]


def test_inconsistent_prediction_abstains():
    rgb, obs, masks, p = fixture()
    masks["h"][1] = ~masks["h"][1]
    c = candidate(assess_tip_surface_evidence(rgb, obs, masks, p))
    assert c["state"] == "unassessed"


def test_multiple_hands_do_not_silently_pick_owner():
    rgb, obs, masks, p = fixture()
    masks["second"] = masks["h"].copy()
    c = candidate(assess_tip_surface_evidence(rgb, obs, masks, p))
    assert c["state"] == "contested_hand_profiles" and c["owner_hand_id"] is None


def test_missing_masks_not_normal():
    rgb, obs, _, p = fixture()
    c = candidate(assess_tip_surface_evidence(rgb, obs, {}, p))
    assert c["state"] == "unassessed" and c["reason"] == "hand_masks_unavailable"


def test_screen_boundary_not_filled_with_background():
    rgb, obs, masks, p = fixture()
    c = obs["regions"][0]["candidates"][0]
    c["tip_xy"][1] -= 49
    for path in c["boundary_paths"]:
        for point in path:
            point[1] -= 49

    result = candidate(assess_tip_surface_evidence(rgb, obs, masks, p))
    assert result["state"] == "unassessed"
    assert result["hand_profiles"]["h"]["reason"] == "sample_outside_image"


def test_rotation_preserves_surface_evidence():
    rgb, obs, masks, p = fixture()
    c = obs["regions"][0]["candidates"][0]
    c["tip_xy"] = c["tip_xy"][::-1]
    c["boundary_paths"] = [[point[::-1] for point in path] for path in c["boundary_paths"]]
    masks["h"] = masks["h"].transpose(0, 2, 1)
    assert candidate(assess_tip_surface_evidence(rgb, obs, masks, p))["state"] == "protrusion_anatomy_unknown"


def test_all_candidates_retained_and_inputs_unchanged():
    rgb, obs, masks, p = fixture()
    base = obs["regions"][0]["candidates"][0]
    obs["regions"][0]["candidates"] = [dict(copy.deepcopy(base), id=f"r:{i}") for i in range(9)]
    old = copy.deepcopy(obs)
    old_masks = masks["h"].copy()
    old_rgb = rgb.copy()
    result = assess_tip_surface_evidence(rgb, obs, masks, p)
    assert len(result["regions"][0]["candidates"]) == 9
    assert obs == old and np.array_equal(masks["h"], old_masks) and np.array_equal(rgb, old_rgb)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("bad", ["sha", "source", "model", "mask_sha", "coordinates", "dtype", "shape", "single_pass", "path", "tip", "bounds", "duplicate"])
def test_bad_evidence_rejected(bad):
    rgb, obs, masks, p = fixture()
    c = obs["regions"][0]["candidates"][0]
    if bad == "sha":
        obs["image_sha256"] = "bad"
    if bad == "source":
        obs["source"] = "fixed_21_points"
    if bad == "model":
        p["checkpoint_sha256"] = ""
    if bad == "mask_sha":
        p["image_sha256"] = "bad"
    if bad == "coordinates":
        p["coordinate_space"] = "crop"
    if bad == "dtype":
        masks["h"] = masks["h"].astype(np.uint8)
    if bad == "shape":
        masks["h"] = masks["h"][:, :80, :]
    if bad == "single_pass":
        masks["h"] = masks["h"][:1]
    if bad == "path":
        c["boundary_paths"][0][0] = [51, 50]
    if bad == "tip":
        c["tip_xy"] = [float("nan"), 50]
    if bad == "bounds":
        c["boundary_paths"][0][-1] = [-1, 50]
    if bad == "duplicate":
        obs["regions"][0]["candidates"].append(copy.deepcopy(c))

    with pytest.raises(ValueError):
        assess_tip_surface_evidence(rgb, obs, masks, p)
