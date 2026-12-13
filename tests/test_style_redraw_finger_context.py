"""분할 겹침이 여섯 손가락 또는 손 소속 판정으로 승격되지 않는지 검증한다."""
import copy
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_context import annotate_candidate_context, _pixel_digest, CONTEXT_LABELS
from genai_lab.core.style_redraw_finger_structure import assess_finger_structure


def inputs():
    image = np.zeros((40, 80, 3), np.uint8)
    digest = _pixel_digest(image)
    candidates = [dict(id=str(i), tip_xy=[5 + 8 * i, 10],
                     boundary_paths=[[[5 + 8 * i, 10], [5 + 8 * i, 12]], [[5 + 8 * i, 10], [6 + 8 * i, 12]]],
                     hand_id=None, finger_identity=None) for i in range(8)]
    obs = dict(source="pixel_boundary_candidates", schema_version=1, image_sha256=digest,
             regions=[dict(id="r", candidates=candidates, candidate_count=8)])
    masks = {k: np.zeros((40, 80), bool) for k in CONTEXT_LABELS}
    provenance = dict(image_sha256=digest, coordinate_space="original_image_pixels",
                    model_id="test", checkpoint_sha256="a" * 64,
                    mask_scope="predicted_semantic_regions_may_overlap_or_be_amodal")
    return image, obs, masks, provenance


def test_no_mask_hit_is_unknown_not_eight_fingers_or_normal_hand():
    args = inputs()
    result = annotate_candidate_context(*args)
    assert result["semantic_summary"]["retained_count"] == 8
    assert result["observed_finger_count"] is None
    assert not result["automatic_repair_trigger"]
    assert all(c["hand_id"] is None for c in result["regions"][0]["candidates"])
    assert assess_finger_structure(result, result["image_sha256"], 1)["state"] == "unassessed"


def test_clothes_and_objects_can_overlap_without_excluding_actual_hand():
    image, obs, masks, provenance = inputs()
    masks["topwear"][:] = True
    masks["objects"][:] = True
    before = copy.deepcopy(obs)
    original = image.copy()
    result = annotate_candidate_context(image, obs, masks, provenance)
    assert obs == before and np.array_equal(image, original)
    assert result["semantic_summary"]["overlap_candidate_count"] == 8
    assert result["semantic_summary"]["retained_count"] == 8
    context = result["regions"][0]["candidates"][0]["semantic_context"]
    assert set(context["tip_labels"]) == {"topwear", "objects"}
    assert not context["eligible_for_automatic_exclusion"]


def test_handwear_is_not_bare_hand_or_finger_evidence():
    image, obs, masks, provenance = inputs()
    masks["handwear"][:] = True
    result = annotate_candidate_context(image, obs, masks, provenance)
    context = result["regions"][0]["candidates"][0]["semantic_context"]
    assert context["tip_labels"] == ["handwear"]
    assert context["state"] == "context_overlap_not_observed"
    assert not context["handwear_confirms_bare_hand"]
    assert result["semantic_summary"]["hand_ownership_confirmed_count"] == 0


@pytest.mark.parametrize("target", ["image", "candidate_hash", "mask_hash", "coordinates", "missing", "shape", "dtype", "scope"])
def test_invalid_or_wrong_image_evidence_fails_explicitly(target):
    image, obs, masks, provenance = inputs()
    if target == "image":
        image[0, 0] = 1
    if target == "candidate_hash":
        obs["image_sha256"] = "other"
    if target == "mask_hash":
        provenance["image_sha256"] = "other"
    if target == "coordinates":
        provenance["coordinate_space"] = "crop_pixels"
    if target == "missing":
        del masks["objects"]
    if target == "shape":
        masks["objects"] = np.zeros((40, 79), bool)
    if target == "dtype":
        masks["objects"] = masks["objects"].astype(np.uint8)
    if target == "scope":
        provenance["mask_scope"] = "visible_ground_truth"

    with pytest.raises(ValueError):
        annotate_candidate_context(image, obs, masks, provenance)


@pytest.mark.parametrize("point", [[float("nan"), 10], [80, 10], [-1, 10], [5, 40]])
def test_out_of_image_or_nonfinite_candidate_not_clipped_silently(point):
    image, obs, masks, provenance = inputs()
    obs["regions"][0]["candidates"][0]["tip_xy"] = point
    with pytest.raises(ValueError):
        annotate_candidate_context(image, obs, masks, provenance)


def test_boundary_overlap_is_reported_per_observed_path():
    image, obs, masks, provenance = inputs()
    masks["objects"][12, 5] = True
    result = annotate_candidate_context(image, obs, masks, provenance)
    c = result["regions"][0]["candidates"][0]["semantic_context"]
    assert c["tip_labels"] == []
    assert c["boundary_path_overlap_fractions"]["objects"] == [.5, 0]
    assert c["state"] == "context_overlap_observed"


def test_empty_candidates_do_not_imply_normal_anatomy():
    image, obs, masks, provenance = inputs()
    obs["regions"][0]["candidates"] = []
    obs["regions"][0]["candidate_count"] = 0
    result = annotate_candidate_context(image, obs, masks, provenance)
    assert result["semantic_summary"]["retained_count"] == 0
    assert not result["semantic_summary"]["finger_count_confirmed"]
