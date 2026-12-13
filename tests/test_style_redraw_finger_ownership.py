"""개수 제한 없는 소속 가설, 충돌·가림·외부 입력 실패를 검증한다."""
import copy
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_ownership import assess_candidate_ownership, bind_palm_anchors, image_digest
from genai_lab.core.style_redraw_finger_structure import assess_finger_structure


def fixture():
    image = np.zeros((60, 100, 3), np.uint8)
    mask = np.zeros((60, 100), bool)
    mask[10:50, 5:95] = True
    hands = [dict(id="h0", box=[5, 10, 95, 50], anchor=dict(palm_xy=[50, 35], wrist_xy=[50, 45]))]
    masks = {"h0": np.stack([mask, mask, mask])}
    candidates = [dict(id=str(i), tip_xy=[10 + i * 10, 10],
        boundary_paths=[[[10 + i * 10, 10], [9 + i * 10, 10]], [[10 + i * 10, 10], [11 + i * 10, 10]]]) for i in range(8)]
    observation = dict(source="pixel_boundary_candidates", schema_version=1, image_sha256=image_digest(image),
        topology_is_fixed=False, regions=[dict(id="r", candidate_count=len(candidates), candidates=candidates)])
    provenance = dict(
        image_sha256=image_digest(image), coordinate_space="original_image_pixels", checkpoint_sha256="a" * 64
    )
    return image, observation, hands, masks, provenance


def test_no_five_cap_and_hypothesis_not_confirmed_finger_graph():
    args = fixture()
    result = assess_candidate_ownership(*args)
    assert result["summary"]["candidate_states"]["visible_finger_hypothesis"] == 8
    assert result["observed_finger_count"] is None and not result["automatic_repair_trigger"]
    assert assess_finger_structure(result, result["image_sha256"], 1)["state"] == "unassessed"
    assert all(
        c["hand_id"] is None and not c["ownership"]["confirmed_finger"] for c in result["regions"][0]["candidates"]
    )


def test_two_masks_claim_tip_no_arbitrary_winner():
    image, obs, hands, masks, prov = fixture()
    hands.append(dict(hands[0], id="h1"))
    masks["h1"] = masks["h0"].copy()
    result = assess_candidate_ownership(image, obs, hands, masks, prov)
    for c in result["regions"][0]["candidates"]:
        assert c["ownership"]["owner_hand_hypothesis"] is None
        assert c["ownership"]["reason"] == "tip_claimed_by_multiple_hands"


def test_path_does_not_bridge_hidden_gap():
    image, obs, hands, masks, prov = fixture()
    masks["h0"][:, 25:28, :] = False
    result = assess_candidate_ownership(image, obs, hands, masks, prov)
    assert result["hands"][0]["state"] == "wrist_palm_connected"
    assert all(
        c["ownership"]["reason"] == "tip_disconnected_from_palm_in_exclusive_mask"
        for c in result["regions"][0]["candidates"]
    )


def test_wrist_outside_visible_mask_prevents_owner_claim():
    image, obs, hands, masks, prov = fixture()
    hands[0]["anchor"]["wrist_xy"] = [50, 55]
    result = assess_candidate_ownership(image, obs, hands, masks, prov)
    assert result["hands"][0]["reason"] == "wrist_palm_disconnected_or_contested"
    assert result["summary"]["candidate_states"] == {"unassessed": 8}


def test_internal_crease_not_silhouette_fingertip():
    image, obs, hands, masks, prov = fixture()
    obs["regions"][0]["candidates"][0]["tip_xy"] = [30, 30]
    result = assess_candidate_ownership(image, obs, hands, masks, prov)
    c = result["regions"][0]["candidates"][0]["ownership"]
    assert c["state"] == "hand_region_only" and c["owner_hand_hypothesis"] == "h0"


def test_unstable_masks_do_not_certify_owner():
    image, obs, hands, masks, prov = fixture()
    masks["h0"][2, :, 50:] = False
    result = assess_candidate_ownership(image, obs, hands, masks, prov)
    assert result["hands"][0]["reason"] == "mask_unstable_or_empty"
    assert all(c["ownership"]["owner_hand_hypothesis"] is None for c in result["regions"][0]["candidates"])


def test_empty_detection_is_unassessed_not_normal():
    image, obs, _, _, prov = fixture()
    result = assess_candidate_ownership(image, obs, [], {}, prov)
    assert result["summary"]["hand_count"] == 0
    assert result["summary"]["confirmed_finger_count"] is None


@pytest.mark.parametrize("bad", ["image", "hash", "shape", "missing", "duplicate", "dtype", "coordinate", "source"])
def test_bad_evidence_rejected(bad):
    image, obs, hands, masks, prov = fixture()
    if bad == "image":
        image[0, 0] = 1
    if bad == "hash":
        prov["image_sha256"] = "b" * 64
    if bad == "shape":
        masks["h0"] = masks["h0"][:, :, :99]
    if bad == "missing":
        masks = {}
    if bad == "duplicate":
        hands.append(hands[0])
    if bad == "dtype":
        masks["h0"] = masks["h0"].astype(np.uint8)
    if bad == "coordinate":
        prov["coordinate_space"] = "crop"
    if bad == "source":
        obs["source"] = "dwpose_fixed_landmarks"

    with pytest.raises(ValueError):
        assess_candidate_ownership(image, obs, hands, masks, prov)


def test_inputs_unchanged_and_path_pixels_have_observed_support():
    args = fixture()
    old = copy.deepcopy(args)
    result = assess_candidate_ownership(*args)
    assert args[1] == old[1] and args[2] == old[2] and np.array_equal(args[0], old[0])
    for c in result["regions"][0]["candidates"]:
        for x, y in c["ownership"]["connection_path_pixels"]:
            assert args[3]["h0"][:, y, x].all()


def pose(x, y, score=1):
    return dict(
        model_hand_slot="s",
        landmarks=[dict(index=i, xy_pixels=[x, y], score=score, in_frame=True) for i in (0, 5, 9, 13, 17)]
    )


def test_ambiguous_box_binding_not_nearest_center_guess():
    hands = [dict(id="a", box=[0, 0, 30, 30]), dict(id="b", box=[10, 0, 40, 30])]
    assert bind_palm_anchors(hands, [pose(15, 15)]) == {"a": None, "b": None}
    result = bind_palm_anchors(hands, [pose(5, 15)])
    assert result["a"] is not None and result["b"] is None


def test_low_confidence_anchor_not_visibility_proof():
    assert bind_palm_anchors([dict(id="a", box=[0, 0, 30, 30])], [pose(15, 15, .1)])["a"] is None


def test_missing_or_nonfinite_anchor_remains_unknown():
    hands = [dict(id="a", box=[0, 0, 30, 30])]
    missing = pose(15, 15)
    missing["landmarks"].pop()
    assert bind_palm_anchors(hands, [missing])["a"] is None
    assert bind_palm_anchors(hands, [pose(15, 15, float("nan"))])["a"] is None


def test_result_can_be_saved_as_strict_json():
    import json
    result = assess_candidate_ownership(*fixture())
    assert json.loads(json.dumps(result, allow_nan=False)) == result
