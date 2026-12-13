"""겹침 소속 후보 보존·경계 오차·오인 연결 차단을 CPU로 검사한다."""
import copy
import json
import numpy as np
import pytest
from genai_lab.core.style_redraw_hand_binding import observe_binding_evidence, assess_with_binding_evidence
from genai_lab.core.style_redraw_finger_ownership import image_digest


def pose(slot, wrist, palm, score=1.):
    # 평균 기준점이 palm이 되도록 네 손가락 뿌리 관측점을 구성한다.
    other = ((np.asarray(palm) * 5 - np.asarray(wrist)) / 4).tolist()
    return dict(model_hand_slot=slot, landmarks=[
        dict(index=i, xy_pixels=wrist if i == 0 else other, in_frame=True, score=score)
        for i in (0, 5, 9, 13, 17)])


def fixture():
    hands = [dict(id="a", box=[0, 0, 50, 50]), dict(id="b", box=[0, 0, 50, 50])]
    a = np.zeros((50, 50), bool)
    a[5:45, 5:20] = True
    b = np.zeros((50, 50), bool)
    b[5:45, 30:45] = True
    masks = {"a": np.stack([a] * 3), "b": np.stack([b] * 3)}
    return hands, masks


def test_overlapping_boxes_keep_both_candidates_but_exclusive_mask_resolves():
    hands, masks = fixture()
    result = observe_binding_evidence(hands, [pose("p", [10, 35], [10, 20])], masks)
    row = result["poses"][0]
    assert len(row["candidates"]) == 2 and row["selected_hand_id"] == "a"
    assert result["anchors"]["b"] is None
    assert not result["anatomical_ownership_verified"]
    assert result["observed_finger_count"] is None and not result["automatic_repair_trigger"]


def test_overlapping_masks_do_not_choose_a_hand_even_with_high_confidence():
    hands, masks = fixture()
    masks["b"] = masks["a"].copy()
    result = observe_binding_evidence(hands, [pose("p", [10, 35], [10, 20])], masks)
    assert result["anchors"] == {"a": None, "b": None}
    assert len(result["poses"][0]["candidates"]) == 2
    assert all(c["connection"]["reason"] == "overlap_exclusion_breaks_path"
               for c in result["poses"][0]["candidates"])


def test_nearby_wrist_is_measured_not_snapped():
    hands, masks = fixture()
    row = observe_binding_evidence(hands, [pose("p", [4, 35], [10, 20])], masks)["poses"][0]
    c = row["candidates"][0]["connection"]
    assert c["wrist"]["distance_to_stable_mask_pixels"] == pytest.approx(1)
    assert c["wrist"]["xy_pixels"] == [4, 35] and not c["coordinate_adjusted"]
    assert row["selected_hand_id"] is None


def test_possible_only_wrist_remains_unknown():
    hands, masks = fixture()
    masks["a"][0, 35, 4] = True
    c = observe_binding_evidence(hands, [pose("p", [4, 35], [10, 20])], masks)["poses"][0]["candidates"][0][
        "connection"
    ]
    assert c["wrist"]["in_possible_mask"] and not c["wrist"]["in_stable_mask"]
    assert not c["exclusive_connection_supported"]


def test_two_pose_slots_cannot_claim_one_hand():
    hands, masks = fixture()
    result = observe_binding_evidence(hands, [
        pose("left", [10, 35], [10, 20]), pose("right", [11, 35], [11, 20])], masks)
    assert result["anchors"]["a"] is None
    assert all(r["reason"] == "competing_pose_slots" for r in result["poses"])


def test_ambiguous_unresolved_pose_still_blocks_other_claim():
    hands, masks = fixture()
    result = observe_binding_evidence(hands, [
        pose("one", [10, 35], [10, 20]), pose("two", [4, 35], [11, 20])], masks)
    assert result["poses"][0]["reason"] == "competing_pose_slots"
    assert result["anchors"]["a"] is None


def test_mask_gap_not_filled():
    hands, masks = fixture()
    masks["a"][:, 27:30, :] = False
    c = observe_binding_evidence(hands, [pose("p", [10, 35], [10, 20])], masks)["poses"][0]["candidates"][0][
        "connection"
    ]
    assert c["reason"] == "stable_mask_disconnected" and c["path_pixels"] == []


@pytest.mark.parametrize("invalid", ["low", "nan", "missing", "outside"])
def test_invalid_anchor_preserves_rejection(invalid):
    hands, masks = fixture()
    p = pose("p", [10, 35], [10, 20])
    if invalid == "low":
        p["landmarks"][0]["score"] = .2
    if invalid == "nan":
        p["landmarks"][0]["xy_pixels"] = [float("nan"), 35]
    if invalid == "missing":
        p["landmarks"].pop()
    if invalid == "outside":
        p["landmarks"][0]["xy_pixels"] = [-1, 35]

    row = observe_binding_evidence(hands, [p], masks)["poses"][0]
    assert row["anchor"] is None and row["reason"] is not None


def test_unstable_mask_does_not_resolve():
    hands, masks = fixture()
    masks["a"][2, :, 5:15] = False
    result = observe_binding_evidence(hands, [pose("p", [16, 35], [16, 20])], masks)
    assert result["anchors"]["a"] is None


def test_duplicate_slots_rejected():
    hands, masks = fixture()
    p = pose("p", [10, 35], [10, 20])
    with pytest.raises(ValueError, match="겹치지 않는 자세"):
        observe_binding_evidence(hands, [p, p], masks)


def test_input_immutable_and_paths_exclusive():
    hands, masks = fixture()
    p = [pose("p", [10, 35], [10, 20])]
    old = copy.deepcopy((hands, masks, p))
    result = observe_binding_evidence(hands, p, masks)
    assert hands == old[0] and p == old[2]
    assert all(np.array_equal(masks[k], old[1][k]) for k in masks)
    for row in result["poses"]:
        for c in row["candidates"]:
            for x, y in c["connection"]["path_pixels"]:
                assert masks[c["hand_id"]][:, y, x].all()
                assert sum(m[:, y, x].any() for m in masks.values()) == 1

    json.dumps(result, allow_nan=False)


def test_wrapper_preserves_rejected_candidates_and_never_certifies_count():
    hands, masks = fixture()
    masks["b"] = masks["a"].copy()
    image = np.zeros((50, 50, 3), np.uint8)
    digest = image_digest(image)
    obs = dict(source="pixel_boundary_candidates", schema_version=1, image_sha256=digest,
             regions=[dict(candidates=[dict(id="tip", tip_xy=[10, 5], boundary_paths=[[[10, 5]], [[11, 5]]])])])
    prov = dict(image_sha256=digest, coordinate_space="original_image_pixels", checkpoint_sha256="f" * 64)
    result = assess_with_binding_evidence(image, obs, hands, masks, prov, [pose("p", [10, 35], [10, 20])])
    assert all(len(h["binding_candidates"]) == 1 for h in result["hands"])
    assert result["regions"][0]["candidates"][0]["ownership"]["reason"] == "tip_claimed_by_multiple_hands"
    assert result["observed_finger_count"] is None and not result["automatic_repair_trigger"]
    bad = dict(prov, image_sha256="bad")
    with pytest.raises(ValueError, match="이미지 근거"):
        assess_with_binding_evidence(image, obs, hands, masks, bad, [])


def test_empty_detection_retains_unknown():
    image = np.zeros((50, 50, 3), np.uint8)
    digest = image_digest(image)
    obs = dict(source="pixel_boundary_candidates", schema_version=1, image_sha256=digest, regions=[])
    prov = dict(image_sha256=digest, coordinate_space="original_image_pixels", checkpoint_sha256="f" * 64)
    result = assess_with_binding_evidence(image, obs, [], {}, prov, [])
    assert result["binding_evidence"]["state"] == "no_hand_detection"
    assert result["observed_finger_count"] is None

def test_two_disjoint_hands_inside_same_boxes_can_both_bind():
    hands, masks = fixture()
    result = observe_binding_evidence(hands, [
        pose("left", [10, 35], [10, 20]), pose("right", [35, 35], [35, 20])], masks)
    assert result["anchors"]["a"]["pose_slot"] == "left"
    assert result["anchors"]["b"]["pose_slot"] == "right"
    assert all(len(r["candidates"]) == 2 for r in result["poses"])


def test_collapsed_wrist_and_palm_not_connection_evidence():
    hands, masks = fixture()
    row = observe_binding_evidence(hands, [pose("p", [10, 20], [10, 20])], masks)["poses"][0]
    assert row["selected_hand_id"] is None
    assert row["candidates"][0]["connection"]["reason"] == "degenerate_anchor_direction"


def test_hand_without_pose_retains_explicit_missing_state():
    hands, masks = fixture()
    result = observe_binding_evidence(hands, [], masks)
    assert result["unclaimed_hand_ids"] == ["a", "b"] and result["anchors"] == {"a": None, "b": None}
