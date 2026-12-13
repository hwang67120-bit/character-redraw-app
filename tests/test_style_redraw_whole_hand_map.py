import copy
import pytest
from genai_lab.core.style_redraw_whole_hand_map import build_whole_hand_map

SHA = "a" * 64

def evidence(indices=range(21), candidates=6):
    pose = dict(image_sha256=SHA, hands=[dict(person_index=0, model_hand_slot="slot_0",
        landmarks=[dict(index=i, xy_pixels=[i + 1., i + 2.], score=.99, in_frame=True) for i in indices])])
    boundary = dict(image_sha256=SHA, regions=[dict(id="r", candidates=[
        dict(id=str(i), tip_xy=[i + 1., 2.]) for i in range(candidates)])])
    return pose, boundary

def test_complete_template_does_not_prove_five_digits_or_visibility():
    result = build_whole_hand_map(*evidence(), SHA)
    assert len(result["model_hands"][0]["nodes"]) == 21
    assert len(result["model_hands"][0]["edges"]) == 20
    assert result["observed_finger_count"] is None
    assert all(n["visibility"] == "unknown" for n in result["model_hands"][0]["nodes"])
    assert not result["automatic_repair_trigger"]

def test_unbounded_extra_candidates_not_snapped_or_deleted():
    result = build_whole_hand_map(*evidence(candidates=30), SHA)
    assert len(result["boundary_candidates"]) == 30
    assert all(n["hand_id"] is None and n["digit"] is None for n in result["boundary_candidates"])

def test_missing_joint_breaks_edges_and_is_not_filled():
    result = build_whole_hand_map(*evidence([0, 5, 7, 8]), SHA)
    edges = result["model_hands"][0]["edges"]
    assert [(e["start"], e["end"]) for e in edges] == [(0, 5), (7, 8)]
    assert 6 in result["model_hands"][0]["missing_indices"]

@pytest.mark.parametrize("which", ["pose", "boundary", "annotation"])
def test_cross_image_evidence_rejected(which):
    pose, boundary = evidence()
    annotation = dict(image_sha256=SHA, target_xy=[1, 2], review_status="user_confirmed")
    {"pose": pose, "boundary": boundary, "annotation": annotation}[which]["image_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="SHA"):
        build_whole_hand_map(pose, boundary, SHA, [annotation])

def test_user_identity_not_copied_to_nearest_model_point():
    pose, boundary = evidence()
    annotation = dict(image_sha256=SHA, target_xy=[1, 2], review_status="user_confirmed",
                      digit="middle", kind="fingertip")
    original = copy.deepcopy((pose, boundary, annotation))
    result = build_whole_hand_map(pose, boundary, SHA, [annotation])
    assert result["user_annotations"][0]["linked_model_node"] is None
    assert result["user_annotations"][0]["digit"] == "middle"
    assert (pose, boundary, annotation) == original

def test_invalid_coordinate_rejected():
    pose, boundary = evidence()
    pose["hands"][0]["landmarks"][0]["xy_pixels"] = [float("nan"), 1]
    with pytest.raises(ValueError):
        build_whole_hand_map(pose, boundary, SHA)

def test_no_pose_remains_unavailable_with_candidates():
    _, boundary = evidence()
    result = build_whole_hand_map(dict(image_sha256=SHA, hands=[]), boundary, SHA)
    assert result["state"] == "pose_unavailable"
    assert len(result["boundary_candidates"]) == 6
