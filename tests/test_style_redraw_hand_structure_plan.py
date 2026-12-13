import copy
import pytest
from genai_lab.core.style_redraw_hand_structure_plan import build_hand_structure_plan

SHA = "a" * 64


def inputs():
    def joint(x, y):
        return dict(x=x, y=y, reliable=True, in_frame=True)

    record = dict(image_size=[1024, 1360], hands=2,
        detections=[dict(box=[510, 830, 705, 1080], confidence=.85),
                    dict(box=[320, 810, 515, 1070], confidence=.85)],
        arm_evidence=dict(person_count=1, issues=[], arms=[
            dict(side="left", joints=dict(wrist=joint(680, 1030), elbow=joint(900, 1090)), matched_hands=[0]),
            dict(side="right", joints=dict(wrist=joint(325, 1020), elbow=joint(140, 1090)), matched_hands=[1])]))
    args = dict(image_sha256=SHA, judgement=dict(image_sha256=SHA, connection_naturalness="user_pass"),
                object_box=[390, 737, 660, 1125], object_basis="prior reviewed manifest")
    return record, args


def test_records_observation_without_approving_size_or_inventing_depth():
    record, args = inputs()
    before = copy.deepcopy((record, args))
    plan = build_hand_structure_plan(record, **args)
    assert (record, args) == before
    assert plan["state"] == "structure_review_required"
    assert plan["hands"][0]["anatomical_side"] == "right"
    assert plan["hands"][1]["anatomical_side"] == "left"
    assert plan["hands"][0]["size"]["proposed_box_size_range_px"]["width"] == pytest.approx([165.75, 224.25])
    assert not plan["hands"][0]["size"]["enforce"]
    assert plan["hands"][0]["finger_joints"] is None
    assert plan["occlusion"]["hand_to_hand_depth_order"] == "unknown"
    assert not plan["executable"] and not plan["generation_condition_delivered"]


def test_visible_contact_does_not_imply_entire_hand_is_in_front():
    record, args = inputs()
    plan = build_hand_structure_plan(record, **args, visible_contact_order="visible_hand_patches_over_object")
    assert plan["occlusion"]["order_scope"] == "visible_contact_patches_only"
    assert plan["occlusion"]["order_status"] == "review_proposal"
    assert plan["occlusion"]["full_depth_geometry"] is None


@pytest.mark.parametrize("change", [
    lambda r, a: a["judgement"].update(image_sha256="b" * 64),
    lambda r, a: a["judgement"].update(connection_naturalness="user_fail"),
    lambda r, a: a.update(image_sha256="invalid"),
    lambda r, a: a.update(object_box=[-1, 0, 200, 200]),
    lambda r, a: a.update(object_box=[0, 0, 0, 200]),
    lambda r, a: a.update(object_basis=""),
    lambda r, a: a.update(size_tolerance=float("nan")),
    lambda r, a: a.update(size_tolerance=True),
    lambda r, a: a.update(visible_contact_order="left_hand_behind_right_hand"),
    lambda r, a: r["arm_evidence"]["arms"][1].update(matched_hands=[0]),
    lambda r, a: r["arm_evidence"]["arms"][0]["joints"]["wrist"].update(reliable=False),
    lambda r, a: r["arm_evidence"]["arms"][0]["joints"]["wrist"].update(x=325),
    lambda r, a: r["arm_evidence"].update(issues=["unknown_connection"]),
    lambda r, a: r["detections"][0].update(box=[0, 0, float("nan"), 1]),
    lambda r, a: r.update(hands=3),
])
def test_bad_or_ambiguous_evidence_blocks_without_execution(change):
    record, args = inputs()
    change(record, args)
    plan = build_hand_structure_plan(record, **args)
    assert plan["state"] == "blocked" and plan["reasons"]
    assert not plan["executable"] and not plan["automatic_adoption"]
