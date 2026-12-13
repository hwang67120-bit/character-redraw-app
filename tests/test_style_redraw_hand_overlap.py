import copy
import pytest
from genai_lab.core.style_redraw_hand_overlap import plan_hand_overlap, overlap_proposal_mask, recheck_hand_overlap
from genai_lab.core.style_redraw_anatomy import candidate_anatomy


def record():
    def joint(x, y):
        return dict(x=x, y=y, reliable=True, in_frame=True)

    return dict(image_size=[500, 500], hands=2, schema_version=2,
        detections=[dict(box=[170, 220, 250, 280], confidence=.9), dict(box=[230, 220, 310, 280], confidence=.9)],
        arm_evidence=dict(person_count=1, state="needs_review", issues=["two_wrists_share_one_hand_detection"], arms=[
            dict(side="left", joints=dict(wrist=joint(190, 260), elbow=joint(120, 290)), matched_hands=[0]),
            dict(side="right", joints=dict(wrist=joint(290, 260), elbow=joint(380, 290)), matched_hands=[0, 1])]))


def test_proposal_contains_both_wrists_and_never_executes():
    r = record()
    before = copy.deepcopy(r)
    p = plan_hand_overlap(r, interaction="holding a book")
    assert r == before and p["state"] == "region_review_required"
    mask = overlap_proposal_mask(p)
    for point in p["wrists"].values():
        assert mask.getpixel(tuple(point)) == 255

    assert not p["executable"] and not p["automatic_repair_trigger"]
    assert p["interaction_review_required"] and p["finger_shape"] == "unassessed"


@pytest.mark.parametrize("change", [
    lambda r:r.update(image_size=None),
    lambda r:r["arm_evidence"].update(person_count=2),
    lambda r:r["arm_evidence"]["arms"][0]["joints"]["wrist"].update(reliable=False),
    lambda r:r["arm_evidence"]["arms"][0]["joints"]["wrist"].update(x=-1),
    lambda r:r["detections"][0].update(box=[0, 0, 250, 280]),
    lambda r:r["detections"][0].update(confidence=float("nan")),
    lambda r:r["arm_evidence"]["arms"][0].update(matched_hands=[-1]),
])
def test_uncertain_geometry_blocks_without_inventing_limbs(change):
    r = record()
    change(r)
    p = plan_hand_overlap(r)
    assert p["state"] == "blocked" and p["reasons"] and not p["executable"]


def test_normal_no_signal_is_not_edited():
    r = record()
    r["arm_evidence"]["issues"] = []
    assert plan_hand_overlap(r)["state"] == "not_requested"


def test_recheck_never_counts_two_boxes_as_finger_success():
    r = record()
    p = plan_hand_overlap(r)
    assert recheck_hand_overlap(p, r)["state"] == "blocked"
    r["arm_evidence"]["issues"] = []
    r["arm_evidence"]["arms"][1]["matched_hands"] = [1]
    result = recheck_hand_overlap(p, r)
    assert result["state"] == "connections_observed_shape_review_required"
    assert not result["use_correction"] and not result["user_quality_approved"]


def test_new_anatomy_record_has_request_without_gate_relaxation():
    from genai_lab.core.style_redraw_anatomy import _with_review_evidence
    r = record()
    r.update(state="anatomy_review_required", eligible_for_review=True, automatic_correction_eligible=False)
    out = _with_review_evidence(r)
    assert out["hand_overlap_repair"]["state"] == "region_review_required"
    assert not out["automatic_correction_eligible"]


def test_saved_candidate_rebuild_keeps_overlap_geometry():
    r = record()
    result = candidate_anatomy(dict(hands=2, anatomy=r))
    assert result["hand_overlap_repair"]["state"] == "region_review_required"
    assert result["image_size"] == [500, 500]
    assert not result["automatic_correction_eligible"]


def test_worker_attaches_geometry_before_request(tmp_path, monkeypatch):
    import numpy as np
    from genai_lab.app.workers import style_redraw_worker as w
    from genai_lab.core import style_redraw_arm_evidence as a
    r = record()
    monkeypatch.setattr(w, "observe_arm_poses", lambda *args:[{}])
    monkeypatch.setattr(w, "hand_detections", lambda *args:[[(d["box"], 0, d["confidence"]) for d in r["detections"]]])
    monkeypatch.setattr(a, "assess_arm_evidence", lambda *args:r["arm_evidence"])
    result = w.inspect_anatomy(tmp_path, [np.zeros((500, 500, 3), dtype=np.uint8)], {}, "cpu-test")
    assert result[0]["hand_overlap_repair"]["state"] == "region_review_required"
    assert (tmp_path / "anatomy-cpu-test.json").is_file()
