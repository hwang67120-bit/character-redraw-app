import copy
import pytest
from test_style_redraw_hand_overlap import record
from genai_lab.core.style_redraw_framing_review import review_arm_framing, plan_framing_repair, recheck_framing_repair

SHA = "a" * 64

def review(decision="crop_rejected", sha=SHA):
    return dict(candidate_sha256=sha, decision=decision, basis="사용자 해당 후보 판정")


def plan():
    return plan_framing_repair(review_arm_framing(record(), candidate_sha256=SHA, user_review=review()),
                               "Upper-body shot", "raise one hand")


def test_same_boundary_can_be_preserved_or_rejected_without_quality_approval():
    r = record()
    r["detections"][0]["box"][1] = 0
    warning = review_arm_framing(r)
    assert warning["state"] == "boundary_review_required" and not warning["crop_confirmed"]
    keep = review_arm_framing(r, candidate_sha256=SHA, user_review=review("crop_exception"))
    reject = review_arm_framing(r, candidate_sha256=SHA, user_review=review())
    assert keep["state"] == "crop_exception_preserve"
    assert plan_framing_repair(keep, "Full-body shot", "wave")["state"] == "not_requested"
    assert reject["state"] == "crop_repair_requested"
    assert not keep["user_quality_approved"] and not reject["automatic_repair_trigger"]


def test_missing_hand_is_not_absence_of_crop():
    r = record()
    r["arm_evidence"]["arms"][0]["matched_hands"] = []
    assert review_arm_framing(r)["state"] == "visibility_review_required"


@pytest.mark.parametrize("change", [
    lambda r:r.update(image_size=None),
    lambda r:r["arm_evidence"].update(person_count=2),
    lambda r:r["detections"][0].update(box=[0, 0, float("nan"), 300]),
    lambda r:r["arm_evidence"]["arms"][0].update(matched_hands=[-1]),
])
def test_malformed_evidence_cannot_enable_repair(change):
    r = record()
    change(r)
    evidence = review_arm_framing(r, candidate_sha256=SHA, user_review=review())
    assert evidence["reasons"]
    assert plan_framing_repair(evidence, "Full-body shot", "wave")["state"] == "blocked"


@pytest.mark.parametrize("bad", [None, "b" * 64, "bad"])
def test_review_is_bound_to_exact_image(bad):
    assert review_arm_framing(record(), candidate_sha256=bad, user_review=review())["state"] == "review_binding_invalid"


@pytest.mark.parametrize("frame,expected", [("Upper-body shot", "do not add unseen legs"),
    ("Cowboy shot", "do not add lower legs"), ("Full-body shot", "head-to-feet")])
def test_repair_preserves_framing_without_stretching(frame, expected):
    r = record()
    before = copy.deepcopy(r)
    p = plan_framing_repair(review_arm_framing(r, candidate_sha256=SHA, user_review=review()), frame, "raise one hand")
    assert p["state"] == "layout_review_required" and expected in p["instruction"]
    assert p["canvas_size"] == [500, 500] and r == before
    assert not any(p[x] for x in ("executable", "warp_pixels", "expand_canvas", "extend_unseen_body"))


def test_missing_action_does_not_invent_pose():
    r = review_arm_framing(record(), candidate_sha256=SHA, user_review=review())
    assert plan_framing_repair(r, "Full-body shot", None)["state"] == "blocked"


def test_raw_and_composite_must_both_be_checked():
    good = record()
    bad = copy.deepcopy(good)
    bad["detections"][0]["box"][1] = 0
    assert recheck_framing_repair(plan(), bad, good)["state"] == "blocked"
    assert recheck_framing_repair(plan(), good, bad)["state"] == "blocked"
    ok = recheck_framing_repair(plan(), good, good)
    assert ok["state"] == "boundary_clear_shape_review_required" and not ok["use_correction"]
    bad = copy.deepcopy(good)
    bad["image_size"] = [501, 500]
    assert "raw:canvas_changed" in recheck_framing_repair(plan(), bad, good)["reasons"]


def test_saved_anatomy_review_includes_framing_without_relaxing_gate():
    from genai_lab.core.style_redraw_anatomy import candidate_anatomy
    result = candidate_anatomy(dict(hands=2, anatomy=record()))
    assert "framing_review" in result and not result["automatic_correction_eligible"]
