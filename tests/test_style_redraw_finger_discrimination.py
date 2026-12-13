import copy
import pytest
from test_style_redraw_finger_semantics import views
from genai_lab.core.style_redraw_finger_ownership import image_digest
from genai_lab.core.style_redraw_finger_semantics import refine_semantic_discrimination

def run(rows, rgb):
    return refine_semantic_discrimination("r:6", image_digest(rgb), rows)

def test_gap_survives_uncertain_auxiliary_without_claiming_count():
    rgb, rows = views()
    for row in rows:
        row["fields"].update(kind="finger_gap", nail="not_visible", joint_fold="not_visible")

    rows[1]["fields"].update(nail="uncertain", joint_fold="uncertain")
    old = copy.deepcopy(rows)
    r = run(rows, rgb)
    assert r["baseline_state"] == "context_disagreement"
    assert r["kind_hypothesis"] == "finger_gap"
    assert not r["confirmed_finger"] and not r["count_eligible"]
    assert r["owner_hand_id"] is None and r["observed_finger_count"] is None
    assert not r["automatic_repair_trigger"] and rows == old

def test_same_wrong_tip_agreement_does_not_override_joint_evidence():
    rgb, rows = views()
    for row in rows:
        row["fields"]["joint_fold"] = "visible"

    r = run(rows, rgb)
    assert r["baseline_kind"] == "fingertip"
    assert r["state"] == "evidence_conflict"
    assert r["kind_hypothesis"] is None  # 관절로 재분류한 것도 아니다.

def test_compatible_tip_remains_hypothesis():
    rgb, rows = views()
    r = run(rows, rgb)
    assert r["kind_hypothesis"] == "fingertip" and not r["generalization_verified"]

@pytest.mark.parametrize("nail", ["not_visible", "uncertain"])
def test_side_view_without_nail_is_unknown_not_bad_hand(nail):
    rgb, rows = views()
    for row in rows:
        row["fields"]["nail"] = nail

    r = run(rows, rgb)
    assert r["kind_hypothesis"] is None
    assert r["reason"] == "terminal_evidence_insufficient_not_anatomical_failure"

def test_knuckle_needs_local_joint_evidence():
    rgb, rows = views()
    for row in rows:
        row["fields"].update(kind="knuckle", nail="not_visible", joint_fold="visible")

    assert run(rows, rgb)["kind_hypothesis"] == "knuckle"
    rows[1]["fields"]["joint_fold"] = "uncertain"
    assert run(rows, rgb)["kind_hypothesis"] is None

@pytest.mark.parametrize("kind", ["finger_gap", "non_hand", "knuckle"])
def test_nail_at_incompatible_target_is_conflict(kind):
    rgb, rows = views()
    for row in rows:
        row["fields"]["kind"] = kind

    assert run(rows, rgb)["state"] == "evidence_conflict"

def test_different_kind_does_not_choose_larger_crop():
    rgb, rows = views()
    rows[1]["fields"]["kind"] = "knuckle"
    assert run(rows, rgb)["reason"] == "target_kind_disagrees"

def test_failure_is_preserved():
    rgb, rows = views()
    rows[0].update(status="failed", fields=None)
    assert run(rows, rgb)["reason"] == "semantic_execution_or_response_failed"

def test_wrong_coordinates_rejected():
    rgb, rows = views()
    rows[1]["evidence"]["target_xy"] = [0, 0]
    with pytest.raises(ValueError):
        run(rows, rgb)

def test_non_hand_with_compatible_evidence():
    rgb, rows = views()
    for row in rows:
        row["fields"].update(kind="non_hand", nail="not_visible", joint_fold="not_visible",
                            palm_connection="uncertain")

    assert run(rows, rgb)["kind_hypothesis"] == "non_hand"

def test_occluded_connection_not_inferred_from_nail():
    rgb, rows = views()
    rows[1]["fields"]["palm_connection"] = "visible"
    r = run(rows, rgb)
    assert r["kind_hypothesis"] == "fingertip"
    assert r["auxiliary_consensus"]["palm_connection"]["value"] == "uncertain"
    assert r["owner_hand_id"] is None
