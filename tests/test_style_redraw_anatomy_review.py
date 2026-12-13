"""판정 설명의 과신·원근 오판을 막는 CPU 회귀. 실제 손가락 형상 분류 시험은 아니다."""
import copy
import pytest
from genai_lab.core.style_redraw_anatomy import assess_hands, attach_arm_evidence, candidate_anatomy, anatomy_review_evidence


def evidence(issues=()):
    return dict(state="needs_review" if issues else "evidence_consistent", issues=list(issues),
                arms=[dict(side="left"), dict(side="right")], person_count=1,
                automatic_correction_eligible=not issues)


@pytest.mark.parametrize("code,category", [
    ("collapsed_arm_chain", "projection_uncertainty"),
    ("arm_chain_length_imbalance", "projection_uncertainty"),
    ("hand_visibility_uncertain", "visibility_uncertainty"),
    ("arm_chain_unassessed", "visibility_uncertainty"),
    ("arm_frame_boundary_risk", "framing_uncertainty"),
    ("hand_pose_disagreement", "detector_disagreement"),
    ("two_wrists_share_one_hand_detection", "detector_disagreement"),
    ("pose_unavailable", "inspection_failure"),
    ("invalid_pose_evidence", "inspection_failure"),
    ("hand_detector_unavailable", "inspection_failure"),
    ("single_person_not_confirmed", "inspection_uncertainty"),
    ("correction_geometry_review_required", "change_uncertainty"),
    ("unknown_new_signal", "unclassified_evidence"),
])
def test_uncertainty_is_not_confirmed_defect_or_repair_order(code, category):
    a = attach_arm_evidence(assess_hands(2), evidence([code]))
    r = a["review_evidence"]
    assert r["findings"][0]["category"] == category
    assert not r["confirmed_defects"] and not r["automatic_repair_trigger"]
    assert not a["automatic_correction_eligible"]
    assert r["crop_intent"] == "unassessed" and r["finger_shape"] == "unassessed"


def test_extra_box_not_claimed_as_extra_real_hand():
    a = attach_arm_evidence(assess_hands(3), evidence(["hand_pose_disagreement"]))
    r = a["review_evidence"]
    assert r["findings"][0]["code"] == "excess_hand_detections"
    assert not r["confirmed_defects"] and not r["automatic_repair_trigger"]
    assert not a["eligible_for_review"]  # 기존 저장/색 맞춤 규칙 유지


def test_consistent_pose_does_not_prove_finger_shape():
    a = attach_arm_evidence(assess_hands(2), evidence())
    assert a["automatic_correction_eligible"]  # 기존 색 맞춤 조건 유지
    r = a["review_evidence"]
    assert r["state"] == "limited_observation_only"
    assert r["finger_shape"] == "unassessed" and not r["automatic_repair_trigger"]
    assert not r["user_quality_approved"]


def test_user_report_is_not_automatically_cleared_or_machine_confirmed():
    a = attach_arm_evidence(assess_hands(2), evidence(["user_anatomy_rejection_not_cleared"]))
    r = a["review_evidence"]
    assert r["state"] == "user_report_pending" and r["user_reported_defect"]
    assert not r["confirmed_defects"] and not a["automatic_correction_eligible"]


def test_saved_fake_summary_is_recomputed_from_evidence():
    a = attach_arm_evidence(assess_hands(2), evidence(["arm_frame_boundary_risk"]))
    a["review_evidence"] = dict(state="passed", automatic_repair_trigger=True)
    b = candidate_anatomy(dict(hands=2, anatomy=a))
    assert b["review_evidence"]["state"] == "review_required"
    assert not b["review_evidence"]["automatic_repair_trigger"]


def test_new_evidence_replaces_stale_review_reason():
    a = attach_arm_evidence(assess_hands(2), evidence(["arm_frame_boundary_risk"]))
    b = attach_arm_evidence(a, evidence(["hand_visibility_uncertain"]))
    assert [f["code"] for f in b["review_evidence"]["findings"]] == ["hand_visibility_uncertain"]


def test_summary_does_not_mutate_source():
    a = attach_arm_evidence(assess_hands(2), evidence())
    before = copy.deepcopy(a)
    anatomy_review_evidence(a)
    assert a == before


@pytest.mark.parametrize("count", [None, 0, False, -1])
def test_missing_count_cannot_trigger_anatomy_repair(count):
    a = assess_hands(count)
    assert not a["review_evidence"]["automatic_repair_trigger"]
    assert not a["review_evidence"]["confirmed_defects"]


def test_ui_explains_projection_uncertainty_without_quality_approval(tmp_path):
    import json
    from PIL import Image
    from genai_lab.core.style_redraw_results import StyleRedrawResults

    record = attach_arm_evidence(assess_hands(2), evidence(["collapsed_arm_chain"]))
    path = tmp_path / "result-seed42.png"
    Image.new("RGB", (100, 100)).save(path)
    metadata = dict(candidates=[dict(file=path.name, seed=42, hands=2, anatomy=record)])
    (tmp_path / "generation.json").write_text(json.dumps(metadata), encoding="utf-8")
    result = StyleRedrawResults(dict(state="review_pending", candidates=[str(path)]))
    assert "원근 단축 또는 관절 추정 오류를 구분하지 못함" in result.head_notice
    assert "자동 보정 채택 보류" in result.head_notice
    assert result.status == "awaiting_user_review" and result.approved_sha is None
