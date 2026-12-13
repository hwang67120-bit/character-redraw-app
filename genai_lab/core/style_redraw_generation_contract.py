"""원래 자세 생성에 선택적으로 거는 제약과 보수적인 결과 검토."""
from genai_lab.core.style_redraw_prompt import initial_arm_proportions

STRUCTURE = (
    "Correct anatomy, consistent original body proportions. "
    "Each visible arm connects its own shoulder, elbow, wrist and hand in one continuous chain. "
    "Preserve the original arm count, pose, grip and natural occlusion; never keep duplicate limb positions. "
    "Hands and fingers follow the original pose, with anatomically correct finger structure; "
    "do not expose hidden fingers or invent off-frame hands or feet. "
    "Keep each held object attached to the same original gripping hand; never float it or add a hand to hold it. "
    "Fit clothing to the original body without changing its shape. "
    "Straps connect to the bodice at the shoulders; sleeves follow the existing arms and their bends."
)


def build_original_pose_prompt(prompt):
    """공통 관계 문단 하나를 더한다. 원래 옷·몸 지시는 그대로 둔다."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("비어 있지 않은 직접 생성 프롬프트가 필요합니다.")

    block = initial_arm_proportions(None) + " " + STRUCTURE
    if block in prompt:
        return prompt

    return prompt.rstrip() + " " + block


def review_generation(record, *, user_reported_errors=()):
    """검출 성공을 인체 승인으로 바꾸지 않고 채택을 제한한다."""
    if not isinstance(record, dict):
        record = {}

    findings = list(user_reported_errors)
    count = record.get("hands")
    if type(count) is not int or count <= 0:
        findings.append("hand_evidence_missing")
    elif count > 2:
        findings.append("excess_hands_suspected")

    arm = record.get("arm_evidence") or {}
    findings.extend(arm.get("issues") or [])
    if arm.get("state") != "evidence_consistent":
        findings.append("arm_connections_unverified")
    if record.get("finger_structure", {}).get("state") == "structure_error_suspected":
        findings.append("finger_structure_suspected")
    if not record.get("eligible_for_review", False):
        findings.append("existing_review_gate_not_passed")

    findings = list(dict.fromkeys(findings))
    return {
        "state": "held_for_review" if findings else "visual_review_required",
        "findings": findings,
        "automatic_adoption_allowed": False,
        "user_quality_approved": False,
        "unverified": ["hand_object_contact", "garment_attachment", "complete_anatomy"],
        "policy": "preserve_raw_output_never_treat_detector_result_as_quality_pass",
    }
