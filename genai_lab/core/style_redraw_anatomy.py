"""단일 캐릭터의 손·팔 검사 근거를 검토와 자동 보정에 연결한다. 인체 전체의 합격 판정은 아니다."""


def assess_hands(count):
    """검출 수로 과다·미확인·과다 미감지를 구분한다. 가려진 손을 누락으로 단정하지 않는다."""
    valid = isinstance(count, int) and not isinstance(count, bool) and count > 0
    state = "unassessed" if not valid else "excess_hands_suspected" if count > 2 else "no_excess_hands_detected"
    return _with_review_evidence(dict(state=state, hands=count, eligible_for_review=valid and count <= 2,
                evidence="hand_detector_count", user_quality_approved=False, automatic_correction_eligible=False,
                unassessed=["arm_attachment", "joint_structure", "body_proportions", "finger_shape"]))


WRISTS, KNEES, ANKLES, FOOT_POINTS = (4, 7), (9, 12), (10, 13), (18, 19, 20, 21, 22, 23)       # 관절 기록(points)의 번호
FOOT_JOINT_MIN = 0.5             # 이 점수 이상인 관절만 근거로 씀


def split_foot_detections(boxes, pose):
    """손 검출 상자 중 **발에 잡힌 것**을 가려낸다 → (손으로 셀 상자들, 발로 본 상자들).
    12/03: 맨발을 손 검출기가 손으로 잡아 손이 3개로 세어지고(K1 + 반바지 옷, 화면 맨 아래 오른발 자리), 후보 3장이 모두 빠져 실행 전체가 거절됐다.
    발로 보는 조건(모두 만족할 때만 — 하나라도 근거가 모자라면 손으로 둔다):
      ① 관절 기록에 사람이 한 명이고 양쪽 무릎이 보임, ② 상자 가운데가 발목·발 점 중 하나와 상자 대각선의 0.6배 안,
      ③ 상자 가운데가 두 무릎보다 아래, ④ 두 손목이 모두 보이고 가까운 손목까지의 거리가 발까지 거리의 3배 이상(손이 발을 만지는 자세는 빼지 않음)."""
    boxes = list(boxes or [])
    try:
        points, scores = pose["points"], pose["scores"]
        if len(points) != 1 or len(scores) != 1 or len(points[0]) <= max(ANKLES):
            return boxes, []

        points, scores = points[0], scores[0]
    except (KeyError, TypeError, IndexError):
        return boxes, []

    seen = lambda i: i < len(points) and float(scores[i]) >= FOOT_JOINT_MIN
    if not all(seen(i) for i in KNEES) or not all(seen(i) for i in WRISTS):
        return boxes, []

    foot_points = [points[i] for i in ANKLES + FOOT_POINTS if seen(i)]
    if not foot_points:
        return boxes, []

    knee_line = max(float(points[i][1]) for i in KNEES)
    hands, feet = [], []
    for item in boxes:
        x0, y0, x1, y1 = (float(v) for v in item[0])
        cx, cy, diagonal = (x0 + x1) / 2, (y0 + y1) / 2, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        to_foot = min(((cx - float(px)) ** 2 + (cy - float(py)) ** 2) ** 0.5 for px, py in foot_points)
        to_wrist = min(((cx - float(points[i][0])) ** 2 + (cy - float(points[i][1])) ** 2) ** 0.5 for i in WRISTS)
        is_foot = to_foot <= 0.6 * diagonal and cy > knee_line and to_wrist >= 3.0 * max(to_foot, 1.0)
        (feet if is_foot else hands).append(item)

    return hands, feet


def attach_arm_evidence(record, evidence):
    """검토와 자동 대체를 분리한다. 미확인 후보도 근거가 있으면 사용자가 볼 수 있으나 자동 채택하지 않는다."""
    result = dict(record, schema_version=2, arm_evidence=evidence,
                  automatic_correction_eligible=False, user_quality_approved=False)
    if record["state"] == "excess_hands_suspected":
        return _with_review_evidence(result)

    observed = evidence.get("person_count") == 1 and len(evidence.get("arms", [])) == 2
    if observed or record["eligible_for_review"]:
        consistent = observed and evidence.get("state") == "evidence_consistent" and not evidence.get("issues")
        result.update(state="limited_evidence_consistent" if consistent else "anatomy_review_required",
                      eligible_for_review=True,
                      automatic_correction_eligible=bool(consistent and record["eligible_for_review"]
                                                        and evidence.get("automatic_correction_eligible") is True))

    return _with_review_evidence(result)


def attach_finger_observation(record, observation):
    """현재 후보의 관찰 그래프를 추가한다. 모델 없는 경우 없는 손가락 근거를 만들지 않는다."""
    import copy
    return _with_review_evidence(dict(record, finger_observation=copy.deepcopy(observation)))


def candidate_anatomy(candidate):
    """이전 기록도 실제 검출 수로 다시 판단한다. 검사 없는 후보를 정상으로 승격하지 않는다."""
    result = assess_hands(candidate.get("hands"))

    # 과거 extra_hands는 원본보다 늘어난 수였다. 실제 수가 있으면 2개 상한을 우선한다.
    if candidate.get("hands") is None and candidate.get("extra_hands") is True:
        result.update(state="excess_hands_suspected", eligible_for_review=False)

    saved = candidate.get("anatomy") or {}
    if (result["state"] == "excess_hands_suspected" and isinstance(saved, dict)
            and saved.get("hands") == result["hands"]
            and "hand_location" in saved):
        result.update(hand_location=saved["hand_location"], detections=saved.get("detections", []),
                      foreground_box_count=saved.get("foreground_box_count"))

    if isinstance(saved, dict) and saved.get("schema_version") == 2 and saved.get("hands") == result["hands"]:
        # 재조회에서도 후보와 같은 캔버스의 손 위치를 전달해 복구 검토 요청을 다시 만든다.
        result.update(image_size=saved.get("image_size"), detections=saved.get("detections", []))
        result.update(finger_observation=saved.get("finger_observation"),
                      image_pixel_sha256=saved.get("image_pixel_sha256"))
        evidence = saved.get("arm_evidence")
        if isinstance(evidence, dict):
            result = attach_arm_evidence(result, evidence)

    return _with_review_evidence(result)


def gate_correction(decision, proposed):
    """특징/의상 점수 개선만으로 손 과다 또는 미확인 후보를 채택하지 않는다."""
    allowed = proposed.get("automatic_correction_eligible") is True and proposed["eligible_for_review"]
    return dict(decision, use_correction=bool(decision["use_correction"] and allowed),
                reason=decision["reason"] if allowed else proposed["state"], anatomy=proposed)



def require_reviewable(candidate):
    """선택·저장·합성 경계에서 같은 검사를 적용한다. 오류 원본 파일은 삭제하지 않는다."""
    result = candidate_anatomy(candidate)
    if not result["eligible_for_review"]:
        raise ValueError("손 과다 의심 또는 인체 검사 미확인 결과는 선택·저장·합성할 수 없습니다.")

    return _with_review_evidence(result)


# 원인 후보는 설명이며 오류 확정값이 아니다. 수치 임계값을 손가락 합격 판정에 쓰지 않는다.
_REVIEW_SIGNALS = {
    "collapsed_arm_chain": ("projection_uncertainty", "원근 단축 또는 관절 추정 오류를 구분하지 못함"),
    "arm_chain_length_imbalance": ("projection_uncertainty", "화면 길이 차이: 원근·가림 여부 확인 필요"),
    "arm_chain_unassessed": ("visibility_uncertainty", "팔 관절 근거 부족: 가림 또는 검출 실패 가능"),
    "hand_visibility_uncertain": ("visibility_uncertainty", "손이 가려졌는지 검출되지 않았는지 미확인"),
    "hand_pose_disagreement": ("detector_disagreement", "손 상자와 손목 위치 불일치: 추가 손 확정 아님"),
    "two_wrists_share_one_hand_detection": ("detector_disagreement", "손 겹침 또는 검출 상자 합쳐짐 확인 필요"),
    "arm_frame_boundary_risk": ("framing_uncertainty", "화면 경계 접근: 의도된 구도인지 잘림인지 미확인"),
    "pose_unavailable": ("inspection_failure", "관절 검사를 실행하지 못함"),
    "invalid_pose_evidence": ("inspection_failure", "관절 검사 자료 형식 오류"),
    "hand_detector_unavailable": ("inspection_failure", "손 검출 결과 없음"),
    "single_person_not_confirmed": ("inspection_uncertainty", "단일 인물 관절 대응 미확인"),
    "user_anatomy_rejection_not_cleared": ("user_report", "사용자가 지적한 인체 문제의 해소 미확인"),
    "correction_geometry_review_required": ("change_uncertainty", "보정 전후 배치 변경 또는 비교 근거 부족"),
}


# 사용자 화면 '인체 확인 필요' 표시(2026-11-26 사용자): 검사가 이상을 잡은 근거만 쓴다(팔 길이 불균형·손 위치 불일치·손 과다·사용자 지적).
# 가려짐·구도·검사 실패(visibility·framing·inspection)는 넣지 않는다 — 팔짱·뒷짐 같은 정상 자세까지 경고하지 않게. 표시만 하고 숨기지 않는다.
BODY_CHECK_CATEGORIES = ("projection_uncertainty", "detector_disagreement", "detector_suspicion", "user_report")


def body_check_reasons(anatomy):
    """후보 인체 기록 → 이상 감지 사유 문구 목록(없으면 빈 목록)."""
    review = (anatomy or {}).get("review_evidence") or {}
    return [
        f.get("message", f.get("code", ""))
        for f in review.get("findings", [])
        if f.get("category") in BODY_CHECK_CATEGORIES
    ]


def anatomy_review_evidence(record):
    """검출 사실·불확실성·사용자 지적을 구분한다. 기존 채택 조건을 완화하지 않는다.

    반환값은 검토 사유 설명이다. 오류 영역이나 손가락 형상을 찾은 결과가 아니므로
    이 기록만으로 국소 복구를 시작해서는 안 된다.
    """
    evidence = record.get("arm_evidence") or {}
    codes = set(evidence.get("issues") or [])
    findings = []
    count = record.get("hands")
    if type(count) is int and count > 2:
        findings.append(dict(code="excess_hand_detections", category="detector_suspicion",
                             message="손 상자가 2개보다 많음: 실제 손인지 배경 오탐인지 확인 필요"))
    elif type(count) is not int or count <= 0:
        codes.add("hand_detector_unavailable" if count is None else "hand_visibility_uncertain")

    if not evidence:
        codes.add("pose_unavailable")

    for code in sorted(codes):
        category, message = _REVIEW_SIGNALS.get(code, ("unclassified_evidence", "분류되지 않은 검사 근거: 직접 검토 필요"))
        findings.append(dict(code=code, category=category, message=message))

    user_reported = "user_anatomy_rejection_not_cleared" in codes
    return dict(schema_version=1,
                state="user_report_pending" if user_reported else "review_required" if findings else "limited_observation_only",
                findings=findings, detected_hand_boxes=count,
                confirmed_defects=[], user_reported_defect=user_reported,
                finger_shape="unassessed", crop_intent="unassessed",
                automatic_repair_trigger=False, user_quality_approved=False,
                next_action="localize_user_report_and_review" if user_reported else "inspect_visible_region" if findings else "review_fingers_visually",
                note="손 검출과 두 팔 골격은 손가락 정상 여부·여분 팔 부재를 증명하지 않는다.")


def _with_review_evidence(record):
    """저장·재조회·보정 후 검사마다 설명을 원시 근거에서 다시 만든다."""
    from genai_lab.core.style_redraw_hand_overlap import plan_hand_overlap
    from genai_lab.core.style_redraw_framing_review import review_arm_framing
    from genai_lab.core.style_redraw_finger_structure import assess_finger_structure
    finger = assess_finger_structure(record.get("finger_observation"),
                                    record.get("image_pixel_sha256"), record.get("hands"))
    result = dict(record, finger_structure=finger)
    review = anatomy_review_evidence(result)

    # 손가락 관찰이 없다는 이유로 기존 색 맞춤 정책을 바꾸지 않는다.
    # 실제 구조 오류 의심이 들어온 경우에만 자동 채택을 추가로 막는다.
    if finger["state"] == "structure_error_suspected":
        result.update(automatic_correction_eligible=False)
        if result.get("state") != "excess_hands_suspected":
            result["state"] = "anatomy_review_required"

        review["findings"].append(dict(code="finger_structure_suspected", category="detector_suspicion",
                                       message="손가락 개수 또는 연결 구조 오류 의심: 관찰 근거 확인 필요"))
        if review["state"] != "user_report_pending":
            review["state"] = "review_required"

        review["next_action"] = "review_finger_observation"

    review["finger_structure_state"] = finger["state"]
    return dict(result, review_evidence=review, hand_overlap_repair=plan_hand_overlap(result),
                framing_review=review_arm_framing(result))
