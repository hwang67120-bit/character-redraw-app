"""경계 접근·미검출·사용자 잘림 판정을 분리한다. 픽셀 변형이나 자동 보정은 하지 않는다."""
import math


def _valid_sha(value):
    """SHA-256 글 모양인지 본다.

    입력: value — 아무 값.
    반환: bool — 소문자 16진수 64자면 True.
    """
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def review_arm_framing(record, *, candidate_sha256=None, user_review=None):
    """판정은 같은 이미지 SHA에만 적용한다. 잘림 예외는 전체 인체 합격이 아니다."""
    result = dict(state="unassessed", automatic_repair_trigger=False, use_correction=False,
                user_quality_approved=False, crop_confirmed=False, sides=[], reasons=[])
    try:
        size = record.get("image_size")
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) != int or v <= 0 for v in size):
            raise ValueError("canvas_unavailable")

        evidence = record.get("arm_evidence") or {}
        arms = evidence.get("arms", [])
        if evidence.get("person_count") != 1 or len(arms) != 2 or {a.get("side") for a in arms} != {"left", "right"}:
            raise ValueError("arm_correspondence_unavailable")

        detections = record.get("detections", [])
        for arm in arms:
            gaps = []
            edges = set()
            observed = []
            for name in ("elbow", "wrist"):
                j = arm["joints"][name]
                x, y = j.get("x"), j.get("y")
                if not j.get("reliable") or any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)):
                    gaps.append(name)
                    continue

                observed.append(dict(joint=name, x=x, y=y))
                edges.update(edge for edge, d in (("left", x / size[0]), ("right", 1 - x / size[0]),
                    ("top", y / size[1]), ("bottom", 1 - y / size[1])) if d < .04)

            matched = arm.get("matched_hands", [])
            if not matched:
                gaps.append("hand_not_detected")

            for index in matched:
                if type(index) != int or not 0 <= index < len(detections):
                    raise ValueError("hand_index_invalid")

                d = detections[index]
                b = d.get("box", [])
                c = d.get("confidence")
                if (len(b) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in b)
                    or type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1):
                        raise ValueError("hand_box_invalid")

                x0, y0, x1, y1 = b
                if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
                    raise ValueError("hand_box_outside")
                if c < .35:
                    gaps.append("hand_confidence_low")
                    continue

                edges.update(edge for edge, d in (("left", x0 / size[0]), ("right", 1 - x1 / size[0]),
                    ("top", y0 / size[1]), ("bottom", 1 - y1 / size[1])) if d <= .01)

            result["sides"].append(
                dict(side=arm["side"], edges=sorted(edges), unassessed=gaps, observed_joints=observed)
            )

        risk = any(s["edges"] for s in result["sides"])
        missing = any(s["unassessed"] for s in result["sides"])
        result.update(state="boundary_review_required" if risk else "visibility_review_required" if missing else "no_boundary_evidence",
                      canvas_size=list(size), candidate_sha256=candidate_sha256)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        result["reasons"].append(str(error))

    if user_review is not None:
        if (not isinstance(user_review, dict) or not _valid_sha(candidate_sha256)
                or user_review.get("candidate_sha256") != candidate_sha256
                or user_review.get("decision") not in ("crop_rejected", "crop_exception")
                or not isinstance(user_review.get("basis"), str) or not user_review["basis"].strip()):
            return dict(
                result,
                state="review_binding_invalid",
                reasons=result["reasons"] + ["user_review_not_bound_to_candidate"]
            )

        result["user_review"] = dict(user_review)
        result["state"] = "crop_repair_requested" if user_review["decision"] == "crop_rejected" else "crop_exception_preserve"
        result["crop_confirmed"] = user_review["decision"] == "crop_rejected"

    return result


def plan_framing_repair(review, framing, scene):
    """잘림 거절 때만 재배치 지시를 준비한다. 관절 좌표 이동/리사이즈/숨은 팔다리 복원은 하지 않는다."""
    result = dict(state="not_requested", executable=False, warp_pixels=False, expand_canvas=False,
                extend_unseen_body=False, automatic_repair_trigger=False, user_quality_approved=False)
    if review["state"] != "crop_repair_requested":
        return result
    if review.get("reasons") or not review.get("canvas_size"):
        return dict(result, state="blocked", reason="localize_visible_arm_first")
    if not isinstance(scene, str) or not scene.strip():
        return dict(result, state="blocked", reason="requested_action_unavailable")
    if not isinstance(framing, str):
        return dict(result, state="blocked", reason="framing_unavailable")

    if framing.startswith("Upper-body"):
        crop = "Keep the original upper-body crop; do not add unseen legs or feet."
    elif framing.startswith("Cowboy"):
        crop = "Keep head-to-mid-thigh framing; do not add lower legs or feet."
    elif framing.startswith("Full-body"):
        crop = "Keep head-to-feet framing and the character's proportions."
    else:
        return dict(result, state="blocked", reason="framing_unavailable")

    return dict(result, state="layout_review_required", canvas_size=review["canvas_size"],
        source_sha256=review["candidate_sha256"], original_scene=scene, original_framing=framing,
        instruction=(crop + " Redraw the affected arm as a connected shoulder-elbow-wrist-hand chain within this canvas. "
            "Keep the requested action; adjust its bend and placement, not limb length. Leave room around visible "
            "elbows and the complete visible hand contour. Preserve intentional occlusion; do not invent hidden limbs."),
        pending=["affected_arm_and_edit_mask", "face_garment_protection", "raw_and_composite_review"],
        reference_policy="failed_candidate_is_evidence_not_identity_reference")


def recheck_framing_repair(plan, raw, composite):
    """raw와 합성본 모두 경계/미확인을 검사한다. 경고 소실만으로 손가락 합격을 선언하지 않는다."""
    result = dict(state="blocked", use_correction=False, user_quality_approved=False, reasons=[])
    if plan.get("state") != "layout_review_required":
        return dict(result, reasons=["plan_not_ready"])

    for name, record in (("raw", raw), ("composite", composite)):
        evidence = review_arm_framing(record)
        result[name] = evidence
        if record.get("image_size") != plan["canvas_size"]:
            result["reasons"].append(name + ":canvas_changed")
        if evidence["state"] != "no_boundary_evidence":
            result["reasons"].append(name + ":boundary_or_visibility_unresolved")

    if not result["reasons"]:
        result["state"] = "boundary_clear_shape_review_required"

    return result
