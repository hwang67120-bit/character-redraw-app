"""겹친 양손의 공동 검토 영역과 복구 후 재검사 계약. 검출을 품질 승인으로 바꾸지 않는다."""
import math
from PIL import Image, ImageDraw


def _point(joint, size):
    """관절 기록에서 좌표를 꺼낸다.

    입력: joint — 관절 기록, size — (너비, 높이).
    반환: [x, y]. 믿을 수 없거나 화면 밖이면 ValueError(보이지 않는 팔을 추정하지 않는다).
    """
    if not joint.get("reliable") or not joint.get("in_frame"):
        raise ValueError("손목/팔꿈치 위치 미확인: 보이지 않는 팔을 추정하지 않습니다.")

    x, y = joint.get("x"), joint.get("y")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)):
        raise ValueError("관절 좌표 오류")
    if not (0 <= x < size[0] and 0 <= y < size[1]):
        raise ValueError("관절이 화면 밖입니다.")

    return [x, y]


def _bounds(points, margin, size):
    """점들을 감싸는 상자에 여유를 더한다.

    입력: points — (x, y) 목록, margin — 여유(픽셀), size — (너비, 높이).
    반환: [x0, y0, x1, y1]. 여유가 화면 밖으로 나가면 ValueError(자동으로 넓히지 않는다).
    """
    box = [math.floor(min(p[0] for p in points)) - margin, math.floor(min(p[1] for p in points)) - margin,
           math.ceil(max(p[0] for p in points)) + margin, math.ceil(max(p[1] for p in points)) + margin]
    if box[0] < 0 or box[1] < 0 or box[2] > size[0] or box[3] > size[1]:
        raise ValueError("양손 영역의 여유가 화면 밖입니다. 자동 확장하지 않습니다.")

    return box


def plan_hand_overlap(record, *, user_report=None, interaction=None):
    """한 후보의 양손/손목을 묶는다. 사용자 위치 확정 전에는 실행 가능한 마스크가 아니다."""
    result = dict(state="not_requested", automatic_repair_trigger=False, executable=False,
                  user_quality_approved=False, finger_shape="unassessed", reasons=[])
    evidence = record.get("arm_evidence") or {}
    if "two_wrists_share_one_hand_detection" not in evidence.get("issues", []) and not user_report:
        return result

    result.update(state="blocked", user_report=user_report, interaction=interaction,
                  repair_kind="paired_hands_and_wrist_connections")
    try:
        size = record.get("image_size")
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) != int or v <= 0 for v in size):
            raise ValueError("후보 캔버스 크기 미확인")

        arms = evidence.get("arms", [])
        if evidence.get("person_count") != 1 or len(arms) != 2 or {a.get("side") for a in arms} != {"left", "right"}:
            raise ValueError("한 사람의 좌우 팔 대응 미확인")

        wrists = {a["side"]: _point(a["joints"]["wrist"], size) for a in arms}
        elbows = {a["side"]: _point(a["joints"]["elbow"], size) for a in arms}
        indices = sorted(set(i for a in arms for i in a.get("matched_hands", [])))
        detections = record.get("detections", [])
        if not indices:
            raise ValueError("겹친 손 영역을 특정할 손 검출이 없습니다.")

        points = list(wrists.values())
        for i in indices:
            if type(i) != int or not 0 <= i < len(detections):
                raise ValueError("손 검출 대응 번호 오류")

            d = detections[i]
            box = d.get("box", [])
            confidence = d.get("confidence")
            if (type(confidence) not in (int, float) or not math.isfinite(confidence) or not .35 <= confidence <= 1
                    or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
                raise ValueError("손 검출 좌표/신뢰도 미확인")

            x0, y0, x1, y1 = box
            if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
                raise ValueError("손 검출 상자 범위 오류")

            points.extend([[x0, y0], [x1, y1]])

        margin = max(8, math.ceil(min(size) * .025))
        edit = _bounds(points, margin, size)
        context = _bounds(points + list(elbows.values()), margin, size)
        if (edit[2] - edit[0]) * (edit[3] - edit[1]) / (size[0] * size[1]) > .35:
            raise ValueError("양손 영역이 화면의 35%를 넘습니다.")

        result.update(state="region_review_required", canvas_size=list(size), proposed_edit_box=edit,
                      context_box=context, wrists=wrists, elbows=elbows, hand_detection_indices=indices,
                      interaction_review_required=True,
                      reference_policy="original_identity_and_garment_only; sanitize_repair_canvas_and_drop_masked_tokens",
                      recheck=["raw_and_composite", "distinct_wrist_connections", "no_shared_detection",
                               "finger_shape_visual_review", "object_occlusion_review", "outside_mask_exact",
                               "identity_garment_style_regression"],
                      note="영역은 검토 제안이다. 손의 앞뒤/접촉 물체/보호 영역 확인 후 기존 국소 복구기에 전달한다.")
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        result["reasons"].append(str(error))

    return result


def overlap_proposal_mask(plan):
    """검토용 마스크만 반환한다. 실행 승인이나 물체 경계 검출을 의미하지 않는다."""
    if plan.get("state") != "region_review_required" or plan.get("executable") is not False:
        raise ValueError("검토 가능한 양손 영역이 없습니다.")

    mask = Image.new("L", tuple(plan["canvas_size"]))
    x0, y0, x1, y1 = plan["proposed_edit_box"]
    ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
    return mask


def recheck_hand_overlap(plan, after):
    """보정 후에도 합쳐진 검출/연결 미확인을 차단한다. 정상 손가락 판정은 하지 않는다."""
    result = dict(state="blocked", use_correction=False, user_quality_approved=False, reasons=[])
    if plan.get("state") != "region_review_required" or after.get("image_size") != plan.get("canvas_size"):
        return dict(result, reasons=["plan_or_canvas_mismatch"])

    observed = plan_hand_overlap(after, user_report="post_repair_connection_check", interaction=plan.get("interaction"))
    if observed["state"] != "region_review_required":
        return dict(result, reasons=["connections_unassessed"], observation=observed)

    arms = after["arm_evidence"]["arms"]
    matches = [a.get("matched_hands", []) for a in arms]
    if any(len(m) != 1 for m in matches) or matches[0][0] == matches[1][0]:
        result["reasons"].append("hands_not_uniquely_connected")
    if after.get("hands") != 2 or len(after.get("detections", [])) != 2:
        result["reasons"].append("hand_count_requires_review")
    if after["arm_evidence"].get("issues"):
        result["reasons"].append("arm_evidence_requires_review")
    if not result["reasons"]:
        result["state"] = "connections_observed_shape_review_required"

    return result
