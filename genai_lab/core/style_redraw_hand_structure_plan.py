"""양손 구조 검토 자료를 만든다. 생성 조건이나 인체 정답으로 자동 채택하지 않는다."""
import math
import re

from genai_lab.core.style_redraw_hand_overlap import plan_hand_overlap


def _box(value, size):
    """상자 값이 유효하고 캔버스 안에 있는지 확인한다.

    입력: value — (x0, y0, x1, y1), size — (너비, 높이).
    반환: list — 같은 상자. 어긋나면 ValueError.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("가시 영역 상자가 필요합니다.")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise ValueError("상자 좌표가 유효하지 않습니다.")

    x0, y0, x1, y1 = value
    if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
        raise ValueError("상자가 캔버스 밖이거나 비어 있습니다.")

    return list(value)


def _size_observation(box, object_box, tolerance):
    """검출 상자 치수를 기록한다. 범위는 검토 여유이며 정상 손 크기 기준이 아니다."""
    width, height = box[2] - box[0], box[3] - box[1]
    object_width = object_box[2] - object_box[0]
    object_height = object_box[3] - object_box[1]
    return dict(
        observed_box_px=[width, height],
        proposed_box_size_range_px={
            "width": [width * (1 - tolerance), width * (1 + tolerance)],
            "height": [height * (1 - tolerance), height * (1 + tolerance)],
        },
        relative_to_object=[width / object_width, height / object_height],
        basis="detected_visible_bbox_not_full_hand_or_bone_length",
        tolerance=tolerance, tolerance_is_anatomical_rule=False,
        approved=False, enforce=False,
    )


def _hand_targets(record, overlap, object_box, tolerance):
    """팔 좌우와 화면 좌우를 구분하고 손목-검출 대응만 보존한다."""
    arms = record["arm_evidence"]["arms"]
    matches = [arm.get("matched_hands", []) for arm in arms]
    if (record.get("hands") != 2 or len(record["detections"]) != 2
            or any(len(match) != 1 for match in matches)
            or matches[0][0] == matches[1][0]):
        raise ValueError("두 손목과 두 손의 독립 대응이 확인되지 않았습니다.")

    if record["arm_evidence"].get("issues"):
        raise ValueError("팔 연결 검사에 미해결 문제가 있습니다.")

    ordered = sorted(arms, key=lambda arm: overlap["wrists"][arm["side"]][0])
    if abs(overlap["wrists"][ordered[0]["side"]][0] -
           overlap["wrists"][ordered[1]["side"]][0]) < 1:
        raise ValueError("화면 좌우 손목을 구분할 수 없습니다.")

    targets = []
    for screen_side, arm in zip(("screen_left", "screen_right"), ordered):
        side = arm["side"]
        box = _box(record["detections"][arm["matched_hands"][0]]["box"], record["image_size"])
        targets.append(dict(
            id=screen_side, anatomical_side=side,
            wrist_px=list(overlap["wrists"][side]), elbow_px=list(overlap["elbows"][side]),
            visible_detection_box_px=box,
            coordinate_basis="detector_observation_not_manual_joint_ground_truth",
            connection="own_elbow_to_own_wrist_to_own_hand",
            size=_size_observation(box, object_box, tolerance),
            finger_joints=None, hidden_geometry=None,
        ))

    return targets


def build_hand_structure_plan(record, *, image_sha256, judgement, object_box,
                              object_basis, visible_contact_order="unknown",
                              size_tolerance=0.15):
    """연결 통과 이미지의 관찰값을 계획으로 반환한다. 부족한 근거는 차단 사유로 남긴다.

    source SHA와 사용자 판정을 묶으며 입력을 변경하지 않는다. 실패 시에도
    executable=False로 반환하고 다른 이미지나 숨은 관절을 만들어 대체하지 않는다.
    """
    result = dict(schema=1, state="blocked", executable=False,
                  gpu_started=False, automatic_adoption=False, reasons=[])
    try:
        if not isinstance(image_sha256, str) or not re.fullmatch("[0-9a-f]{64}", image_sha256):
            raise ValueError("검증된 이미지 SHA256이 필요합니다.")
        if (judgement.get("image_sha256") != image_sha256
                or judgement.get("connection_naturalness") != "user_pass"):
            raise ValueError("대상 이미지와 연결 통과 판정이 일치하지 않습니다.")
        if (type(size_tolerance) not in (int, float) or not math.isfinite(size_tolerance)
                or not 0 < size_tolerance <= .5):
            raise ValueError("크기 검토 여유는 0 초과 0.5 이하여야 합니다.")
        if not isinstance(object_basis, str) or not object_basis.strip():
            raise ValueError("접촉 물체 영역의 출처가 필요합니다.")
        if visible_contact_order not in ("unknown", "visible_hand_patches_over_object"):
            raise ValueError("전체 손의 앞뒤 또는 숨은 손가락 순서는 확정하지 않습니다.")

        overlap = plan_hand_overlap(record, user_report="structure_planning_only", interaction="object_contact")
        if overlap["state"] != "region_review_required":
            raise ValueError("관찰 좌표 계획 불가: " + "; ".join(overlap["reasons"]))

        box = _box(object_box, record["image_size"])
        targets = _hand_targets(record, overlap, box, size_tolerance)
        result.update(
            state="structure_review_required", source_sha256=image_sha256,
            canvas_size=list(record["image_size"]), hands=targets,
            object=dict(box_px=box, basis=object_basis, kind="book",
                        outline_confirmed=False, boundary_action="review_before_guide"),
            occlusion=dict(
                visible_contact_order=visible_contact_order,
                order_status="unknown" if visible_contact_order == "unknown" else "review_proposal",
                order_scope="visible_contact_patches_only",
                hand_to_hand_depth_order="unknown",
                hidden_fingers="leave_unspecified_do_not_force_five_visible",
                contact_points=None, full_depth_geometry=None,
            ),
            user_approved_scope=["connection_naturalness"],
            unassessed=["hand_size", "finger_shape", "hidden_geometry", "contact_boundary",
                        "hand_to_hand_depth_order", "guide_effect"],
            next_step="review_structure_then_build_separate_guide",
            generation_condition_delivered=False,
        )
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        result["reasons"].append(str(error))

    return result
