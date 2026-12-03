"""계획된 손 전체가 국소 수정 범위 안에 있는지 검사한다. 인체 정상 판정은 아니다."""
import math
import numpy as np
from PIL import Image


def _mask_pixels(image, size):
    """마스크 그림이 맞는 크기·형식인지 확인하고 배열로 준다.

    입력: image — L 모드 PIL 그림, size — (너비, 높이).
    반환: numpy 배열. 크기나 모드가 다르면 ValueError.
    """
    if not isinstance(image, Image.Image) or image.mode != "L" or image.size != size:
        raise ValueError("마스크 크기·모드가 후보와 다릅니다.")

    return np.asarray(image)


def _hand_rectangle(target, size):
    """손 상자와 여유를 확인해 정수 상자 두 개를 만든다.

    입력: target — {"box": 보이는 손 전체 상자, "margin_pixels": 여유}, size — (너비, 높이).
    반환: (core, padded) — 손 상자와 여유를 더한 상자. 캔버스 밖이면 ValueError(자동으로 잘라 맞추지 않는다).
    """
    box = target.get("box")
    margin = target.get("margin_pixels")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("보이는 손 전체의 예상 상자가 필요합니다.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        raise ValueError("손 상자 좌표가 유효하지 않습니다.")
    if type(margin) is not int or not 1 <= margin <= max(size):
        raise ValueError("손 주위 여유 공간을 양의 정수 픽셀로 지정해야 합니다.")

    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
        raise ValueError("보이는 손 전체가 캔버스 안에 있지 않습니다. 자동으로 잘라 맞추지 않습니다.")

    core = (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))
    padded = (core[0] - margin, core[1] - margin, core[2] + margin, core[3] + margin)
    if padded[0] < 0 or padded[1] < 0 or padded[2] > size[0] or padded[3] > size[1]:
        raise ValueError("손의 여유 공간이 캔버스 밖입니다. 구도를 다시 검토해야 합니다.")

    return core, padded


def _slice(box):
    """상자를 배열 자르기용 값으로 바꾼다.

    입력: box — (x0, y0, x1, y1).
    반환: (행 slice, 열 slice).
    """
    return (slice(box[1], box[3]), slice(box[0], box[2]))


def inspect_hand_space(size, hard_mask, blend_mask, plan, *, protected_mask=None):
    """명시한 손 계획을 검사하고 차단·미평가를 반환한다. 마스크를 늘리지는 않는다."""
    result = dict(state="blocked", targets=[], reasons=[], anatomy_assessed=False,
                  user_quality_approved=False, mask_expanded=False)
    try:
        hard = _mask_pixels(hard_mask, size)
        blend = _mask_pixels(blend_mask, size)
        protected = (np.zeros_like(hard) if protected_mask is None else _mask_pixels(protected_mask, size))
        if not isinstance(plan, dict) or plan.get("canvas_size") != list(size):
            raise ValueError("같은 캔버스에 대응하는 손 수정 계획이 필요합니다.")

        targets = plan.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError("수정할 손의 가시성·공간 계획이 비어 있습니다.")

        ids = set()
        for target in targets:
            if (
                not isinstance(target, dict)
                or not isinstance(target.get("id"), str)
                or not target["id"].strip()
                or target["id"] in ids
            ):
                raise ValueError("손 대상 식별자가 없거나 중복입니다.")

            ids.add(target["id"])
            visibility = target.get("visibility")
            item = dict(id=target["id"], visibility=visibility, state="blocked")
            result["targets"].append(item)
            if visibility in ("occluded", "out_of_frame"):
                if (
                    target.get("action") != "preserve"
                    or not isinstance(target.get("basis"), str)
                    or not target["basis"].strip()
                ):
                    raise ValueError("보이지 않는 손은 가시성 근거와 보존 지시가 필요합니다.")

                item.update(state="not_assessed", reason="hidden_hand_not_invented")
                continue

            if visibility != "visible" or target.get("action") != "reconstruct":
                raise ValueError("손 가시성 또는 복원 동작이 미확정입니다.")
            if not isinstance(target.get("basis"), str) or not target["basis"].strip():
                raise ValueError("예상 손 영역의 근거가 필요합니다.")

            core, padded = _hand_rectangle(target, size)
            region = _slice(padded)
            center = _slice(core)
            missing = int(np.count_nonzero(hard[region] != 255))
            protected_count = int(np.count_nonzero(protected[region]))
            weak = int(np.count_nonzero(blend[center] < 242))
            item.update(box=list(core), padded_box=list(padded), missing_support_pixels=missing,
                        protected_pixels=protected_count, weak_blend_pixels=weak)
            if missing:
                result["reasons"].append(target["id"] + ":hand_or_margin_outside_mask")
            if protected_count:
                result["reasons"].append(target["id"] + ":protected_region_conflict")
            if weak:
                result["reasons"].append(target["id"] + ":hand_inside_blend_transition")
            if not (missing or protected_count or weak):
                item["state"] = "ready"

        if not result["reasons"]:
            result["state"] = "ready" if any(t["state"] == "ready" for t in result["targets"]) else "not_assessed"
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        result["reasons"].append(str(error))

    return result


def build_hand_repair_instruction(plan):
    """명시된 주먹 자세만 문장으로 전달한다. 좌표나 검출 수를 인체 정답으로 바꾸지 않는다."""
    clauses = []
    for target in plan.get("targets", []):
        if target.get("visibility") != "visible" or target.get("action") != "reconstruct":
            continue

        pose = target.get("pose")
        if pose is None:
            continue
        if pose != "closed_fist":
            raise ValueError("지원하지 않는 손 자세입니다. 다른 자세로 바꿔 추측하지 않습니다.")

        location = target.get("location_description")
        if not isinstance(location, str) or not location.strip():
            raise ValueError("주먹을 복구할 위치 설명이 필요합니다.")

        clauses.append(
            f"At {location.strip()}, reconstruct one naturally closed fist connected to its wrist. "
            "Keep the complete fist silhouette and curled fingertip ends inside the editable area, "
            "with visible separation from the adjacent garment. The thumb wraps naturally across "
            "the folded fingers. Preserve natural finger occlusion; do not expose all five fingertips "
            "or open the fist just to show fingers. Do not merge fingertips into fabric, stretch "
            "the forearm, move the shoulder, or invent an off-frame limb."
        )

    return " ".join(clauses)



def _detected_hand_box(detection, size):
    """검출 상자는 캔버스 경계에 닿아도 허용한다. 여유 공간 검사는 수정 대상에만 적용한다."""
    if not isinstance(detection, dict):
        raise ValueError("손 검출 형식이 유효하지 않습니다.")

    confidence = detection.get("confidence")
    box = detection.get("box")
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError("손 검출 신뢰도가 유효하지 않습니다.")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("생성된 손 상자가 없습니다.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        raise ValueError("생성된 손 상자 좌표가 유효하지 않습니다.")

    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
        raise ValueError("생성된 손 검출이 캔버스 범위 밖입니다.")

    return (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)), confidence


def inspect_generated_hand_space(size, hard_mask, blend_mask, plan, record, *, protected_mask=None):
    """raw 검출과 계획을 대조한다. 검출 누락·모호함은 합성 보류이며 손 모양은 항상 별도 검토다."""
    result = dict(state="blocked", reasons=[], matches=[], finger_shape="unassessed",
                  contour_completeness="unassessed", user_quality_approved=False,
                  anatomy_assessed=False, mask_expanded=False)
    preflight = inspect_hand_space(size, hard_mask, blend_mask, plan, protected_mask=protected_mask)
    if preflight["state"] != "ready":
        result["reasons"].append("hand_plan_not_ready")
        result["preflight"] = preflight
        return result

    try:
        if not isinstance(record, dict) or record.get("image_size") != list(size):
            raise ValueError("raw 검출 기록과 후보 크기가 다릅니다.")

        detections = record.get("detections")
        if not isinstance(detections, list):
            raise ValueError("생성된 손의 검출 기록이 없습니다.")

        boxes = [_detected_hand_box(detection, size) for detection in detections]
        used = set()
        actual_targets = []
        for target in plan["targets"]:
            if target["visibility"] != "visible":
                continue

            _, envelope = _hand_rectangle(target, size)
            overlaps = [i for i, (box, _) in enumerate(boxes)
                        if max(box[0], envelope[0]) < min(box[2], envelope[2])
                        and max(box[1], envelope[1]) < min(box[3], envelope[3])]
            if len(overlaps) != 1 or overlaps[0] in used:
                result["reasons"].append(target["id"] + ":missing_or_ambiguous_generated_hand")
                continue

            index = overlaps[0]
            box, confidence = boxes[index]
            used.add(index)
            if confidence < 0.35:
                result["reasons"].append(target["id"] + ":uncertain_generated_hand")
                continue

            result["matches"].append(dict(id=target["id"], detection_index=index, box=list(box)))
            actual_targets.append(dict(target, box=list(box), basis="raw_detector_box_not_finger_quality"))

        # 원래 계획과 겹치지 않더라도 수정 범위에 들어온 다른 손을 무시하지 않는다.
        hard = _mask_pixels(hard_mask, size)
        for index, (box, _) in enumerate(boxes):
            if index not in used and np.any(hard[_slice(box)]):
                result["reasons"].append("unassigned_hand_intersects_repair")

        if actual_targets:
            actual = inspect_hand_space(size, hard_mask, blend_mask,
                dict(canvas_size=list(size), targets=actual_targets), protected_mask=protected_mask)
            result["actual_space"] = actual
            result["reasons"].extend(actual["reasons"])

        if not actual_targets and not result["reasons"]:
            result["reasons"].append("no_generated_hand_evidence")
        if not result["reasons"]:
            result["state"] = "space_ready_shape_review_required"
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        result["reasons"].append(str(error))

    return result
