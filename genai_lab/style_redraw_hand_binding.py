"""겹친 손의 위치 가설을 보존하고 배타적 연결 증거로만 소속을 좁힌다."""
from collections import Counter
from copy import deepcopy

import cv2
import numpy as np

from .style_redraw_finger_ownership import (
    MIN_ANCHOR_SCORE, MIN_MASK_IOU, _connected_path, _inside_box,
    _mask_iou, _point, _validate_inputs, assess_candidate_ownership, image_digest,
)


def _read_anchor(row, shape):
    """검출 점의 신뢰도·좌표를 검증하고 손목과 손바닥 가설을 반환한다."""
    landmarks = {p["index"]: p for p in row.get("landmarks", [])}
    if not all(i in landmarks for i in (0, 5, 9, 13, 17)):
        return None, "missing_palm_landmarks"

    selected = [landmarks[i] for i in (0, 5, 9, 13, 17)]
    if any(not p["in_frame"] or not np.isfinite(p["score"])
           or p["score"] < MIN_ANCHOR_SCORE for p in selected):
        return None, "low_confidence_or_out_of_frame"

    points = np.asarray([p["xy_pixels"] for p in selected], dtype=float)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None, "invalid_coordinates"

    try:
        for point in points:
            _point(point, shape)
    except ValueError:
        return None, "coordinates_out_of_frame"

    return dict(
        palm_xy=points.mean(axis=0).tolist(), wrist_xy=points[0].tolist(),
        pose_slot=row["model_hand_slot"], minimum_score=min(p["score"] for p in selected),
        basis="exclusive_mask_connection_hypothesis",
        pose_is_visibility_ground_truth=False, used_for_finger_count=False,
    ), None


def _mask_evidence(hands, stacks):
    """저장된 분할 결과를 변경하지 않고 공통·가능·충돌 영역을 계산한다."""
    ids = [h["id"] for h in hands]
    if len(ids) != len(set(ids)) or set(ids) != set(stacks) or not stacks:
        raise ValueError("겹치지 않는 손 id와 비어 있지 않은 맞는 마스크가 필요합니다")

    shapes = set()
    for stack in stacks.values():
        if (not isinstance(stack, np.ndarray) or stack.dtype != np.bool_
                or stack.ndim != 3 or stack.shape[0] < 2):
            raise ValueError("참/거짓 마스크 여러 개가 필요합니다")

        shapes.add(stack.shape[1:])

    if len(shapes) != 1:
        raise ValueError("같은 원본 이미지 크기가 필요합니다")

    core = {k: s.all(axis=0) for k, s in stacks.items()}
    possible = {k: s.any(axis=0) for k, s in stacks.items()}
    shape = next(iter(shapes))
    conflict = sum((m.astype(np.uint16) for m in possible.values()),
                   np.zeros(shape, np.uint16)) > 1
    return core, possible, conflict


def _anchor_location(xy, core, possible, conflict, distance):
    """원래 좌표의 경계 오차를 기록한다. 가까운 픽셀로 이동시키지 않는다."""
    x, y = _point(xy, core.shape)
    return dict(
        xy_pixels=list(xy), rounded_xy=[x, y],
        in_stable_mask=bool(core[y, x]), in_possible_mask=bool(possible[y, x]),
        in_conflict=bool(conflict[y, x]),
        distance_to_stable_mask_pixels=float(distance[y, x]) if distance is not None else None,
        coordinate_adjusted=False,
    )


def _connection_evidence(anchor, core, possible, conflict, iou, distance):
    """손목→손바닥 방향과 실제 관찰 픽셀 연결을 별도로 기록한다."""
    palm = _anchor_location(anchor["palm_xy"], core, possible, conflict, distance)
    wrist = _anchor_location(anchor["wrist_xy"], core, possible, conflict, distance)
    p = _point(anchor["palm_xy"], core.shape)
    w = _point(anchor["wrist_xy"], core.shape)
    path = _connected_path(core & ~conflict, w, p)
    relaxed = _connected_path(core, w, p) is not None
    if p == w:
        reason = "degenerate_anchor_direction"
    elif iou < MIN_MASK_IOU:
        reason = "mask_unstable_or_empty"
    elif not palm["in_stable_mask"] or not wrist["in_stable_mask"]:
        reason = "anchor_outside_stable_mask"
    elif path is not None:
        reason = "exclusive_mask_connected"
    elif relaxed:
        reason = "overlap_exclusion_breaks_path"
    else:
        reason = "stable_mask_disconnected"

    vector = np.asarray(anchor["palm_xy"]) - np.asarray(anchor["wrist_xy"])
    length = float(np.linalg.norm(vector))
    return dict(
        reason=reason, palm=palm, wrist=wrist, mask_stability_iou=iou,
        exclusive_connection_supported=reason == "exclusive_mask_connected",
        path_pixels=path or [], diagnostic_core_connected=relaxed,
        wrist_to_palm_vector=vector.tolist(), wrist_to_palm_length_pixels=length,
        wrist_gap_relative_to_palm_length=(
            wrist["distance_to_stable_mask_pixels"] / length
            if length > 0 and wrist["distance_to_stable_mask_pixels"] is not None else None),
        forearm_direction_available=False, boundary_alignment_verified=False,
        anatomical_connection_verified=False, coordinate_adjusted=False,
    )


def observe_binding_evidence(hands, pose_hands, mask_stacks):
    """여러 소속 후보를 보존하고 유일한 배타적 연결만 손 위치 가설로 선택한다."""
    core, possible, conflict = _mask_evidence(hands, mask_stacks)
    slots = [row["model_hand_slot"] for row in pose_hands]
    if len(slots) != len(set(slots)):
        raise ValueError("겹치지 않는 자세 자리가 필요합니다")

    shape = conflict.shape
    distances = {
        k: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        if m.any() else None for k, m in core.items()
    }
    rows = []
    for pose in pose_hands:
        anchor, error = _read_anchor(pose, shape)
        row = dict(pose_slot=pose["model_hand_slot"], anchor=anchor, candidates=[],
                   state="unresolved", selected_hand_id=None, reason=error)
        if anchor is not None:
            for hand in hands:
                if not _inside_box(anchor["palm_xy"], hand["box"]):
                    continue

                ident = hand["id"]
                row["candidates"].append(dict(
                    hand_id=ident, connection=_connection_evidence(
                        anchor, core[ident], possible[ident], conflict,
                        _mask_iou(mask_stacks[ident]), distances[ident])))

            supported = [c["hand_id"] for c in row["candidates"]
                         if c["connection"]["exclusive_connection_supported"]]
            # 점·마스크가 서로 모순될 때도 가까운 상자를 임의로 고르지 않는다.
            row["supported_hand_ids"] = supported
            row["reason"] = ("no_matching_box" if not row["candidates"]
                             else "no_exclusive_connection" if not supported
                             else "multiple_supported_hands" if len(supported) > 1
                             else "pending_cross_pose_check")

        rows.append(row)

    # 미해결 후보도 점유 가능성을 유지한다. 같은 손을 두 자세 슬롯에 배정하지 않는다.
    claims = Counter(c["hand_id"] for row in rows for c in row["candidates"]
                     if (c["connection"]["palm"]["in_possible_mask"]
                         or c["connection"]["wrist"]["in_possible_mask"])
                     and c["connection"]["reason"] not in (
                         "stable_mask_disconnected", "degenerate_anchor_direction"))
    anchors = {h["id"]: None for h in hands}
    for row in rows:
        supported = row.get("supported_hand_ids", [])
        if len(supported) != 1:
            continue

        ident = supported[0]
        if claims[ident] != 1:
            row["reason"] = "competing_pose_slots"
            continue

        row.update(state="exclusive_binding_hypothesis", reason="exclusive_connection_and_unique_pose",
                   selected_hand_id=ident)
        anchors[ident] = deepcopy(row["anchor"])

    return dict(
        schema_version=1, state="binding_hypotheses_with_unknowns", poses=rows, anchors=anchors,
        unclaimed_hand_ids=[h["id"] for h in hands if not any(
            c["hand_id"] == h["id"] for row in rows for c in row["candidates"])],
        conflict_pixels=int(conflict.sum()), observed_finger_count=None,
        automatic_repair_trigger=False, anatomical_ownership_verified=False,
    )


def assess_with_binding_evidence(rgb, observation, hands, mask_stacks, provenance, pose_hands):
    """동일 이미지의 소속 후보와 경계 진단을 결과에 보존하는 명시적 CPU 검사 경로."""
    _validate_inputs(observation, hands, mask_stacks, provenance,
                     image_digest(rgb), np.asarray(rgb).shape[:2])
    if not hands:
        result = assess_candidate_ownership(rgb, observation, hands, mask_stacks, provenance)
        result["binding_evidence"] = dict(state="no_hand_detection", poses=[], anchors={},
                                          observed_finger_count=None, automatic_repair_trigger=False)
        return result

    evidence = observe_binding_evidence(hands, pose_hands, mask_stacks)
    resolved = [dict(h, anchor=evidence["anchors"][h["id"]]) for h in hands]
    result = assess_candidate_ownership(rgb, observation, resolved, mask_stacks, provenance)
    result["binding_evidence"] = evidence

    # 통과 못한 원래 가설도 손별로 보존해 다음 검사에서 원인을 구분할 수 있게 한다.
    for hand in result["hands"]:
        hand["binding_candidates"] = [
            dict(pose_slot=row["pose_slot"], anchor=deepcopy(row["anchor"]),
                 connection=deepcopy(candidate["connection"]))
            for row in evidence["poses"] for candidate in row["candidates"]
            if candidate["hand_id"] == hand["id"]
        ]

    return result
