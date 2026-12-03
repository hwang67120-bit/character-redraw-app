"""손별 분할·손목 연결·보이는 경계를 교차 확인한다. 손가락 개수 정답기는 아니다."""
from copy import deepcopy
from collections import deque
import hashlib
import cv2
import numpy as np

MIN_ANCHOR_SCORE = .6
MIN_MASK_IOU = .8
BOUNDARY_TOLERANCE = 3.
MIN_BOUNDARY_SUPPORT = .6


def image_digest(rgb):
    """그림 배열의 모양·자료형·픽셀로 SHA-256을 만든다.

    입력: rgb — RGB uint8 배열(또는 그렇게 바꿀 수 있는 값).
    반환: str — 16진수 64자. 형식이 다르면 ValueError.
    """
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB uint8이 필요합니다")

    h = hashlib.sha256(str((image.shape, image.dtype.str)).encode("ascii"))
    h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def bind_palm_anchors(hands, pose_hands):
    """손바닥이 정확히 한 검출 상자에 들어갈 때만 위치 가설을 묶는다. 다섯 갈래는 세지 않는다."""
    bindings = {h["id"]: [] for h in hands}
    for row in pose_hands:
        lm = {p["index"]: p for p in row["landmarks"]}
        if not all(i in lm for i in (0, 5, 9, 13, 17)):
            continue

        selected = [lm[i] for i in (0, 5, 9, 13, 17)]
        if any(not p["in_frame"] or not np.isfinite(p["score"]) or p["score"] < MIN_ANCHOR_SCORE for p in selected):
            continue

        points = np.array([p["xy_pixels"] for p in selected], dtype=float)
        if not np.isfinite(points).all():
            continue

        palm = points.mean(axis=0).tolist()
        matching = [h for h in hands if _inside_box(palm, h["box"])]
        if len(matching) != 1:
            continue

        bindings[matching[0]["id"]].append(dict(palm_xy=palm, wrist_xy=points[0].tolist(),
            pose_slot=row["model_hand_slot"], basis="pose_palm_in_one_detector_box_only",
            pose_is_visibility_ground_truth=False, used_for_finger_count=False))

    return {ident: matches[0] if len(matches) == 1 else None for ident, matches in bindings.items()}


def _inside_box(point, box):
    """점이 상자 안에 있는지 본다(오른쪽·아래 끝은 포함하지 않음).

    입력: point — (x, y), box — (x0, y0, x1, y1).
    반환: bool.
    """
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def assess_candidate_ownership(rgb, observation, hands, mask_stacks, provenance):
    """같은 이미지의 마스크·위치·경계를 검사하고 소속 가설과 불확실 사유를 반환한다."""
    image = np.asarray(rgb)
    digest = image_digest(image)
    _validate_inputs(observation, hands, mask_stacks, provenance, digest, image.shape[:2])
    core = {h["id"]: np.all(mask_stacks[h["id"]], axis=0) for h in hands}
    possible = {h["id"]: np.any(mask_stacks[h["id"]], axis=0) for h in hands}
    conflict = sum((m.astype(np.uint16) for m in possible.values()), np.zeros(image.shape[:2], np.uint16)) > 1
    states, connections = _prepare_connections(hands, mask_stacks, core, conflict)
    result = deepcopy(observation)
    result.update(source="segmented_hand_boundary_hypotheses", image_sha256=digest,
        state="ownership_observed_with_unknowns", hands=states,
        count_evidence=None, observed_finger_count=None, hidden_finger_count=None,
        automatic_repair_trigger=False, user_quality_approved=False,
        confirmed_defects=[], provenance=deepcopy(provenance),
        reasons=["mask_and_pose_are_predictions", "silhouette_tip_is_not_confirmed_finger",
                 "overlap_or_hidden_connections_remain_unknown"])
    for region in result["regions"]:
        for candidate in region["candidates"]:
            candidate["ownership"] = _assess_candidate(candidate, core, possible, conflict, connections)
            candidate["hand_id"] = None
            candidate["finger_identity"] = None

        region["observed_finger_count"] = None
        region["hand_ownership"] = "see_per_candidate_hypotheses"

    counts = {}
    for r in result["regions"]:
        for c in r["candidates"]:
            key = c["ownership"]["state"]
            counts[key] = counts.get(key, 0) + 1

    result["summary"] = dict(candidate_states=counts, candidate_count=sum(counts.values()),
        conflict_pixels=int(conflict.sum()), hand_count=len(hands),
        wrist_palm_supported=sum(h["state"] == "wrist_palm_connected" for h in states),
        confirmed_finger_count=None)
    return result


def _validate_inputs(observation, hands, masks, provenance, digest, shape):
    """경계 후보·손 목록·손 마스크가 같은 그림의 것이고 형식이 맞는지 확인한다.

    입력: observation — 경계 후보 관찰값, hands — 손 목록(id가 있다), masks — 손 id별 마스크 묶음, provenance — 마스크 출처 기록, digest — 그림의 SHA-256, shape — (높이, 너비).
    반환: 없음. 어긋나면 ValueError.
    """
    if observation.get("source") != "pixel_boundary_candidates" or observation.get("schema_version") != 1:
        raise ValueError("원본 가변 경계 후보가 필요합니다")
    if observation.get("image_sha256") != digest or provenance.get("image_sha256") != digest:
        raise ValueError("이미지 근거가 맞지 않습니다")
    if provenance.get("coordinate_space") != "original_image_pixels" or not provenance.get("checkpoint_sha256"):
        raise ValueError("모델과 원본 좌표의 출처 기록이 필요합니다")

    ids = [h["id"] for h in hands]
    if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids) or set(ids) != set(masks):
        raise ValueError("겹치지 않는 손 id와 그에 맞는 마스크가 필요합니다")

    for ident, stack in masks.items():
        if (
            not isinstance(stack, np.ndarray)
            or stack.dtype != np.bool_
            or stack.ndim != 3
            or stack.shape[0] < 2
            or stack.shape[1:] != shape
        ):
            raise ValueError("원본 해상도의 참/거짓 마스크 예측 여러 개가 필요합니다")


def _point(point, shape):
    """좌표를 그림 안의 정수 픽셀로 바꾼다.

    입력: point — (x, y), shape — (높이, 너비).
    반환: (x, y) 정수. 숫자가 아니거나 그림 밖이면 ValueError.
    """
    p = np.asarray(point, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all() or min(p) < 0 or p[0] > shape[1] - 1 or p[1] > shape[0] - 1:
        raise ValueError("화면 안의 유한한 xy가 필요합니다")

    return tuple(int(v) for v in np.rint(p))


def _mask_iou(stack):
    """여러 번 예측한 마스크가 서로 얼마나 같은지 잰다.

    입력: stack — 같은 손의 마스크 예측 묶음(회차 x 높이 x 너비).
    반환: float — 모두 겹친 넓이 ÷ 하나라도 덮은 넓이(0~1). 비어 있으면 0.
    """
    inter = np.all(stack, axis=0).sum()
    union = np.any(stack, axis=0).sum()
    return float(inter / union) if union else 0.


def _prepare_connections(hands, stacks, cores, conflict):
    """손마다 마스크가 안정적인지, 손목에서 손바닥까지 이어지는지 살펴 상태를 정한다.

    입력: hands — 손 목록, stacks — 손 id별 마스크 예측 묶음, cores — 손 id별 안정된 마스크, conflict — 여러 손이 함께 덮은 자리.
    반환: (states, connections) — 손별 상태 기록 목록과, 손 id별 연결 정보(dict).
    """
    states = []
    connections = {}
    for hand in hands:
        ident = hand["id"]
        core = cores[ident]
        state = dict(id=ident, state="unassessed", mask_stability_iou=_mask_iou(stacks[ident]),
                   anchor=deepcopy(hand.get("anchor")), wrist_palm_path_pixels=[],
                   handedness="unassigned", depth_order="unassigned")
        if state["mask_stability_iou"] < MIN_MASK_IOU:
            state["reason"] = "mask_unstable_or_empty"
        elif hand.get("anchor") is None:
            state["reason"] = "unique_palm_wrist_anchor_unavailable"
        else:
            palm = _point(hand["anchor"]["palm_xy"], core.shape)
            wrist = _point(hand["anchor"]["wrist_xy"], core.shape)
            allowed = core & ~conflict
            path = _connected_path(allowed, palm, wrist)
            if path is None:
                state["reason"] = "wrist_palm_disconnected_or_contested"
            else:
                state.update(state="wrist_palm_connected", reason=None, wrist_palm_path_pixels=path)
                _, labels = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
                component = labels == labels[palm[1], palm[0]]
                boundary = core & ~cv2.erode(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                distance = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5)
                connections[ident] = dict(component=component, palm=palm, distance=distance)

        states.append(state)

    return states, connections


def _connected_path(mask, start, goal):
    """관찰 마스크 안에서만 경로를 찾는다. 가림·충돌 구간은 메우지 않는다."""
    sx, sy = start
    gx, gy = goal
    if not mask[sy, sx] or not mask[gy, gx]:
        return None

    # 경로는 픽셀 연결의 증거이며 실제 뼈·관절 위치가 아니다.
    h, w = mask.shape
    parents = np.full((h, w), -1, np.int32)
    parents[sy, sx] = sy * w + sx
    queue = deque([(sx, sy)])
    while queue:
        x, y = queue.popleft()
        if (x, y) == (gx, gy):
            path = []
            while (x, y) != (sx, sy):
                path.append([int(x), int(y)])
                old = int(parents[y, x])
                x, y = old % w, old // w

            path.append([sx, sy])
            return list(reversed(path))

        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and parents[ny, nx] < 0:
                parents[ny, nx] = y * w + x
                queue.append((nx, ny))

    return None


def _assess_candidate(candidate, core, possible, conflict, connections):
    """후보 하나가 어느 손에 속한 보이는 손가락인지 가정을 세운다.

    입력: candidate — 경계 후보, core — 손 id별 안정된 마스크, possible — 손 id별 가능한 마스크, conflict — 여러 손이 함께 덮은 자리, connections — _prepare_connections의 연결 정보.
    반환: dict — state(unassessed·hand_region_only·visible_finger_hypothesis 등), reason, owner_hand_hypothesis, connection_path_pixels. 손가락이라고 확정하지는 않는다(confirmed_finger는 항상 False).
    """
    shape = conflict.shape
    tip = _point(candidate["tip_xy"], shape)
    x, y = tip
    base = dict(state="unassessed", owner_hand_hypothesis=None, confirmed_finger=False,
              connection_path_pixels=[], visible_finger_count=None)
    if conflict[y, x]:
        return dict(base, reason="tip_claimed_by_multiple_hands")

    owners = [ident for ident, mask in core.items() if mask[y, x]]
    if len(owners) != 1:
        return dict(base, reason="tip_not_stably_inside_one_hand")

    ident = owners[0]
    if ident not in connections:
        return dict(base, reason="hand_wrist_connection_unverified")

    connection = connections[ident]
    if not connection["component"][y, x]:
        return dict(base, reason="tip_disconnected_from_palm_in_exclusive_mask")

    paths = candidate.get("boundary_paths", [])
    if len(paths) != 2:
        raise ValueError("관찰된 경계 경로 두 개가 필요합니다")

    fractions = []
    for path in paths:
        if not path:
            raise ValueError("경계 경로가 비어 있습니다")

        points = [_point(p, shape) for p in path]
        fractions.append(sum(connection["distance"][py, px] <= BOUNDARY_TOLERANCE for px, py in points) / len(points))

    boundary_distance = float(connection["distance"][y, x])
    base.update(owner_hand_hypothesis=ident, boundary_distance_pixels=boundary_distance,
                boundary_support_fractions=fractions)
    if boundary_distance > BOUNDARY_TOLERANCE or min(fractions) < MIN_BOUNDARY_SUPPORT:
        return dict(base, state="hand_region_only", reason="not_supported_by_outer_finger_boundary")

    path = _connected_path(connection["component"], tip, connection["palm"])
    if path is None:
        return dict(base, reason="no_exclusive_visible_mask_path")

    return dict(base, state="visible_finger_hypothesis", reason="boundary_and_palm_wrist_connection_supported",
                connection_path_pixels=path, path_is_anatomical_finger_axis=False)
