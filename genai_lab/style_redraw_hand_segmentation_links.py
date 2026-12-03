"""손 영역 예측과 고정 연결 가설의 충돌을 비교한다. 해부학 정답을 추정하지 않는다."""
import math
import cv2
import numpy as np
from .style_redraw_finger_ownership import image_digest


def validate_prompt_points(points, shape):
    """원본 좌표의 포함/제외점을 검증한다. 잘못된 좌표는 이동하지 않는다."""
    height, width = shape
    seen = {}
    for point in points:
        xy = point["xy"]
        if len(xy) != 2 or not np.isfinite(xy).all():
            raise ValueError("유한한 원본 좌표가 필요합니다")

        x, y = xy
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("프롬프트 점이 원본 이미지 밖입니다")
        if type(point["label"]) is not int or point["label"] not in (0, 1):
            raise ValueError("두 값짜리 프롬프트 표시가 필요합니다")
        if tuple(xy) in seen and seen[tuple(xy)] != point["label"]:
            raise ValueError("프롬프트 표시가 서로 어긋납니다")

        seen[tuple(xy)] = point["label"]

    return [dict(p) for p in points]


def _pixel(xy, shape):
    """좌표를 (행, 열) 픽셀 번호로 바꾼다.

    입력: xy — (x, y), shape — (높이, 너비).
    반환: (행, 열). 그림 밖이면 None. 숫자가 아니면 ValueError.
    """
    if len(xy) != 2 or not np.isfinite(xy).all():
        raise ValueError("유한한 좌표가 필요합니다")

    x, y = xy
    if not (0 <= x < shape[1] and 0 <= y < shape[0]):
        return None

    return int(math.floor(y)), int(math.floor(x))


def _point_state(xy, stack):
    """한 점이 손 마스크 예측들에서 어떻게 나오는지 이름 붙인다.

    입력: xy — (x, y), stack — 마스크 예측 묶음.
    반환: str — out_of_frame, prediction_unavailable, stable_hand_hypothesis(모든 예측이 손), outside_hand_hypothesis(모두 손 아님), uncertain_boundary(엇갈림).
    """
    pixel = _pixel(xy, stack.shape[1:])
    if pixel is None:
        return "out_of_frame"
    if not stack.any(axis=(1, 2)).all():
        return "prediction_unavailable"

    values = stack[:, pixel[0], pixel[1]]
    if values.all():
        return "stable_hand_hypothesis"
    if not values.any():
        return "outside_hand_hypothesis"

    return "uncertain_boundary"


def _segment_evidence(start, end, stack, component_labels):
    """기존 연결 가설의 분할 충돌과 영역 연결 가능성을 따로 반환한다."""

    # 이전 모델의 직선 연결 가설을 표본화한다. 실제 손가락 추적이라고 해석하지 않는다.
    length = math.dist(start, end)
    points = np.linspace(start, end, max(2, math.ceil(length) + 1))
    states = [_point_state(p, stack) for p in points]
    available = not any(s in ("out_of_frame", "prediction_unavailable") for s in states)
    a, b = _pixel(start, stack.shape[1:]), _pixel(end, stack.shape[1:])
    component_connected = bool(
        a is not None and b is not None
        and component_labels[a] > 0
        and component_labels[a] == component_labels[b]
    )
    if not available:
        state = "unassessed"
    elif all(s == "stable_hand_hypothesis" for s in states):
        state = "mask_compatible_not_anatomy_verified"
    else:
        state = "mask_conflict_or_uncertain"

    return dict(
        state=state, sample_count=len(states),
        stable_fraction=states.count("stable_hand_hypothesis") / len(states),
        outside_fraction=states.count("outside_hand_hypothesis") / len(states),
        uncertain_fraction=states.count("uncertain_boundary") / len(states),
        same_stable_component=component_connected,
        basis="frozen_straight_template_not_actual_finger_path",
        anatomical_connection_verified=False,
    )


def assess_prompt_adherence(stack, points):
    """입력 단서와 예측이 모순되면 그대로 보고한다. 마스크를 덮어써 맞추지 않는다."""
    validate_prompt_points(points, stack.shape[1:])
    rows = []
    for point in points:
        yy, xx = _pixel(point["xy"], stack.shape[1:])
        values = stack[:, yy, xx]
        expected = bool(point["label"])
        rows.append(dict(**point, predicted_inside=values.tolist(),
                         all_passes_agree_with_prompt=bool((values == expected).all())))

    conflicts = [i for i, row in enumerate(rows) if not row["all_passes_agree_with_prompt"]]
    return dict(
        source="agent_visual_diagnostic_not_ground_truth",
        points=rows, conflicting_point_indices=conflicts,
        state=("no_independent_object_constraint" if not points
               else "prompt_conflict" if conflicts else "prompt_consistent_only"),
        sufficient_for_anatomy=False,
    )


def compare_mask_and_links(rgb, hand, candidates, stack, provenance):
    """원본 SHA 확인 후 모든 좌표·연결·경계 후보를 같은 분할 가설과 대조한다."""
    shape = np.asarray(rgb).shape[:2]
    if provenance.get("image_sha256") != image_digest(rgb):
        raise ValueError("이미지 SHA가 맞지 않습니다")
    if (not isinstance(stack, np.ndarray) or stack.dtype != np.bool_
            or stack.ndim != 3 or stack.shape[0] < 3 or stack.shape[1:] != shape):
        raise ValueError("원본 크기의 참/거짓 마스크 세 개가 필요합니다")

    _, components = cv2.connectedComponents(stack.all(axis=0).astype(np.uint8))
    nodes = [
        dict(index=n["index"], xy_pixels=list(n["xy_pixels"]),
             digit_hypothesis=n["digit_hypothesis"],
             state=_point_state(n["xy_pixels"], stack), coordinate_adjusted=False)
        for n in hand["nodes"]
    ]
    by_id = {n["index"]: n for n in hand["nodes"]}
    edges = []
    for edge in hand["edges"]:
        evidence = _segment_evidence(
            by_id[edge["start"]]["xy_pixels"],
            by_id[edge["end"]]["xy_pixels"], stack, components,
        )
        edges.append(dict(start=edge["start"], end=edge["end"],
                          digit_hypothesis=edge["digit_hypothesis"], **evidence))

    observed = [
        dict(id=c["id"], xy_pixels=c["tip_xy"],
             state=_point_state(c["tip_xy"], stack),
             ownership_verified=False, retained=True)
        for c in candidates
    ]
    adherence = assess_prompt_adherence(stack, provenance.get("points", []))
    usable = not adherence["conflicting_point_indices"] and stack.any(axis=(1, 2)).all()
    for edge in edges:
        edge["combined_state"] = (
            edge["state"] if usable else "withheld_due_to_region_evidence_conflict"
        )

    return dict(
        prompt_adherence=adherence, region_evidence_consistent=bool(usable),
        nodes=nodes, template_segments=edges, boundary_candidates=observed,
        empty_prediction_passes=int((~stack.any(axis=(1, 2))).sum()),
        coordinates_changed=0, automatic_repair_trigger=False,
        anatomy_verified=False, provenance=dict(provenance),
    )


def measure_probe_support(stack, probes):
    """추론에 사용하지 않은 점의 주변 영역 보존율을 기록한다."""

    # 모델에 주지 않은 별도 표본을 평가한다. 원본 전체의 정답 분할은 아니다.
    result = []
    for point in probes:
        pixel = _pixel(point["xy"], stack.shape[1:])
        if pixel is None:
            raise ValueError("확인 점이 이미지 밖입니다")

        yy, xx = pixel
        patch = stack[:, max(0, yy - 1):yy + 2, max(0, xx - 1):xx + 2]
        fractions = patch.mean(axis=(1, 2))
        result.append(dict(**point, support_min=float(fractions.min()),
                           support_max=float(fractions.max()),
                           status=_point_state(point["xy"], stack)))

    return result
