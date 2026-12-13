"""손 영역 가설과 기존 관절 좌표를 대조한다. 물체 종류나 인체 정상을 확정하지 않는다."""
from collections import Counter
import math
import numpy as np
from .style_redraw_finger_ownership import image_digest


def _disk(xy, shape, box, radius=2):
    """좌표 주변이 원본과 관찰 영역 안에 온전히 들어올 때만 표본을 만든다."""
    if len(xy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy):
        raise ValueError("유한한 원본 좌표가 필요합니다")

    x, y = xy
    h, w = shape
    x0, y0, x1, y1 = box
    if not (max(0, x0) <= x - radius and x + radius < min(w, x1)
            and max(0, y0) <= y - radius and y + radius < min(h, y1)):
        return None

    xx, yy = np.meshgrid(np.arange(math.floor(x - radius), math.ceil(x + radius) + 1),
                      np.arange(math.floor(y - radius), math.ceil(y + radius) + 1))
    keep = (xx - x)**2 + (yy - y)**2 <= radius**2
    return yy[keep], xx[keep]


def _point_evidence(xy, region, stacks):
    """안정적인 안팎과 불확실·중첩을 구분하되 보이지 않는 좌표를 이동하지 않는다."""
    key = region["id"]
    stack = stacks[key]
    result = dict(xy_pixels=list(xy), state="unassessed", coordinate_adjusted=False)
    sample = _disk(xy, stack.shape[1:], region["box"])
    if sample is None:
        return dict(result, reason="sample_outside_observation_region")
    if not stack.any(axis=(1, 2)).all():
        return dict(result, reason="empty_mask_prediction")

    yy, xx = sample
    fractions = stack[:, yy, xx].mean(axis=1)
    other = [k for k, s in stacks.items() if k != key and s[:, yy, xx].any(axis=0).mean() > .2]
    if other:
        state = "overlapping_hand_hypotheses"
    elif fractions.min() >= .8:
        state = "hand_interior_hypothesis"
    elif fractions.max() <= .2:
        state = "outside_hand_hypothesis"
    else:
        state = "uncertain_boundary"

    return dict(result, state=state, mask_fractions=fractions.tolist(),
                competing_hand_ids=other, reason="predicted_mask_support_only",
                object_class=None, anatomical_visibility="unknown")


def assess_hand_region_coordinates(rgb, graph, regions, stacks, provenance):
    """같은 이미지의 예측 영역을 좌표와 대조하고 미확인 사유를 반환한다."""
    digest = image_digest(np.asarray(rgb))
    shape = np.asarray(rgb).shape[:2]
    if graph.get("image_sha256") != digest or provenance.get("image_sha256") != digest:
        raise ValueError("이미지 SHA가 맞지 않습니다")
    if provenance.get("coordinate_space") != "original_image_pixels" or not provenance.get("checkpoint_sha256"):
        raise ValueError("모델과 원본 좌표의 출처 기록이 필요합니다")

    ids = [r["id"] for r in regions]
    if len(ids) != len(set(ids)) or set(ids) != set(stacks):
        raise ValueError("겹치지 않는 영역과 그에 맞는 마스크가 필요합니다")

    lookup = {}
    for region in regions:
        box = region["box"]
        if (
            len(box) != 4
            or any(type(v) is not int for v in box)
            or not (0 <= box[0] < box[2] <= shape[1] and 0 <= box[1] < box[3] <= shape[0])
        ):
            raise ValueError("원본 픽셀 영역이 필요합니다")

        key = (region["person_index"], region["slot"])
        if key in lookup:
            raise ValueError("자세 자리가 중복됩니다")

        lookup[key] = region
        stack = stacks[region["id"]]
        if (
            not isinstance(stack, np.ndarray)
            or stack.dtype != np.bool_
            or stack.ndim != 3
            or stack.shape[0] < 3
            or stack.shape[1:] != shape
        ):
            raise ValueError("원본 참/거짓 마스크 실행이 세 번 이상 필요합니다")

    hands = []
    for hand in graph["model_hands"]:
        region = lookup.get((hand["person_index"], hand["model_hand_slot"]))
        nodes = []
        for node in hand["nodes"]:
            evidence = (_point_evidence(node["xy_pixels"], region, stacks) if region else
                      dict(state="unassessed", reason="no_observation_region", xy_pixels=node["xy_pixels"],
                           coordinate_adjusted=False))
            nodes.append(dict(index=node["index"], digit_hypothesis=node["digit_hypothesis"],
                role_hypothesis=node["role_hypothesis"], evidence=evidence))

        paths = []
        byid = {n["index"]: n for n in hand["nodes"]}
        if region:
            for edge in hand["edges"]:
                a = np.array(byid[edge["start"]]["xy_pixels"])
                b = np.array(byid[edge["end"]]["xy_pixels"])
                samples = [
                    _point_evidence(((1 - t) * a + t * b).tolist(), region, stacks) for t in np.linspace(0, 1, 9)
                ]
                paths.append(dict(start=edge["start"], end=edge["end"], samples=samples,
                    basis="straight_template_segment_not_actual_finger_path",
                    anatomical_connection_verified=False))

        hands.append(dict(person_index=hand["person_index"], model_hand_slot=hand["model_hand_slot"],
                          nodes=nodes, template_segments=paths))

    return dict(schema_version=1, image_sha256=digest, hands=hands,
        summary=dict(Counter(n["evidence"]["state"] for h in hands for n in h["nodes"])),
        provenance=dict(provenance), settings=dict(radius_pixels=2, inside_fraction=.8, outside_fraction=.2,
            thresholds_calibrated=False), automatic_repair_trigger=False, observed_finger_count=None,
        limitations=["마스크가 일치해도 독립된 증거는 아님", "자세에서 잘라 낸 영역은 손가락을 놓칠 수 있음",
                     "손 밖이 곧 물건이라는 뜻은 아님", "가림과 인체는 확인되지 않음"])
