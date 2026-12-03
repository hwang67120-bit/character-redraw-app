"""관절 가설 주변의 원본 경계와 가변 후보를 관찰한다. 손톱·관절 의미는 확정하지 않는다."""
import math
import cv2
import numpy as np
from .style_redraw_finger_ownership import image_digest

def _local_window(rgb, xy, radius):
    """잘린 창은 숨기지 않고 원본 경계 거리·닫힌 윤곽 관찰을 반환한다."""
    h, w = rgb.shape[:2]
    x, y = xy
    box = [max(0, math.floor(x - radius)), max(0, math.floor(y - radius)),
         min(w, math.ceil(x + radius) + 1), min(h, math.ceil(y + radius) + 1)]
    clipped = x - radius < 0 or y - radius < 0 or x + radius >= w or y + radius >= h
    gray = cv2.cvtColor(rgb[box[1]:box[3], box[0]:box[2]], cv2.COLOR_RGB2GRAY)
    runs = []
    for sigma, low, high in ((.6, 25, 70), (1., 35, 90), (1.4, 45, 110)):
        edge = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), sigma), low, high)
        yy, xx = np.nonzero(edge)
        distance = float(np.min(np.hypot(xx + box[0] - x, yy + box[1] - y))) if len(xx) else None
        contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        enclosed = []
        paths = []
        for contour in contours:
            a = cv2.contourArea(contour)
            if len(contour) >= 2:
                paths.append((contour.reshape(-1, 2) + np.array(box[:2])).tolist())

            bx, by, bw, bh = cv2.boundingRect(contour)
            if a >= 3 and bx > 0 and by > 0 and bx + bw < gray.shape[1] and by + bh < gray.shape[0]:
                enclosed.append(dict(area_pixels=float(a), box=[box[0] + bx, box[1] + by, bw, bh]))

        runs.append(dict(sigma=sigma, edge_pixels=len(xx), distance_to_edge_pixels=distance,
                         enclosed_contours=enclosed, contour_paths=paths))

    return dict(radius_pixels=radius, box=box, clipped=clipped, passes=runs,
                closed_contour_is_nail=False, edge_is_joint=False)

def observe_local_hand_details(rgb, graph, boundaries):
    """전 손 관절 가설을 두 크기 창에서 관찰하며 가까운 후보를 삭제·강제 배정하지 않는다."""
    rgb = np.asarray(rgb)
    digest = image_digest(rgb)
    if graph.get("image_sha256") != digest or boundaries.get("image_sha256") != digest:
        raise ValueError("원본 이미지 SHA가 맞지 않습니다")

    candidates = [dict(region_id=r["id"], **c) for r in boundaries["regions"] for c in r["candidates"]]
    for c in candidates:
        if len(c["tip_xy"]) != 2 or not np.isfinite(c["tip_xy"]).all():
            raise ValueError("후보 좌표가 올바르지 않습니다")

    rows = []
    for hand in graph["model_hands"]:
        for node in hand["nodes"]:
            xy = node["xy_pixels"]
            if len(xy) != 2 or not np.isfinite(xy).all():
                raise ValueError("관절점 좌표가 올바르지 않습니다")

            base = dict(person_index=hand["person_index"], slot=hand["model_hand_slot"], index=node["index"],
                xy_pixels=list(xy), digit_hypothesis=node["digit_hypothesis"], role_hypothesis=node["role_hypothesis"],
                coordinate_adjusted=False, anatomical_kind="unassessed", nail="unassessed",
                joint_fold="unassessed", hand_assignment_verified=False)
            x, y = xy
            if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                rows.append(dict(base, state="out_of_frame", windows=[], nearby_candidates=[]))
                continue

            windows = [_local_window(rgb, xy, r) for r in (8, 16)]
            nearby = [dict(id=c["id"], region_id=c["region_id"], xy_pixels=c["tip_xy"],
                         distance_pixels=float(math.dist(xy, c["tip_xy"])))
                    for c in candidates if math.dist(xy, c["tip_xy"]) <= 16]
            distances = [v["distance_to_edge_pixels"] for z in windows for v in z["passes"]]
            state = ("edge_near_estimate" if all(v is not None and v <= 2 for v in distances)
                   else "local_edge_uncertain")
            rows.append(dict(base, state=state, windows=windows, nearby_candidates=nearby,
                             reason="geometry_only_semantics_and_occlusion_unverified"))

    candidate_observations = []
    for candidate in candidates:
        x, y = candidate["tip_xy"]
        inside = 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]
        candidate_observations.append(dict(
            id=candidate["id"], region_id=candidate["region_id"], xy_pixels=[x, y],
            windows=[_local_window(rgb, [x, y], r) for r in (8, 16)] if inside else [],
            state="unclassified_boundary_candidate" if inside else "out_of_frame",
            anatomical_kind="unassessed", hand_assignment_verified=False))

    return dict(schema_version=1, image_sha256=digest, nodes=rows, candidate_count=len(candidates),
        independent_candidate_observations=candidate_observations,
        candidate_limit=None, coordinates_changed=0, automatic_repair_trigger=False,
        confirmed_fingertips=0, confirmed_joints=0,
        limitations=["원본 픽셀만 씀. 확대해도 근거가 늘지 않음",
                     "닫힌 윤곽은 손톱·주름·머리카락·물건일 수 있음",
                     "가깝다고 그 손가락의 것이라고 볼 수 없음"])
