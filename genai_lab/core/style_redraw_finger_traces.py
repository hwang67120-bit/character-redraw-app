"""보이는 경계의 연결·끊김·갈림을 기록한다. 손가락 의미나 가림 깊이의 정답기는 아니다."""
from collections import Counter
import math
import cv2
import numpy as np
from genai_lab.core.style_redraw_finger_candidates import EDGE_SETTINGS, _validate_regions
from genai_lab.core.style_redraw_finger_ownership import image_digest


def observe_visible_connections(rgb, observation):
    """같은 이미지의 후보 양옆 선을 추적하고 중단 위치와 설정 간 불일치를 반환한다."""
    image = np.asarray(rgb)
    digest = image_digest(image)
    if observation.get("source") != "pixel_boundary_candidates" or observation.get("schema_version") != 1:
        raise ValueError("원본 경계 후보가 필요합니다")
    if observation.get("image_sha256") != digest:
        raise ValueError("이미지 근거가 맞지 않습니다")

    regions = observation.get("regions")
    _validate_regions(regions, image.shape)
    results = [_observe_region(image, region) for region in regions]
    counts = Counter(c["state"] for r in results for c in r["candidates"])
    return dict(schema_version=1, source="visible_boundary_connections", image_sha256=digest,
                topology_is_fixed=False, regions=results, summary=dict(counts),
                observed_finger_count=None, hidden_finger_count=None,
                automatic_repair_trigger=False, user_quality_approved=False,
                root_connection_state="not_established_by_boundary_trace",
                depth_order="unassessed", confirmed_defects=[],
                settings=dict(edge_settings=[list(s) for s in EDGE_SETTINGS], maximum_working_side=512,
                              seed_snap_radius=2, candidate_count_limit=None,
                              bridge_gaps=False, thresholds_calibrated=False))


def _observe_region(image, region):
    """손 영역 하나에서 후보마다 경계선을 양쪽으로 따라가 본다(경계 검출 설정별로 따로).

    입력: image — RGB 배열, region — 영역("box"와 "candidates"가 있다).
    반환: dict — id, box, candidates(후보별 추적 요약), candidate_count, working_size. 후보 id가 겹치면 ValueError.
    """
    x0, y0, x1, y1 = region["box"]
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    scale = min(1., 512. / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    inverse = np.array([(x1 - x0) / gray.shape[1], (y1 - y0) / gray.shape[0]])
    edges = [cv2.Canny(cv2.GaussianBlur(gray, (0, 0), sigma), low, high) > 0
             for sigma, low, high in EDGE_SETTINGS]
    candidates = []
    seen = set()
    for candidate in region["candidates"]:
        if not isinstance(candidate.get("id"), str) or candidate["id"] in seen:
            raise ValueError("겹치지 않는 후보 id들이 필요합니다")

        seen.add(candidate["id"])
        seeds = _validate_seed_paths(candidate, region["box"])
        passes = []
        for index, edge in enumerate(edges):
            branches = []
            for seed in seeds:
                local = (seed - [x0, y0]) / inverse
                start = _snap_seed(edge, local[0])
                if start is None:
                    branch = dict(path=[], stop_reason="seed_edge_missing_or_ambiguous", junction=None)
                else:
                    direction = _initial_direction(local)
                    if direction is None:
                        branch = dict(path=[list(start)], stop_reason="seed_direction_insufficient", junction=None)
                    else:
                        branch = trace_visible_edge(edge, start, direction, max_steps=2 * sum(edge.shape))

                branch["path_xy"] = (np.asarray(branch.pop("path"), dtype=float).reshape(-1, 2)
                                     * inverse + [x0, y0]).tolist()
                branch["working_path_length"] = len(branch["path_xy"])
                if branch["junction"] is not None:
                    junction = branch["junction"]
                    junction["xy"] = (np.asarray(junction["xy"]) * inverse + [x0, y0]).tolist()

                branches.append(branch)

            passes.append(dict(pass_id=index, branches=branches))

        candidates.append(_summarize_candidate(candidate, passes, max(inverse) * 3))

    return dict(id=region["id"], box=list(region["box"]), candidates=candidates,
                candidate_count=len(candidates), working_size=[gray.shape[1], gray.shape[0]])


def _validate_seed_paths(candidate, box):
    """후보의 시작 경로 두 개가 끝점에서 출발해 이어져 있고 검토 영역 안에 있는지 확인한다.

    입력: candidate — 경계 후보, box — 검토 영역 (x0, y0, x1, y1).
    반환: list — 확인된 경로 두 개. 어긋나면 ValueError.
    """
    tip = np.asarray(candidate.get("tip_xy"), dtype=float)
    paths = candidate.get("boundary_paths")
    if tip.shape != (2,) or not np.isfinite(tip).all() or not isinstance(paths, list) or len(paths) != 2:
        raise ValueError("유한한 끝점과 보이는 시작 경로 두 개가 필요합니다")

    result = []
    for path in paths:
        p = np.asarray(path, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("유한한 시작 경로가 필요합니다")

        if (
            np.linalg.norm(p[0] - tip) > .01
            or np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) > max(3., 1.5 * max(box[2] - box[0], box[3] - box[1]) / 512.)
        ):
            raise ValueError("끝점에서 시작하는 이어진 시작 경로가 필요합니다")

        if (
            np.any(p[:, 0] < box[0])
            or np.any(p[:, 0] >= box[2])
            or np.any(p[:, 1] < box[1])
            or np.any(p[:, 1] >= box[3])
        ):
            raise ValueError("시작 경로가 검토 영역 밖입니다")

        result.append(p)

    return result


def _initial_direction(path):
    """되돌아오는 짧은 잡음 선은 방향 증거로 삼지 않는다."""
    for point in path[1:5]:
        vector = point - path[0]
        if np.linalg.norm(vector) >= 2:
            return vector

    return None


def _snap_seed(edge, point):
    """축소 좌표의 오차만 허용한다. 동률인 다른 선으로 임의 이동하지 않는다."""
    x, y = point
    px, py = int(round(x)), int(round(y))
    options = []
    for yy in range(max(0, py - 2), min(edge.shape[0], py + 3)):
        for xx in range(max(0, px - 2), min(edge.shape[1], px + 3)):
            distance = (xx - x)**2 + (yy - y)**2
            if edge[yy, xx] and distance <= 4:
                options.append((distance, xx, yy))

    options.sort()
    if not options or (len(options) > 1 and abs(options[0][0] - options[1][0]) < 1e-8):
        return None

    return options[0][1:]


def _neighbors(edge, point):
    """모서리의 대각 중복은 빼되 선이 없는 픽셀로 연결하지 않는다."""
    x, y = point
    result = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        nx, ny = x + dx, y + dy
        if not (0 <= nx < edge.shape[1] and 0 <= ny < edge.shape[0]) or not edge[ny, nx]:
            continue
        if dx and dy and (edge[y, nx] or edge[ny, x]):
            continue

        result.append((nx, ny))

    return result


def trace_visible_edge(edge, start, direction, max_steps=1024):
    """초기 방향을 제외하고 갈림길을 선택하지 않는다. 끊김·교차·닫힌 선에서 멈춘다."""
    if not isinstance(edge, np.ndarray) or edge.dtype != np.bool_ or edge.ndim != 2:
        raise ValueError("참/거짓 가장자리 이미지가 필요합니다")
    if type(max_steps) is not int or max_steps < 2:
        raise ValueError("양수인 추적 한도가 필요합니다")

    point = np.asarray(start)
    vector = np.asarray(direction, dtype=float)
    if (point.shape != (2,) or not np.issubdtype(point.dtype, np.integer) or
        vector.shape != (2,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8):
        raise ValueError("정수 시작점과 0이 아닌 유한한 방향이 필요합니다")

    start = tuple(int(v) for v in point)
    if not (0 <= start[0] < edge.shape[1] and 0 <= start[1] < edge.shape[0]) or not edge[start[1], start[0]]:
        raise ValueError("시작점은 관찰된 가장자리 위여야 합니다")

    path = [start]
    neighbors = _neighbors(edge, start)
    if len(neighbors) > 2:
        return _stop(edge, path, "junction")
    if _on_border(start, edge.shape):
        return _stop(edge, path, "crop_boundary")
    if not neighbors:
        return _stop(edge, path, "visible_edge_end")

    scored = sorted(((float(np.dot(np.asarray(p) - start, vector) /
                       (np.linalg.norm(np.asarray(p) - start) * np.linalg.norm(vector))), p)
                   for p in neighbors), reverse=True)
    if scored[0][0] <= 0 or (len(scored) > 1 and scored[0][0] - scored[1][0] < .2):
        return _stop(edge, path, "seed_direction_ambiguous")

    current = scored[0][1]
    visited = {start}
    while len(path) < max_steps:
        if current in visited:
            return _stop(edge, path, "closed_boundary")

        visited.add(current)
        path.append(current)
        if _on_border(current, edge.shape):
            return _stop(edge, path, "crop_boundary")

        neighbors = _neighbors(edge, current)
        if len(neighbors) > 2:
            return _stop(edge, path, "junction")

        following = [p for p in neighbors if p != path[-2]]
        if not following:
            return _stop(edge, path, "visible_edge_end")

        current = following[0]

    return _stop(edge, path, "trace_budget")


def _on_border(point, shape):
    """점이 그림 가장자리에 있는지 본다.

    입력: point — (x, y), shape — (높이, 너비).
    반환: bool.
    """
    return point[0] in (0, shape[1] - 1) or point[1] in (0, shape[0] - 1)


def _stop(edge, path, reason):
    """경계선 따라가기가 멈춘 지점의 기록을 만든다.

    입력: edge — 경계 그림, path — 지나온 점들, reason — 멈춘 까닭.
    반환: dict — path, stop_reason, junction(갈림길에서 멈췄을 때만 그 모양).
    """
    junction = _junction_geometry(edge, path[-1]) if reason == "junction" else None
    return dict(path=[list(p) for p in path], stop_reason=reason, junction=junction)


def _junction_geometry(edge, point):
    """T 모양 여부만 기록한다. 주름과 가림의 구분 또는 앞뒤 손 배정은 하지 않는다."""
    rays = []
    for first in _neighbors(edge, point):
        previous, current = point, first
        for _ in range(5):
            following = [p for p in _neighbors(edge, current) if p != previous]
            if len(following) != 1:
                break

            previous, current = current, following[0]

        v = np.asarray(current, dtype=float) - point
        if np.linalg.norm(v):
            rays.append(v / np.linalg.norm(v))

    shape = "branch"
    if len(rays) == 3:
        pairs = [(float(np.dot(rays[i], rays[j])), i, j) for i in range(3) for j in range(i + 1, 3)]
        cosine, a, b = min(pairs)
        stem = 3 - a - b
        if cosine < -.85 and abs(float(np.dot(rays[a], rays[stem]))) < .45:
            shape = "T_shape_hypothesis"
    elif len(rays) >= 4:
        shape = "crossing_or_complex_junction"

    return dict(xy=list(point), degree=len(rays), shape=shape,
                occlusion_confirmed=False, front_hand_id=None, back_hand_id=None)


def _summarize_candidate(candidate, passes, tolerance):
    """후보 하나의 회차별 추적 결과를 모아 안정적인지 판단한다.

    입력: candidate — 경계 후보, passes — 회차별 추적 기록, tolerance — 끝 위치가 같다고 볼 거리.
    반환: dict — id, tip_xy, state, passes, branches_meet_again(두 가지가 다시 만남). 손가락 확정이나 뿌리 위치는 정하지 않는다.
    """
    complete = all(len(b["path_xy"]) >= 4 for p in passes for b in p["branches"])
    stops = [tuple(b["stop_reason"] for b in p["branches"]) for p in passes]
    stable = complete and len(set(stops)) == 1
    if stable:
        for side in (0, 1):
            ends = [p["branches"][side]["path_xy"][-1] for p in passes]
            stable &= all(math.dist(a, b) <= tolerance for a in ends for b in ends)

    # 같은 선의 두 방향이 다시 만나는 경우도 손가락 두 개로 세지 않는다.
    merged = False
    for p in passes:
        a, b = (branch["path_xy"] for branch in p["branches"])
        if len(a) > 3 and len(b) > 3:
            merged |= bool(set(map(tuple, a[3:])) & set(map(tuple, b[3:])))

    state = "stable_visible_connections" if stable else "unassessed_connections"
    return dict(id=candidate["id"], tip_xy=list(candidate["tip_xy"]), state=state,
                passes=passes, branches_meet_again=merged,
                confirmed_finger=False, owner_hand_id=None,
                root_xy=None, root_connection_state="unassessed",
                depth_order="unassessed", observed_finger_count=None,
                reason="boundary_only_not_finger_root_or_depth_proof")
