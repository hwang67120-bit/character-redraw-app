"""픽셀 경계의 가변 개수 끝·경로 후보. 손가락 확정 검출기는 아니다."""
import hashlib
import math
import cv2
import numpy as np

EDGE_SETTINGS = ((1.0, 35, 90), (1.4, 45, 110), (1.8, 55, 130))


def observe_finger_candidates(rgb, regions):
    """RGB와 손 관심 영역에서 실제 보이는 경계만 수집한다. 입력을 수정하지 않는다."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 8:
        raise ValueError("8픽셀 이상의 RGB uint8 이미지가 필요합니다")

    boxes = _validate_regions(regions, image.shape)
    digest = hashlib.sha256(str((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(image).tobytes())
    observations = [_observe_region(image, region) for region in boxes]
    return dict(schema_version=1, source="pixel_boundary_candidates",
        image_sha256=digest.hexdigest(), topology_is_fixed=False,
        state="candidates_observed" if observations else "unassessed",
        reasons=["candidate_semantics_and_ownership_unverified"] if observations else ["hand_regions_unavailable"],
        regions=observations, observed_finger_count=None, hidden_finger_count=None,
        count_evidence=None, automatic_repair_trigger=False, user_quality_approved=False,
        evidence_scope="visible_boundary_hypotheses_only",
        settings=dict(edge_settings=EDGE_SETTINGS, maximum_working_side=512,
                      minimum_distinct_passes=2, candidate_count_limit=None))


def _validate_regions(regions, shape):
    """크롭 경계는 검증하며 잘린 영역을 조용히 늘리지 않는다."""
    if not isinstance(regions, list):
        raise ValueError("regions는 목록이어야 합니다")

    height, width = shape[:2]
    result, seen = [], set()
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("region은 dict여야 합니다")

        ident, box = region.get("id"), region.get("box")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("겹치지 않는 영역 id가 필요합니다")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("정수 픽셀 사각형이 필요합니다")

        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) or min(x1 - x0, y1 - y0) < 8:
            raise ValueError("영역이 이미지 밖이거나 너무 작습니다")

        seen.add(ident)
        result.append(dict(id=ident, box=list(box), basis=region.get("basis", "unspecified")))

    return result


def _observe_region(image, region):
    """손 영역 하나에서 손가락 끝일 수 있는 경계 후보를 찾는다. 경계 검출 설정을 바꿔 여러 번 보고, 여러 번 모두 나온 것만 남긴다.

    입력: image — RGB 배열, region — 영역("box"가 있다).
    반환: dict — 영역 정보에 candidates(안정된 후보들), candidate_count, passes(검출 회차별 기록)를 더한 것. 손가락 수나 어느 손 것인지는 판단하지 않는다.
    """
    x0, y0, x1, y1 = region["box"]
    crop = image[y0:y1, x0:x1]
    scale = min(1., 512. / max(crop.shape[:2]))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    inverse = np.array([(x1 - x0) / gray.shape[1], (y1 - y0) / gray.shape[0]])
    radius = max(4., min(gray.shape) * .04)
    all_candidates, passes = [], []
    for pass_id, (sigma, low, high) in enumerate(EDGE_SETTINGS):
        edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), sigma), low, high)
        candidates = _boundary_turns(edges, pass_id)
        all_candidates.extend(candidates)
        passes.append(dict(pass_id=pass_id, edge_pixels=int(np.count_nonzero(edges)), raw_turns=len(candidates)))

    stable = _merge_repeated_turns(all_candidates, radius, len(EDGE_SETTINGS))
    for index, candidate in enumerate(stable):
        candidate.update(id=region["id"] + ":" + str(index), hand_id=None,
            visibility="boundary_visible_semantics_unknown", finger_identity=None)
        candidate["tip_xy"] = (np.asarray(candidate["tip_xy"]) * inverse + [x0, y0]).tolist()
        candidate["boundary_paths"] = [
            (np.asarray(p) * inverse + [x0, y0]).tolist() for p in candidate["boundary_paths"]
        ]

    return dict(**region, candidates=stable, candidate_count=len(stable), passes=passes,
        observed_finger_count=None, hand_ownership="unassessed",
        connection_meaning="observed_boundary_only_not_joint_or_palm_connection",
        crop_boundary_is_not_a_fingertip=True)


def _boundary_turns(edges, pass_id):
    """짧고 긴 굽음을 함께 관찰한다. 특정 손가락 개수나 좌표로 조정하지 않는다."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    height, width = edges.shape
    distances = sorted({max(8, int(min(height, width) * fraction)) for fraction in (.055, .10, .16)})
    candidates = []
    for contour_id, contour in enumerate(contours):
        points = contour[:, 0, :].astype(float)
        for step in distances:
            candidates.extend(_turns_at_distance(points, step, width, height, pass_id, contour_id))

    return candidates


def _turns_at_distance(points, step, width, height, pass_id, contour_id):
    """관찰 끝에서 양옆 경계를 따라간다. 손목·손바닥 연결을 추정하지 않는다."""
    n = len(points)
    if n < 4 * step:
        return []

    candidates = []
    for i in range(0, n, 2):
        tip = points[i]
        if min(tip[0], tip[1], width - 1 - tip[0], height - 1 - tip[1]) < step * .45:
            continue

        left, right = points[(i - step) % n] - tip, points[(i + step) % n] - tip
        a, b = np.linalg.norm(left), np.linalg.norm(right)
        if min(a, b) < step * .45:
            continue

        cosine = float(np.dot(left, right) / (a * b))
        base_width = float(np.linalg.norm(left - right))
        depth = float(np.linalg.norm((left + right) / 2))
        if not (.20 < cosine < .94 and base_width >= max(4, step * .30) and depth > step * .48):
            continue

        indices = [[(i - j) % n for j in range(step + 1)], [(i + j) % n for j in range(step + 1)]]
        paths = [points[k].tolist() for k in indices]
        if any(np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) > 1.5 for p in paths):
            continue

        candidates.append(dict(tip_xy=tip.tolist(), boundary_paths=paths, pass_id=pass_id,
            contour_id=contour_id, contour_index=i, geometric_score=depth / (base_width + 1)))

    return _local_turn_peaks(candidates, step, n)


def _local_turn_peaks(candidates, step, contour_length):
    """같은 경계 굽음의 인접 점은 가장 뚜렷한 한 지점으로 묶는다. 개수 상한은 없다."""
    peaks = []
    for item in sorted(candidates, key=lambda c:(-c["geometric_score"], c["contour_index"])):
        index = item["contour_index"]
        if any(min(abs(index - p["contour_index"]), contour_length - abs(index - p["contour_index"])) < step
               for p in peaks):
            continue

        peaks.append(item)

    return peaks


def _merge_repeated_turns(candidates, radius, pass_count):
    """같은 설정의 중복은 반복 관찰로 세지 않으며 다섯 개로 자르지 않는다."""
    clusters = []
    for candidate in sorted(candidates, key=lambda c:-c["geometric_score"]):
        match = next(
            (c for c in clusters if math.dist(c["representative"]["tip_xy"], candidate["tip_xy"]) <= radius), None
        )
        if match is None:
            clusters.append(dict(representative=candidate, passes={candidate["pass_id"]}))
        else:
            match["passes"].add(candidate["pass_id"])

    result = []
    for cluster in clusters:
        if len(cluster["passes"]) < 2:
            continue

        best = cluster["representative"]
        result.append(dict(tip_xy=best["tip_xy"], boundary_paths=best["boundary_paths"],
            supporting_passes=sorted(cluster["passes"]), repeatability=len(cluster["passes"]) / pass_count,
            repeatability_is_probability=False, geometric_score=best["geometric_score"]))

    return sorted(result, key=lambda c:(c["tip_xy"][1], c["tip_xy"][0]))
