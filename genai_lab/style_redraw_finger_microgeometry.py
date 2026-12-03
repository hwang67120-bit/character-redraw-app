
"""원본 픽셀의 끝 닫힘·양옆 폭을 대조하는 미세 형상 관찰기. 손가락 정답기는 아니다."""
from collections import Counter
import cv2
import numpy as np
from .style_redraw_finger_ownership import image_digest
from .style_redraw_finger_surface import assess_tip_surface_evidence, _candidate_geometry

SCALES = (.8, 1., 1.2)

def section_profile(mask, center, normal, half_width):
    """횡단면에서 중심과 연결된 구간만 잰다. 가림이나 끊김을 채우지 않는다."""
    count = max(3, int(np.ceil(2 * half_width)) + 1)
    if count % 2 == 0:
        count += 1

    offsets = np.linspace(-half_width, half_width, count)
    xy = np.asarray(center)[None, :] + offsets[:, None] * np.asarray(normal)[None, :]
    h, w = mask.shape
    if np.any(xy < 0) or np.any(xy[:, 0] > w - 1) or np.any(xy[:, 1] > h - 1):
        return dict(state="unassessed", reason="section_outside_image")

    points = np.rint(xy).astype(int)
    inside = mask[points[:, 1], points[:, 0]]
    mid = count // 2
    if not inside[mid]:
        return dict(state="center_outside", center_xy=list(map(float, center)), width_pixels=None)

    left = right = mid
    while left > 0 and inside[left - 1]:
        left -= 1

    while right < count - 1 and inside[right + 1]:
        right += 1

    if left == 0 or right == count - 1:
        return dict(state="unbounded", reason="side_not_observed_in_window", width_pixels=None)

    return dict(state="bounded", width_pixels=float(offsets[right] - offsets[left]),
        left_xy=xy[left].tolist(), right_xy=xy[right].tolist(), center_xy=list(map(float, center)))

def _sample_shape(mask, tip, direction, radius):
    """끝 앞 빈 공간과 뒤쪽 연속 폭을 기록하며 넓은 돌출과 띠 형태를 나눈다."""
    normal = np.array([-direction[1], direction[0]])
    sections = [section_profile(mask, tip + distance * radius * direction, normal, 4 * radius)
              for distance in (-1., 1., 2., 3.)]
    row = dict(sections=sections, state="unassessed", reason=None)
    if any(s["state"] == "unassessed" for s in sections):
        return dict(row, reason="sample_outside_image")
    if sections[0]["state"] != "center_outside":
        return dict(row, reason="terminal_end_not_separated")
    if any(s["state"] != "bounded" for s in sections[1:]):
        return dict(row, reason="two_sides_or_continuity_unresolved")

    widths = [s["width_pixels"] for s in sections[1:]]
    if min(widths) < 2:
        return dict(row, reason="too_few_original_pixels")

    ratio = max(widths) / min(widths)
    aspect = 2 * radius / max(widths)

    # 형상 설명용 임계값이다. 해부학적 손가락 비율 또는 채택 기준으로 쓰지 않는다.
    kind = "terminal_strip_hypothesis" if ratio <= 1.8 and aspect >= .55 else "broad_or_changing_protrusion"
    return dict(row, state=kind, reason="measured_local_shape_only",
                widths_pixels=widths, width_ratio=ratio, span_to_width=aspect)

def _edge_support(rgb, candidate):
    """원본 해상도에서 양쪽 관측 경로가 여러 경계 설정에 지지되는지 기록한다."""
    paths = [np.asarray(p, float) for p in candidate["boundary_paths"]]
    points = np.concatenate(paths)
    h, w = rgb.shape[:2]
    lo = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - 8)
    hi = np.minimum([w, h], np.ceil(points.max(axis=0)).astype(int) + 9)
    gray = cv2.cvtColor(rgb[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_RGB2GRAY)
    runs = []
    for sigma, low, high in ((.6, 25, 70), (1., 35, 90), (1.4, 45, 110)):
        edge = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), sigma), low, high) > 0
        distance = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
        support = []
        for path in paths:
            p = np.rint(path - lo).astype(int)
            support.append(float(np.mean(distance[p[:, 1], p[:, 0]] <= 1.5)))

        runs.append(dict(sigma=sigma, low=low, high=high, side_support=support))

    return dict(passes=runs, both_sides_supported=all(min(r["side_support"]) >= .6 for r in runs),
                original_resolution=True, thresholds_calibrated=False)

def _refine_candidate(rgb, candidate, surface, masks):
    """표면 근거·국소 단면·원본 해상도 경계를 순서대로 대조한다."""
    tip, direction, radius = _candidate_geometry(candidate, rgb.shape[:2])
    result = dict(id=candidate["id"], tip_xy=tip.tolist(), state="unassessed",
                reason=None, surface_state=surface["state"], surface_hand_hypothesis=surface.get("surface_hand_hypothesis"),
                confirmed_finger=False, count_eligible=False, owner_hand_id=None,
                anatomical_kind="unknown", samples=[])
    if direction is None:
        return dict(result, reason="direction_unavailable")

    result.update(direction_to_base=direction.tolist(), radius_pixels=radius,
                  edge_evidence=_edge_support(rgb, candidate))
    if surface["state"] == "outside_predicted_hands":
        return dict(result, state="outside_predicted_hand_region", reason="mask_only_not_semantic_non_hand")
    if surface["state"] == "internal_surface_hypothesis":
        return dict(result, state="internal_detail_unresolved", reason="could_be_fold_nail_or_hidden_digit")
    if surface["state"] != "protrusion_anatomy_unknown":
        return dict(result, reason="surface_conflict_or_uncertainty")

    ident = surface["surface_hand_hypothesis"]
    samples = []
    for factor in SCALES:
        for index, mask in enumerate(masks[ident]):
            samples.append(dict(scale=factor, mask_pass=index, **_sample_shape(mask, tip, direction, radius * factor)))

    edge = result["edge_evidence"]
    result.update(samples=samples)
    kinds = {r["state"] for r in samples}
    if len(kinds) != 1 or "unassessed" in kinds:
        return dict(result, reason="scale_or_mask_shape_uncertain")
    if not edge["both_sides_supported"]:
        return dict(result, reason="original_edge_support_insufficient")

    return dict(result, state=next(iter(kinds)), reason="shape_consistent_semantics_unverified")

def refine_finger_details(rgb, observation, masks, provenance):
    """검증된 원본과 가변 후보를 받아 미세 형상 근거와 보류 사유를 반환한다."""
    image = np.asarray(rgb)
    surface = assess_tip_surface_evidence(image, observation, masks, provenance)
    regions = []
    for region, sr in zip(observation["regions"], surface["regions"]):
        rows = [_refine_candidate(image, c, s, masks) for c, s in zip(region["candidates"], sr["candidates"])]
        regions.append(dict(id=region["id"], box=list(region["box"]), candidates=rows))

    return dict(schema_version=1, source="finger_microgeometry_evidence", image_sha256=image_digest(image),
        regions=regions, summary=dict(Counter(c["state"] for r in regions for c in r["candidates"])),
        observed_finger_count=None, hidden_finger_count=None, confirmed_defects=[],
        automatic_repair_trigger=False, user_quality_approved=False,
        settings=dict(scales=list(SCALES), stations=[-1, 1, 2, 3], section_half_width_radii=4,
                      maximum_width_ratio=1.8, minimum_span_to_width=.55, candidate_limit=None,
                      thresholds_calibrated=False),
        limitations=["shape_is_not_finger_identity", "knuckle_can_have_same_shape",
                     "mask_predictions_can_be_wrong", "occluded_digit_not_reconstructed",
                     "no_nail_or_joint_semantic_classifier"])
