"""손 경계의 안팎을 확인한다. 돌출 윤곽을 손가락 끝으로 자동 확정하지 않는다."""
from collections import Counter
import numpy as np
from genai_lab.core.style_redraw_finger_candidates import _validate_regions
from genai_lab.core.style_redraw_finger_ownership import image_digest


def assess_tip_surface_evidence(rgb, observation, masks, provenance):
    """손별 마스크와 후보의 방향을 대조하고 후보마다 형상 근거·미확인 사유를 반환한다."""
    image = np.asarray(rgb)
    digest = image_digest(image)
    _validate_evidence(observation, masks, provenance, digest, image.shape[:2])
    regions = []
    for region in observation["regions"]:
        candidates = [_assess_candidate(c, masks, image.shape[:2]) for c in region["candidates"]]
        regions.append(dict(id=region["id"], box=list(region["box"]), candidates=candidates))

    counts = Counter(c["state"] for region in regions for c in region["candidates"])
    return dict(schema_version=1, source="tip_surface_evidence", image_sha256=digest,
                topology_is_fixed=False, regions=regions, summary=dict(counts),
                observed_finger_count=None, automatic_repair_trigger=False,
                user_quality_approved=False, confirmed_defects=[],
                settings=dict(mask_fraction_low=.2, mask_fraction_high=.8,
                              minimum_radius=2., maximum_radius=12.,
                              scale_factors=[1., 1.6], candidate_count_limit=None,
                              thresholds_calibrated=False),
                provenance=dict(provenance),
                limitations=["predicted_masks_not_ground_truth",
                             "convex_knuckle_and_fingertip_not_distinguished",
                             "occluded_roots_and_depth_unknown"])


def _validate_evidence(observation, masks, provenance, digest, shape):
    """경계 후보와 손 마스크가 같은 그림·같은 좌표의 것이고 형식이 맞는지 확인한다.

    입력: observation — 경계 후보 관찰값, masks — 손 id별 마스크 예측 묶음, provenance — 마스크 출처 기록, digest — 그림의 SHA-256, shape — (높이, 너비).
    반환: 없음. 어긋나면 ValueError.
    """
    if not isinstance(observation, dict) or observation.get("source") != "pixel_boundary_candidates":
        raise ValueError("원본 경계 후보가 필요합니다")
    if observation.get("schema_version") != 1 or observation.get("image_sha256") != digest:
        raise ValueError("후보 이미지가 맞지 않습니다")
    if provenance.get("image_sha256") != digest or provenance.get("coordinate_space") != "original_image_pixels":
        raise ValueError("마스크의 이미지나 좌표가 맞지 않습니다")
    if not provenance.get("checkpoint_sha256"):
        raise ValueError("마스크 모델의 출처 기록이 필요합니다")
    if not isinstance(masks, dict) or any(not isinstance(key, str) or not key for key in masks):
        raise ValueError("손마다 구분된 마스크가 필요합니다")

    for stack in masks.values():
        if (
            not isinstance(stack, np.ndarray)
            or stack.dtype != np.bool_
            or stack.ndim != 3
            or stack.shape[0] < 2
            or stack.shape[1:] != shape
        ):
            raise ValueError("원본 좌표의 참/거짓 마스크 예측 여러 개가 필요합니다")

    _validate_regions(observation.get("regions"), (*shape, 3))
    seen = set()
    for region in observation["regions"]:
        if not isinstance(region.get("candidates"), list):
            raise ValueError("후보 목록이 필요합니다")

        for candidate in region["candidates"]:
            ident = candidate.get("id")
            if not isinstance(ident, str) or not ident or ident in seen:
                raise ValueError("겹치지 않는 후보 id가 필요합니다")

            seen.add(ident)


def _candidate_geometry(candidate, shape):
    """후보의 끝점과 두 경계 경로에서 손가락이 뻗은 방향과 굵기를 구한다.

    입력: candidate — 경계 후보, shape — (높이, 너비).
    반환: (끝점, 방향 단위 벡터, 반지름). 방향을 구할 수 없으면 (끝점, None, None). 형식이 잘못됐으면 ValueError.
    """
    tip = np.asarray(candidate.get("tip_xy"), dtype=float)
    paths = candidate.get("boundary_paths")
    if tip.shape != (2,) or not np.isfinite(tip).all() or not isinstance(paths, list) or len(paths) != 2:
        raise ValueError("유한한 끝점과 경계 경로 두 개가 필요합니다")

    endpoints = []
    for path in paths:
        points = np.asarray(path, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("유한한 경계 경로가 필요합니다")
        if np.linalg.norm(points[0] - tip) > .01:
            raise ValueError("경계 경로는 끝점에서 시작해야 합니다")
        if np.any(points < 0) or np.any(points[:, 0] > shape[1] - 1) or np.any(points[:, 1] > shape[0] - 1):
            raise ValueError("경계 근거가 이미지 밖입니다")

        endpoints.append(points[max(1, len(points) // 2)])

    base = np.mean(endpoints, axis=0)
    direction = base - tip
    length = float(np.linalg.norm(direction))
    if length < 1:
        return tip, None, None

    radius = float(np.clip(np.mean([np.linalg.norm(p - tip) for p in endpoints]) * .3, 2., 12.))
    return tip, direction / length, radius


def _disk_pixels(center, radius, shape):
    """부분만 들어온 표본은 쓰지 않는다. 화면 경계를 배경으로 채우지 않는다."""
    x, y = center
    if x - radius < 0 or y - radius < 0 or x + radius > shape[1] - 1 or y + radius > shape[0] - 1:
        return None

    xs = np.arange(int(np.floor(x - radius)), int(np.ceil(x + radius)) + 1)
    ys = np.arange(int(np.floor(y - radius)), int(np.ceil(y + radius)) + 1)
    xx, yy = np.meshgrid(xs, ys)
    inside = (xx - x)**2 + (yy - y)**2 <= radius**2
    if not inside.any():
        return None

    return yy[inside], xx[inside]


def _profile_class(behind, ahead):
    """끝점 앞뒤에서 손 마스크가 덮인 비율로 그 자리의 모양을 이름 붙인다.

    입력: behind — 끝점 뒤쪽이 덮인 비율, ahead — 앞쪽이 덮인 비율(0~1).
    반환: str — convex_boundary(볼록한 끝), concave_boundary(오목한 틈), inside_surface(손 안), outside_mask(손 밖), mixed_surface(섞임).
    """
    if behind >= .8 and ahead <= .2:
        return "convex_boundary"
    if behind <= .2 and ahead >= .8:
        return "concave_boundary"
    if behind >= .8 and ahead >= .8:
        return "inside_surface"
    if behind <= .2 and ahead <= .2:
        return "outside_mask"

    return "mixed_surface"


def _observe_hand_profile(stack, tip, direction, radius):
    """한 손의 마스크 예측들에서, 크기를 바꿔 가며 끝점 앞뒤 모양을 본다.

    입력: stack — 그 손의 마스크 예측 묶음, tip — 끝점, direction — 방향 단위 벡터, radius — 반지름.
    반환: dict — state(모든 예측·크기가 같은 모양이면 그 모양, 아니면 "unassessed"), reason, samples.
    """
    observations = []
    for factor in (1., 1.6):
        distance = radius * factor * 1.5
        patches = [_disk_pixels(tip + sign * direction * distance, radius * factor * .45, stack.shape[1:])
                 for sign in (1., -1.)]
        if any(patch is None for patch in patches):
            return dict(state="unassessed", reason="sample_outside_image", samples=observations)

        for index, mask in enumerate(stack):
            behind, ahead = [float(mask[p].mean()) for p in patches]
            observations.append(dict(pass_id=index, scale=factor, behind_fraction=behind,
                                     ahead_fraction=ahead, shape=_profile_class(behind, ahead)))

    shapes = {row["shape"] for row in observations}
    if len(shapes) != 1 or "mixed_surface" in shapes:
        return dict(state="unassessed", reason="mask_or_scale_disagreement", samples=observations)

    return dict(state=next(iter(shapes)), reason="all_mask_passes_and_scales_agree", samples=observations)


def _assess_candidate(candidate, masks, shape):
    """후보 하나가 손들의 마스크에 비춰 어떤 자리인지(끝·틈·손 밖·여러 손이 겹침) 판정한다.

    입력: candidate — 경계 후보, masks — 손 id별 마스크 예측 묶음, shape — (높이, 너비).
    반환: dict — id, tip_xy, state, reason, hand_profiles. 자리의 모양만 말하고 어느 손가락인지는 확정하지 않는다.
    """
    if not isinstance(candidate.get("id"), str) or not candidate["id"]:
        raise ValueError("후보 id가 필요합니다")

    tip, direction, radius = _candidate_geometry(candidate, shape)
    result = dict(id=candidate["id"], tip_xy=tip.tolist(), state="unassessed",
                hand_profiles={}, confirmed_finger=False, owner_hand_id=None,
                root_xy=None, total_finger_count=None, anatomical_kind="unknown",
                count_eligible=False)
    if direction is None:
        return dict(result, reason="candidate_direction_unavailable")
    if not masks:
        return dict(result, reason="hand_masks_unavailable")

    result.update(direction_to_base=direction.tolist(), sample_radius=radius)
    profiles = {ident: _observe_hand_profile(stack, tip, direction, radius) for ident, stack in masks.items()}
    result["hand_profiles"] = profiles
    if any(p["state"] == "unassessed" for p in profiles.values()):
        return dict(result, reason="at_least_one_hand_profile_uncertain")

    supported = [(key, p["state"]) for key, p in profiles.items() if p["state"] != "outside_mask"]
    if not supported:
        return dict(result, state="outside_predicted_hands", reason="all_profiles_outside_predicted_hands")
    if len(supported) > 1:
        return dict(result, state="contested_hand_profiles", reason="multiple_hands_claim_local_surface")

    ident, kind = supported[0]

    # 형상 근거의 손 식별자도 실제 손가락의 소속 확정값으로 승격하지 않는다.
    result["surface_hand_hypothesis"] = ident
    labels = {"convex_boundary": "protrusion_anatomy_unknown",
            "concave_boundary": "gap_boundary_hypothesis",
            "inside_surface": "internal_surface_hypothesis"}
    return dict(result, state=labels[kind], reason="local_shape_only_not_digit_identity")
