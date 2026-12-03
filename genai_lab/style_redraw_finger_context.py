"""경계 후보에 의미 분할의 겹침 증거를 붙인다. 손 판정이나 자동 제외는 하지 않는다."""
from copy import deepcopy
import hashlib
import numpy as np

# 원도구의 handwear는 손바닥·손·소매·장갑을 함께 포함한다. 비손 마스크로 쓰지 않는다.
CONTEXT_LABELS = ("topwear", "bottomwear", "objects", "handwear")


def annotate_candidate_context(rgb, observation, masks, provenance):
    """동일 이미지의 후보와 원해상도 bool 마스크를 검증하고 새 관찰 기록을 반환한다."""
    image = np.asarray(rgb)
    digest = _pixel_digest(image)
    _validate_evidence(observation, masks, provenance, digest, image.shape[:2])
    result = deepcopy(observation)
    result["source"] = "boundary_candidates_with_semantic_context"
    result["semantic_evidence"] = dict(provenance)
    result["reasons"] = ["context_overlap_is_not_finger_or_hand_ownership_evidence"]
    result["observed_finger_count"] = None
    result["count_evidence"] = None
    result["automatic_repair_trigger"] = False
    result["user_quality_approved"] = False
    for region in result["regions"]:
        for candidate in region["candidates"]:
            candidate["semantic_context"] = _candidate_overlap(candidate, masks, image.shape[:2])
            candidate["hand_id"] = None
            candidate["finger_identity"] = None

        region["observed_finger_count"] = None
        region["hand_ownership"] = "unassessed"

    result["semantic_summary"] = _summarize_context(result["regions"])
    return result


def _pixel_digest(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB uint8 이미지가 필요합니다")

    digest = hashlib.sha256(str((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def _validate_evidence(observation, masks, provenance, digest, shape):
    if observation.get("source") != "pixel_boundary_candidates" or observation.get("schema_version") != 1:
        raise ValueError("원본 픽셀 경계 관찰값이 필요합니다")
    if observation.get("image_sha256") != digest or provenance.get("image_sha256") != digest:
        raise ValueError("이미지가 다릅니다. 후보와 의미 근거는 같은 픽셀을 써야 합니다")
    if provenance.get("coordinate_space") != "original_image_pixels":
        raise ValueError("원본 이미지 좌표가 필요합니다")
    if not provenance.get("model_id") or not provenance.get("checkpoint_sha256"):
        raise ValueError("의미 모델의 출처 기록이 필요합니다")
    if provenance.get("mask_scope") != "predicted_semantic_regions_may_overlap_or_be_amodal":
        raise ValueError("의미 마스크의 한계를 명시해야 합니다")
    if set(masks) != set(CONTEXT_LABELS):
        raise ValueError("문맥 마스크 네 개가 모두 필요합니다. 없는 것은 빈 마스크가 아닙니다")

    for mask in masks.values():
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != shape:
            raise ValueError("원본 해상도의 참/거짓 마스크가 필요합니다")


def _pixel_points(points, shape):
    coords = np.asarray(points, dtype=float)
    height, width = shape
    if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords) or not np.isfinite(coords).all():
        raise ValueError("유한하고 비어 있지 않은 xy 좌표가 필요합니다")
    if (coords < 0).any() or (coords[:, 0] > width - 1).any() or (coords[:, 1] > height - 1).any():
        raise ValueError("후보 좌표가 이미지 밖입니다")

    # 경계 점의 픽셀을 읽을 뿐, 경로 사이를 보간해 연결하지 않는다.
    pixels = np.rint(coords).astype(int)
    return pixels[:, 0], pixels[:, 1]


def _candidate_overlap(candidate, masks, shape):
    tip_x, tip_y = _pixel_points([candidate["tip_xy"]], shape)
    paths = candidate.get("boundary_paths")
    if not isinstance(paths, list) or len(paths) != 2:
        raise ValueError("관찰된 경계 경로 두 개가 필요합니다")

    samples = [_pixel_points(path, shape) for path in paths]
    tip_labels = [name for name, mask in masks.items() if bool(mask[tip_y[0], tip_x[0]])]
    ratios = {name: [float(mask[y, x].mean()) for x, y in samples] for name, mask in masks.items()}
    overlaps = any(name in tip_labels or any(v > 0 for v in ratios[name])
                   for name in ("topwear", "bottomwear", "objects"))
    return dict(tip_labels=tip_labels, boundary_path_overlap_fractions=ratios,
                state="context_overlap_observed" if overlaps else "context_overlap_not_observed",
                handwear_confirms_bare_hand=False, handwear_scope="mixed_hands_arms_sleeves_and_gloves",
                absence_is_hand_evidence=False,
                overlaps_are_predictions_not_ground_truth=True,
                eligible_for_automatic_exclusion=False, retained_for_review=True)


def _summarize_context(regions):
    candidates = [c for r in regions for c in r["candidates"]]
    return dict(candidate_count=len(candidates), retained_count=len(candidates),
                overlap_candidate_count=sum(c["semantic_context"]["state"] == "context_overlap_observed"
                                            for c in candidates),
                hand_ownership_confirmed_count=0, finger_count_confirmed=False)
