"""명시한 윤곽 안/밖 표본의 소실·침범만 검사한다. 손가락 정상 판정은 아니다."""
import hashlib
import struct
import numpy as np
from PIL import Image


def source_pixel_sha256(image):
    """그림의 크기와 픽셀로 SHA-256을 만든다(파일 형식과 무관하게 같은 그림이면 같은 값).

    입력: image — PIL 그림.
    반환: str — 16진수 64자.
    """
    return hashlib.sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()


def _sample_patches(image, points):
    """지정 좌표 주변 3×3의 중앙색을 읽는다. 경계 밖은 잘라 맞추지 않는다."""
    if not isinstance(points, list) or not points:
        raise ValueError("검사 표본이 없습니다.")

    array = np.asarray(image, dtype=float)
    values = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2 or any(type(v) is not int for v in point):
            raise ValueError("표본은 정수 좌표여야 합니다.")

        x, y = point
        if not (1 <= x < image.width - 1 and 1 <= y < image.height - 1):
            raise ValueError("표본의 여유가 화면 밖입니다.")

        values.append(np.median(array[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3), axis=0))

    return np.asarray(values)


def inspect_contour_presence(source, candidate, profile):
    """고정 원본의 명시적 표본으로 후보를 검사해 검토·차단·판정불가를 구분한다."""
    result = dict(state="unassessed", reasons=[], anatomy_assessed=False,
                automatic_adoption=False, user_quality_approved=False)
    try:
        if any(not isinstance(im, Image.Image) or im.mode != "RGB" for im in (source, candidate)):
            raise ValueError("RGB 이미지가 필요합니다.")
        if source.size != candidate.size or profile.get("size") != list(source.size):
            raise ValueError("원본과 후보의 좌표계가 다릅니다.")
        if profile.get("source_pixel_sha256") != source_pixel_sha256(source):
            raise ValueError("윤곽 표본이 지정된 원본과 다릅니다.")
        if profile.get("basis") != "agent_local_contour_proposal_not_anatomy_ground_truth":
            raise ValueError("표본의 한계를 명시해야 합니다.")

        fore = _sample_patches(source, profile["foreground_reference"])
        back = _sample_patches(source, profile["background_reference"])
        fg = np.median(fore, axis=0)
        bg = np.median(back, axis=0)
        separation = float(np.linalg.norm(fg - bg))
        result["reference_separation_rgb"] = separation
        if separation < 35:
            result["reasons"].append("reference_colours_not_separable")
            return result

        # 후보의 고정 문맥 색조가 달라졌으면 피부 소실로 단정하지 않는다.
        newfg = np.median(_sample_patches(candidate, profile["foreground_reference"]), axis=0)
        newbg = np.median(_sample_patches(candidate, profile["background_reference"]), axis=0)
        if max(np.linalg.norm(newfg - fg), np.linalg.norm(newbg - bg)) > .25 * separation:
            result["reasons"].append("context_colour_shift_requires_review")
            return result

        rows = []
        bad = False
        uncertain = False
        for role in ("required_foreground", "required_background"):
            samples = _sample_patches(candidate, profile[role])
            margin = (np.linalg.norm(samples - bg, axis=1) - np.linalg.norm(samples - fg, axis=1)) / separation
            if role == "required_background":
                margin = -margin

            missing = int(np.count_nonzero(margin < -.15))
            ambiguous = int(np.count_nonzero(np.abs(margin) <= .15))
            rows.append(dict(role=role, total=len(samples), contradictions=missing, ambiguous=ambiguous, margins=margin.tolist()))
            bad |= missing > 0
            uncertain |= ambiguous > 0

        result["checks"] = rows
        if bad:
            result["state"] = "blocked_contour_mismatch"
            result["reasons"].append("required_contour_sample_missing_or_invaded")
        elif uncertain:
            result["reasons"].append("contour_sample_ambiguous")
        else:
            result["state"] = "contour_samples_consistent_shape_unverified"

        return result
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        result["reasons"].append(str(error))
        return result
