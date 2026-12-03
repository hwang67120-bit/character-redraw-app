"""사용자 판정에 묶인 검지 끝 수정 준비. 생성·손 품질 판정은 수행하지 않는다."""
import hashlib
import struct

import numpy as np
from PIL import Image, ImageFilter


def candidate_pixel_sha256(candidate):
    """인코딩 방식 대신 크기와 RGB 픽셀을 고정하여 판정 대상 교체를 막는다."""
    rgb = candidate.convert("RGB")
    payload = struct.pack(">II", *rgb.size) + rgb.tobytes()
    return hashlib.sha256(payload).hexdigest()


def prepare_index_tip_repair(candidate, feedback, appearance_prompt):
    """해당 후보의 중지 통과·검지 미달 판정으로 국소 지시만 만든다."""
    if feedback.get("candidate_pixel_sha256") != candidate_pixel_sha256(candidate):
        raise ValueError("사용자 판정과 수정할 이미지가 다릅니다.")
    if feedback.get("middle_finger") != "accepted" or feedback.get("index_tip") != "needs_correction":
        raise ValueError("중지 유지와 검지 끝 수정 판정이 필요합니다.")
    if not isinstance(appearance_prompt, str) or not appearance_prompt.strip():
        raise ValueError("그림체·동일성·의상 조건이 필요합니다.")

    instruction = (
        "Edit only the inaccurate index fingertip of the closed fist in front of the waist in image 3. "
        "Keep the already accepted middle finger unchanged, including its contour, position and shading. "
        "Preserve the other fingers, fist size, wrist connection, sleeve, arm and shoulders. "
        "Form one coherent curled index finger connected to its existing base. "
        "Where its tip is visible, give it a continuous rounded contour separated from the garment; "
        "where naturally occluded, keep the occlusion instead of inventing an exposed fingertip. "
        "Do not open the fist, expose all five fingertips, add a finger, rebuild the arm, or stretch any limb. "
        "Preserve the face, hair, clothing, lighting, framing and the hand beside the window."
    )
    return dict(
        state="requires_region_review", executable=False,
        candidate_pixel_sha256=feedback["candidate_pixel_sha256"],
        prompt=appearance_prompt.strip() + "\n" + instruction,
        correction_scope="index_tip", preserved_user_accepted_parts=["middle_finger"],
        finger_shape_assessed=False, preservation_verified=False,
        user_quality_approved=False,
        required_evidence=["reviewed_index_edit_mask", "reviewed_middle_finger_keep_mask",
                           "existing_protection_conflicts_resolved", "post_composite_pixel_and_visual_review"],
    )


def inspect_finger_focus_masks(size, edit_mask, keep_mask, *, regions_reviewed=False):
    """별도로 지정한 수정·보존 영역의 충돌을 검사한다. 손가락 식별은 하지 않는다."""
    result = dict(state="blocked", reasons=[], executable=False,
                  finger_identity_assessed=False, user_quality_approved=False)
    if regions_reviewed is not True:
        result["reasons"].append("finger_regions_not_reviewed")

    arrays = []
    for name, mask in (("edit", edit_mask), ("keep", keep_mask)):
        if not isinstance(mask, Image.Image) or mask.mode != "L" or mask.size != size:
            result["reasons"].append(name + "_mask_invalid")
            return result

        pixels = np.asarray(mask)
        if not np.isin(pixels, [0, 255]).all() or not np.any(pixels == 255):
            result["reasons"].append(name + "_mask_empty_or_not_binary")
            return result

        arrays.append(pixels)

    # 합성 경계의 번짐이 통과한 중지에 닿지 않도록 2픽셀 여유도 검사한다.
    expanded_keep = np.asarray(keep_mask.filter(ImageFilter.MaxFilter(5)))
    overlap = int(np.count_nonzero((arrays[0] > 0) & (expanded_keep > 0)))
    result["protected_margin_overlap_pixels"] = overlap
    if overlap:
        result["reasons"].append("accepted_finger_or_margin_intersects_edit")
    if not result["reasons"]:
        result["state"] = "spatially_disjoint_other_guards_required"

    # 이 검사만으로 생성 실행이나 손 모양 합격을 허용하지 않는다.
    return result
