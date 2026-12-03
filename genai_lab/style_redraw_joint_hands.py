"""겹친 양손을 공동 수정한다. 가려진 손가락 좌표나 앞뒤 소유권은 추측하지 않는다."""
import numpy as np
from PIL import Image


def _binary(mask, size):
    """공동 영역 마스크를 확인하고 참/거짓 배열로 바꾼다.

    입력: mask — L 모드 PIL 그림, size — (너비, 높이).
    반환: bool 배열. 크기가 다르거나 0·255 말고 다른 값이 있으면 ValueError.
    """
    if not isinstance(mask, Image.Image) or mask.mode != "L" or mask.size != size:
        raise ValueError("공동 영역 마스크는 같은 크기의 L 이미지여야 합니다.")

    values = np.asarray(mask)
    if not np.isin(values, [0, 255]).all():
        raise ValueError("공동 영역은 이진 마스크여야 합니다.")

    return values > 0


def build_joint_hand_masks(allowed_region, joint_region, shared_boundary, fixed_anchors):
    """입력 범위 안의 양손·공유 경계만 수정 가능하게 하고 나머지를 보호한다.

    fixed_anchors에는 확인된 얼굴·책 중심·팔 부분만 넣는다. 공유 경계와 충돌하면
    잘못된 부분을 조용히 보호하지 않고 중단한다. 결과는 품질 승인이 아니다.
    """
    if not isinstance(allowed_region, Image.Image):
        raise ValueError("허용 영역 이미지가 필요합니다.")

    size = allowed_region.size
    allowed, joint, shared, fixed = [_binary(m, size) for m in
        (allowed_region, joint_region, shared_boundary, fixed_anchors)]
    if not joint.any() or joint.mean() > .35 or not shared.any():
        raise ValueError("공동 영역이 없거나 너무 크거나 공유 경계가 없습니다.")
    if np.any(joint & ~allowed) or np.any(shared & ~joint):
        raise ValueError("공동 영역 또는 공유 경계가 지정 범위를 벗어났습니다.")
    if np.any(joint & fixed):
        raise ValueError("공동 수정 영역과 보호 기준이 충돌합니다. 경계를 다시 검토해야 합니다.")

    edit = Image.fromarray((joint * 255).astype(np.uint8))
    protected = Image.fromarray((~joint * 255).astype(np.uint8))
    return edit, protected, dict(state="cpu_region_ready", joint_pixels=int(joint.sum()),
        shared_pixels=int(shared.sum()), fixed_anchor_overlap=0,
        initialization_policy="neutral_joint_region_v1", automatic_adoption=False,
        hidden_geometry=None, quality_verified=False)
