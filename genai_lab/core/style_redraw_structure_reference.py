"""국소 복구용 별도 윤곽 참조. 구조 효과는 GPU에서 별도로 확인해야 한다."""
import hashlib
import numpy as np
from PIL import Image


def validate_structure_reference(image, mask, canvas_size):
    """같은 좌표계의 명시적 안내 영역만 허용하고 원본과 분리된 사본을 반환한다."""
    if image is None and mask is None:
        return None, None
    if not isinstance(image, Image.Image) or image.mode != "RGB" or image.size != canvas_size:
        raise ValueError("윤곽 안내는 작업 캔버스와 같은 크기의 RGB여야 합니다.")
    if not isinstance(mask, Image.Image) or mask.mode != "L" or mask.size != canvas_size:
        raise ValueError("윤곽 안내 영역은 같은 크기의 L 마스크여야 합니다.")

    values = np.asarray(mask)
    if not np.isin(values, [0, 255]).all() or not values.any() or (values > 0).mean() > .35:
        raise ValueError("윤곽 안내 영역은 비어 있지 않은 이진 마스크이며 화면의 35% 이하여야 합니다.")
    if any(v % 16 for v in canvas_size):
        raise ValueError("윤곽 안내 캔버스는 16 배수여야 합니다.")

    return image.copy(), mask.copy()


def encode_structure_reference(inpaint, image, mask, generator, encode_canvas):
    """영역 밖은 중립색으로 비운 뒤 VAE를 한 번 거치고 안내 격자만 선택한다."""
    import torch
    support = np.asarray(mask) > 0
    pixels = np.array(image)
    pixels[~support] = 128
    encoded = encode_canvas(inpaint, Image.fromarray(pixels), mask, generator)
    mean = inpaint.vae.bn.running_mean.view(1, -1, 1, 1).to(encoded)
    variance = inpaint.vae.bn.running_var.view(1, -1, 1, 1).to(encoded)
    normalized = (encoded - mean) / torch.sqrt(variance + inpaint.vae.config.batch_norm_eps)
    if not torch.isfinite(normalized).all().item():
        raise ValueError("윤곽 안내 잠재값에 유효하지 않은 값이 있습니다.")

    multiple = inpaint.vae_scale_factor * 2
    height, width = support.shape
    active = support.reshape(height // multiple, multiple, width // multiple, multiple).any(axis=(1, 3))
    keep = torch.as_tensor(active.reshape(-1), device=encoded.device)
    audit = dict(role="local_structure_hint_not_identity_or_quality_truth",
                 canvas_size=list(image.size), retained_tokens=int(keep.sum().item()),
                 excluded_tokens=int((~keep).sum().item()),
                 sanitized_rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                 mask_sha256=hashlib.sha256(np.asarray(mask).tobytes()).hexdigest())
    return normalized, keep, audit


def filter_structure_and_canvas(latents, ids, keep_canvas, keep_structure):
    """앞쪽 동일성·의상은 보존하고 캔버스와 안내의 마스크만 각각 적용한다."""
    import torch
    prefix = latents.shape[1] - keep_canvas.numel() - keep_structure.numel()
    if prefix <= 0 or ids.shape[1] != latents.shape[1]:
        raise ValueError("윤곽 안내의 참조 토큰 또는 좌표 길이가 맞지 않습니다.")

    keep = torch.cat([torch.ones(prefix, dtype=torch.bool, device=latents.device),
                      keep_canvas.to(latents.device), keep_structure.to(latents.device)])
    return latents[:, keep], ids[:, keep.to(ids.device)]


def append_structure_instruction(prompt, reference_count):
    """기존 image 1/2 대상을 유지하고 마지막 별도 안내의 역할을 명시한다."""
    if type(reference_count) is not int or reference_count not in (1, 2):
        raise ValueError("윤곽 시험의 캐릭터·의상 참조 수가 다릅니다.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("기존 생성 지시가 필요합니다.")

    index = reference_count + 2
    return prompt.rstrip() + (f"\nImage {index} is a local contour diagram in the editing canvas coordinates. "
        "Use its line only as a proposed silhouette for the bent index finger. "
        "Render a natural finger consistent with the existing hand and wrist, preserving their size and pose. "
        "Do not reproduce the diagram line, neutral background, labels, or diagram colours. "
        "Do not treat this diagram as a character, garment, or style reference.")


def validate_paired_hand_instruction(prompt, reference_count):
    """양손용 완성 문장을 검증하며 검지 전용 문장을 덧붙이지 않는다."""
    if type(reference_count) is not int or reference_count not in (1, 2):
        raise ValueError("양손 안내의 참조 수가 다릅니다.")

    canvas, guide = reference_count + 1, reference_count + 2
    marker = f"Image {canvas} is the editing canvas; image {guide} is a schematic, not anatomy truth."
    if not isinstance(prompt, str) or marker not in prompt:
        raise ValueError("양손 안내의 캔버스·구조 참조 번호가 맞지 않습니다.")

    required = ("screen-left wrist", "screen-right wrist", "two distinct connected hands",
                "keep hidden fingers hidden", "Do not reproduce diagram colours or lines")
    if any(part not in prompt for part in required) or "bent index finger" in prompt:
        raise ValueError("양손 연결 지시가 빠졌거나 검지 전용 지시가 섞였습니다.")

    return prompt
