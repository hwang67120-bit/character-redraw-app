"""양손 관찰 계획을 별도 위치 안내로 만든다. 숨은 골격·윤곽을 확정하지 않는다."""
import hashlib
import json
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from genai_lab.core.style_redraw_structure_reference import validate_structure_reference, validate_paired_hand_instruction


def pixel_sha(image):
    """그림의 픽셀로 SHA-256을 만든다.

    입력: image — PIL 그림.
    반환: str — 16진수 64자.
    """
    return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def _point(value, size, allowed):
    """안내 기준점이 유효하고 승인된 영역 안에 있는지 확인한다.

    입력: value — (x, y), size — (너비, 높이), allowed — 승인된 영역(bool 배열).
    반환: (x, y) 반올림한 정수. 어긋나면 ValueError.
    """
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError("안내 좌표가 유효하지 않습니다.")

    x, y = value
    if not (0 <= x < size[0] and 0 <= y < size[1]) or not allowed[int(y), int(x)]:
        raise ValueError("안내 기준점이 승인된 공동 영역 밖입니다.")

    return (round(x), round(y))


def render_hand_structure_guide(plan, allowed_mask):
    """손목-관찰 중심의 위치만 그린다. 검출 상자·크기 범위·손가락·책 윤곽은 그리지 않는다."""
    if (plan.get("state") != "structure_review_required" or plan.get("executable") is not False
            or plan.get("user_approved_scope") != ["connection_naturalness"]):
        raise ValueError("검토용 연결 계획이 필요합니다.")

    size = tuple(plan["canvas_size"])
    if not isinstance(allowed_mask, Image.Image) or allowed_mask.mode != "L" or allowed_mask.size != size:
        raise ValueError("계획과 공동 영역의 크기 또는 모드가 다릅니다.")

    allowed = np.asarray(allowed_mask)
    if not np.isin(allowed, [0, 255]).all() or not 0 < (allowed > 0).mean() <= .35:
        raise ValueError("공동 영역은 35% 이하의 비어 있지 않은 이진 마스크여야 합니다.")
    if plan["occlusion"]["hand_to_hand_depth_order"] != "unknown":
        raise ValueError("미확정 깊이 순서를 안내에 넣지 않습니다.")

    hands = plan.get("hands", [])
    if [h.get("id") for h in hands] != ["screen_left", "screen_right"]:
        raise ValueError("화면 좌우 대응이 다릅니다.")

    image = Image.new("RGB", size, (128, 128, 128))
    lines = Image.new("L", size)
    draw, support_draw = ImageDraw.Draw(image), ImageDraw.Draw(lines)
    anchors = []
    for hand, color in zip(hands, ((40, 170, 220), (235, 160, 55))):
        if hand.get("finger_joints") is not None or hand.get("hidden_geometry") is not None:
            raise ValueError("숨은 관절은 그리지 않습니다.")

        box = hand["visible_detection_box_px"]
        if (len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                or not 0 <= box[0] < box[2] <= size[0] or not 0 <= box[1] < box[3] <= size[1]):
            raise ValueError("관찰 상자가 유효하지 않습니다.")

        wrist = _point(hand["wrist_px"], size, allowed)
        center = _point([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], size, allowed)
        for painter, ink in ((draw, color), (support_draw, 255)):
            painter.line([wrist, center], fill=ink, width=4)
            for x, y in (wrist, center):
                painter.ellipse((x - 5, y - 5, x + 5, y + 5), outline=ink, width=2)

        anchors.append(dict(id=hand["id"], wrist=wrist, observed_center=center))

    # 선은 이미 있는 편집 가능 영역 안으로 잘린다. 수리 마스크를 넓히지 않는다.
    support = (np.asarray(lines.filter(ImageFilter.MaxFilter(9))) > 0) & (allowed > 0)
    pixels = np.array(image)
    pixels[~support] = 128
    image = Image.fromarray(pixels)
    mask = Image.fromarray((support * 255).astype("uint8"))
    image, mask = validate_structure_reference(image, mask, size)
    audit = dict(role="wrist_to_observed_hand_center_proposal", anchors=anchors,
        geometry_not_drawn=["finger_joints", "hand_outline", "size_range", "book_outline", "hidden_depth"],
        limited_to_existing_edit=True, quality_verified=False,
        guide_pixel_sha256=pixel_sha(image), mask_pixel_sha256=pixel_sha(mask))
    return image, mask, audit


def paired_guide_prompt(base_prompt, reference_count):
    """참조 번호만 확장하고 기존 문장을 자르지 않는다. 길이는 호출자가 실제 토크나이저로 검사한다."""
    if type(reference_count) != int or reference_count not in (1, 2) or not base_prompt.strip():
        raise ValueError("원본 참조 수와 기본 지시가 필요합니다.")

    suffix = (f" Image {reference_count+1} is the editing canvas; image {reference_count+2} is a schematic, not anatomy truth. "
        "Blue links the screen-left wrist to its observed hand centre; orange links the screen-right wrist. "
        "Use these as soft placement hints for two distinct connected hands, not hand outlines or size rules; "
        "keep hidden fingers hidden. Infer natural book contact; hidden depth is unspecified. "
        "Do not reproduce diagram colours or lines. Preserve identity, clothes, style and all pixels outside the edit.")
    return validate_paired_hand_instruction(base_prompt.rstrip() + suffix, reference_count)


def make_guide_packet(plan, candidate, edit_mask, base_prompt, reference_count):
    """실행 대상과 안내를 해시로 묶는다. 계획 원본과 실행 대상은 같은 좌표계의 서로 다른 이미지일 수 있다."""
    if candidate.mode != "RGB" or list(candidate.size) != plan["canvas_size"]:
        raise ValueError("실행 대상 캔버스가 다릅니다.")

    image, mask, audit = render_hand_structure_guide(plan, edit_mask)
    return dict(image=image, mask=mask, prompt=paired_guide_prompt(base_prompt, reference_count),
        reference_count=reference_count, candidate_pixel_sha256=pixel_sha(candidate),
        edit_pixel_sha256=pixel_sha(edit_mask), plan_sha256=hashlib.sha256(
            json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        plan_source_sha256=plan["source_sha256"], audit=audit)


def bind_hand_structure_guide(draw, packet):
    """명시적 호출에만 안내를 전달한다. 모델 로드·재시도·기본값 변경은 하지 않는다."""
    image, mask = packet["image"].copy(), packet["mask"].copy()
    frozen = {key: packet[key] for key in ("prompt", "reference_count", "candidate_pixel_sha256", "edit_pixel_sha256")}
    audit = dict(packet["audit"])
    if pixel_sha(image) != audit["guide_pixel_sha256"] or pixel_sha(mask) != audit["mask_pixel_sha256"]:
        raise ValueError("안내 묶음이 변경됐습니다.")

    def draw_with_guide(**kwargs):
        """고정해 둔 묶음과 같은 호출일 때만 구조 안내를 붙여 그리고, 안내가 실제로 전달됐는지 확인한다.

        입력: kwargs — 그리기 함수에 넘길 값(prompt·image·mask_image·image_reference 등).
        반환: 그려진 그림. 대상·마스크·문장·참조 수가 다르거나 전달 증거가 맞지 않으면 ValueError.
        """
        if (kwargs.get("prompt") != frozen["prompt"]
                or len(kwargs.get("image_reference", [])) != frozen["reference_count"]
                or pixel_sha(kwargs["image"]) != frozen["candidate_pixel_sha256"]
                or pixel_sha(kwargs["mask_image"]) != frozen["edit_pixel_sha256"]):
            raise ValueError("실행 대상·마스크·문장·참조 수가 고정 묶음과 다릅니다.")

        if any(key in kwargs for key in ("structure_reference", "structure_mask", "structure_purpose")):
            raise ValueError("기존 구조 안내와 중복 연결할 수 없습니다.")

        result = draw(**kwargs, structure_reference=image.copy(), structure_mask=mask.copy(),
                    structure_purpose="paired_hands")
        delivery = result.info.get("repair_reference_audit", {}).get("structure_reference", {})
        if (delivery.get("image_number") != frozen["reference_count"] + 2
                or delivery.get("retained_tokens", 0) <= 0
                or delivery.get("mask_sha256") != audit["mask_pixel_sha256"]
                or delivery.get("sanitized_rgb_sha256") != audit["guide_pixel_sha256"]):
            raise ValueError("구조 안내의 실제 전달 증거가 일치하지 않습니다.")

        result.info["hand_structure_delivery"] = {**audit, "delivered": True, "quality_verified": False}
        return result

    return draw_with_guide
