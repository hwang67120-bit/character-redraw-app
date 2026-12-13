"""얼굴 다듬기(D-243, 사용자 11/1 "남은 크레딧 다 쓰고 이미지 생성 마무리" — 전신 구도에서 얼굴이 작아 눈·얼굴 세부가 뭉개짐).

후보 그림에서 머리를 찾아(deepghs anime_head_detection) 머리 상자의 1.9배 정사각형을 잘라 1024로 키우고, 같은 FLUX + 그림체 LoRA로
'원래 얼굴에서 출발해 뒤쪽 단계만 다시 그리기'(flux_img2img, 세기 0.5)를 한 뒤 원래 크기로 줄여 위상상관으로 맞추고 가장자리를
부드럽게 한 타원으로 붙인다. 편집으로 새로 그리면 구도·표정이 바뀌어 붙일 수 없었다(S41 1판 6/6 어긋남). 어긋남이 크거나 머리를
못 찾으면 그대로 둔다. S41 2판: 6/6 붙음(어긋남 0.2px 이하), 후보 1장 +18초, 최고 6.0GiB.

12/03 사용자 '네, 연결' 두 가지:
  - 붙일 때 어긋남을 픽셀 단위로만 맞춘다(소수점 이동은 그림을 보간해 흐리게 만들었다 — paste 설명).
  - 얼굴이 이미 커서 머리 둘레 정사각형이 1024 이상이면(확대 없음) 얼굴 자리만 좁게 잘라 다듬는다(face_square).
    얼굴 자리는 인체 검사가 이미 재 둔 자세 추정의 얼굴 점으로 잡고, 점을 못 쓰면 머리 상자에서 계산한다. 그것도 1024 이상이면 다듬지 않는다.
"""
import numpy as np

CROP_SCALE = 1.9            # 머리 상자의 1.9배 정사각형(귀·머리카락 끝까지)
FACE_SIZE = 1024
FACE_POINTS = slice(24, 92)  # 자세 추정(134점: 몸 18·발 6·얼굴 68·손 42)에서 얼굴 68점(턱선·눈썹·코·눈·입)
FACE_POINT_SCORE = 0.3      # 이 점수 이상인 얼굴 점만 쓴다
FACE_POINT_COUNT = 40       # 쓸 수 있는 얼굴 점이 이보다 적으면 얼굴 점을 믿지 않는다
FACE_POINTS_SCALE = 1.7     # 얼굴만 좁게: 얼굴 점 상자(눈썹~턱) 긴 변의 이 배수가 자를 정사각형의 변(임시 — 12장에서 고른 값, face_square 설명)
FACE_POINTS_LIFT = 0.15     # 얼굴만 좁게: 정사각형 중심을 얼굴 점 상자 중심에서 이만큼(긴 변 대비) 위로(이마·앞머리는 눈썹 위에 있다)
FACE_INNER = 0.9            # 얼굴 점을 못 쓸 때: 머리 상자 긴 변의 이 배수가 자를 정사각형의 변(임시)
FACE_DROP = 0.14            # 얼굴 점을 못 쓸 때: 정사각형 중심을 머리 상자 중심에서 이만큼(긴 변 대비) 아래로(얼굴은 머리 상자의 아래쪽에 있다)
STRENGTH = 0.5              # 4단계 중 뒤쪽 2단계만(0.75는 세부가 더 바뀜)
MAX_SHIFT = 12.0            # 원래 크기에서 이보다 어긋나면 붙이지 않는다
FEATHER = 0.18              # 타원 가장자리 부드럽게(자른 변 대비)
MIN_SIDE = 96               # 이보다 작은 머리 상자는 다듬지 않는다(검출 잡음)
SEED = 7
NOT_ENLARGED = "얼굴이 이미 커서 다듬어도 확대되지 않음"
PROMPT = ("Redraw image 1, a close-up of the character's head, as the same picture with much finer detail: keep exactly the same "
          "face, expression, head angle, hair shape, hair colour, eye colour, ears, accessories, lighting and framing as image 1. "
          "The character is the one shown in image 2. Sharp detailed eyes with clear reflections and eyelashes, fine individual "
          "hair strands, clean crisp line art, smooth soft shading. No text, no new objects.")


def head_box(rgb, head_cache):
    """가장 확실한 머리 상자 [x0, y0, x1, y1]과 점수. 없으면 None."""
    import huggingface_hub.constants as hub
    from PIL import Image
    hub.HF_HUB_CACHE = str(head_cache)
    from imgutils.detect import detect_heads
    found = detect_heads(Image.fromarray(np.asarray(rgb, np.uint8)))
    if not found:
        return None

    (x0, y0, x1, y1), _, score = max(found, key=lambda d: d[2])
    return [int(x0), int(y0), int(x1), int(y1)], float(score)


def square(box, w, h):
    """머리 상자 → 그림 안에 들어가는 정사각형 (left, top, side)."""
    x0, y0, x1, y1 = box
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, CROP_SCALE * max(x1 - x0, y1 - y0)
    side = int(min(side, w, h))
    left = int(min(max(cx - side / 2, 0), w - side))
    top = int(min(max(cy - side / 2, 0), h - side))
    return left, top, side


def face_points_box(record):
    """관절 검사 기록 한 장(style_redraw_pose_evidence) → 얼굴 68점을 두르는 상자 [x0, y0, x1, y1](눈썹~턱), 믿을 수 없으면 None."""
    if not isinstance(record, dict) or record.get("state") != "observed":
        return None

    points, scores = (record.get("points") or [[]])[0][FACE_POINTS], (record.get("scores") or [[]])[0][FACE_POINTS]
    good = [
        point
        for point, score in zip(points, scores)
        if score is not None and score >= FACE_POINT_SCORE and len(point) >= 2
    ]
    if len(good) < FACE_POINT_COUNT:
        return None

    xs, ys = [float(point[0]) for point in good], [float(point[1]) for point in good]
    return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]


def face_points_usable(box, face_points):
    """얼굴 점 상자가 머리 상자와 맞는가: 중심이 머리 상자 안에 있고 긴 변이 머리 상자 긴 변의 0.25~0.9배(12장은 0.40~0.49배)."""
    if not face_points or len(face_points) != 4:
        return False

    x0, y0, x1, y1 = (float(v) for v in face_points)
    longer = max(box[2] - box[0], box[3] - box[1])
    size = max(x1 - x0, y1 - y0)
    return (longer > 0 and box[0] <= (x0 + x1) / 2 <= box[2] and box[1] <= (y0 + y1) / 2 <= box[3] and 0.25 * longer <= size <= 0.9 * longer)


def face_square(box, w, h, face_points=None):
    """얼굴 자리만 덮는 정사각형 (left, top, side, 근거). 얼굴이 커서 머리 둘레 정사각형(square)으로는 확대가 없을 때 쓴다.
    근거 "points": 자세 추정의 얼굴 점 상자(face_points_box, 인체 검사가 후보마다 이미 재 둔 것)에서 — 기본.
    근거 "head_box": 얼굴 점이 없거나 머리 상자와 맞지 않을 때 머리 상자에서.
    12/03 시험(face_tight_detail_trial, 12장): 얼굴만 좁게 잘라 1.5~3.6배 키워 다듬으면 이음매 없이 붙고 손 변화 0~5%, 되돌림 0,
      픽셀 단위로 붙였을 때 눈 둘레 선명도가 12장 모두 올랐다(+56~107%). 그 시험은 얼굴 자리를 부위 분할(See-through)로 찾았는데,
      앱의 이 단계는 FLUX가 올라와 있어 부위 분할을 함께 올릴 수 없다(메모리 상한) → 새 모델 없이 이미 있는 기록으로 잡는다.
    얼굴 점(같은 12장): 68점이 12장 모두 잡혔고 턱 끝은 부위 분할의 얼굴 상자와 15px 안에서 맞았다. 긴 변의 1.7배·0.15배 위면
      시험 자리와 겹침(IoU) 0.70~0.82, 확대 1.44~3.24배(시험 1.46~3.58배).
    머리 상자(같은 12장): 얼굴 상자의 긴 변이 머리 상자 긴 변의 0.45~0.67배로 캐릭터마다 달라(동물 귀·모자가 머리 상자를 키움)
      넓게 잡을 수밖에 없다 — 0.9배·0.14배 아래면 시험 자리와 겹침 0.43~0.71, 확대 1.27~2.44배.
    **두 값 모두 이 자리로 다듬은 결과를 아직 생성으로 확인하지 않았다(임시).**"""
    x0, y0, x1, y1 = box
    if face_points_usable(box, face_points):
        fx0, fy0, fx1, fy1 = (float(v) for v in face_points)
        size = max(fx1 - fx0, fy1 - fy0)
        cx, cy, side, source = (fx0 + fx1) / 2, (fy0 + fy1) / 2 - FACE_POINTS_LIFT * size, FACE_POINTS_SCALE * size, "points"
    else:
        longer = max(x1 - x0, y1 - y0)
        cx, cy, side, source = (x0 + x1) / 2, (y0 + y1) / 2 + FACE_DROP * longer, FACE_INNER * longer, "head_box"

    side = int(min(side, w, h))
    side -= side % 2
    left = int(min(max(cx - side / 2, 0), w - side))
    top = int(min(max(cy - side / 2, 0), h - side))
    return left, top, side, source


def detail_crop(box, w, h, face_points=None):
    """머리 상자 → 다듬을 정사각형과 방식 dict(crop=[left, top, side], mode[, face_from]).
    mode: "head" = 머리 둘레(기본), "face" = 얼굴만 좁게(머리 둘레로는 확대가 없을 때, face_from = 얼굴 자리의 근거)."""
    left, top, side = square(box, w, h)
    if side < FACE_SIZE:
        return dict(crop=[left, top, side], mode="head")

    left, top, side, source = face_square(box, w, h, face_points)
    return dict(crop=[left, top, side], mode="face", face_from=source)


def detail_region(rgb, head_cache, face_points=None):
    """다듬을 자리만 미리 잰다(다시 그리지 않음) → dict(box, score, crop=[left, top, side], mode[, face_from]). 머리를 못 찾거나 너무 작으면 None.
    detail_face가 쓰는 것과 같은 검출·같은 규칙이라 같은 그림·같은 얼굴 점이면 같은 자리가 나온다."""
    found = head_box(rgb, head_cache)
    if not found:
        return None

    box, score = found
    if max(box[2] - box[0], box[3] - box[1]) < MIN_SIDE / CROP_SCALE:
        return None

    h, w = np.asarray(rgb).shape[:2]
    return dict(detail_crop(box, w, h, face_points), box=box, score=round(score, 3))


def touches(crop, box):
    """상자가 붙이는 타원(자른 정사각형에 내접, 그 밖은 가중치 0) 안에 걸치는가."""
    left, top, side = crop
    cx, cy = left + side / 2, top + side / 2
    px, py = min(max(cx, float(box[0])), float(box[2])), min(max(cy, float(box[1])), float(box[3]))
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5 < side / 2


def review_block(crop, hand_boxes):
    """손·팔 검사에 걸린('인체 검토 필요') 후보를 다듬어도 되는가 → 막는 이유(없으면 None).
    12/03 실제 생성(고양이 귀·간호사 상반신 6장): 얼굴이 이미 큰 그림은 자른 변이 화면 폭 전체(1024)라 확대가 없고, 붙이는 타원이 화면의 약 30%를 덮어
      간호사 3장은 손 상자 안 픽셀의 53~85%가 바뀌었다(손 모양은 유지, 색·명암이 달라짐). '다듬기는 머리 둘레만 바꾼다'는 전제가 이런 그림에서는 틀림.
      기존 기록 601건(모두 손·팔 검사를 통과한 후보)에서도 204건이 손이 타원에 걸쳤다 — 그쪽은 다듬은 뒤 다시 검사해 통과해야 붙지만,
      검토 필요 후보는 다시 검사해도 '통과'를 요구할 수 없으므로 손을 건드리는 다듬기 자체를 하지 않는다.
    not_enlarged: 자른 변이 FACE_SIZE 이상 — 키우지 않으니 선명해질 것이 없다(이 완화의 목적은 작은 얼굴의 선명도).
      같은 날 사용자 결정으로 이 조건은 모든 후보에 적용된다(detail_face가 스스로 건너뜀) — 여기서는 검토 필요 후보를 다시 그리기 전에 먼저 거른다.
      crop은 실제로 다듬을 자리(detail_region의 crop — 큰 얼굴이면 얼굴만 좁게 자른 자리)를 넘긴다.
    hands_in_region: 검출된 손 상자가 붙이는 타원에 걸침."""
    if crop[2] >= FACE_SIZE:
        return "not_enlarged"
    if any(touches(crop, box) for box in hand_boxes or ()):
        return "hands_in_region"

    return None


def paste(base, detail, left, top, side):
    """detail(side×side)을 위상상관으로 맞춰 타원 가중치로 base에 붙인다. 반환 (그림, dict). 어긋남은 **픽셀 단위로 반올림**해 옮긴다(moved).
    12/03: 전에는 잰 소수점 어긋남만큼 그대로 옮겼는데(cv2.warpAffine 보간), 0.5px 옮긴 두 장은 눈 둘레 선명도가 다듬기 전보다
      낮아졌고(955→532, 1627→857) 0.05~0.1px 옮긴 장도 일부 잃었다. 다시 그린 얼굴 자체는 12장 모두 또렷했다 — 흐려짐은 붙이기에서 생겼다.
      픽셀 단위로만 옮기면 같은 12장이 모두 다듬기 전보다 또렷하다(위 두 장 1544·2542). 남는 어긋남은 0.5px 이하이고 가장자리는 타원으로 섞인다.
      사용자 '네, 연결' — 다듬기가 붙는 모든 그림의 결과가 이 변경 전과 달라진다(더 또렷한 쪽)."""
    import cv2
    from scipy.ndimage import gaussian_filter
    base = np.asarray(base, np.uint8)
    detail = np.asarray(detail, np.uint8)
    region = base[top:top + side, left:left + side]
    gray = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(
        gray(detail), gray(region), cv2.createHanningWindow((side, side), cv2.CV_32F)
    )
    info = dict(shift=[round(float(dx), 1), round(float(dy), 1)], response=round(float(response), 3))
    if max(abs(dx), abs(dy)) > MAX_SHIFT:
        return base, dict(info, pasted=False)

    mx, my = int(np.floor(dx + 0.5)), int(np.floor(dy + 0.5))
    info["moved"] = [mx, my]
    moved = detail if (mx, my) == (0, 0) else cv2.warpAffine(detail, np.float32([[1, 0, mx], [0, 1, my]]), (side, side),
                                                               borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:side, 0:side]
    r = np.sqrt(((xx - side / 2) / (side / 2)) ** 2 + ((yy - side / 2) / (side / 2)) ** 2)
    weight = gaussian_filter(np.clip((1.0 - r) / FEATHER, 0, 1).astype(np.float32), side * 0.02)[..., None]
    out = base.copy()
    out[top:top + side, left:left + side] = np.clip(moved * weight + region * (1 - weight), 0, 255).astype(np.uint8)
    return out, dict(info, pasted=True)


def detail_face(
    pipe, rgb, reference, head_cache, prompt_prefix="", steps=4, guidance=1.0, max_sequence_length=256, face_points=None
):
    """후보 하나(RGB 배열)의 얼굴을 다듬는다. 반환 (RGB 배열, dict). 머리를 못 찾거나 작거나 어긋나면 원래 그림.
    face_points: 이 그림의 얼굴 점 상자(인체 기록의 face_points_box) — 얼굴만 좁게 다듬을 때 얼굴 자리를 잡는 데 쓴다."""
    from PIL import Image
    from genai_lab.core.flux_img2img import redraw
    found = head_box(rgb, head_cache)
    if not found:
        return rgb, dict(pasted=False, reason="머리를 찾지 못함")

    box, score = found
    if max(box[2] - box[0], box[3] - box[1]) < MIN_SIDE / CROP_SCALE:
        return rgb, dict(pasted=False, reason="머리가 너무 작음", box=box, score=round(score, 3))

    h, w = rgb.shape[:2]
    placed = detail_crop(box, w, h, face_points)
    left, top, side = placed["crop"]
    if side >= FACE_SIZE:
        # 12/03 사용자 '네, 건너뜀': 얼굴이 이미 커서 자른 변이 FACE_SIZE 이상이면 키우지 않으니 선명해질 것이 없다 — 다시 그리지 않는다.
        #   상반신 6장(고양이 귀·간호사)에서 선명도 이득 없이 화면의 약 30%(손 포함)를 다시 그렸고 원본과의 차이는 그대로이거나 멀어졌다.
        #   같은 날 '네, 연결' 뒤로는 머리 둘레가 1024 이상이면 얼굴만 좁게 자른 자리를 쓰므로, 여기 걸리는 것은 그 자리마저 1024 이상인 그림뿐이다.
        return rgb, dict(
            placed, pasted=False, reason=NOT_ENLARGED, blocked="not_enlarged", box=box, score=round(score, 3)
        )

    crop = Image.fromarray(np.asarray(rgb, np.uint8)[top:top + side, left:left + side]).resize(
        (FACE_SIZE, FACE_SIZE), Image.LANCZOS
    )
    detail = redraw(pipe, crop, [crop, reference], f"{prompt_prefix} {PROMPT}".strip(), STRENGTH, SEED, steps=steps, guidance=guidance,
                    max_sequence_length=max_sequence_length)
    out, info = paste(rgb, np.asarray(detail.resize((side, side), Image.LANCZOS)), left, top, side)
    return out, dict(info, **placed, box=box, score=round(score, 3))
