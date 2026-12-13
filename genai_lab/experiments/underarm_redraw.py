"""겨드랑이만 다시 그리기(2026-11-21, 사용자 '겨드랑이 깨진 거 보정 할 수 있어?' → '둘 다 구현'). 시험 도구 — 앱에 연결하지 않는다.

왜: 5017(손 머리 뒤·민소매) 원본의 겨드랑이 털이 C와 가슴 다듬기까지 그대로 남았다(가슴 합성은 겨드랑이를 건드리지 않음).
예방은 오리지널 문장 4판('smooth clean underarms'), 이미 만든 그림은 여기서 그 부분만 다시 그린다.

영역: 관절(OpenPose 순서 2 오른어깨·3 오른팔꿈치, 5 왼어깨·6 왼팔꿈치)로 양쪽 겨드랑이 타원을 잡는다.
    중심 = 어깨에서 팔꿈치 쪽으로 가로 CENTRE_ALONG만큼, 아래로 어깨 폭 × CENTRE_DOWN
    (5017: 털 중심 약 (265, 595)·(765, 595), 어깨 (316, 547)·(696, 544), 팔꿈치 (74, 322)·(945, 338), 어깨 폭 380).
    팔을 내린 쪽(팔꿈치가 어깨보다 어깨 폭 × RAISED_BELOW 넘게 아래)은 겨드랑이가 가려져 있으므로 건너뛴다.
다시 그리기는 chest_composite.redraw_chest와 같은 방식(영역 밖 잠재값·픽셀 그대로). 참조 그림은 넣지 않는다 —
원본 참조에 털이 있어 그대로 따라 그릴 수 있기 때문(영역 밖 잠재값이 주변 맥락을 준다).

1판(60d4ae89) 결과: 0.5·0.75 모두 털을 더 진하게 다시 그렸다 — 시작 잠재값에 털이 남아 있고, 문장의 'hairless'가
털을 불렀다(부정 낱말이 그 특징을 부른 N1-negation-words와 같은 현상). 2판: 먼저 CPU로 털을 지우고(clean_underarms:
피부 안쪽의 어두운 선 → 주변으로 메우기, 남은 회색 그림자 → 영역 바깥 고리 피부의 흐린 평균 쪽으로 밝힘), 문장에서
'hair'를 빼고, 털이 없는 그림에서 낮은 세기로 피부 결만 다시 그린다.
"""
import numpy as np

PATCH = 16
MIN_SCORE = 0.4
CENTRE_ALONG = 0.2      # 어깨→팔꿈치 가로 거리 중 이만큼 바깥으로
CENTRE_DOWN = 0.15      # 어깨 폭 × 이만큼 아래
RADIUS_X = 0.17         # 어깨 폭 × (가로 반지름)
RADIUS_Y = 0.20         # 어깨 폭 × (세로 반지름)
RAISED_BELOW = 0.35     # 팔꿈치가 어깨보다 어깨 폭 × 이만큼 넘게 아래면 팔을 내린 것
SIDES = (("right", 2, 3), ("left", 5, 6))
PROMPT = ("gnlbq4 style illustration. The same anime character with raised arms. Smooth, clean underarms with soft, "
          "even skin shading in the same skin tone as the surrounding skin. A single character, nonsexual.")
# CPU 털 지우기(clean_underarms) — 5017·5012에서 맞춘 값
WARM_MIN = 0.06         # 피부 = R − B가 이보다 크고
BRIGHT_MIN = 0.3        #        밝기가 이보다 큼
CLOSE = 15              # 피부 안의 가는 털 선을 메워 피부 영역으로 보는 닫기 크기
EDGE_ERODE = 13         # 피부 가장자리(몸 윤곽선)를 빼는 깎기 크기
LOCAL_MEDIAN = 31       # 주변 밝기(중앙값) 창
HAIR_DARKER = 18        # 주변보다 이만큼 어두우면 털 선
HAIR_GROW = 5           # 털 선 둘레까지 메우기
INPAINT_RADIUS = 7
RING = 61               # 그림자 밝히기 기준 = 영역 바깥 이 폭 고리의 피부
RING_BLUR = 30
LIFT_RANGE = 25.0       # 기준보다 이만큼(밝기) 어두우면 기준 색으로 다 바꿈
LIFT_FEATHER = 6
# 일괄 도구 자동 보정 기준(11/22): 털 있는 결과 2,806~6,467픽셀(5012·5041·5011·5017), 보정한 결과(접힘선만) 206~1,968픽셀
# → 그 사이. 코덱스 지적대로 팔을 들 때 생기는 접힘선까지 지우지 않게 보정본 최댓값보다 위로 잡는다.
HAIR_AUTO_MIN = 2200


def underarm_regions(points, scores):
    """양쪽 겨드랑이 타원 [(쪽, 중심 (x, y), 반지름 (rx, ry))]. 어깨 두 점이 불확실하면 ValueError."""
    points, scores = np.asarray(points, np.float32), np.asarray(scores, np.float32)
    if min(scores[2], scores[5]) < MIN_SCORE:
        raise ValueError("어깨 관절이 불확실합니다.")

    width = float(np.hypot(*(points[2] - points[5])))
    regions = []
    for side, shoulder, elbow in SIDES:
        if scores[elbow] < MIN_SCORE:
            continue

        s, e = points[shoulder], points[elbow]
        if e[1] > s[1] + RAISED_BELOW * width:
            continue

        centre = (float(s[0] + CENTRE_ALONG * (e[0] - s[0])), float(s[1] + CENTRE_DOWN * width))
        regions.append((side, centre, (RADIUS_X * width, RADIUS_Y * width)))

    return regions


def underarm_grid(points, scores, width, height):
    """다시 그릴 토큰 격자(height/16 × width/16, 타원 안 칸 = 1)와 기록. 보이는 겨드랑이가 없으면 ValueError."""
    regions = underarm_regions(points, scores)
    if not regions:
        raise ValueError("두 팔 모두 내려 있어 겨드랑이가 보이지 않습니다.")

    gy, gx = np.mgrid[0:height // PATCH, 0:width // PATCH]
    cx, cy = (gx + 0.5) * PATCH, (gy + 0.5) * PATCH
    grid = np.zeros(gx.shape, np.float32)
    for _, (x, y), (rx, ry) in regions:
        grid[((cx - x) / rx) ** 2 + ((cy - y) / ry) ** 2 <= 1.0] = 1.0

    record = dict(sides=[r[0] for r in regions], centres=[[round(v, 1) for v in r[1]] for r in regions],
                  radii=[[round(v, 1) for v in r[2]] for r in regions], cells=int(grid.sum()))
    return grid, record


def region_mask(points, scores, width, height):
    """겨드랑이 타원들의 픽셀 마스크(bool)."""
    yy, xx = np.mgrid[0:height, 0:width]
    mask = np.zeros((height, width), bool)
    for _, (cx, cy), (rx, ry) in underarm_regions(points, scores):
        mask |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0

    return mask


def clean_underarms(image, points, scores):
    """CPU: 겨드랑이 영역 안 털 선을 지우고 남은 그림자를 주변 피부색으로 밝힌다. 반환: (그림, 기록)."""
    import cv2
    from PIL import Image
    img = np.asarray(image.convert("RGB"))
    h, w = img.shape[:2]
    region = region_mask(points, scores, w, h)
    if not region.any():
        raise ValueError("두 팔 모두 내려 있어 겨드랑이가 보이지 않습니다.")

    f = img.astype(np.float32) / 255
    warm = ((f[..., 0] - f[..., 2] > WARM_MIN) & (f.mean(-1) > BRIGHT_MIN)).astype(np.uint8)
    closed = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((CLOSE, CLOSE), np.uint8))
    inner = cv2.erode(closed, np.ones((EDGE_ERODE, EDGE_ERODE), np.uint8)).astype(bool)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    local = cv2.medianBlur(gray, LOCAL_MEDIAN).astype(np.float32)
    hair = region & inner & (gray.astype(np.float32) < local - HAIR_DARKER)
    hair = cv2.dilate(hair.astype(np.uint8), np.ones((HAIR_GROW, HAIR_GROW), np.uint8))
    out = cv2.inpaint(np.ascontiguousarray(img[..., ::-1]), hair, INPAINT_RADIUS, cv2.INPAINT_TELEA)[..., ::-1].astype(
        np.float32
    )
    ring = cv2.dilate(region.astype(np.uint8), np.ones((RING, RING), np.uint8)).astype(bool) & inner & ~region
    weight = ring.astype(np.float32)
    est = cv2.GaussianBlur(out * weight[..., None], (0, 0), RING_BLUR) / np.maximum(
        cv2.GaussianBlur(weight, (0, 0), RING_BLUR), 1e-3)[..., None]
    zone = cv2.GaussianBlur((region & inner).astype(np.float32), (0, 0), LIFT_FEATHER)
    lift = np.clip((est.mean(-1) - out.mean(-1)) / LIFT_RANGE, 0.0, 1.0) * zone
    out = out * (1 - lift[..., None]) + est * lift[..., None]
    result = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
    return result, dict(method="underarm_clean_v1", hair_pixels=int(hair.sum()), lifted_pixels=int((lift > 0.05).sum()),
                        region_pixels=int(region.sum()), ring_pixels=int(ring.sum()))


def redraw_underarms(pipe, image, points, scores, seed, strength, prompt=PROMPT, cleaned=None):
    """승인된 GPU 실행에서만 호출. cleaned = clean_underarms 결과(없으면 여기서 만든다). 반환: (그림, 기록)."""
    from genai_lab.experiments.chest_composite import redraw_chest, redraw_mask
    if cleaned is None:
        cleaned, _ = clean_underarms(image, points, scores)

    grid, record = underarm_grid(points, scores, image.width, image.height)
    out, redraw = redraw_chest(pipe, composite=cleaned, references=None, prompt=prompt, mask=redraw_mask(grid),
                               seed=int(seed), strength=float(strength), width=image.width, height=image.height)
    redraw.pop("prompt_delivery", None)
    return out, dict(record, **redraw)
