"""몸에 붙는 상의 아래 가슴만 평평하게 다시 그리기(2026-11-23, 사용자 '가슴 부분 고치기'). 시험 도구 — 앱에 연결하지 않는다.

왜: 몸에 붙는 상의(민소매·운동 티) 아래 가슴은 그림체만으로도 둥근 볼륨·밑가슴 그림자로 그려지고, 중성 LoRA 2·3차 학습,
LoRA 단계 나누기, 평평한 비키니에 옷 입히기(androgynous-dress-trial-20261123) 모두 이기지 못했다.
배 보정(belly_redraw, 세기 0.75에서 배꼽을 다시 만들지 않았다)과 같은 틀로 가슴 부분만 고친다.

영역: 관절(어깨 2·5, 엉덩이 8·11). 11/23 옷 입힌 그림 12장에서 둥근 볼륨은 어깨에서 몸통 길이의 0.15~0.42,
밑가슴 그림자 0.38~0.45, 젖꼭지 점 약 0.27, 가로는 어깨 가운데 ± 어깨 폭 0.45 → 중심 0.29, 세로 반지름 0.19,
가로 반지름 어깨 폭 × 0.50.
CPU 평평하게(flatten_chest): 영역 안 천 픽셀(따뜻하지 않은 색 — 피부·목둘레 살은 R − B가 커서 빠진다)의 명암을 아주 넓게
흐린 천 색(정규화 흐림)으로 바꾼다 → 둥근 볼륨의 밝은 면·밑가슴 그림자·젖꼭지 점이 함께 사라진다. 옷 주름도 사라지므로
다시 그리기가 주름을 새로 만든다. 밝은 천에서 아주 어두운 선(목둘레·진동둘레 외곽선)과 피부 둘레 띠는 지키며, 어두운 천
(검은 목폴라 등)은 지금 다루지 않는다(선과 천을 가르지 못함 — ValueError).
다시 그리기: belly_redraw와 같이 chest_composite.redraw_chest, 참조 그림 없음, 중성 LoRA 끄고 그림체만, 문장에 몸 낱말 없음.
"""
import numpy as np

from genai_lab.experiments.belly_redraw import PATCH, WARM_WEAK, outside_changed

MIN_SCORE = 0.4
CENTRE_DOWN = 0.29      # 어깨 가운데에서 몸통 길이 × 이만큼 아래
RADIUS_Y = 0.19         # 몸통 길이 × (세로 반지름)
RADIUS_X = 0.50         # 어깨 폭 × (가로 반지름)
LIGHT_CLOTH = 0.45      # 천 밝기 중앙값이 이보다 커야 다룬다(밝은 천)
LINE_MAX = 0.30         # 밝은 천에서 이보다 어두운 픽셀 = 외곽선(지킨다)
SKIN_GUARD = 7          # 피부 둘레 이 폭은 지킨다(목둘레·진동둘레 경계)
SMOOTH = 0.20           # 넓게 흐리는 폭 = 어깨 폭 × 이만큼(볼륨보다 넓게)
FEATHER = 3.0
PROMPT = ("gnlbq4 style illustration. The same anime character wearing {garment}. The top hangs straight down from the "
          "shoulders with soft vertical folds, made of thick, opaque fabric in the same colour as the rest of the top. "
          "A single character, nonsexual.")


def chest_region(points, scores):
    """가슴 타원 (중심 (x, y), 반지름 (rx, ry)). 어깨·엉덩이 관절이 불확실하면 ValueError."""
    points, scores = np.asarray(points, np.float32), np.asarray(scores, np.float32)
    if min(scores[2], scores[5], scores[8], scores[11]) < MIN_SCORE:
        raise ValueError("어깨·엉덩이 관절이 불확실합니다.")

    shoulder = (points[2] + points[5]) / 2
    hip = (points[8] + points[11]) / 2
    torso = float(hip[1] - shoulder[1])
    width = float(np.hypot(*(points[2] - points[5])))
    if torso <= 0 or width <= 0:
        raise ValueError("어깨가 엉덩이보다 아래에 있습니다.")

    return (float(shoulder[0]), float(shoulder[1] + CENTRE_DOWN * torso)), (RADIUS_X * width, RADIUS_Y * torso), width


def region_mask(points, scores, width, height):
    (cx, cy), (rx, ry), _ = chest_region(points, scores)
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def flatten_chest(image, points, scores):
    """CPU: 가슴 영역 천의 명암을 넓게 흐린 천 색으로 바꾼다. 반환: (그림, 기록, 바뀐 픽셀 마스크)."""
    import cv2
    from PIL import Image
    rgb = np.asarray(image.convert("RGB"))
    f = rgb.astype(np.float32) / 255
    h, w = f.shape[:2]
    region = region_mask(points, scores, w, h)
    _, _, shoulder_width = chest_region(points, scores)
    luma = f.mean(-1)
    warm = (f[..., 0] - f[..., 2]) > WARM_WEAK
    guard = cv2.dilate(warm.astype(np.uint8), np.ones((SKIN_GUARD, SKIN_GUARD), np.uint8)).astype(bool)
    cloth = region & ~guard
    if cloth.sum() < 1000:
        raise ValueError("가슴 영역에서 천을 찾지 못했습니다.")

    level = float(np.median(luma[cloth]))
    if level < LIGHT_CLOTH:
        raise ValueError(f"어두운 천(밝기 중앙값 {level:.2f})은 아직 다루지 않습니다.")

    cloth &= luma >= LINE_MAX
    weight = cloth.astype(np.float32)
    sigma = SMOOTH * shoulder_width
    target = cv2.GaussianBlur(f * weight[..., None], (0, 0), sigma) / np.maximum(
        cv2.GaussianBlur(weight, (0, 0), sigma), 1e-3)[..., None]
    alpha = cv2.GaussianBlur(cloth.astype(np.float32), (0, 0), FEATHER) * cloth
    out = f * (1 - alpha[..., None]) + target * alpha[..., None]
    out = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    changed = np.any(out != rgb, axis=-1)
    before = float(luma[cloth].std())
    after = float((out.astype(np.float32) / 255).mean(-1)[cloth].std())
    return Image.fromarray(out), dict(method="chest_flatten_v1", region_pixels=int(region.sum()),
                                      cloth_pixels=int(cloth.sum()), cloth_level=round(level, 3),
                                      shading_std_before=round(before, 4), shading_std_after=round(after, 4),
                                      changed_pixels=int(changed.sum())), changed


def chest_grid(points, scores, width, height, changed=None):
    """다시 그릴 토큰 격자(타원 안 칸 + 바뀐 픽셀이 걸친 칸 = 1)와 기록."""
    (x, y), (rx, ry), _ = chest_region(points, scores)
    gy, gx = np.mgrid[0:height // PATCH, 0:width // PATCH]
    cx, cy = (gx + 0.5) * PATCH, (gy + 0.5) * PATCH
    grid = (((cx - x) / rx) ** 2 + ((cy - y) / ry) ** 2 <= 1.0).astype(np.float32)
    if changed is not None and np.asarray(changed).any():
        d = np.asarray(changed, bool)[:height // PATCH * PATCH, :width // PATCH * PATCH]
        grid[d.reshape(height // PATCH, PATCH, width // PATCH, PATCH).any(axis=(1, 3))] = 1.0

    return grid, dict(centre=[round(x, 1), round(y, 1)], radii=[round(rx, 1), round(ry, 1)], cells=int(grid.sum()))


def redraw_flat_chest(pipe, image, points, scores, garment, seed, strength):
    """승인된 GPU 실행에서만 호출(중성 LoRA를 끄고 그림체만 켠 pipe). 반환: (그림, 기록, 평평하게 한 그림)."""
    from genai_lab.experiments.chest_composite import redraw_chest, redraw_mask
    image = image.convert("RGB")
    flat, record, changed = flatten_chest(image, points, scores)
    grid, grid_record = chest_grid(points, scores, image.width, image.height, changed)
    out, redraw = redraw_chest(pipe, composite=flat, references=None, prompt=PROMPT.format(garment=garment),
                               mask=redraw_mask(grid), seed=int(seed), strength=float(strength),
                               width=image.width, height=image.height)
    redraw.pop("prompt_delivery", None)
    outside = outside_changed(image, out, grid)
    if outside:
        raise ValueError(f"다시 그릴 영역 밖 픽셀 {outside}개가 바뀌었습니다.")

    return out, dict(grid_record, flatten=record, outside_changed_pixels=outside, **redraw), flat
