"""평평한 가슴 조각을 한 흐름으로 붙이기(2026-11-20, GPU 효과 확인 전, 시험 코드).

순서(11/20 시험들을 하나로 정리):
    ① 재료 맞추기   — 재료(평평한 가슴 위 검은 브라형 상의, 19번)를 어깨 두 점으로 결과 좌표에 옮긴다.
                      붙일 영역은 빗장뼈 아래(어깨→골반 0.0)부터 0.42까지: 위쪽 가슴 피부도 재료의 평평한 피부를 쓴다
                      (C의 피부를 남기면 그 자리에 가슴골이 남았다 — chest-triangle-redraw-20261120).
    ② 색 바꾸기     — 재료의 검은 천을 입힐 옷 색으로(recolor_dark_garment).
    ③ 삼각형        — 컵 안쪽 선을 45도로(triangle_cups, 사용자 11/20).
    ④ 네 접점 맞춤  — 조각 상의의 네 접점(두 끈 끝·아랫단 양끝)을 C 상의의 네 접점에 원근 변환으로 맞춘다
                      (코덱스 T05-43-cpu-alignment-20261120: 어깨만 맞추면 끈 쪽이 약 50px 아래였다).
    ⑤ 피부색 맞춤   — 조각의 피부를 C의 가슴 위 피부 평균·분산에 맞춘다(재료 피부가 더 하얗다).
    ⑥ 붙이기        — 조각 영역에만 붙인다.
    ⑦ 다시 그릴 곳  — 붙인 경계 띠 + 조각이 덮지 못한 C 상의 조각만(토큰 격자). 가슴 피부 전체를 다시 그리게 하면
                      모델이 가슴골을 다시 그렸다(TRI·EDIT cleavage 0.08~0.18) → 이음새만 맡긴다.
    다시 그리기 자체는 chest_composite.redraw_chest(strength 0.25 권장)로 GPU에서 한다.

C = 같은 캐릭터·옷으로 보통 생성한 결과(옷은 맞고 가슴만 틀림). 몸매가 드러나는 옷에만 쓴다(사용자 11/20).
"""
import numpy as np

from genai_lab.experiments.chest_composite import (PATCH, changed_mask, chest_weights, dilate_grid, garment_landmarks, pixel_mask,
                                       recolor_dark_garment, similarity_from_shoulders, triangle_cups, warp_to)

LAYER_TOP, LAYER_BOTTOM = 0.0, 0.42        # 조각 영역(어깨→골반 비율)
SEARCH_TOP, SEARCH_BOTTOM, SEARCH_HALF = 0.0, 0.60, 0.85   # C 상의를 찾을 넓은 영역
MAX_CORNER_SHIFT = 0.35                    # 네 접점 이동 상한(어깨 폭 대비) — 넘으면 다른 것을 잡은 것으로 보고 멈춘다
SKIN_SMOOTH = 4.0                          # 조각 피부 흐림 반지름(픽셀)
SKIN_FEATHER = 10                          # 조각 피부 가장자리를 안쪽으로 부드럽게 붙일 반지름(픽셀)
STRAP_MARGIN, STRAP_REACH = 0, 6           # 끈 끝 아래 여유·끈 둘레(픽셀): 끈 끝 위의 끈 자리만 C의 끈·피부를 그대로 둔다
HEM_BAND = 14                              # 아랫단 아래 경계 다시 그리기 띠(픽셀)
LEFTOVER_GROW, INPAINT_RADIUS = 6, 7       # 남은 C 천을 메울 때 넓힐 폭(컵 윤곽선 포함)·인페인트 반지름(픽셀)
# 맞춘 조각 상의와 C 상의의 겹침(IoU) 하한. 0.35 → 0.50(11/21): 깨진 합성 5016·5024·5025 = 0.436·0.387·0.395,
# 일괄 도구로 수록된 7명은 0.538~0.590, 판정 대기 5018·5019·5021은 0.518~0.599. 가슴 앞 긴 머리·끈 끝 오인식이 이 값을 낮춘다.
MIN_OVERLAP = 0.50
SIDE_BAND, SIDE_INSET = 28, 6              # 조각 양 끝(겨드랑이 쪽): 바깥으로 더 다시 그릴 폭·안쪽으로 들어갈 폭(픽셀)
SKIN_MIN_WARMTH = 0.02                     # 피부 표본의 빨강−파랑 하한(배경 하늘·회색 제외)


def perspective_coefficients(src, dst):
    """PIL Image.transform(PERSPECTIVE) 계수 8개: 결과 좌표 dst → 원래 좌표 src(네 점 정확히 일치)."""
    rows, values = [], []
    for (x, y), (u, v) in zip(np.asarray(dst, float), np.asarray(src, float)):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        values.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values.append(v)

    return np.linalg.solve(np.array(rows), np.array(values))


def apply_perspective(coefficients, points):
    """계수(결과 → 원래)로 결과 좌표 점들을 원래 좌표로 옮긴다(시험·확인용)."""
    a, b, c, d, e, f, g, h = coefficients
    out = []
    for x, y in np.asarray(points, float):
        w = g * x + h * y + 1
        out.append([(a * x + b * y + c) / w, (d * x + e * y + f) / w])

    return np.array(out)


def _chroma(pixels):
    return np.stack([pixels[..., 0] - pixels[..., 1], pixels[..., 1] - pixels[..., 2]], -1)


WARM_TOLERANCE = 0.035                     # 흰·회색 천: 빨강−파랑(따뜻함)이 천 색보다 이만큼 넘으면 피부로 본다


def colour_mask(image, region, colour, tolerance=0.35, chroma_tolerance=0.05, centre=None):
    """region 안에서 colour(0~1 RGB) 천. 밝기 차(tolerance)와 색 기운 차(chroma_tolerance)를 함께 본다.
    흰·회색 천(채도 낮음)은 색 기운 대신 따뜻함(빨강−파랑)으로 피부와 가른다 — 하얀 피부의 밝은 곳은 색 기운 차가
    작아도 따뜻하고, 그늘진 흰 천은 오히려 차갑다(T01·T05-44 실측, 11/20).
    centre(x, y)를 주면 그 점에 가까운 덩어리만 남긴다. 덩어리는 메우기 전에 나눈다 — 먼저 메우면 가는 윤곽선을
    건너 배경과 붙었다(T05-44)."""
    from PIL import Image, ImageFilter
    pixels = np.asarray(image.convert("RGB"), np.float32) / 255.0
    target = np.asarray(colour, np.float32)
    near = (np.abs(pixels - target).max(-1) < tolerance) & (np.asarray(region) > 0.05)
    if float(target.max() - target.min()) < 0.08:        # 흰·회색 천
        warmth = (pixels[..., 0] - pixels[..., 2]) - float(target[0] - target[2])
        near &= (warmth < WARM_TOLERANCE) & (warmth > -0.12)
    else:
        near &= np.abs(_chroma(pixels) - _chroma(target[None, None])).max(-1) < chroma_tolerance

    if centre is not None:
        near = _near_components(near, centre)

    closed = Image.fromarray((near * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(
        ImageFilter.MinFilter(5)
    )
    return np.asarray(closed) > 127


def _near_components(mask, centre, reach=0.6):
    """centre에 가장 가까운 덩어리 거리의 (1+reach)배 안에 있는 큰 덩어리만 남긴다(끈·컵 두 쪽을 함께 잡도록)."""
    from scipy import ndimage
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask

    cx, cy = centre
    keep = []
    distances = {}
    for index, region in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = np.nonzero(labels[region] == index)
        if len(ys) < 300:
            continue

        ys, xs = ys + region[0].start, xs + region[1].start
        distances[index] = float(np.min(np.hypot(xs - cx, ys - cy)))

    if not distances:
        return mask

    nearest = min(distances.values())
    keep = [i for i, d in distances.items() if d <= nearest * (1 + reach) + 40]
    return np.isin(labels, keep)


def match_skin(pixels, skin, reference_pixels, reference_skin):
    """pixels의 skin 픽셀 색을 reference의 피부 평균·표준편차에 맞춘다(채널별)."""
    if skin.sum() < 200 or reference_skin.sum() < 200:
        raise ValueError("피부색을 맞출 피부 표본이 부족합니다.")

    src, ref = pixels[skin], reference_pixels[reference_skin]
    out = pixels.copy()
    out[skin] = (src - src.mean(0)) / (src.std(0) + 1e-3) * ref.std(0) + ref.mean(0)
    return np.clip(out, 0, 1), dict(source_mean=[round(float(v), 3) for v in src.mean(0)],
                                    reference_mean=[round(float(v), 3) for v in ref.mean(0)])


def seam_grid(alpha, leftover, width, height, band=6, margin=1):
    """다시 그릴 토큰 격자: 붙인 경계 띠(±band 픽셀) + 덮지 못한 C 상의 조각, 바깥으로 margin칸."""
    from PIL import Image, ImageFilter
    hard = (np.asarray(alpha) > 0.5).astype(np.uint8) * 255
    grown = np.asarray(Image.fromarray(hard).filter(ImageFilter.MaxFilter(2 * band + 1))) > 127
    shrunk = np.asarray(Image.fromarray(hard).filter(ImageFilter.MinFilter(2 * band + 1))) > 127
    pixels = (grown & ~shrunk) | np.asarray(leftover, bool)
    rows, cols = height // PATCH, width // PATCH
    tokens = pixels[:rows * PATCH, :cols * PATCH].reshape(rows, PATCH, cols, PATCH).any(axis=(1, 3))
    return dilate_grid(tokens, margin).astype(np.float32)


HULL_MARGIN = 10                           # C 상의 모양 바깥 여유(픽셀): 컵 윤곽선까지 덮도록


STRAP_MAX_WIDTH = 18                       # 이 폭(픽셀) 이하의 가로 띠만 끈으로 본다


def thin_runs(mask, max_width):
    """각 줄에서 연속 길이가 max_width 이하인 조각만 남긴다(끈처럼 가는 부분)."""
    m = np.asarray(mask, bool)
    out = np.zeros_like(m)
    for y in np.nonzero(m.any(axis=1))[0]:
        row = m[y]
        edges = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
        for s, e in zip(starts, ends):
            if e - s <= max_width:
                out[y, s:e] = True

    return out


def garment_hull(c_cloth, landmarks, layer, margin=HULL_MARGIN):
    """조각을 붙여도 되는 곳: 끈 끝 아래는 C 천의 줄마다 [가장 왼쪽, 가장 오른쪽], 끈 끝 위는 두 끈 사이(위쪽 가슴 피부).
    끈 바깥 어깨·팔은 빠진다. margin만큼 넓힌다."""
    from PIL import Image, ImageFilter
    c = np.asarray(c_cloth, bool)
    height, width = c.shape
    (lx, ly), (rx, ry) = landmarks[0], landmarks[1]
    strap_y = int(min(ly, ry))
    hull = np.zeros_like(c)
    for y in range(height):
        if y < strap_y:
            hull[y, int(lx):int(rx) + 1] = True
        else:
            xs = np.nonzero(c[y])[0]
            if len(xs):
                hull[y, xs[0]:xs[-1] + 1] = True

    hull &= np.asarray(layer, bool) | (np.arange(height)[:, None] >= strap_y)
    if margin <= 0:                      # MaxFilter(1)은 이 PIL에서 프로세스를 멈추게 했다
        return hull

    grown = Image.fromarray((hull * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * margin + 1))
    return np.asarray(grown) > 127


def flat_chest_patch(base, material, src_points, src_scores, dst_points, dst_scores, garment_colour, triangle=True):
    """C(base)에 평평한 가슴 조각을 붙인다. 반환: (붙인 그림, 다시 그릴 토큰 격자, 기록). GPU 없음."""
    from PIL import Image
    width, height = base.size
    base_px = np.asarray(base.convert("RGB"), np.float32) / 255.0

    # ① 재료를 어깨로 옮긴 조각(빗장뼈 아래~가슴 아래)
    weights, mask_record = chest_weights(dst_points, dst_scores, width, height, top=LAYER_TOP, bottom=LAYER_BOTTOM)
    matrix, fit = similarity_from_shoulders(src_points, src_scores, dst_points, dst_scores)
    layer = np.asarray(warp_to(material, matrix, base.size), np.float32) / 255.0
    alpha = pixel_mask(weights, base.size) * layer[..., 3]
    layer_img = Image.fromarray(np.clip(layer[..., :3] * 255 + 0.5, 0, 255).astype(np.uint8))

    # ② 색 ③ 삼각형 — 가슴 가운데에 붙은 어두운 천 덩어리만(재료의 검은 머리·초커는 빼기)
    from PIL import ImageFilter
    hsv_layer = np.asarray(layer_img.convert("HSV"), np.float32) / 255.0
    dark = (hsv_layer[..., 2] < 0.42) & (hsv_layer[..., 1] < 0.45) & (alpha > 0.05)
    top_piece = _near_components(dark, mask_record["centre"], reach=0.0)
    piece_region = np.asarray(Image.fromarray((top_piece * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)),
                              np.float32) / 255.0 * alpha
    recolored, recolor_record = recolor_dark_garment(layer_img, piece_region, colour=garment_colour, keep_metal=False)
    cloth = changed_mask(layer_img, recolored) & (alpha > 0.05)

    # 상의가 아닌 어두운 것(재료의 초커·머리카락)은 붙이지 않는다 — 그 자리는 C가 그대로 보인다
    other_dark = np.asarray(Image.fromarray(((dark & (piece_region < 0.05)) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 127
    alpha = alpha * ~other_dark
    if triangle:
        shaped, triangle_record, cloth = triangle_cups(recolored, cloth, return_keep=True)
    else:
        shaped, triangle_record = recolored, None

    # ④ 네 접점: 조각 상의 → C 상의
    search, search_record = chest_weights(dst_points, dst_scores, width, height, top=SEARCH_TOP, bottom=SEARCH_BOTTOM,
                                          half_width=SEARCH_HALF)
    c_cloth = colour_mask(base, pixel_mask(search, base.size), garment_colour, centre=mask_record["centre"])
    src4, dst4 = garment_landmarks(cloth), garment_landmarks(c_cloth)
    shoulder_width = abs(float(np.asarray(dst_points)[2][0]) - float(np.asarray(dst_points)[5][0]))
    shift = float(np.abs(dst4 - src4).max())
    if shift > MAX_CORNER_SHIFT * shoulder_width:
        raise ValueError(f"네 접점 이동이 너무 큽니다({shift:.0f}px) — 상의를 잘못 찾았을 수 있습니다.")

    coefficients = perspective_coefficients(src4, dst4)
    rgba = np.dstack([np.asarray(shaped, np.float32) / 255.0, alpha, cloth.astype(np.float32)])
    moved = [np.asarray(Image.fromarray(np.clip(rgba[..., i] * 255 + 0.5, 0, 255).astype(np.uint8)).transform(
        base.size, Image.Transform.PERSPECTIVE, coefficients.tolist(), resample=Image.Resampling.BICUBIC), np.float32) / 255.0
        for i in range(5)]
    patch, alpha, cloth = np.dstack(moved[:3]), moved[3], moved[4] > 0.5

    # 맞춘 뒤 조각 상의와 C 상의가 실제로 겹치는지 — 네 접점이 이동 상한 안이어도 C 상의를 잘못 찾으면 엉뚱한 곳에
    # 붙었다(N01: 몸이 작게 그려진 전신, 조각이 두 컵을 가로지름).
    overlap = float((cloth & c_cloth).sum() / max((cloth | c_cloth).sum(), 1))
    if overlap < MIN_OVERLAP:
        raise ValueError(f"맞춘 조각 상의와 C 상의가 거의 겹치지 않습니다(겹침 {overlap:.2f}) — 상의를 잘못 찾았을 수 있습니다.")

    # C 상의 모양 안에만 붙인다(끈 끝 아래는 C 천의 줄마다 좌우 끝, 끈 끝 위는 두 끈 사이) — 밖에 붙이면 위팔을 덮어
    # 회색 얼룩(T05-44 seed 7), 끈 바깥 어깨에 각진 피부 조각이 남았다. 관절로 팔을 빼는 방법은 가슴 옆까지 비워
    # C의 둥근 컵 옆선이 드러났다(chest-patch-flow-arms-zip-20261120, flat_chest 0.80 → 0.13).
    hull = garment_hull(c_cloth, dst4, alpha > 0.05)
    alpha = alpha * hull
    cloth = cloth & hull
    rows = np.arange(height)[:, None]

    # 끈 끝보다 위는 재료 끈 대신 C의 끈을 쓴다 — 재료 끈의 조절 고리가 회색 덩어리로 남았다(SEAM 4장 공통, 11/20)
    strap_y = int(max(dst4[0][1], dst4[1][1])) + STRAP_MARGIN

    # 끈 끝 위에서도 C 천이 넓은 곳(C 컵 꼭짓점)은 지우지 않는다 — 다 지우면 삼각 컵 윗부분이 수평으로 잘려 겨드랑이
    # 쪽 컵 윗선에 계단이 생겼다(N35 round3, 끈 끝이 컵 꼭짓점보다 낮게 잡히는 삼각 비키니). 폭은 C 기준으로 본다 —
    # 재료 끈은 두꺼워 재료 기준으로 보면 조절 고리가 다시 붙었다(T05-44).
    above = rows < strap_y
    c_tips = c_cloth & above & ~thin_runs(c_cloth & above, STRAP_MAX_WIDTH)
    c_tips = np.asarray(Image.fromarray((c_tips * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 127

    # 둥글게 넓힌다(11/21, 정사각형 MaxFilter의 각진 모서리 대신). 끈 오른쪽의 옅은 세로 띠는 재료 끈이 거의 세로라 생긴다 —
    # 재료 끈을 조각 안에서 먼저 지우는 시험은 C 끈 윗부분이 사라지고 점이 생겨 버렸다(scratchpad junction-fix4). 다시 그리기가 흐리게 한다.
    import cv2
    strap_zone = cv2.dilate(((cloth | c_cloth) & above & ~c_tips).astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STRAP_REACH + 1, 2 * STRAP_REACH + 1))).astype(bool)
    seam_alpha = alpha.copy()        # 끈 자리 구멍은 C 끈·피부가 그대로라 이음새로 보지 않는다(다시 그릴 곳이 가슴 안쪽까지 넓어지지 않게)
    alpha = alpha * ~strap_zone
    cloth = cloth & ~strap_zone

    # ⑤ 피부색: 조각의 피부 ↔ C 상의 위쪽 피부
    hsv = np.asarray(base.convert("HSV"), np.float32) / 255.0
    top_row = int(np.nonzero(c_cloth.any(axis=1))[0].min())

    # 피부 표본은 따뜻한 색만 — 채도만 보면 파란 하늘 배경까지 피부로 읽어 조각이 푸르게 물들었다(N35)
    warm = (base_px[..., 0] - base_px[..., 2]) > SKIN_MIN_WARMTH
    c_skin = (pixel_mask(search, base.size) > 0.05) & ~c_cloth & (hsv[..., 1] > 0.08) & warm & (rows < top_row + 40)
    patch_skin = (alpha > 0.5) & ~cloth
    patch, skin_record = match_skin(patch, patch_skin, base_px, c_skin)

    # 피부의 가는 선(재료의 흉터 선·삼각형 자리 채움 줄무늬)을 흐리게: 평평한 피부라 큰 형태는 그대로다
    blurred = np.asarray(Image.fromarray(np.clip(patch * 255 + 0.5, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(SKIN_SMOOTH)), np.float32) / 255.0
    patch[patch_skin] = blurred[patch_skin]

    # ⑥ 붙이기 ⑦ 다시 그릴 곳
    # 피부 부분은 가장자리를 부드럽게 붙인다(천은 그대로) — 딱 잘린 피부 가장자리가 가로 피부색 경계·각진 이음새로
    # 남았다(N28 025-7). 안쪽으로만 흐려 바깥으로 번지지 않는다.
    soft = np.asarray(Image.fromarray(np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(SKIN_FEATHER)), np.float32) / 255.0
    cloth_zone = np.asarray(Image.fromarray((cloth * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 127
    alpha = np.where(cloth_zone, alpha, alpha * soft)
    a = alpha[..., None]
    out = base_px * (1 - a) + patch * a
    leftover = c_cloth & (alpha < 0.5) & ~strap_zone    # C 끈은 일부러 남긴 것이라 다시 그리지 않는다

    # 조각이 덮지 못한 C 천(조각보다 큰 컵)은 다시 그리게 맡기지 않고 여기서 피부로 메운다 — 다시 그릴 곳에 두면
    # 모델이 그 자리에 볼륨을 되살렸다(chest-patch-flow-new4-20261120: N05 cleavage 0.006 → 0.146). 컵 윤곽선까지 메우도록 넓힌다.
    fill = np.asarray(Image.fromarray((leftover * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * LEFTOVER_GROW + 1))) > 127
    fill &= ~(cloth & (alpha > 0.5)) & ~strap_zone
    if fill.any():
        import cv2
        painted = cv2.inpaint(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), (fill * 255).astype(np.uint8),
                              INPAINT_RADIUS, cv2.INPAINT_TELEA)
        out = painted.astype(np.float32) / 255.0

    # 아랫단 아래 경계는 더 넓게 다시 그린다(가는 불규칙선이 남았다, SEAM 4장 공통)
    hem = cloth & ~np.vstack([cloth[1:], np.zeros((1, width), bool)]) & (rows > float(dst4[:, 1].min()))
    hem = np.asarray(Image.fromarray((hem * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * HEM_BAND + 1))) > 127

    # 양 끝(겨드랑이 쪽)은 몸 윤곽과 조각 윤곽이 엇갈려 단차가 남았다(N35 seed 7) → 양 끝에서는 조각 바깥으로
    # SIDE_BAND만큼 더 다시 그린다. 조각 안쪽(컵)은 넣지 않는다 — 넣으면 볼륨이 되살아남(N05).
    covered = (seam_alpha > 0.5) | fill
    cols = np.nonzero(covered.any(axis=0))[0]
    sides = np.zeros_like(covered)
    if len(cols):
        sides[:, :cols[0] + SIDE_BAND] = True
        sides[:, max(cols[-1] - SIDE_BAND, 0):] = True
        img8 = Image.fromarray((covered * 255).astype(np.uint8))
        outer = np.asarray(img8.filter(ImageFilter.MaxFilter(2 * SIDE_BAND + 1))) > 127
        inner = np.asarray(img8.filter(ImageFilter.MinFilter(2 * SIDE_INSET + 1))) > 127
        sides &= outer & ~inner

    # 다시 그릴 곳 = (붙인 조각 ∪ 메운 곳)의 바깥 경계 띠 + 아랫단 띠 + 양 끝. 메운 곳 안쪽은 다시 그리지 않는다.
    grid = seam_grid(np.maximum(seam_alpha, fill.astype(np.float32)), hem | sides, width, height)
    image = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))
    record = dict(method="flat_chest_patch_v2", fit=fit, layer_mask=mask_record, recolor=recolor_record, triangle=triangle_record,
                  landmarks=dict(patch=src4.round(1).tolist(), c=dst4.round(1).tolist(), max_shift_px=round(shift, 1)), overlap=round(overlap, 3),
                  skin=skin_record, leftover_c_cloth_pixels=int(leftover.sum()), filled_pixels=int(fill.sum()),
                  redraw_tokens=int((grid > 0).sum()),
                  garment_colour=[round(float(v), 3) for v in garment_colour])
    return image, grid, record
