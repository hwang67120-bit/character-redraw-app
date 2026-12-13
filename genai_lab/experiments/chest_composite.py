"""가슴 작은 부위만 합성한 뒤 그 자리만 다시 그려 옷을 입히기(2026-11-20, GPU 효과 확인 전, 시험 코드).

왜: 삼각 비키니처럼 몸매가 드러나는 옷에서 중성 캐릭터 가슴이 둥글게 그려진다. 문장·몸통 가이드·가슴 영역 섞기
(regional chest)는 4장 중 1장만 통과했고, 실패하면 상의가 지워지거나 밀려났다(regional-chest-N1-mask-seeds-20261119).
사용자 결정(11/20): "가슴 그 작은 부위만 합성 후 위에다 옷을 입히는 것". 몸매가 드러나는 옷에만 쓰고, 드러나지 않는
옷에는 쓰지 않는다.

방식:
    ① 붙이기: '평평한 가슴 위에 상의가 납작하게 놓인' 재료 그림의 가슴을, 생성 결과의 어깨 두 점에 맞춰
       회전·균등 확대·이동한 뒤 가슴 영역(regional_chest.chest_weights와 같은 타원)에만 부드럽게 붙인다.
       재료는 옷을 입은 가슴이다(맨가슴 재료는 받지 않는 것이 원칙 — 11/19 '옷 지우기 구조 금지').
    ② 가슴만 다시 그리기: 붙인 그림을 시작값에 섞고(source_anchored_redraw와 같은 시작 방식) 남은 단계를 그린다.
       매 단계 끝에 가슴 영역 밖은 붙인 그림의 잠재값(같은 잡음 수준)으로 되돌려, 바뀌는 곳은 가슴 영역(+여유 칸)뿐이다
       (잠재 공간 인페인팅의 일반적인 방식). 마지막에 영역 밖 픽셀은 붙인 그림 그대로 둔다.
    문장·참조(Image 1 = 캐릭터 원본, Image 2 = 입힐 옷)는 직접 생성과 같게 넘겨, 재료의 옷 디자인이 입힐 옷으로 바뀐다.

한계(시험으로 확인할 것): 재료의 옷 색·디자인이 입힐 옷과 많이 다르면 약한 세기로는 덜 바뀌고, 강한 세기로는 다시
부풀 수 있다. 재료의 피부색·빛이 캐릭터와 다르다. 어깨 두 점만 맞추므로 몸통 기울기·길이 차이는 맞추지 않는다.
"""
import math

import numpy as np

from genai_lab.experiments.regional_chest import MIN_SCORE, PATCH, SHOULDERS, chest_weights, dilate_grid
from genai_lab.experiments.source_anchored_redraw import condition_dtype, mix_start, tail_plan

STRENGTHS = (0.25, 0.5, 0.75)      # 4단계 일정에서 시작 sigma 0.569 · 0.799 · 0.922(1.0은 잡음부터라 합성이 의미 없음)
MAX_TILT = math.radians(45)        # 재료와 결과의 어깨선 기울기 차이 상한(30도에서 N18 37도가 막힘, 11/20)
MIN_COVERAGE = 0.95                # 가슴 영역 가중치 중 재료 그림이 덮어야 하는 비율
# 붙이는 영역(어깨→골반 거리 비율). regional chest의 0.08~0.55는 윗배까지 덮어, 짧은 상의 재료에서는 재료의 배·바지가
# 함께 붙었다(11/20 CPU 시험, 19번 재료). 가슴만 붙도록 아래를 줄인다.
COMPOSITE_TOP, COMPOSITE_BOTTOM = 0.05, 0.42


def similarity_from_shoulders(src_points, src_scores, dst_points, dst_scores):
    """재료 좌표 → 결과 좌표의 2x3 행렬(회전·균등 확대·이동). 어깨 두 점(OpenPose 2·5)만 쓴다."""
    for scores in (src_scores, dst_scores):
        if any(float(np.asarray(scores)[i]) < MIN_SCORE for i in SHOULDERS):
            raise ValueError("어깨 관절 신뢰도가 낮아 재료를 맞출 수 없습니다.")

    s0, s1 = (np.asarray(src_points, float)[i] for i in SHOULDERS)
    d0, d1 = (np.asarray(dst_points, float)[i] for i in SHOULDERS)
    vs, vd = s1 - s0, d1 - d0
    ns, nd = float(np.hypot(*vs)), float(np.hypot(*vd))
    if ns < 20 or nd < 20:
        raise ValueError("어깨 폭이 너무 작습니다.")

    angle = math.atan2(vd[1], vd[0]) - math.atan2(vs[1], vs[0])
    angle = (angle + math.pi) % (2 * math.pi) - math.pi
    if abs(angle) > MAX_TILT:
        raise ValueError("재료와 결과의 어깨선 기울기 차이가 커서 맞추지 않습니다.")

    scale = nd / ns
    c, s = scale * math.cos(angle), scale * math.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    t = (d0 + d1) / 2 - rot @ ((s0 + s1) / 2)
    return np.array([[c, -s, t[0]], [s, c, t[1]]]), dict(scale=round(scale, 4), angle_deg=round(math.degrees(angle), 2))


def warp_to(image, matrix, size):
    """재료 그림을 결과 좌표로 옮긴다(RGBA, 재료 밖은 투명)."""
    from PIL import Image
    inverse = np.linalg.inv(np.vstack([matrix, [0.0, 0.0, 1.0]]))[:2]
    return image.convert("RGBA").transform(size, Image.Transform.AFFINE, inverse.flatten().tolist(),
                                           resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0, 0))


def pixel_mask(grid, size):
    """토큰 격자 가중치를 픽셀 크기로 부드럽게 늘린다(0~1)."""
    from PIL import Image
    small = Image.fromarray(np.clip(np.asarray(grid, float) * 255, 0, 255).astype(np.uint8))
    return np.asarray(small.resize(size, Image.Resampling.BILINEAR), np.float32) / 255.0


def adjust_fit(matrix, dx=0.0, dy=0.0, scale=1.0, centre=(0.0, 0.0)):
    """맞춘 행렬 뒤에 사람이 정한 위치 조정을 더한다: centre 기준 확대 후 (dx, dy) 픽셀 이동(결과 좌표)."""
    if not 0.5 <= scale <= 2.0:
        raise ValueError("위치 조정 확대 비율은 0.5~2.0이어야 합니다.")

    cx, cy = centre
    extra = np.array([[scale, 0.0, cx - scale * cx + dx], [0.0, scale, cy - scale * cy + dy], [0.0, 0.0, 1.0]])
    return (extra @ np.vstack([matrix, [0.0, 0.0, 1.0]]))[:2]


def composite_chest(base, material, src_points, src_scores, dst_points, dst_scores,
                    top=COMPOSITE_TOP, bottom=COMPOSITE_BOTTOM, dx=0.0, dy=0.0, scale=1.0):
    """base(생성 결과)의 가슴 영역에만 material(재료)의 가슴을 붙인다. 반환: (합성 그림, 가슴 가중치 격자, 기록).
    dx·dy·scale: 사용자가 보고 정하는 위치 조정(가슴 영역 중심 기준, 11/20 사용자 '위치 조정')."""
    from PIL import Image
    width, height = base.size
    weights, mask_record = chest_weights(dst_points, dst_scores, width, height, top=top, bottom=bottom)
    matrix, fit = similarity_from_shoulders(src_points, src_scores, dst_points, dst_scores)
    if (dx, dy, scale) != (0.0, 0.0, 1.0):
        matrix = adjust_fit(matrix, dx, dy, scale, mask_record["centre"])
        fit = dict(fit, adjust=dict(dx=dx, dy=dy, scale=scale))

    warped = np.asarray(warp_to(material, matrix, base.size), np.float32) / 255.0
    region = pixel_mask(weights, base.size)
    coverage = float((region * warped[..., 3]).sum() / max(region.sum(), 1e-6))
    if coverage < MIN_COVERAGE:
        raise ValueError(f"재료 그림이 가슴 영역을 덮지 못합니다(덮은 비율 {coverage:.2f}).")

    alpha = (region * warped[..., 3])[..., None]
    pixels = np.asarray(base.convert("RGB"), np.float32) / 255.0
    out = pixels * (1 - alpha) + warped[..., :3] * alpha
    image = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))
    record = dict(
        fit, matrix=[[round(float(v), 4) for v in row] for row in matrix], coverage=round(coverage, 4), mask=mask_record
    )
    return image, weights, record


METAL_GAP = 25                     # 천 사이에 낀 금속(지퍼)을 찾을 때 메우는 틈 크기(픽셀, 홀수)


def recolor_dark_garment(image, region, colour=(0.985, 0.985, 0.995), dark_value=0.42, dark_saturation=0.45,
                         keep_bright=0.6, keep_metal=True):
    """region(픽셀 0~1) 안의 어두운 무채색 천(재료의 검은 상의)만 밝은 천으로 바꾼다. 천의 명암 순서는 유지하고
    (밝은 곳 = 빛 받는 곳), 금속 지퍼 같은 밝은 부분은 그대로, 바깥 가장자리에는 옅은 회색 윤곽을 남긴다.
    11/20 사용자: 'T05-43 0.5에서 검정 부분만 색을 바꾸면 가능성'. 반환: (그림, 기록)."""
    from PIL import Image, ImageFilter
    pixels = np.asarray(image.convert("RGB"), np.float32) / 255.0
    hsv = np.asarray(image.convert("HSV"), np.float32) / 255.0
    value, saturation = hsv[..., 2], hsv[..., 1]
    inside = np.asarray(region) > 0.05
    dark = inside & (value < dark_value) & (saturation < dark_saturation)
    if dark.sum() < 100:
        raise ValueError("바꿀 어두운 천이 영역 안에 없습니다.")

    closed = Image.fromarray((dark * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9)).filter(
        ImageFilter.MinFilter(9)
    )
    fill = (np.asarray(closed) > 127) & inside & (value < keep_bright)          # 천 사이 작은 틈은 메우고 밝은 금속은 뺀다
    inner = np.asarray(Image.fromarray((fill * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 127
    edge = fill & ~inner
    alpha = (np.asarray(Image.fromarray((fill * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255.0)[..., None]
    lo, hi = np.percentile(value[dark], 2), np.percentile(value[dark], 98)
    level = np.clip((value - lo) / max(hi - lo, 1e-3), 0, 1)[..., None]
    cloth = np.asarray(colour, np.float32) * (0.80 + 0.20 * level) + np.array([-0.02, -0.01, 0.0], np.float32) * (
        1 - level
    )
    out = pixels * (1 - alpha) + cloth * alpha
    out[edge] = out[edge] * 0.55 + np.array([0.42, 0.42, 0.46], np.float32) * 0.45
    covered = 0
    if not keep_metal:
        # 천 안의 밝은 금속(지퍼·고리)과 그 둘레를 천으로 덮는다 — 재료 상의의 지퍼가 결과마다 같은 자리에 반복돼
        # 학습 자료로 쓰면 '중성 = 지퍼 달린 브라'로 배울 수 있다(사용자 11/20 '지퍼 빼기').
        wide = np.asarray(Image.fromarray((fill * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(METAL_GAP))
                          .filter(ImageFilter.MinFilter(METAL_GAP))) > 127
        metal = wide & inside & ~fill & (saturation < dark_saturation)
        strip = np.asarray(Image.fromarray((metal * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 127
        strip &= wide
        if strip.any():
            middle = np.asarray(colour, np.float32) * (0.80 + 0.20 * float(np.median(level[fill])))
            out[strip] = middle
            smooth = np.asarray(Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(3)), np.float32) / 255.0
            near = np.asarray(Image.fromarray((strip * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 127
            out[near & wide] = smooth[near & wide]
            covered = int(strip.sum())

    result = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))
    return result, dict(recolored_pixels=int(fill.sum()), value_range=[round(float(lo), 3), round(float(hi), 3)],
                        metal_covered_pixels=covered)


def changed_mask(before, after, threshold=40):
    """두 그림에서 바뀐 픽셀(색 바꾼 천 등). 작은 틈은 메운다."""
    from PIL import Image, ImageFilter
    a = np.asarray(before.convert("RGB"), np.float32)
    b = np.asarray(after.convert("RGB"), np.float32)
    if a.shape != b.shape:
        raise ValueError("두 그림 크기가 다릅니다.")

    changed = (np.abs(a - b).max(-1) > threshold).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(changed).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))) > 127


def strap_ends(garment):
    """브라형 상의 불리언 영역에서 두 끈이 컵으로 넓어지기 직전 점 [(x, y) 왼쪽, (x, y) 오른쪽]."""
    g = np.asarray(garment, bool)
    ys, xs = np.nonzero(g)
    if len(ys) < 1000:
        raise ValueError("상의 영역이 너무 작습니다.")

    mid = int(np.median(xs))

    def strap_end(x_lo, x_hi):
        for y in range(int(ys.min()) + 8, int(ys.max())):
            if np.count_nonzero(g[y, x_lo:x_hi]) > 30:
                prev = np.nonzero(g[y - 8, x_lo:x_hi])[0]
                if len(prev) == 0:
                    raise ValueError("끈을 찾지 못했습니다(끈 없는 상의).")

                return int(x_lo + prev.mean()), y - 8

        raise ValueError("컵을 찾지 못했습니다.")

    return [strap_end(int(xs.min()), mid), strap_end(mid, int(xs.max()) + 1)]


def garment_landmarks(garment, outward=0.5):
    """상의의 네 접점: 왼쪽·오른쪽 끈 끝, 아래 바깥 모서리 왼쪽·오른쪽(코덱스 11/20 네 접점 맞춤과 같은 자리).
    아래 바깥 모서리 = 각 반쪽에서 '아래로 + 바깥으로'(y + outward·|x − 가운데|)가 가장 큰 점 — 삼각 비키니의 컵 바깥
    아래 끝과 브라형 상의의 아랫단 양끝을 같은 규칙으로 잡는다. 반환: 4x2 배열 [왼끈, 오른끈, 아래왼, 아래오른]."""
    g = np.asarray(garment, bool)
    (lx, ly), (rx, ry) = strap_ends(g)
    mid = (lx + rx) / 2
    ys, xs = np.nonzero(g & (np.arange(g.shape[0])[:, None] > max(ly, ry)))
    corners = []
    for side in (xs < mid, xs >= mid):
        if not side.any():
            raise ValueError("상의 아래 모서리를 찾지 못했습니다.")

        score = ys[side] + outward * np.abs(xs[side] - mid)
        i = int(np.argmax(score))
        corners.append([xs[side][i], ys[side][i]])

    return np.array([[lx, ly], [rx, ry], corners[0], corners[1]], np.float64)


SKIN_REACH = 10          # triangle_cups: 잘라 낸 구간 좌우 이 폭(픽셀)에서 피부색 표본
SKIN_MIN_LUMA = 60       # 이보다 어두운 표본(조각 밖 투명 = 검정, 테두리)은 버린다


def triangle_cups(image, garment, band_ratio=0.24, skin_shade=0.10, return_keep=False):
    """브라형 상의(garment, 픽셀 불리언)의 두 컵 안쪽 선을 끈 아래 끝에서 45도로 잘라 삼각 상의 모양으로 만든다
    (11/20 사용자: '컵 옆선을 45도 삼각형으로'). 바깥 옆선·끈·아랫단은 그대로, 잘라 낸 곳은 같은 열의 상의 바로 위
    피부색으로 채운다(거칠다 — 뒤의 약한 다시 그리기가 다듬는다). 반환: (그림, 기록)."""
    from PIL import Image, ImageFilter
    pixels = np.asarray(image.convert("RGB"), np.float32)
    g = np.asarray(garment, bool)
    height, width = g.shape
    (lx, ly), (rx, ry) = strap_ends(g)
    ys = np.nonzero(g)[0]
    covered = [y for y in range(int(ys.min()), int(ys.max()) + 1) if g[y, lx:rx].mean() > 0.5]
    bottom = max(covered)
    band_top = bottom - int(band_ratio * (bottom - max(ly, ry)))
    yy, xx = np.mgrid[0:height, 0:width]
    cups = np.where(xx < (lx + rx) / 2, xx <= lx + (yy - ly), xx >= rx - (yy - ry))
    keep = (g & cups) | (g & (yy >= band_top) & (yy <= bottom)) | (g & (yy < max(ly, ry) + 2))
    remove = g & ~keep & (yy <= bottom)
    out = pixels.copy()

    # 채울 피부색 = 같은 줄에서 잘라 낸 구간 바로 옆(SKIN_REACH 안)의 상의가 아닌 밝은 픽셀(밝은 쪽 절반 평균).
    # 1판은 같은 열의 상의 꼭대기 6줄 위 한 픽셀을 썼다. 끈이 덮은 열에서는 끈이 재료 조각 위 끝까지 올라가 그 픽셀이
    # 조각 밖(투명 = 검정)이었고, 잘라 낸 자리가 거의 검정(31~38)으로 채워져 끈 옆 회색 네모가 됐다(수록 5장, 11/21).
    shade_from = {}
    for x in np.unique(np.nonzero(remove)[1]):
        shade_from[x] = max(int(np.nonzero(g[:, x])[0].min()) - 6, 0)

    for y in np.unique(np.nonzero(remove)[0]):
        row = remove[y]
        edges = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        for s0, e0 in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
            near = np.r_[max(s0 - SKIN_REACH, 0):s0, e0:min(e0 + SKIN_REACH, width)]
            near = near[~g[y, near]]
            samples = pixels[y, near] if len(near) else np.zeros((0, 3), np.float32)
            samples = samples[samples.mean(axis=1) > SKIN_MIN_LUMA]
            if len(samples):
                luma = samples.mean(axis=1)
                skin = samples[luma >= np.median(luma)].mean(axis=0)
            else:                                           # 옆에 피부가 없으면 열 위쪽(밝은 것만)
                column = pixels[:shade_from[s0] + 1, s0]
                column = column[(column.mean(axis=1) > SKIN_MIN_LUMA) & ~g[:shade_from[s0] + 1, s0]]
                skin = column[-1] if len(column) else pixels[y, s0]

            for x in range(s0, e0):
                out[y, x] = skin * (1 - skin_shade * min((y - shade_from[x]) / 120, 1))

    inner = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 127
    edge = keep & ~inner
    out[edge] = out[edge] * 0.55 + np.array([110, 110, 120], np.float32) * 0.45
    result = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
    record = dict(
        straps=[[lx, ly], [rx, ry]], band_top=int(band_top), bottom=int(bottom), removed_pixels=int(remove.sum())
    )
    return (result, record, keep) if return_keep else (result, record)


def redraw_mask(weights, margin=1):
    """다시 그릴 영역: 가슴 가중치 + 바깥 여유 칸(0.5). 경계도 조금 다시 그려 이음새를 줄인다."""
    weights = np.asarray(weights, np.float32)
    ring = dilate_grid(weights > 0, margin).astype(np.float32) * 0.5
    return np.maximum(weights, ring)


def keep_outside(noise_packed, known_packed, mask_packed):
    """매 단계 끝에 영역 밖 잠재값을 붙인 그림(같은 잡음 수준)으로 되돌리는 콜백을 만든다.
    단계 i가 끝난 잠재값의 잡음 수준은 scheduler.sigmas[i+1](마지막은 0 = 붙인 그림 그대로)."""

    def callback(pipe, i, t, kwargs):
        latents = kwargs["latents"]
        sigma = float(pipe.scheduler.sigmas[i + 1])
        noise = noise_packed.to(device=latents.device, dtype=latents.dtype)
        known = known_packed.to(device=latents.device, dtype=latents.dtype)
        mask = mask_packed.to(device=latents.device, dtype=latents.dtype)
        target = sigma * noise + (1.0 - sigma) * known
        return dict(latents=mask * latents + (1.0 - mask) * target)

    return callback


def redraw_chest(
    pipe, *, composite, references, prompt, mask, seed, strength, width=1024, height=1360, base_length=256
):
    """승인된 GPU 시험에서만 호출. composite = composite_chest 결과, mask = redraw_mask 결과(토큰 격자).
    references는 직접 생성과 같게(Image 1 캐릭터 원본, Image 2 입힐 옷). 반환: (그림, 기록)."""
    import hashlib
    import torch
    from PIL import Image
    from diffusers.utils.torch_utils import randn_tensor
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    if strength not in STRENGTHS:
        raise ValueError(f"strength는 {STRENGTHS} 중 하나여야 합니다.")
    if not isinstance(composite, Image.Image) or composite.mode != "RGB" or composite.size != (width, height):
        raise ValueError("합성 그림은 생성 크기와 같은 RGB 그림이어야 합니다.")

    mask = np.asarray(mask, np.float32)
    if mask.shape != (height // PATCH, width // PATCH) or not (mask > 0).any():
        raise ValueError("다시 그릴 영역 격자 크기가 생성 크기와 다르거나 비었습니다.")

    tail, expected = tail_plan(width, height, strength)
    try:
        condition, audit = build_flux_condition(pipe, prompt, base_length)
        dtype = condition_dtype(pipe, condition)
        device = pipe._execution_device
        shape = (1, pipe.transformer.config.in_channels, height // PATCH, width // PATCH)
        noise = randn_tensor(
            shape, generator=torch.Generator(device="cpu").manual_seed(seed), device=device, dtype=dtype
        )
        with torch.no_grad():
            pixels = pipe.image_processor.preprocess(composite, height=height, width=width)
            if tuple(pixels.shape) != (1, 3, height, width):
                raise ValueError("합성 그림 전처리에서 크기가 바뀌었습니다.")

            known = pipe._encode_vae_image(pixels.to(device=device, dtype=pipe.vae.dtype),
                                           torch.Generator(device="cpu").manual_seed(seed))

        if tuple(known.shape) != shape:
            raise ValueError(f"합성 그림 잠재값 모양 {tuple(known.shape)} ≠ {shape}")

        start = mix_start(noise.float(), known.float(), expected[0]).to(dtype)
        mask_packed = torch.as_tensor(mask).reshape(1, -1, 1)       # _pack_latents와 같은 행 우선 순서
        callback = keep_outside(pipe._pack_latents(noise), pipe._pack_latents(known), mask_packed)
        del pixels
        image = pipe(image=references or None, **condition, latents=start, sigmas=tail, num_inference_steps=len(tail),
                     width=width, height=height, guidance_scale=1.0, generator=torch.Generator(device="cpu").manual_seed(seed),
                     callback_on_step_end=callback, callback_on_step_end_tensor_inputs=["latents"]).images[0]
        actual = [round(float(s), 4) for s in pipe.scheduler.sigmas[:len(tail)]]
        if any(abs(a - e) > 1e-3 for a, e in zip(actual, expected)):
            raise ValueError(f"sigma 일정 불일치: 기대 {[round(e, 4) for e in expected]}, 실제 {actual}")
        if image.size != (width, height):
            raise ValueError(f"결과 크기 불일치: {image.size}")

        # 영역 밖 픽셀은 붙인 그림 그대로(VAE 왕복 차이 제거)
        alpha = pixel_mask(mask, (width, height))[..., None]
        out = np.asarray(composite, np.float32) * (1 - alpha) + np.asarray(image.convert("RGB"), np.float32) * alpha
        image = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
        record = dict(method="chest_composite_redraw_v1", strength=strength, steps_run=len(tail), sigmas=actual, seed=seed,
                      redraw_tokens=int((mask > 0).sum()),
                      noise_sha256=hashlib.sha256(pipe._pack_latents(noise).detach().contiguous().cpu()
                                                  .view(torch.uint8).numpy().tobytes()).hexdigest(),
                      prompt_delivery=audit, quality_verified=False)
        return image, record
    finally:
        pipe.maybe_free_model_hooks()
