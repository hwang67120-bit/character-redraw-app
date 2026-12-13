"""배를 덮는 옷의 배 부분만 다시 그리기(2026-11-23, 코덱스 제안·사용자 결정 '배 부분만 다시 그리는 보정 먼저'). 시험 도구 — 앱에 연결하지 않는다.

왜: 중성 LoRA 2차 1600은 비키니를 가장 평평하게 그리지만, 몸에 붙는 상의(민소매·운동 티·래시가드)에서 천 위로 배꼽이 비치거나
천 가운데 피부색 면이 생긴다. 3차 학습(맨배 캡션·덮는 상의 추가)과 단계 나눠 붙이기 모두 둘을 함께 잡지 못했다.
→ 체형은 2차 1600으로 그리고, 배를 덮어야 하는 옷일 때 결함이 있는 배 부분만 고친다(겨드랑이 보정 underarm_redraw와 같은 틀).

영역: 관절(OpenPose 2 오른어깨·5 왼어깨·8 오른엉덩이·11 왼엉덩이)로 배 타원을 잡는다.
    몸통 길이 = 엉덩이 가운데 y − 어깨 가운데 y. 11/23 결함 그림 8장에서 배꼽은 어깨에서 몸통 길이의 0.60~0.78,
    엉덩이 가운데 x에서 어깨 폭의 ±0.06 안(손을 허리에 댄 7079 하나만 0.22). 넓게 드러난 피부(6002 운동 티·래시가드)는
    배꼽 위아래로 더 퍼져 허리띠까지 닿는다 → 중심 0.72, 세로 반지름 0.30(0.42~1.02, 가슴은 0.3 위라 밖), 가로 어깨 폭 × 0.50.
CPU 덮기(cover_belly): 따뜻한 색(R − B) = 피부색 면·갈색 배꼽점. 흰·파란·회색 천은 R − B가 0 아래(재 보니 99% 값 −0.008 이하).
    이력 문턱: 강한 따뜻함(> WARM_STRONG) 픽셀을 품은 약한 따뜻함(> WARM_WEAK) 덩어리 전체 — 비친 피부의 옅은 가장자리까지.
    덩어리는 그림 전체에서 잇고, 영역 밖 넓이가 영역 안보다 크면(영역 밖에서 들어온 팔·손) 뺀다.
    작은 결함(배꼽점)은 주변에서 메우고(cv2 inpaint), 큰 결함(피부 면)은 둘레 천의 중앙값 색으로 칠한 뒤 가장자리를 흐린다
    (넓은 면을 inpaint로 메우면 피부색이 번져 남았다 — 6002 래시가드 그림체만, 11/23 CPU 확인).
    결함이 MIN_DEFECT 픽셀보다 적으면 고치지 않는다(이미 잘 덮인 그림에 불필요한 보정 금지 — 6003 대조).
다시 그리기: 메운 그림에서 chest_composite.redraw_chest(영역 밖 잠재값·픽셀 그대로, 참조 그림 없음)로 천 주름·밑단을 잇는다.
    다시 그릴 칸 = 배 타원 ∪ 결함을 덮는 칸(결함이 타원 밖으로 조금 넘친 경우).
    중성 LoRA는 끄고 그림체만(그림체만으로 그릴 때 비침이 적었다). 문장에 배·배꼽·피부 낱말을 넣지 않는다 —
    부정·명시 낱말이 그 특징을 부른 적이 있다(겨드랑이 'hairless'). 옷 문장만 'thick, opaque fabric'으로.
허리띠·버클 보호(11/23 2판, 코덱스 셔츠 시험): 상의가 짧아져 배가 드러난 6002 셔츠에서 세기 0.75가 배는 덮었지만
    피부 덩어리에 붙은 가죽 허리띠 밝은 부분까지 결함으로 칠해져 버클이 바지 허릿단·단추로 바뀌었다. → 타원 아래쪽 절반의
    아주 어두운 픽셀(허리띠·검은 바지)을 닫기로 묶어 버클까지 보호 영역으로 두고, CPU 덮기와 다시 그릴 칸 양쪽에서 뺀다.
    어두운 상의(검은 옷)의 배 아래쪽은 그래서 다시 그리지 않는다(지금 대상은 밝은 천).
한계: 피부색과 비슷한 따뜻한 색 옷(베이지·주황 등)은 결함과 천을 가르지 못한다 → 그런 옷은 쓰지 않는다(호출하는 쪽이 판단).
"""
import numpy as np

PATCH = 16
MIN_SCORE = 0.4
CENTRE_DOWN = 0.72      # 어깨 가운데에서 몸통 길이 × 이만큼 아래
RADIUS_Y = 0.30         # 몸통 길이 × (세로 반지름)
RADIUS_X = 0.50         # 어깨 폭 × (가로 반지름)
WARM_STRONG = 0.06      # R − B(0~1)가 이보다 크면 확실한 피부·배꼽(겨드랑이 보정의 피부 기준과 같음)
WARM_WEAK = 0.02        # 강한 픽셀과 이어진 이보다 큰 픽셀까지(비친 피부의 옅은 가장자리)
DARK_MIN = 0.15         # 이보다 어두운 픽셀은 결함으로 보지 않는다(그림자·선)
GROW = 9                # 결함 둘레까지 메우기(배꼽 테두리 선·피부 경계)
INPAINT_RADIUS = 9
FLAT_MIN = 4000         # 이보다 큰 결함은 둘레 천 색으로 칠한다(inpaint는 넓은 면에서 피부색을 번지게 함)
RING = 25               # 둘레 천 색 표본 고리 폭
FEATHER = 4.0
MIN_DEFECT = 60         # 결함 픽셀이 이보다 적으면 고치지 않음
PROTECT_DARK = 0.22     # 타원 아래쪽 절반에서 이보다 어두운 픽셀 = 허리띠·바지(보호)
PROTECT_CLOSE = 31      # 허리띠 사이 금속 버클까지 묶는 닫기 크기
PROTECT_GROW = 5
PROTECT_MIN_AREA = 2500 # 이보다 작은 어두운 덩어리(배꼽 안쪽·몸 외곽선)는 보호하지 않는다
PROTECT_CELL = 0.25     # 보호 픽셀이 이 비율을 넘는 칸은 다시 그리지 않는다
PROMPT = ("gnlbq4 style illustration. The same anime character wearing {garment}. The top is made of thick, opaque fabric "
          "and continues smoothly down to the waistband with soft natural folds, in the same colour as the rest of the top. "
          "A single character, nonsexual.")


def belly_region(points, scores):
    """배 타원 (중심 (x, y), 반지름 (rx, ry)). 어깨·엉덩이 관절이 불확실하면 ValueError."""
    points, scores = np.asarray(points, np.float32), np.asarray(scores, np.float32)
    if min(scores[2], scores[5], scores[8], scores[11]) < MIN_SCORE:
        raise ValueError("어깨·엉덩이 관절이 불확실합니다.")

    shoulder = (points[2] + points[5]) / 2
    hip = (points[8] + points[11]) / 2
    torso = float(hip[1] - shoulder[1])
    width = float(np.hypot(*(points[2] - points[5])))
    if torso <= 0 or width <= 0:
        raise ValueError("어깨가 엉덩이보다 아래에 있습니다.")

    centre = (float(hip[0]), float(shoulder[1] + CENTRE_DOWN * torso))
    return centre, (RADIUS_X * width, RADIUS_Y * torso)


def region_mask(points, scores, width, height):
    (cx, cy), (rx, ry) = belly_region(points, scores)
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def protect_mask(image, points, scores):
    """허리띠·버클·어두운 바지 보호 영역(bool): 타원 아래쪽 절반의 아주 어두운 픽셀을 닫기로 묶고, 작은 덩어리(배꼽 안쪽 —
    1판에서 보호돼 배꼽이 안 지워졌다, 몸 외곽선)는 버리고 조금 넓힌다."""
    import cv2
    img = np.asarray(image.convert("RGB")).astype(np.float32) / 255
    h, w = img.shape[:2]
    (cx, cy), (rx, ry) = belly_region(points, scores)

    # 타원보다 칸 3개 넓게 — 다시 그릴 칸의 바깥 여유 칸(0.5)과 결함이 넘친 칸까지 허리띠 끝을 지키려고
    # (4판 단위 시험: 타원 밖 허리띠 끝이 여유 칸에서 바뀜, 코덱스 셔츠 재시험의 고리 안쪽 밝은 경계와 같은 자리)
    yy, xx = np.mgrid[0:h, 0:w]
    pad = 3 * PATCH
    lower = ((xx - cx) / (rx + pad)) ** 2 + ((yy - cy) / (ry + pad)) ** 2 <= 1.0
    lower[:int(cy)] = False
    dark = (lower & (img.mean(-1) < PROTECT_DARK)).astype(np.uint8)
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((PROTECT_CLOSE, PROTECT_CLOSE), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PROTECT_MIN_AREA]
    closed = np.isin(labels, big).astype(np.uint8)
    grown = cv2.dilate(closed, np.ones((PROTECT_GROW, PROTECT_GROW), np.uint8)).astype(bool)
    grown[:int(cy)] = False
    return grown


def protected_cells(protect, width, height):
    p = np.asarray(protect, np.float32)[:height // PATCH * PATCH, :width // PATCH * PATCH]
    return p.reshape(height // PATCH, PATCH, width // PATCH, PATCH).mean(axis=(1, 3)) > PROTECT_CELL


def redraw_area(grid, protect, width, height):
    """다시 그릴 토큰 가중치: redraw_mask(grid)에서 보호 칸을 0으로(바깥 여유 칸이 허리띠로 번지지 않게)."""
    from genai_lab.experiments.chest_composite import redraw_mask
    mask = redraw_mask(grid)
    if protect is not None:
        mask[protected_cells(protect, width, height)] = 0.0

    return mask


def belly_grid(points, scores, width, height, defects=None, protect=None):
    """다시 그릴 토큰 격자(height/16 × width/16, 타원 안 칸 + 결함이 걸친 칸 = 1)와 기록."""
    (x, y), (rx, ry) = belly_region(points, scores)
    gy, gx = np.mgrid[0:height // PATCH, 0:width // PATCH]
    cx, cy = (gx + 0.5) * PATCH, (gy + 0.5) * PATCH
    grid = (((cx - x) / rx) ** 2 + ((cy - y) / ry) ** 2 <= 1.0).astype(np.float32)
    extra = 0
    if defects is not None and np.asarray(defects).any():
        d = np.asarray(defects, bool)[:height // PATCH * PATCH, :width // PATCH * PATCH]
        cells = d.reshape(height // PATCH, PATCH, width // PATCH, PATCH).any(axis=(1, 3))
        extra = int((cells & (grid == 0)).sum())
        grid[cells] = 1.0

    held = 0
    if protect is not None:
        cells = protected_cells(protect, width, height)
        held = int((cells & (grid > 0)).sum())
        grid[cells] = 0.0

    return grid, dict(centre=[round(x, 1), round(y, 1)], radii=[round(rx, 1), round(ry, 1)], cells=int(grid.sum()),
                      defect_cells_outside_ellipse=extra, protected_cells=held)


def find_defects(image, points, scores):
    """배 영역의 피부색 면·배꼽점 마스크(bool, 그림 전체 크기)와 기록. 영역 밖에서 들어온 덩어리(팔·손)는 뺀다."""
    import cv2
    img = np.asarray(image.convert("RGB")).astype(np.float32) / 255
    h, w = img.shape[:2]
    region = region_mask(points, scores, w, h)
    protect = protect_mask(image, points, scores)
    rb, bright = img[..., 0] - img[..., 2], img.mean(-1) > DARK_MIN
    weak = (rb > WARM_WEAK) & bright & ~protect
    strong = (rb > WARM_STRONG) & bright & region
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep, dropped = [], 0
    for label in set(np.unique(labels[strong]).tolist()) - {0}:
        comp = labels == label
        inside = int((comp & region).sum())
        if int(comp.sum()) - inside > inside:
            dropped += 1
            continue

        keep.append(label)

    defects = np.isin(labels, keep) if keep else np.zeros((h, w), bool)
    return defects, dict(region_pixels=int(region.sum()), strong_pixels=int(strong.sum()),
                         defect_pixels=int(defects.sum()), defect_outside_region=int((defects & ~region).sum()),
                         dropped_from_outside=dropped, protected_pixels=int(protect.sum()))


def plan_belly(image, points, scores):
    """CPU 덮기와 GPU 다시 그리기가 함께 쓰는 범위(11/23 4판, 코덱스 셔츠 재시험: CPU가 보호 칸으로 빠진 곳의 72픽셀을
    바꿔 최종 범위 밖 차이가 생겼고, 칸 단위 보호라 픽셀 가중치가 허리띠 안으로 번져 2,293픽셀이 달라졌다).
    결함 → 넓힌 결함(보호 픽셀 제외) → 다시 그릴 칸(보호 칸 제외) → 픽셀 가중치 alpha → 고칠 수 있는 픽셀 = alpha > 0이고 보호 아님."""
    import cv2
    from genai_lab.experiments.chest_composite import pixel_mask
    image = image.convert("RGB")
    defects, record = find_defects(image, points, scores)
    protect = protect_mask(image, points, scores)
    grown = cv2.dilate(defects.astype(np.uint8), np.ones((GROW, GROW), np.uint8)).astype(bool) & ~protect
    grid, grid_record = belly_grid(points, scores, image.width, image.height, grown, protect)
    mask = redraw_area(grid, protect, image.width, image.height)
    alpha = pixel_mask(mask, image.size)
    return dict(defects=defects, record=record, protect=protect, grown=grown, grid=grid, grid_record=grid_record,
                mask=mask, alpha=alpha, editable=(alpha > 0) & ~protect)


def cover_belly(image, points, scores, plan=None):
    """CPU: 배 결함을 주변 천으로 메운다(고칠 수 있는 픽셀 안에서만). 반환: (그림, 기록, 바뀐 픽셀 마스크).
    결함이 MIN_DEFECT보다 적으면 그림 그대로(fixed=False)."""
    import cv2
    from PIL import Image
    plan = plan or plan_belly(image, points, scores)
    record, editable = plan["record"], plan["editable"]
    if record["defect_pixels"] < MIN_DEFECT:
        return image.convert("RGB"), dict(record, method="belly_cover_v4", fixed=False), np.zeros_like(editable)

    grown = plan["grown"] & editable
    rgb = np.asarray(image.convert("RGB"))
    if grown.sum() < FLAT_MIN:
        out = cv2.inpaint(np.ascontiguousarray(rgb[..., ::-1]), grown.astype(np.uint8), INPAINT_RADIUS,
                          cv2.INPAINT_TELEA)[..., ::-1].astype(np.float32)
        out = np.where(grown[..., None], out, rgb.astype(np.float32))
        fill = "inpaint"
    else:
        f = rgb.astype(np.float32) / 255
        ring = cv2.dilate(grown.astype(np.uint8), np.ones((RING, RING), np.uint8)).astype(bool) & ~grown
        cloth = ring & (f[..., 0] - f[..., 2] <= WARM_WEAK) & (f.mean(-1) > DARK_MIN)
        if cloth.sum() < 50:
            raise ValueError("결함 둘레에서 천 색 표본을 찾지 못했습니다.")

        colour = np.median(rgb[cloth].astype(np.float32), axis=0)
        alpha = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), FEATHER)[..., None]
        alpha = np.maximum(alpha, grown[..., None].astype(np.float32)) * editable[..., None]
        out = rgb.astype(np.float32) * (1 - alpha) + colour * alpha
        fill = "ring_median"

    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    changed = np.any(out != rgb, axis=-1)
    return Image.fromarray(out), dict(record, method="belly_cover_v4", fixed=True, fill=fill,
                                      filled_pixels=int(grown.sum()), changed_pixels=int(changed.sum()),
                                      changed_outside_editable=int((changed & ~editable).sum())), changed


def finish_redraw(image, redrawn, plan):
    """다시 그린 그림에서 보호 픽셀을 원본으로 되돌리고 두 검사 값을 돌려준다: (그림, 영역 밖 바뀐 픽셀, 보호 픽셀 바뀐 수)."""
    from PIL import Image
    before = np.asarray(image.convert("RGB"))
    out = np.where(plan["protect"][..., None], before, np.asarray(redrawn.convert("RGB")))
    diff = np.any(out != before, axis=-1)
    return Image.fromarray(np.ascontiguousarray(out)), int((diff & (plan["alpha"] == 0)).sum()), int(
        (diff & plan["protect"]).sum()
    )


def outside_changed(before, after, grid, mask=None):
    """다시 그릴 영역(픽셀 가중치 0) 밖에서 바뀐 픽셀 수 — 가슴·어깨·팔·허리띠는 0이어야 한다.
    mask = 실제로 쓴 토큰 가중치(없으면 redraw_mask(grid))."""
    from genai_lab.experiments.chest_composite import pixel_mask, redraw_mask
    alpha = pixel_mask(redraw_mask(grid) if mask is None else mask, before.size)
    diff = np.any(np.asarray(before.convert("RGB")) != np.asarray(after.convert("RGB")), axis=-1)
    return int((diff & (alpha == 0)).sum())


def redraw_belly(pipe, image, points, scores, garment, seed, strength):
    """승인된 GPU 실행에서만 호출(중성 LoRA를 끄고 그림체만 켠 pipe). 결함이 없으면 다시 그리지 않고 원본을 돌려준다.
    반환: (그림, 기록, 메운 그림). 영역 밖·보호 픽셀이 하나라도 바뀌면 ValueError."""
    from genai_lab.experiments.chest_composite import redraw_chest
    image = image.convert("RGB")
    plan = plan_belly(image, points, scores)
    cleaned, cover, changed = cover_belly(image, points, scores, plan)
    if not cover["fixed"]:
        return image, dict(cover=cover, redrawn=False), cleaned
    if cover["changed_outside_editable"]:
        raise ValueError(f"CPU 덮기가 고칠 수 있는 범위 밖 {cover['changed_outside_editable']}픽셀을 바꿨습니다.")

    out, redraw = redraw_chest(pipe, composite=cleaned, references=None, prompt=PROMPT.format(garment=garment),
                               mask=plan["mask"], seed=int(seed), strength=float(strength),
                               width=image.width, height=image.height)
    redraw.pop("prompt_delivery", None)
    out, outside, protected = finish_redraw(image, out, plan)
    if outside or protected:
        raise ValueError(f"영역 밖 {outside}픽셀·보호 부속 {protected}픽셀이 바뀌었습니다.")

    return out, dict(plan["grid_record"], cover=cover, redrawn=True, outside_changed_pixels=outside,
                     protected_changed_pixels=protected, **redraw), cleaned
