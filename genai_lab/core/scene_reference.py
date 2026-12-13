"""검증된 장면 참조를 사용한다. RGB 초기화·인페인트·가려진 부위 복원은 없다. 분석기는 프로젝트 연결 경계이며 구현된 의미 모델이 아니다. 모든 마스크와
대상 관절은 최종 출력 화면 좌표를 쓴다.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
import logging
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)


class AnalysisRejected(ValueError):
    """제한된 재분석으로 해결할 수 있는 오류다. 좌표를 임의로 만들지 않는다."""


@dataclass
class PartReference:
    name: str
    rgb: Image.Image
    region: Image.Image
    scale: float

    def close(self):
        self.rgb.close()
        self.region.close()


@dataclass
class SceneAnalysis:
    source: Image.Image
    garment_rgba: Image.Image
    keep_mask: Image.Image
    old_garment_mask: Image.Image
    front_mask: Image.Image
    placement_mask: Image.Image
    src_points: np.ndarray
    dst_points: np.ndarray
    parts: list[PartReference]
    unresolved: tuple[str, ...] = ()
    point_labels: tuple[str, ...] = ()
    # 자료를 만드는 곳에서 원본·대상 좌표 변환과 근거를 기록해야 한다.
    evidence: dict = field(default_factory=dict)

    def close(self):
        for image in (self.source, self.garment_rgba, self.keep_mask,
                      self.old_garment_mask, self.front_mask, self.placement_mask):
            image.close()

        for part in self.parts:
            part.close()


class AutomaticSceneAnalyzer(Protocol):
    def analyze(self, source: Image.Image, garment: Image.Image, *,
                attempt: int) -> SceneAnalysis:
        """호출부가 소유할 사본을 반환한다. 단독 의상과 착용 이미지를 구분한다. 부위별 근거를 보존하며 미검출로 없음을 증명하지 않는다. 깊이만으로 가림을 확정하지
        않고 미확정 사례를 기록한다.
        """
        ...

    def close(self) -> None:
        """확산 생성 전에 분석기가 소유한 모델과 텐서를 해제한다."""
        ...


def binary_mask(image, size, name):
    if not isinstance(image, Image.Image) or image.mode != "L" or image.size != size:
        raise AnalysisRejected(f"{name}: 결과 크기의 L 마스크여야 합니다")

    values = np.asarray(image)
    if not np.isin(values, (0, 255)).all():
        raise AnalysisRejected(f"{name}: 구조 마스크는 0/255여야 합니다")

    return values == 255


def validate_points(points, size, name):
    points = np.asarray(points, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 64
            or not np.isfinite(points).all()):
        raise AnalysisRejected(f"{name}: 기준점이 올바르지 않습니다")

    width, height = size
    if ((points < 0).any() or (points[:, 0] >= width).any()
            or (points[:, 1] >= height).any()):
        raise AnalysisRejected(f"{name}: 기준점이 이미지 밖입니다")
    if len(np.unique(points, axis=0)) != len(points):
        raise AnalysisRejected(f"{name}: 기준점이 중복됩니다")

    normalized = points / np.array([width, height])
    if np.linalg.matrix_rank(normalized - normalized.mean(axis=0)) < 2:
        raise AnalysisRejected(f"{name}: 기준점이 한 직선 위에 있습니다")

    return points


def validate_scene(scene, maximum_parts=8):
    if not isinstance(scene, SceneAnalysis):
        raise AnalysisRejected("analyzer는 SceneAnalysis를 돌려줘야 합니다")
    if scene.unresolved:
        raise AnalysisRejected("; ".join(scene.unresolved))
    if scene.source.mode != "RGB" or min(scene.source.size) < 8:
        raise AnalysisRejected("source는 올바른 RGB 캔버스여야 합니다")
    if scene.garment_rgba.mode != "RGBA" or scene.garment_rgba.getchannel("A").getbbox() is None:
        raise AnalysisRejected("옷 그림에는 보이는 RGBA 픽셀이 있어야 합니다")
    if not 1 <= len(scene.parts) <= maximum_parts:
        raise AnalysisRejected("캐릭터 참조 수가 분석 한도를 넘습니다")

    size = scene.source.size
    keep = binary_mask(scene.keep_mask, size, "keep")
    old = binary_mask(scene.old_garment_mask, size, "old_garment")
    front = binary_mask(scene.front_mask, size, "front")
    placement = binary_mask(scene.placement_mask, size, "placement")
    if not keep.any() or not placement.any():
        raise AnalysisRejected("유지/배치 영역이 비어 있습니다")
    if np.any(keep & old) or np.any(front & ~keep):
        raise AnalysisRejected("유지/옛 옷/앞쪽 마스크가 서로 어긋납니다")

    occupied = np.zeros_like(keep)
    names = set()
    for part in scene.parts:
        region = binary_mask(part.region, size, part.name)
        if (not part.name or part.name in names or part.name == "garment"
                or part.rgb.mode != "RGB" or min(part.rgb.size) <= 0):
            raise AnalysisRejected("부위 참조가 올바르지 않거나 중복됩니다")
        if not region.any() or np.any(region & ~keep) or np.any(occupied & region):
            raise AnalysisRejected(f"{part.name}: 영향 영역이 올바르지 않거나 겹칩니다")
        if not np.isfinite(part.scale) or not 0 <= part.scale <= 1:
            raise AnalysisRejected(f"{part.name}: 영향 세기가 올바르지 않습니다")

        names.add(part.name)
        occupied |= region

    if "identity" not in names:
        raise AnalysisRejected("얼굴/머리카락 동일성 참조가 필요합니다")

    src = validate_points(scene.src_points, scene.garment_rgba.size, "source")
    dst = validate_points(scene.dst_points, size, "target")
    if src.shape != dst.shape:
        raise AnalysisRejected("기준점 수가 다릅니다")

    if (len(scene.point_labels) != len(src)
            or any(not name for name in scene.point_labels)
            or len(set(scene.point_labels)) != len(src)):
        raise AnalysisRejected("서로 맞는 의미 기준점 이름이 필요합니다")

    if not isinstance(scene.evidence, dict) or not scene.evidence:
        raise AnalysisRejected("분석 근거가 필요합니다")


def analyze_with_retry(analyzer, source, garment, attempts=2, cancelled=lambda: False,
                       status=lambda message: None):
    if not 1 <= attempts <= 3:
        raise ValueError("분석 시도 횟수는 1~3이어야 합니다")

    last_error = None
    for attempt in range(attempts):
        if cancelled():
            raise InterruptedError("장면 분석이 취소되었습니다")

        scene = None
        accepted = False
        try:
            status(f"장면 자동 분석 {attempt + 1}/{attempts}")
            scene = analyzer.analyze(source, garment, attempt=attempt)
            validate_scene(scene)
            if scene.source.size != source.size or scene.source.tobytes() != source.tobytes():
                raise AnalysisRejected("분석기가 원본 픽셀/좌표를 바꿨습니다")
            if cancelled():
                raise InterruptedError("장면 분석이 취소되었습니다")

            accepted = True
            return scene
        except AnalysisRejected as exc:
            last_error = exc
            logger.warning("장면 분석 시도 %d: %s", attempt + 1, exc)
        finally:
            if isinstance(scene, SceneAnalysis) and not accepted:
                scene.close()

    raise AnalysisRejected(f"자동 장면 분석을 끝내지 못함: {last_error}")


def warp_garment(garment, src_points, dst_points, canvas_size, *,
                 chunk_rows=64, maximum_pixels=4_194_304, cancelled=lambda: False):
    import cv2
    from scipy.interpolate import RBFInterpolator

    if garment.mode != "RGBA":
        raise AnalysisRejected("옷 그림은 RGBA여야 합니다")

    width, height = canvas_size
    if min(width, height) < 2 or width * height > maximum_pixels or chunk_rows < 1:
        raise AnalysisRejected("변형 캔버스가 자원 한도를 넘습니다")

    src = validate_points(src_points, garment.size, "source")
    dst = validate_points(dst_points, canvas_size, "target")
    if src.shape != dst.shape:
        raise AnalysisRejected("기준점 수가 다릅니다")

    # 두 좌표계를 섞지 않고 정규화로 조건 전달을 개선한다.
    target_scale = np.array([width, height], dtype=np.float64)
    try:
        inverse = RBFInterpolator(dst / target_scale, src,
                                  kernel="thin_plate_spline", smoothing=0.0)
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise AnalysisRejected("TPS 기준점이 불안정합니다") from exc

    map_x = np.empty((height, width), dtype=np.float32)
    map_y = np.empty_like(map_x)
    for top in range(0, height, chunk_rows):
        if cancelled():
            raise InterruptedError("옷 맞춤이 취소되었습니다")

        bottom = min(top + chunk_rows, height)
        yy, xx = np.mgrid[top:bottom, :width]
        mapped = inverse(np.column_stack([xx.ravel(), yy.ravel()]) / target_scale)
        if not np.isfinite(mapped).all():
            raise AnalysisRejected("TPS 대응이 유한하지 않습니다")

        map_x[top:bottom] = mapped[:, 0].reshape(bottom - top, width)
        map_y[top:bottom] = mapped[:, 1].reshape(bottom - top, width)

    rgba = np.asarray(garment, dtype=np.float32) / 255
    rgba[..., :3] *= rgba[..., 3:4]
    warped = cv2.remap(rgba, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    visible = warped[..., 3] > .01
    if not visible.any():
        raise AnalysisRejected("맞춘 옷이 비어 있습니다")

    dx_dy, dx_dx = np.gradient(map_x)
    dy_dy, dy_dx = np.gradient(map_y)
    if np.any((dx_dx * dy_dy - dx_dy * dy_dx)[visible] <= 0):
        raise AnalysisRejected("TPS가 접히거나 좌표가 뒤집혔습니다")

    alpha = warped[..., 3:4]
    rgb = np.divide(warped[..., :3], alpha, out=np.zeros_like(warped[..., :3]),
                    where=alpha > 1e-6)
    output = np.concatenate([rgb, alpha], axis=2)
    return Image.fromarray(np.round(np.clip(output, 0, 1) * 255).astype(np.uint8))


class LineartExtractor:
    def __init__(self, cache_dir, *, output_white_lines):
        if not isinstance(output_white_lines, bool):
            raise ValueError("추출기의 흑백 방향을 명시해야 합니다")

        from controlnet_aux import LineartDetector
        self.output_white_lines = output_white_lines
        self.detector = LineartDetector.from_pretrained(
            "lllyasviel/Annotators", cache_dir=str(cache_dir)).to("cpu")

    def extract(self, image):
        import torch
        with torch.inference_mode():
            result = self.detector(image.convert("RGB"), detect_resolution=512,
                                   image_resolution=512).convert("L")

        result = result.resize(image.size, Image.Resampling.BILINEAR)
        if not self.output_white_lines:
            result = ImageOps.invert(result)

        return np.array(result)

    def close(self):
        self.detector = None


def flatten_white(rgba):
    return Image.alpha_composite(
        Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")


def as_mask(values):
    return Image.fromarray(np.asarray(values, dtype=np.uint8) * 255)


@dataclass
class SceneCondition:
    # 흰 배경의 검은 선 구조만 사용한다. 원본 RGB로 생성 초기화하지 않는다.
    hint: Image.Image
    references: list[PartReference]
    debug_dir: Path

    def close(self):
        self.hint.close()
        for ref in self.references:
            ref.close()


def compose_scene(scene, warped, extractor, debug_dir, garment_scale=.45):
    validate_scene(scene)
    if warped.mode != "RGBA" or warped.size != scene.source.size:
        raise AnalysisRejected("맞춘 옷의 틀이 맞지 않습니다")
    if not np.isfinite(garment_scale) or not 0 <= garment_scale <= 1:
        raise AnalysisRejected("옷 영향 세기가 올바르지 않습니다")

    debug_dir = Path(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    size = scene.source.size
    keep = binary_mask(scene.keep_mask, size, "keep")
    old = binary_mask(scene.old_garment_mask, size, "old")
    front = binary_mask(scene.front_mask, size, "front")
    placement = binary_mask(scene.placement_mask, size, "placement")
    coverage = np.asarray(warped.getchannel("A")) >= 128
    if np.any(coverage & ~placement):
        raise AnalysisRejected("맞춘 옷이 허용된 배치 영역 밖입니다")

    visible = coverage & ~front
    if not visible.any():
        raise AnalysisRejected("새 옷에 보이는 영역이 없습니다")

    character_lines = np.asarray(extractor.extract(scene.source))
    garment_lines = np.asarray(extractor.extract(flatten_white(warped)))
    for lines in (character_lines, garment_lines):
        if lines.shape != keep.shape or lines.dtype != np.uint8:
            raise AnalysisRejected("추출기는 결과 크기의 uint8 흰 선을 돌려줘야 합니다")

    # 캐릭터 선이 정상이어도 의상 선이 비어 있으면 자동으로 허용하지 않는다.
    if not np.any(garment_lines[visible] > 16):
        raise AnalysisRejected("옷 선화가 비어 있습니다")

    merged = np.where(keep & ~old, character_lines, 0).astype(np.uint8)
    merged[coverage] = 0
    merged[visible] = garment_lines[visible]
    merged[front] = character_lines[front]
    for part in scene.parts:
        if part.name == "identity" and np.any(binary_mask(part.region, size, part.name) & visible):
            raise AnalysisRejected("옷이 얼굴/머리카락 동일성 영역을 덮게 됩니다")

    refs = []
    for part in scene.parts:
        region = binary_mask(part.region, size, part.name) & ~visible
        if region.any():
            refs.append(PartReference(part.name, part.rgb.copy(), as_mask(region), part.scale))

    box = scene.garment_rgba.getchannel("A").getbbox()
    refs.append(PartReference("garment", flatten_white(scene.garment_rgba.crop(box)),
                              as_mask(visible), garment_scale))
    hint = ImageOps.invert(Image.fromarray(merged)).convert("RGB")
    result = SceneCondition(hint, refs, debug_dir)
    try:
        hint.save(debug_dir / "scene_lineart.png")
        warped.save(debug_dir / "aligned_garment.png")
        as_mask(visible).save(debug_dir / "garment_region.png")
        for index, part in enumerate(refs):
            part.rgb.save(debug_dir / f"reference_{index:02d}.png")
            part.region.save(debug_dir / f"region_{index:02d}.png")

        import json
        (debug_dir / "analysis.json").write_text(json.dumps({
            "point_labels": scene.point_labels, "src_points": np.asarray(scene.src_points).tolist(),
            "dst_points": np.asarray(scene.dst_points).tolist(), "evidence": scene.evidence,
            "references": [{"name": p.name, "scale": p.scale} for p in refs],
            "note": "structural validation is not image-quality or species proof",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        result.close()
        raise

    return result
