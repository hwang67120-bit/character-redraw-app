"""옛 SDXL 경로의 화면 부품(작업자 스레드·확인 창·그림 보조 함수).

리팩터링 3단계(2026-11-24)에 gui_main.py에서 글자 그대로 옮겼다(동작 변경 없음). 지금 화면에서는 정적 분석상 호출 경로가 없다
(docs/REFACTOR_PLAN.md 0단계 묶음 A). 보관 폴더로 옮길지는 4단계에서 사용자가 정한다.
"""
import gc
import traceback
from threading import Event
from math import ceil, floor
from pathlib import Path
from time import perf_counter
from PIL import Image
import torch
from PySide6.QtCore import QObject, QPoint, QRect, Qt, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QMessageBox, QComboBox, QCheckBox, QDialog,
    QScrollArea, QGridLayout, QGroupBox,
)
from run import check_environment, configure_system_certificates
from genai_lab.core.model import prepare_pipeline
from genai_lab.core.generator import generate_character_candidate
from genai_lab.core.guardrails import GuardSeverity, create_human_agnostic_guard_decision
from genai_lab.core.body_comparison import (
    CharacterBodyComparisonCandidate, CharacterBodyComparisonSettings, execute_character_body_comparison,
)
from genai_lab.core.catvton_preflight import (
    CatVTONInputSnapshot, CatVTONPreflightCandidate, CatVTONPreflightSettings, create_catvton_input_snapshot,
    execute_catvton_preflight,
)
from genai_lab.core.target_masks import ApprovedTargetMasks
from genai_lab.core.visual_reference import prepare_visual_inputs, generate_visual_batch, CandidateBatch
from genai_lab.app.generation_orchestrator import BaseCandidateSelection, GenerationOrchestrator
from genai_lab.app.generation_replay import save_generation_replay_bundle
from genai_lab.ui.character_tag_review import analyze_character_tags
from genai_lab.core.hair_detail_analysis import hair_analysis_log_detail
from genai_lab.core.reference_features import automatic_feature_selection, tag_scope
from genai_lab.core.reference_prompt_budget import load_reference_tokenizers
from genai_lab.core.reference_tag_policy import excluded_garment_tag
from genai_lab.core.clothing import (
    CatVTONLocalSettings, CharacterAgnosticApprovedInput, ClothingCategory, ClothingReferenceInput,
    prepare_catvton_clothing_condition_image,
)
from genai_lab.core.clothing_reference import (
    ClothingCombinedMaskCandidate, ClothingDetectionSettings, ClothingDesignAnalysisResult,
    ClothingExtractionCandidate, ClothingMaskExtractionResult, ClothingMaskExtractionSettings,
    ClothingMaskReviewCandidate, ClothingPixelExtractionSettings, ClothingRegionCandidate,
    ClothingRegionDetectionResult, ClothingSourceInput, NormalizedClothingSource, create_manual_clothing_region,
    detect_clothing_regions, load_and_normalize_clothing_source, extract_clothing_mask_candidates,
    measure_clothing_region,
)
from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, analyze_clothing_design
from genai_lab.core.request import CharacterFramingType, CharacterGenerationRequest, load_reference_image_as_rgb
from genai_lab.core.reference import ReferenceImageEnhancementCandidate, prepare_reference_image_for_review
from genai_lab.core.pose_reference import PoseReferenceApprovedInput, PoseReferenceReviewCandidate
from genai_lab.core.pose_estimation import (
    PoseEstimationApprovedInput, PoseEstimationReviewCandidate, PoseReferenceEstimationSettings,
    execute_pose_reference_estimation, prepare_pose_control_input,
)
from genai_lab.core.pose_fallback import SavedApprovedPose
from genai_lab.core.garment_landmarks import extract_garment_mask_landmarks
from genai_lab.core.character_target_landmarks import extract_character_target_landmarks
from genai_lab.core.garment_component_matching import GarmentComponentMatchResult, propose_garment_component_matches
from genai_lab.core.garment_warp_review import GarmentWarpReviewCandidate, create_garment_tps_warp_review
from genai_lab.core.garment_lineart import GarmentLineartReviewCandidate
from genai_lab.core.result import CharacterGenerationCandidate
from genai_lab.infra.run_log import GenerationRunLog, find_recovery_action


APP_ROOT = Path(__file__).resolve().parents[2]      # 앱 폴더(gui_main.py가 있는 곳)

FRAMING_OPTIONS = (
    (CharacterFramingType.FULL_BODY, "전신 (머리부터 발끝까지)"),
    (CharacterFramingType.UPPER_BODY, "상반신 (허리 위)"),
    (CharacterFramingType.FACE, "얼굴 중심 (어깨 위)"),
)
# 결과 확인 전에는 자세 ControlNet과 참조 의상 IP-Adapter를 연결하지 않고
# 기존 의상 제거/신체 복원만 단독 검증한다.
CLOTHING_REFERENCE_GENERATION_MODE = True


def create_pil_image_pixmap(image) -> QPixmap:
    """PIL 이미지를 파일 저장 없이 Qt 화면 이미지로 변환한다."""
    rgb_image = image.convert("RGB")
    try:
        image_bytes = rgb_image.tobytes("raw", "RGB")
        qt_image = QImage(
            image_bytes,
            rgb_image.width,
            rgb_image.height,
            rgb_image.width * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(qt_image)
    finally:
        rgb_image.close()


class ClothingRegionDetectionWorker(QObject):
    """의상 원본 정규화와 Grounding DINO 위치 탐지를 GUI 밖에서 실행한다."""

    status_changed = Signal(str)
    completed = Signal(object, object, str)
    failed = Signal(str, str)

    def __init__(
        self,
        image_path: Path,
        settings: ClothingDetectionSettings,
    ) -> None:
        super().__init__()
        self.image_path = image_path
        self.settings = settings

    @Slot()
    def run(self) -> None:
        normalized_source = None
        try:
            self.status_changed.emit("의상 이미지 정규화 중 (1/2)")
            normalized_source = load_and_normalize_clothing_source(
                ClothingSourceInput(image_path=self.image_path)
            )
            self.status_changed.emit("의상 영역 자동 탐지 중 (2/2)")
            try:
                detection_result = detect_clothing_regions(
                    normalized_source,
                    self.settings,
                )
                self.completed.emit(normalized_source, detection_result, "")
            except Exception as detection_error:
                self.completed.emit(
                    normalized_source,
                    None,
                    (
                        f"자동 탐지 실패: {detection_error}\n"
                        "수동 영역 선택으로 전환합니다.\n\n"
                        f"{traceback.format_exc()}"
                    ),
                )
        except Exception as error:
            if normalized_source is not None:
                normalized_source.image.close()

            self.failed.emit(str(error), traceback.format_exc())


class ClothingRegionCanvas(QLabel):
    """의상 이미지 위에서 사각형 최대 8개와 새 드래그 영역을 표시한다."""

    def __init__(self, source_image, parent=None) -> None:
        super().__init__(parent)
        self.source_size = source_image.size
        preview_pixmap = create_pil_image_pixmap(source_image).scaled(
            680,
            600,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(preview_pixmap)
        self.setFixedSize(preview_pixmap.size())
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.selection_origin = QPoint()
        self.is_selecting = False
        self.region_display_rects: list[QRect] = []
        self.pending_display_rect: QRect | None = None
        self.active_region_index = -1

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return

        self.selection_origin = event.position().toPoint()
        self.is_selecting = True
        self.pending_display_rect = QRect(
            self.selection_origin,
            self.selection_origin,
        )
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if not self.is_selecting:
            return

        self.pending_display_rect = QRect(
            self.selection_origin,
            event.position().toPoint(),
        ).normalized().intersected(self.rect())
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return

        self.mouseMoveEvent(event)
        self.is_selecting = False
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        try:
            for region_index, region_rect in enumerate(self.region_display_rects):
                is_active = region_index == self.active_region_index
                pen = QPen(
                    QColor("#00e5ff" if is_active else "#00c853"),
                    3 if is_active else 2,
                )
                painter.setPen(pen)
                painter.drawRect(region_rect)
                painter.drawText(
                    region_rect.topLeft() + QPoint(4, 16),
                    str(region_index + 1),
                )

            if self.pending_display_rect is not None:
                pending_pen = QPen(QColor("#ffca28"), 2)
                pending_pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pending_pen)
                painter.drawRect(self.pending_display_rect)
        finally:
            painter.end()

    def set_region_boxes(
        self,
        boxes_xyxy: tuple[tuple[int, int, int, int], ...],
    ) -> None:
        """원본 이미지 좌표 목록을 화면 미리보기 좌표로 표시한다."""
        self.region_display_rects = [
            self.image_box_to_display_rect(box_xyxy) for box_xyxy in boxes_xyxy
        ]
        self.active_region_index = 0 if self.region_display_rects else -1
        self.pending_display_rect = None
        self.update()

    def image_box_to_display_rect(
        self,
        box_xyxy: tuple[int, int, int, int],
    ) -> QRect:
        source_width, source_height = self.source_size
        x1, y1, x2, y2 = box_xyxy
        return QRect(
            floor(x1 * self.width() / source_width),
            floor(y1 * self.height() / source_height),
            max(1, ceil((x2 - x1) * self.width() / source_width)),
            max(1, ceil((y2 - y1) * self.height() / source_height)),
        ).intersected(self.rect())

    def display_rect_to_image_box(
        self,
        display_rect: QRect | None,
    ) -> tuple[int, int, int, int] | None:
        """화면 사각형을 원본 이미지 픽셀 좌표로 변환한다."""
        if display_rect is None or display_rect.width() < 2 or display_rect.height() < 2:
            return None

        source_width, source_height = self.source_size
        x1 = floor(display_rect.left() * source_width / self.width())
        y1 = floor(display_rect.top() * source_height / self.height())
        x2 = ceil((display_rect.right() + 1) * source_width / self.width())
        y2 = ceil((display_rect.bottom() + 1) * source_height / self.height())
        return (
            max(0, x1),
            max(0, y1),
            min(source_width, x2),
            min(source_height, y2),
        )

    def pending_image_box(self) -> tuple[int, int, int, int] | None:
        return self.display_rect_to_image_box(self.pending_display_rect)

    def region_image_boxes(self) -> tuple[tuple[int, int, int, int], ...]:
        return tuple(
            image_box
            for image_box in (
                self.display_rect_to_image_box(region_rect)
                for region_rect in self.region_display_rects
            )
            if image_box is not None
        )

    def add_pending_region(self) -> bool:
        if self.pending_display_rect is None:
            return False

        self.region_display_rects.append(QRect(self.pending_display_rect))
        self.active_region_index = len(self.region_display_rects) - 1
        self.pending_display_rect = None
        self.update()
        return True

    def replace_active_region(self) -> bool:
        if (
            self.pending_display_rect is None
            or not 0 <= self.active_region_index < len(self.region_display_rects)
        ):
            return False

        self.region_display_rects[self.active_region_index] = QRect(
            self.pending_display_rect
        )
        self.pending_display_rect = None
        self.update()
        return True

    def delete_active_region(self) -> bool:
        if not 0 <= self.active_region_index < len(self.region_display_rects):
            return False

        del self.region_display_rects[self.active_region_index]
        self.active_region_index = min(
            self.active_region_index,
            len(self.region_display_rects) - 1,
        )
        self.update()
        return True

    def set_active_region(self, region_index: int) -> None:
        self.active_region_index = (
            region_index if 0 <= region_index < len(self.region_display_rects) else -1
        )
        self.update()


class ClothingRegionReviewDialog(QDialog):
    """자동 영역과 사용자가 추가한 영역 최대 8개를 확인한다."""

    MAXIMUM_REGION_COUNT = 8

    def __init__(
        self,
        normalized_source: NormalizedClothingSource,
        detection_result: ClothingRegionDetectionResult | None,
        detection_warning: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("복수 의상 영역 확인")
        self.resize(760, 850)
        self.selected_candidates: tuple[ClothingRegionCandidate, ...] = ()
        self.normalized_source = normalized_source
        self.automatic_candidate = (
            detection_result.selected_candidate
            if detection_result is not None
            else None
        )

        layout = QVBoxLayout(self)
        guide_label = QLabel(
            "초록색·하늘색 사각형은 SAM2 위치 안내입니다. "
            "추가할 부위를 드래그한 뒤 '새 영역 추가'를 누르세요. "
            "기존 영역의 위치나 크기를 바꾸려면 목록에서 고르고 새로 드래그한 뒤 "
            "'선택 영역 교체'를 누르세요. 최대 8개입니다."
        )
        guide_label.setWordWrap(True)
        layout.addWidget(guide_label)

        self.canvas = ClothingRegionCanvas(normalized_source.image, self)
        initial_boxes = (
            (self.automatic_candidate.box_xyxy,)
            if self.automatic_candidate is not None
            else ()
        )
        self.canvas.set_region_boxes(initial_boxes)
        layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)

        self.region_combo = QComboBox()
        self.region_combo.currentIndexChanged.connect(
            self.canvas.set_active_region
        )
        layout.addWidget(self.region_combo)
        self.refresh_region_list()

        if self.automatic_candidate is not None and detection_result is not None:
            measurement = measure_clothing_region(
                self.automatic_candidate,
                normalized_source.image.size,
            )
            info_text = (
                f"자동 후보={len(detection_result.candidates)}개, "
                f"초기 채택=1개, 신뢰도={measurement.confidence_percent:.1f}%, "
                f"점유율={measurement.area_ratio_percent:.1f}%, "
                f"처리 시간={detection_result.elapsed_seconds:.2f}초"
            )
        else:
            info_text = "자동 후보=0개. 영역을 1개 이상 직접 추가해야 합니다."

        if detection_warning:
            info_text += "\n" + detection_warning.split("\n\n", 1)[0]

        info_label = QLabel(info_text)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        edit_button_layout = QHBoxLayout()
        add_button = QPushButton("새 영역 추가")
        replace_button = QPushButton("선택 영역 교체")
        delete_button = QPushButton("선택 영역 삭제")
        add_button.clicked.connect(self.add_drawn_region)
        replace_button.clicked.connect(self.replace_selected_region)
        delete_button.clicked.connect(self.delete_selected_region)
        edit_button_layout.addWidget(add_button)
        edit_button_layout.addWidget(replace_button)
        edit_button_layout.addWidget(delete_button)
        layout.addLayout(edit_button_layout)

        decision_button_layout = QHBoxLayout()
        approve_button = QPushButton("전체 영역 승인")
        cancel_button = QPushButton("의상 선택 취소")
        approve_button.clicked.connect(self.accept_selected_regions)
        cancel_button.clicked.connect(self.reject)
        decision_button_layout.addWidget(approve_button)
        decision_button_layout.addWidget(cancel_button)
        layout.addLayout(decision_button_layout)

    def refresh_region_list(self) -> None:
        active_index = self.canvas.active_region_index
        self.region_combo.blockSignals(True)
        self.region_combo.clear()
        for region_number, box_xyxy in enumerate(
            self.canvas.region_image_boxes(),
            start=1,
        ):
            x1, y1, x2, y2 = box_xyxy
            self.region_combo.addItem(
                f"영역 {region_number}/{len(self.canvas.region_display_rects)} - "
                f"{x2 - x1}x{y2 - y1}px, 좌표={box_xyxy}"
            )

        if self.region_combo.count() > 0:
            self.region_combo.setCurrentIndex(
                min(max(active_index, 0), self.region_combo.count() - 1)
            )

        self.region_combo.blockSignals(False)
        self.canvas.set_active_region(self.region_combo.currentIndex())

    def validate_pending_region(self) -> bool:
        if self.canvas.pending_image_box() is not None:
            return True

        QMessageBox.warning(
            self,
            "새 영역 필요",
            "이미지 위에서 가로와 세로가 각각 2픽셀 이상인 영역을 드래그하세요.",
        )
        return False

    @Slot()
    def add_drawn_region(self) -> None:
        if len(self.canvas.region_display_rects) >= self.MAXIMUM_REGION_COUNT:
            QMessageBox.warning(
                self,
                "영역 수 초과",
                f"의상 영역은 최대 {self.MAXIMUM_REGION_COUNT}개까지 추가할 수 있습니다.",
            )
            return

        if not self.validate_pending_region():
            return

        self.canvas.add_pending_region()
        self.refresh_region_list()

    @Slot()
    def replace_selected_region(self) -> None:
        if self.region_combo.currentIndex() < 0:
            QMessageBox.warning(self, "선택 영역 없음", "교체할 영역이 없습니다.")
            return
        if not self.validate_pending_region():
            return

        self.canvas.set_active_region(self.region_combo.currentIndex())
        self.canvas.replace_active_region()
        self.refresh_region_list()

    @Slot()
    def delete_selected_region(self) -> None:
        self.canvas.set_active_region(self.region_combo.currentIndex())
        if not self.canvas.delete_active_region():
            QMessageBox.warning(self, "선택 영역 없음", "삭제할 영역이 없습니다.")
            return

        self.refresh_region_list()

    @Slot()
    def accept_selected_regions(self) -> None:
        selected_boxes = self.canvas.region_image_boxes()
        if not 1 <= len(selected_boxes) <= self.MAXIMUM_REGION_COUNT:
            QMessageBox.warning(
                self,
                "의상 영역 필요",
                f"의상 영역을 1개~{self.MAXIMUM_REGION_COUNT}개 지정하세요.",
            )
            return

        selected_candidates: list[ClothingRegionCandidate] = []
        try:
            for region_index, selected_box in enumerate(selected_boxes):
                if (
                    region_index == 0
                    and self.automatic_candidate is not None
                    and selected_box == self.automatic_candidate.box_xyxy
                ):
                    selected_candidates.append(self.automatic_candidate)
                else:
                    selected_candidates.append(
                        create_manual_clothing_region(
                            self.normalized_source.image.size,
                            selected_box,
                        )
                    )
        except ValueError as error:
            QMessageBox.warning(self, "의상 영역 오류", str(error))
            return

        self.selected_candidates = tuple(selected_candidates)
        self.accept()


class ClothingMaskExtractionWorker(QObject):
    """SAM2 의상 마스크 후보 생성을 GUI 밖에서 실행한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        normalized_source: NormalizedClothingSource,
        approved_regions: tuple[ClothingRegionCandidate, ...],
        settings: ClothingMaskExtractionSettings,
    ) -> None:
        super().__init__()
        self.normalized_source = normalized_source
        self.approved_regions = approved_regions
        self.settings = settings

    @Slot()
    def run(self) -> None:
        try:
            self.status_changed.emit("SAM2 의상 마스크 후보 생성 중...")
            configure_system_certificates()
            extraction_result = extract_clothing_mask_candidates(
                normalized_source=self.normalized_source,
                approved_regions=self.approved_regions,
                settings=self.settings,
            )
            self.completed.emit(extraction_result)
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())


class ClothingDesignAnalysisWorker(QObject):
    """WD14 의상 태그 분석을 GUI 밖에서 최대 1개 실행한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        extraction_candidate: ClothingExtractionCandidate,
        settings: ClothingDesignAnalysisSettings,
    ) -> None:
        super().__init__()
        self.extraction_candidate = extraction_candidate
        self.settings = settings

    @Slot()
    def run(self) -> None:
        try:
            self.status_changed.emit(
                "WD14 의상 전체·확대 영역 분석 중... 같은 모델 세션을 재사용합니다."
            )
            configure_system_certificates()
            analysis_result = analyze_clothing_design(
                self.extraction_candidate,
                self.settings,
            )
            self.completed.emit(analysis_result)
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())


class CharacterBodyComparisonWorker(QObject):
    """SCHP·DensePose·DWPose 신체 비교를 GUI 밖에서 최대 1개 실행한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        character_image: Image.Image,
        clothing_type: str,
        settings: CharacterBodyComparisonSettings,
        clothing_reference_input: ClothingReferenceInput,
        preflight_settings: CatVTONPreflightSettings,
        approved_target_masks: ApprovedTargetMasks | None = None,
    ) -> None:
        super().__init__()
        self.character_image = character_image.copy()
        self.clothing_type = clothing_type
        self.settings = settings
        self.clothing_reference_input = clothing_reference_input
        self.preflight_settings = preflight_settings
        self.approved_target_masks = (
            approved_target_masks.copy() if approved_target_masks is not None else None
        )

    @Slot()
    def run(self) -> None:
        comparison_candidate = None
        clothing_condition = None
        input_snapshot = None
        preflight_candidate = None
        try:
            self.status_changed.emit(
                "SCHP·DensePose 신체 영역과 DWPose 관절 18개 분석 중..."
            )
            comparison_candidate = execute_character_body_comparison(
                self.character_image,
                self.clothing_type,
                self.settings,
                approved_target_masks=self.approved_target_masks,
            )
            self.status_changed.emit(
                "CatVTON 실제 모델 입력 Preflight 변환 중..."
            )
            clothing_condition = prepare_catvton_clothing_condition_image(
                self.clothing_reference_input
            )
            input_snapshot = create_catvton_input_snapshot(
                person_image=comparison_candidate.source_image,
                approved_change_mask=(
                    comparison_candidate.mask_refinement.safe_change_mask
                ),
                clothing_condition_image=clothing_condition.image,
                identity_protection_mask=(
                    comparison_candidate.mask_refinement.identity_protection_mask
                ),
                expanded_foreground_mask=(
                    comparison_candidate.mask_refinement.expanded_foreground_mask
                ),
            )
            preflight_candidate = execute_catvton_preflight(
                person_image=comparison_candidate.source_image,
                approved_change_mask=(
                    comparison_candidate.mask_refinement.safe_change_mask
                ),
                clothing_condition_image=clothing_condition.image,
                identity_protection_mask=(
                    comparison_candidate.mask_refinement.identity_protection_mask
                ),
                expanded_foreground_mask=(
                    comparison_candidate.mask_refinement.expanded_foreground_mask
                ),
                settings=self.preflight_settings,
            )
            self.completed.emit(
                (comparison_candidate, input_snapshot, preflight_candidate)
            )
            comparison_candidate = None
            input_snapshot = None
            preflight_candidate = None
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())
        finally:
            if comparison_candidate is not None:
                comparison_candidate.close()
            if preflight_candidate is not None:
                preflight_candidate.close()
            if input_snapshot is not None:
                input_snapshot.close()
            if clothing_condition is not None:
                clothing_condition.image.close()
            if self.clothing_reference_input.approved_image is not None:
                self.clothing_reference_input.approved_image.close()

            self.character_image.close()
            if self.approved_target_masks is not None:
                self.approved_target_masks.close()


class PoseReferenceEstimationWorker(QObject):
    """승인 자세 이미지의 DWPose 관절 추출을 GUI 밖에서 1회 실행한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        approved_pose_reference: PoseReferenceApprovedInput,
        settings: PoseReferenceEstimationSettings,
    ) -> None:
        super().__init__()
        self.approved_pose_reference = PoseReferenceApprovedInput(
            source_path=approved_pose_reference.source_path,
            image=approved_pose_reference.image.copy(),
            image_format=approved_pose_reference.image_format,
            width=approved_pose_reference.width,
            height=approved_pose_reference.height,
            pixel_count=approved_pose_reference.pixel_count,
            aspect_ratio=approved_pose_reference.aspect_ratio,
            file_size_bytes=approved_pose_reference.file_size_bytes,
        )
        self.settings = settings

    @Slot()
    def run(self) -> None:
        try:
            self.status_changed.emit(
                "승인 자세 이미지에서 DWPose 관절 18개 추출 중..."
            )
            configure_system_certificates()
            estimation_candidate = execute_pose_reference_estimation(
                self.approved_pose_reference,
                self.settings,
            )
            self.completed.emit(estimation_candidate)
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())
        finally:
            self.approved_pose_reference.close()


class OriginalBodyPoseEstimationWorker(QObject):
    """기준 캐릭터 자체의 DWPose를 기존 실행기로 추출한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        character_image: Image.Image,
        settings: PoseReferenceEstimationSettings,
    ) -> None:
        super().__init__()
        self.character_image = character_image.convert("RGB")
        self.settings = settings

    @Slot()
    def run(self) -> None:
        approved_source = PoseReferenceApprovedInput(
            source_path=Path("generated-character-memory.png"),
            image=self.character_image,
            image_format="MEMORY_RGB",
            width=self.character_image.width,
            height=self.character_image.height,
            pixel_count=self.character_image.width * self.character_image.height,
            aspect_ratio=self.character_image.width / self.character_image.height,
            file_size_bytes=0,
        )
        try:
            self.status_changed.emit(
                "기준 캐릭터 자체에서 신체 복원용 DWPose 추출 중..."
            )
            configure_system_certificates()
            self.completed.emit(
                execute_pose_reference_estimation(approved_source, self.settings)
            )
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())
        finally:
            approved_source.close()


class ClothingMaskReviewDialog(QDialog):
    """의상 영역별 SAM2 후보를 공개하고 각 영역에서 1개씩 선택한다."""

    def __init__(
        self,
        normalized_source: NormalizedClothingSource,
        extraction_result: ClothingMaskExtractionResult,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("SAM2 의상 마스크 후보 확인")
        self.resize(1050, 760)
        self.normalized_source = normalized_source
        self.extraction_result = extraction_result
        self.selected_candidates: tuple[ClothingMaskReviewCandidate, ...] = ()
        self.selected_candidates_by_region: dict[
            int,
            ClothingMaskReviewCandidate,
        ] = {}
        self.retry_region_selection = False

        layout = QVBoxLayout(self)
        guide_label = QLabel(
            "각 의상 영역에서 SAM2 후보 1개를 선택하세요. "
            "이 화면은 마스크만 만들며 원본 RGB 픽셀은 아직 추출하지 않습니다."
        )
        guide_label.setWordWrap(True)
        layout.addWidget(guide_label)

        self.region_combo = QComboBox()
        for region_group in extraction_result.region_groups:
            self.region_combo.addItem(
                f"영역 {region_group.region_number}/"
                f"{len(extraction_result.region_groups)} - "
                f"좌표={region_group.approved_region.box_xyxy}",
                region_group.region_number,
            )

        self.region_combo.currentIndexChanged.connect(self.change_region)
        layout.addWidget(self.region_combo)

        self.candidate_combo = QComboBox()
        self.candidate_combo.currentIndexChanged.connect(
            self.show_selected_candidate
        )
        layout.addWidget(self.candidate_combo)

        preview_layout = QHBoxLayout()
        self.source_preview = self.create_preview_label("정규화 원본")
        self.mask_preview = self.create_preview_label("흑백 마스크")
        self.overlay_preview = self.create_preview_label("원본 위 50% 겹쳐보기")
        preview_layout.addWidget(self.source_preview)
        preview_layout.addWidget(self.mask_preview)
        preview_layout.addWidget(self.overlay_preview)
        layout.addLayout(preview_layout)

        self.measurement_label = QLabel()
        self.measurement_label.setWordWrap(True)
        layout.addWidget(self.measurement_label)

        self.selection_progress_label = QLabel()
        layout.addWidget(self.selection_progress_label)

        button_layout = QHBoxLayout()
        select_button = QPushButton("현재 영역 마스크 선택")
        complete_button = QPushButton("선택 완료하고 마스크 합치기")
        retry_button = QPushButton("의상 위치 다시 선택")
        cancel_button = QPushButton("의상 사용 취소")
        select_button.clicked.connect(self.select_current_candidate)
        complete_button.clicked.connect(self.accept_selected_candidates)
        retry_button.clicked.connect(self.request_region_reselection)
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(select_button)
        button_layout.addWidget(complete_button)
        button_layout.addWidget(retry_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self.change_region(0)
        self.update_selection_progress()

    @staticmethod
    def create_preview_label(title: str) -> QLabel:
        preview_label = QLabel(title)
        preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_label.setMinimumSize(300, 520)
        preview_label.setStyleSheet(
            "border: 1px solid #777; background-color: #202020; color: #dddddd;"
        )
        return preview_label

    @Slot(int)
    def show_selected_candidate(self, candidate_index: int) -> None:
        """선택한 후보의 세 중간 이미지와 측정 수치를 표시한다."""
        region_index = self.region_combo.currentIndex()
        if not 0 <= region_index < len(self.extraction_result.region_groups):
            return

        region_group = self.extraction_result.region_groups[region_index]
        if not 0 <= candidate_index < len(region_group.candidates):
            return

        candidate = region_group.candidates[candidate_index]
        overlay_image = create_clothing_mask_overlay_image(
            self.normalized_source.image,
            candidate.mask_image,
        )
        try:
            self.set_preview_image(
                self.source_preview,
                self.normalized_source.image,
            )
            self.set_preview_image(
                self.mask_preview,
                candidate.mask_image,
            )
            self.set_preview_image(
                self.overlay_preview,
                overlay_image,
            )
        finally:
            overlay_image.close()

        self.measurement_label.setText(
            f"모델={self.extraction_result.model_id}, "
            f"구성={self.extraction_result.source_model_type}→"
            f"{self.extraction_result.runtime_model_type}, "
            f"영역={region_group.region_number}/"
            f"{len(self.extraction_result.region_groups)}, "
            f"후보={candidate.candidate_number}/"
            f"{len(region_group.candidates)}, "
            f"모델 점수={candidate.model_score * 100.0:.1f}%, "
            f"선택 픽셀={candidate.selected_pixel_count:,}개, "
            f"사각형 내부 점유율="
            f"{candidate.region_coverage_percent:.1f}%, "
            f"분리 영역={candidate.connected_region_count}개, "
            f"경계 접촉 픽셀="
            f"{candidate.boundary_touch_pixel_count:,}개, "
            f"처리 시간={self.extraction_result.elapsed_seconds:.2f}초"
        )

    @staticmethod
    def set_preview_image(preview_label: QLabel, image) -> None:
        preview_pixmap = create_pil_image_pixmap(image).scaled(
            300,
            520,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        preview_label.setPixmap(preview_pixmap)

    @Slot(int)
    def change_region(self, region_index: int) -> None:
        """영역을 바꾸면 그 영역에서 생성된 후보 최대 3개를 표시한다."""
        if not 0 <= region_index < len(self.extraction_result.region_groups):
            return

        region_group = self.extraction_result.region_groups[region_index]
        selected_candidate = self.selected_candidates_by_region.get(
            region_group.region_number
        )
        self.candidate_combo.blockSignals(True)
        self.candidate_combo.clear()
        selected_index = 0
        for candidate_index, candidate in enumerate(region_group.candidates):
            self.candidate_combo.addItem(
                f"후보 {candidate.candidate_number}/"
                f"{len(region_group.candidates)} - "
                f"모델 점수 {candidate.model_score * 100.0:.1f}%",
                candidate.candidate_number,
            )
            if candidate is selected_candidate:
                selected_index = candidate_index

        self.candidate_combo.setCurrentIndex(selected_index)
        self.candidate_combo.blockSignals(False)
        self.show_selected_candidate(selected_index)

    @Slot()
    def select_current_candidate(self) -> None:
        region_index = self.region_combo.currentIndex()
        candidate_index = self.candidate_combo.currentIndex()
        if not 0 <= region_index < len(self.extraction_result.region_groups):
            return

        region_group = self.extraction_result.region_groups[region_index]
        if not 0 <= candidate_index < len(region_group.candidates):
            QMessageBox.warning(
                self,
                "마스크 후보 없음",
                "선택할 수 있는 SAM2 마스크 후보가 없습니다.",
            )
            return

        self.selected_candidates_by_region[region_group.region_number] = (
            region_group.candidates[candidate_index]
        )
        self.update_selection_progress()
        for next_index, next_group in enumerate(
            self.extraction_result.region_groups
        ):
            if next_group.region_number not in self.selected_candidates_by_region:
                self.region_combo.setCurrentIndex(next_index)
                return

    def update_selection_progress(self) -> None:
        self.selection_progress_label.setText(
            f"선택 완료={len(self.selected_candidates_by_region)}/"
            f"{len(self.extraction_result.region_groups)}개 영역"
        )

    @Slot()
    def accept_selected_candidates(self) -> None:
        missing_region_numbers = [
            region_group.region_number
            for region_group in self.extraction_result.region_groups
            if region_group.region_number not in self.selected_candidates_by_region
        ]
        if missing_region_numbers:
            QMessageBox.warning(
                self,
                "마스크 선택 미완료",
                "다음 영역의 마스크를 선택하세요: "
                + ", ".join(str(number) for number in missing_region_numbers),
            )
            return

        self.selected_candidates = tuple(
            self.selected_candidates_by_region[region_group.region_number]
            for region_group in self.extraction_result.region_groups
        )
        self.accept()


    @Slot()
    def request_region_reselection(self) -> None:
        """현재 후보를 버리고 의상 위치 선택 단계로 돌아가도록 표시한다."""
        self.retry_region_selection = True
        self.reject()


class ClothingCombinedMaskReviewDialog(QDialog):
    """영역별 선택 마스크를 합친 최종 마스크의 사용자 승인을 받는다."""

    def __init__(
        self,
        normalized_source: NormalizedClothingSource,
        combined_mask: ClothingCombinedMaskCandidate,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("합친 의상 마스크 최종 확인")
        self.resize(1050, 760)
        self.approved = False
        self.retry_region_selection = False

        layout = QVBoxLayout(self)
        guide_label = QLabel(
            "영역별 선택 마스크를 합친 결과입니다. "
            "상의·하의·신발 등 필요한 부위가 모두 포함됐는지 확인하세요."
        )
        guide_label.setWordWrap(True)
        layout.addWidget(guide_label)

        preview_layout = QHBoxLayout()
        source_preview = ClothingMaskReviewDialog.create_preview_label("정규화 원본")
        mask_preview = ClothingMaskReviewDialog.create_preview_label("합친 흑백 마스크")
        overlay_preview = ClothingMaskReviewDialog.create_preview_label(
            "원본 위 50% 겹쳐보기"
        )
        overlay_image = create_clothing_mask_overlay_image(
            normalized_source.image,
            combined_mask.mask_image,
        )
        try:
            ClothingMaskReviewDialog.set_preview_image(
                source_preview,
                normalized_source.image,
            )
            ClothingMaskReviewDialog.set_preview_image(
                mask_preview,
                combined_mask.mask_image,
            )
            ClothingMaskReviewDialog.set_preview_image(
                overlay_preview,
                overlay_image,
            )
        finally:
            overlay_image.close()

        preview_layout.addWidget(source_preview)
        preview_layout.addWidget(mask_preview)
        preview_layout.addWidget(overlay_preview)
        layout.addLayout(preview_layout)

        measurement_label = QLabel(
            f"합친 영역={combined_mask.source_region_count}개, "
            f"선택 픽셀={combined_mask.selected_pixel_count:,}개, "
            f"분리 영역={combined_mask.connected_region_count}개, "
            f"경계 접촉 픽셀={combined_mask.boundary_touch_pixel_count:,}개"
        )
        measurement_label.setWordWrap(True)
        layout.addWidget(measurement_label)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("합친 마스크 승인")
        retry_button = QPushButton("의상 영역 다시 선택")
        cancel_button = QPushButton("의상 사용 취소")
        approve_button.clicked.connect(self.approve_combined_mask)
        retry_button.clicked.connect(self.request_region_reselection)
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(retry_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_combined_mask(self) -> None:
        self.approved = True
        self.accept()

    @Slot()
    def request_region_reselection(self) -> None:
        self.retry_region_selection = True
        self.reject()


class ClothingPixelExtractionReviewDialog(QDialog):
    """원본 RGB 추출본과 자동 공백 처리 수치를 공개하고 승인을 받는다."""

    def __init__(
        self,
        normalized_source: NormalizedClothingSource,
        approved_mask: ClothingCombinedMaskCandidate,
        extraction_candidate: ClothingExtractionCandidate,
        extraction_settings: ClothingPixelExtractionSettings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("원본 의상 픽셀 추출 확인")
        self.resize(1320, 780)
        self.approved = False
        self.retry_mask_selection = False

        layout = QVBoxLayout(self)
        guide_label = QLabel(
            "AI가 의상을 다시 그린 결과가 아닙니다. 승인한 마스크를 알파로 사용해 "
            "원본 RGB 픽셀을 그대로 꺼낸 결과입니다. 자동으로 메운 공백과 "
            "빠진 의상 부위가 없는지 확인하세요."
        )
        guide_label.setWordWrap(True)
        layout.addWidget(guide_label)

        preview_layout = QHBoxLayout()
        source_preview = ClothingMaskReviewDialog.create_preview_label(
            "정규화 원본"
        )
        approved_mask_preview = ClothingMaskReviewDialog.create_preview_label(
            "사용자 승인 마스크"
        )
        repaired_mask_preview = ClothingMaskReviewDialog.create_preview_label(
            "공백 검사 후 알파 마스크"
        )
        extracted_preview = ClothingMaskReviewDialog.create_preview_label(
            "투명 의상 흰 배경 확인"
        )
        white_preview = create_white_background_clothing_preview(
            extraction_candidate
        )
        try:
            ClothingMaskReviewDialog.set_preview_image(
                source_preview,
                normalized_source.image,
            )
            ClothingMaskReviewDialog.set_preview_image(
                approved_mask_preview,
                approved_mask.mask_image,
            )
            ClothingMaskReviewDialog.set_preview_image(
                repaired_mask_preview,
                extraction_candidate.clothing_mask,
            )
            ClothingMaskReviewDialog.set_preview_image(
                extracted_preview,
                white_preview,
            )
        finally:
            white_preview.close()

        preview_layout.addWidget(source_preview)
        preview_layout.addWidget(approved_mask_preview)
        preview_layout.addWidget(repaired_mask_preview)
        preview_layout.addWidget(extracted_preview)
        layout.addLayout(preview_layout)

        x1, y1, x2, y2 = extraction_candidate.preview_crop_box
        measurement_label = QLabel(
            f"추출 알파 픽셀={extraction_candidate.selected_alpha_pixel_count:,}개, "
            f"반투명 경계 픽셀={extraction_candidate.soft_edge_pixel_count:,}개, "
            f"내부 공백={extraction_candidate.enclosed_hole_count}개, "
            f"복원 공백={extraction_candidate.filled_hole_count}개/"
            f"{extraction_candidate.filled_hole_pixel_count:,}픽셀, "
            f"보류 공백={extraction_candidate.skipped_hole_count}개, "
            f"원본 RGB 변경={extraction_candidate.changed_rgb_pixel_count}개, "
            f"원본 보존율="
            f"{extraction_candidate.original_pixel_preservation_percent:.3f}%, "
            f"미리보기 범위=({x1}, {y1})~({x2}, {y2}), "
            f"공백 최대={extraction_settings.maximum_hole_area_pixels:,}픽셀과 "
            f"전체의 {extraction_settings.maximum_hole_area_ratio * 100.0:.3f}% 중 "
            "작은 값, "
            f"RGB 거리≤{extraction_settings.maximum_rgb_distance:.1f}, "
            f"흰 의상 명도≥{extraction_settings.white_clothing_luminance:.1f}, "
            f"명도 차이≤"
            f"{extraction_settings.maximum_white_luminance_difference:.1f}"
        )
        measurement_label.setWordWrap(True)
        layout.addWidget(measurement_label)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("픽셀 추출 승인")
        retry_button = QPushButton("마스크 다시 선택")
        cancel_button = QPushButton("의상 사용 취소")
        approve_button.clicked.connect(self.approve_extraction)
        retry_button.clicked.connect(self.request_mask_reselection)
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(retry_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_extraction(self) -> None:
        self.approved = True
        self.accept()

    @Slot()
    def request_mask_reselection(self) -> None:
        self.retry_mask_selection = True
        self.reject()


class ClothingDesignAnalysisReviewDialog(QDialog):
    """WD14 일반 태그와 점수를 보여주고 사용자가 포함 여부를 정한다."""

    def __init__(
        self,
        extraction_candidate: ClothingExtractionCandidate,
        analysis_result: ClothingDesignAnalysisResult,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("적용할 의상 특징 확인")
        self.resize(900, 780)
        self.approved = False
        self.approved_tag_names: tuple[str, ...] = ()
        self.tag_checkboxes: list[tuple[str, QCheckBox]] = []

        layout = QVBoxLayout(self)
        guide_label = QLabel(
            "의상 종류·색·재질·장식에 해당하는 특징을 자동으로 골랐습니다. "
            "이미지와 요약을 확인하고 승인하세요. 바꾸려면 상세 수정을 열어주세요. "
            "착용자의 성별·얼굴·헤어·체형과 배경은 자동 반영하지 않습니다."
        )
        guide_label.setWordWrap(True)
        layout.addWidget(guide_label)

        preview_label = ClothingMaskReviewDialog.create_preview_label(
            "분석에 사용한 추출 의상"
        )
        white_preview = create_white_background_clothing_preview(
            extraction_candidate
        )
        try:
            ClothingMaskReviewDialog.set_preview_image(
                preview_label,
                white_preview,
            )
        finally:
            white_preview.close()

        layout.addWidget(preview_label)

        measurement_label = QLabel(
            f"모델={analysis_result.model_id}, "
            f"장치={analysis_result.execution_provider}, "
            f"입력={analysis_result.input_width}x{analysis_result.input_height}"
            f"→{analysis_result.model_input_size}x"
            f"{analysis_result.model_input_size}, "
            f"전체 라벨={analysis_result.total_label_count:,}개, "
            f"일반 라벨={analysis_result.general_label_count:,}개, "
            f"제외 등급={analysis_result.excluded_rating_label_count}개, "
            f"제외 캐릭터={analysis_result.excluded_character_label_count:,}개, "
            f"기준={analysis_result.score_threshold * 100.0:.1f}%, "
            f"표시 후보={len(analysis_result.tag_candidates)}개, "
            f"처리 시간={analysis_result.elapsed_seconds:.2f}초"
        )
        measurement_label.setWordWrap(True)
        from genai_lab.core.garment_detail_analysis import detail_review_text
        self.garment_detail_report = getattr(analysis_result, 'garment_detail_report', None)
        self.optional_detail_tags = set((self.garment_detail_report or {}).get('optional_detail_tags', ()))
        self.approved_detail_tag_names = ()
        self.approved_garment_topology = None
        detail_label = QLabel(detail_review_text(self.garment_detail_report))
        detail_label.setWordWrap(True)
        if self.garment_detail_report:
            status = QLabel(f"전체·확대 {self.garment_detail_report['view_count']}개 영역 분석 완료. "
                            '구성품·장식·무늬·색 표본은 상세 수정에서 확인하세요. 겹침·부재는 판단 보류입니다.')
            status.setWordWrap(True)
            layout.addWidget(status)

        self.feature_route = automatic_feature_selection(analysis_result.tag_candidates, 'garment')
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        self.details_button = QPushButton('상세 수정')
        self.details_button.setCheckable(True)
        layout.addWidget(self.details_button)

        scroll_area = QScrollArea()
        self.details_panel = scroll_area
        scroll_area.setWidgetResizable(True)
        tag_container = QWidget()
        tag_layout = QVBoxLayout(tag_container)
        tag_layout.addWidget(measurement_label)
        tag_layout.addWidget(detail_label)
        if analysis_result.tag_candidates:
            for tag_candidate in analysis_result.tag_candidates:
                if (excluded_garment_tag(tag_candidate.tag_name)
                        or tag_scope(tag_candidate.tag_name) in ('character', 'scene', 'context')):
                    tag_layout.addWidget(QLabel(f'{tag_candidate.display_name} — 의상 조건에서 자동 제외 (인물/배경 정보)'))
                    continue

                checkbox = QCheckBox(
                    f"{tag_candidate.display_name} "
                    f"(모델 점수 {tag_candidate.score:.3f})"
                    + (" — 확대 세부 후보 / 토큰 여유 시 반영" if tag_candidate.tag_name in self.optional_detail_tags else "")
                )
                checkbox.setChecked(tag_candidate.tag_name in self.feature_route['selected'])
                tag_layout.addWidget(checkbox)
                self.tag_checkboxes.append(
                    (tag_candidate.tag_name, checkbox)
                )
        else:
            empty_label = QLabel(
                "35.0% 이상인 일반 태그가 0개입니다. "
                "태그 없이 승인하면 확인 불가 항목으로 기록됩니다."
            )
            empty_label.setWordWrap(True)
            tag_layout.addWidget(empty_label)

        scroll_area.setWidget(tag_container)
        layout.addWidget(scroll_area)
        scroll_area.setVisible(False)
        self.details_button.toggled.connect(scroll_area.setVisible)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("이 의상 특징 승인")
        self.approve_button = approve_button
        cancel_button = QPushButton("의상 사용 취소")
        approve_button.clicked.connect(self.approve_selected_tags)
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)
        for _, checkbox in self.tag_checkboxes:
            checkbox.toggled.connect(self.refresh_feature_summary)

        self.refresh_feature_summary()

    @Slot()
    def approve_selected_tags(self) -> None:
        if not self.approve_button.isEnabled():
            return

        self.approved_tag_names = tuple(
            tag_name
            for tag_name, checkbox in self.tag_checkboxes
            if checkbox.isChecked() and tag_name not in self.optional_detail_tags
        )
        self.approved_detail_tag_names = tuple(
            name for name, box in self.tag_checkboxes
            if box.isChecked() and name in self.optional_detail_tags)
        from genai_lab.core.garment_topology import resolve_garment_topology
        self.approved_garment_topology = resolve_garment_topology(
            self.approved_tag_names, self.approved_detail_tag_names)
        self.approved = True
        self.accept()

    def refresh_feature_summary(self, *_):
        selected = [name.replace('_', ' ') for name, box in self.tag_checkboxes if box.isChecked()]
        text = '적용할 의상 특징: ' + (', '.join(selected) or '없음 — 상세 수정에서 확인하세요')
        uncertain = [name for name in self.feature_route['unresolved'] if name.replace('_', ' ') not in selected]
        if uncertain:
            text += '\n자동 확정하지 않은 항목: ' + ', '.join(
                name.replace('_', ' ') for name in uncertain)
        if self.optional_detail_tags:
            text += '\n확대 세부 후보는 토큰 여유가 있을 때 반영합니다. 누락 항목은 다음 프롬프트 승인 화면에서 확인하세요.'

        from genai_lab.core.garment_topology import resolve_garment_topology
        topology = resolve_garment_topology(selected)
        topology_labels = {
            "two_piece": "상의·하의 분리",
            "one_piece": "연결된 원피스",
            "upper_only": "상의만 확인",
            "lower_only": "하의만 확인",
            "unresolved": "판별 보류",
        }
        text += (
            "\n의상 구조: "
            + topology_labels[topology["topology"]]
            + " — 생성 차단 없이 소프트 유도와 진단에만 사용"
        )
        self.summary_label.setText(text)
        self.approve_button.setEnabled(any(box.isChecked() and name not in self.optional_detail_tags
                                          for name, box in self.tag_checkboxes))


class CharacterBodyComparisonReviewDialog(QDialog):
    """신체 보호 영역과 마스크 보정 중간 결과를 스크롤로 보여준다."""

    def __init__(
        self,
        comparison_candidate: CharacterBodyComparisonCandidate,
        input_snapshot: CatVTONInputSnapshot,
        preflight_candidate: CatVTONPreflightCandidate,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("캐릭터 의상 변경 마스크 확인")
        available_geometry = self.screen().availableGeometry()
        self.resize(
            min(1400, max(700, available_geometry.width() - 80)),
            min(900, max(500, available_geometry.height() - 80)),
        )
        self.approved = False

        layout = QVBoxLayout(self)
        guide_label = QLabel(
            "isnet-anime 캐릭터 외곽, DensePose와 신체 보호 영역은 AI 추정 "
            "후보입니다. 마스크 보정 뒤 "
            "Clothing Region Erasure와 Inpainting Mask Neutralization으로 만든 "
            "Human-Agnostic Image를 확인하세요. 다음 Inpaint에 전달하는 것은 "
            "10번 Human-Agnostic과 8번 승인 변경 마스크입니다. "
            "13~21번은 CatVTON 호환 전처리 진단이며 현재 Inpaint 마스크를 대체하지 않습니다. "
            "승인 전에는 의상 생성을 실행하지 않습니다."
        )
        guide_label.setWordWrap(True)
        layout.addWidget(guide_label)

        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        content_layout = QVBoxLayout(scroll_content)

        mask_refinement = comparison_candidate.mask_refinement
        foreground_candidate = comparison_candidate.foreground_candidate
        agnostic_candidate = comparison_candidate.human_agnostic_candidate
        removal_verification = (
            comparison_candidate.clothing_removal_verification
        )
        self.guard_decision = create_human_agnostic_guard_decision(
            remaining_clothing_pixel_count=(
                removal_verification.remaining_clothing_pixel_count
            ),
            removal_percent=removal_verification.removal_percent,
            removal_status=removal_verification.status,
            protected_clothing_overlap_pixel_count=removal_verification.protected_overlap_pixel_count,
            input_change_mask_pixel_count=input_snapshot.change_mask_pixel_count,
            input_protected_overlap_pixel_count=(
                input_snapshot.protected_overlap_pixel_count
            ),
            input_outside_foreground_pixel_count=(
                input_snapshot.outside_foreground_pixel_count
            ),
            processed_mask_pixel_count=(
                preflight_candidate.processed_mask_pixel_count
            ),
            model_mask_pixel_count=preflight_candidate.model_mask_pixel_count,
            soft_overlap_pixel_count=(
                preflight_candidate.soft_overlap_pixel_count
            ),
            hard_overlap_pixel_count=(
                preflight_candidate.hard_overlap_pixel_count
            ),
            final_protected_overlap_pixel_count=(
                preflight_candidate.protected_overlap_pixel_count
            ),
            final_outside_foreground_pixel_count=(
                preflight_candidate.outside_foreground_pixel_count
            ),
        )

        input_group = QGroupBox("A. CatVTON 전처리 전 입력 5개")
        input_group_layout = QVBoxLayout(input_group)
        input_preview_grid = QGridLayout()
        input_preview_items = (
            ("입력 1. 기준 캐릭터 원본", input_snapshot.person_image),
            (
                "입력 2. 실제 변경 마스크 원천",
                input_snapshot.approved_change_mask,
            ),
            (
                "입력 3. 추출된 참조 의상",
                input_snapshot.clothing_condition_image,
            ),
            (
                "입력 4. 변경 금지 보호 영역",
                input_snapshot.identity_protection_mask,
            ),
            (
                "입력 5. 캐릭터 외곽 허용 범위",
                input_snapshot.expanded_foreground_mask,
            ),
        )
        for preview_index, (preview_title, preview_image) in enumerate(
            input_preview_items
        ):
            preview_label = ClothingMaskReviewDialog.create_preview_label(
                preview_title
            )
            preview_label.setMinimumSize(300, 320)
            ClothingMaskReviewDialog.set_preview_image(
                preview_label,
                preview_image,
            )
            input_preview_grid.addWidget(
                preview_label,
                preview_index // 4,
                preview_index % 4,
            )

        input_group_layout.addLayout(input_preview_grid)
        input_measurement_label = QLabel(
            f"캐릭터 좌표={input_snapshot.person_image.width}x"
            f"{input_snapshot.person_image.height}, "
            f"참조 의상 크기="
            f"{input_snapshot.clothing_condition_image.width}x"
            f"{input_snapshot.clothing_condition_image.height}, "
            f"변경 마스크={input_snapshot.change_mask_pixel_count:,}px, "
            f"보호 영역 침범="
            f"{input_snapshot.protected_overlap_pixel_count:,}px, "
            f"캐릭터 외곽 밖 침범="
            f"{input_snapshot.outside_foreground_pixel_count:,}px, "
            f"입력 판정={input_snapshot.reason_ko}"
        )
        input_measurement_label.setWordWrap(True)
        input_group_layout.addWidget(input_measurement_label)
        input_hash_label = QLabel(
            f"입력 SHA-256: 캐릭터={input_snapshot.person_sha256}, "
            f"변경 마스크={input_snapshot.change_mask_sha256}, "
            f"참조 의상={input_snapshot.clothing_sha256}"
        )
        input_hash_label.setWordWrap(True)
        input_group_layout.addWidget(input_hash_label)
        content_layout.addWidget(input_group)

        processing_group = QGroupBox("B. 실제 적용 마스크와 호환 전처리 진단 구분")
        processing_group_layout = QVBoxLayout(processing_group)
        preview_grid = QGridLayout()
        preview_items = (
            ("1. 캐릭터 원본", comparison_candidate.source_image),
            ("2. 캐릭터 전체 외곽", mask_refinement.character_foreground_mask),
            ("3. 캐릭터 외곽 확장", mask_refinement.expanded_foreground_mask),
            ("4. DensePose 신체 표면", comparison_candidate.densepose_preview_image),
            (f"5. 실제 교체 영역 원천: {comparison_candidate.mask_source}", mask_refinement.raw_mask),
            ("6. 구멍 닫기 후", mask_refinement.closed_mask),
            ("7. 의상 외곽 팽창 후", mask_refinement.expanded_mask),
            ("8. 캐릭터 외곽·보호 제한 후", mask_refinement.safe_change_mask),
            ("9. 신체 보호 영역", mask_refinement.identity_protection_mask),
            (
                "10. Human-Agnostic Image 승인 후보",
                agnostic_candidate.neutralized_image,
            ),
            (
                "10-A. 중립화 영역 투명 구멍 확인",
                agnostic_candidate.cutout_preview,
            ),
            (
                "11. 캐릭터 외곽 밖 SCHP 오탐",
                removal_verification.outside_foreground_mask,
            ),
            (
                "12. 캐릭터 외곽 안의 기존 의상 잔여",
                removal_verification.remaining_clothing_mask,
            ),
            ("13. 실제 처리 크기 Person 입력", preflight_candidate.processed_person_image),
            ("14. resize·이분화 후 승인 마스크", preflight_candidate.processed_binary_mask),
            (
                "15. blur 직후 원본 마스크",
                preflight_candidate.raw_blurred_mask_image,
            ),
            ("16. 1~127 약한 침범", preflight_candidate.soft_overlap_mask),
            ("17. 128~255 강한 침범", preflight_candidate.hard_overlap_mask),
            (
                "18. 금지 영역 제한 후 실제 model_mask",
                preflight_candidate.model_mask_image,
            ),
            ("19. padding 후 참조 의상 입력", preflight_candidate.processed_clothing_image),
            ("20. 최종 model_mask의 보호 영역 침범", preflight_candidate.protected_overlap_mask),
            ("21. 최종 model_mask의 캐릭터 외곽 밖 침범", preflight_candidate.outside_foreground_mask),
        )
        if removal_verification.protected_conflict_mask is not None:
            preview_items += (("22. 교체 의상·보호 충돌 (재선택 필요)",
                               removal_verification.protected_conflict_mask),)

        if comparison_candidate.automatic_change_mask is not None:
            preview_items += ((("23. 자동 의상 후보 (사용자 레이어와 합성)"
                               if comparison_candidate.mask_layers is not None
                               else "23. AutoMasker 진단 후보 (적용 안 함)"),
                               comparison_candidate.automatic_change_mask),)

        layers = comparison_candidate.mask_layers
        if layers is not None:
            preview_items += (
                ("레이어 결과: 빨강=제거, 파랑=보호, 초록=자동 보호 수정, 노랑=추가·고정 보호 충돌, 자홍=외곽 밖",
                 layers.images["overlay"]),
                ("사용자 추가 중 얼굴·머리/명시적 보호 때문에 제외", layers.images["manual_conflict"]),
                ("사용자 추가로 자동 보호를 수정한 위치", layers.images["manual_override"]),
                ("사용자 제외로 유지할 위치", layers.images["user_excluded"]),
                ("외곽 밖으로 판정되어 제외된 사용자 선택", layers.images["manual_outside"]),
            )

        automatic_repair = comparison_candidate.automatic_mask_repair
        if automatic_repair is not None:
            preview_items += (
                ("24. 자동 보정 전 SAM2 마스크", automatic_repair.original_mask),
                ("25. MORPH_CLOSE 자동 추가", automatic_repair.added_mask),
                ("26. 보호·외곽 제한으로 자동 제거", automatic_repair.removed_mask),
                ("27. 최종 합성용 소프트 페더", automatic_repair.composite_mask),
            )

        for preview_index, (preview_title, preview_image) in enumerate(
            preview_items
        ):
            preview_label = ClothingMaskReviewDialog.create_preview_label(
                preview_title
            )
            preview_label.setMinimumSize(300, 320)
            ClothingMaskReviewDialog.set_preview_image(
                preview_label,
                preview_image,
            )
            preview_grid.addWidget(
                preview_label,
                preview_index // 4,
                preview_index % 4,
            )

        processing_group_layout.addLayout(preview_grid)

        measurement_label = QLabel(
            f"모델={comparison_candidate.model_ids}, "
            f"캐릭터 외곽={foreground_candidate.foreground_pixel_count:,}px "
            f"({foreground_candidate.foreground_percent:.3f}%), "
            f"외곽 AI 시간={foreground_candidate.elapsed_seconds:.2f}초, "
            f"외곽 팽창={mask_refinement.foreground_expansion_pixels}px, "
            f"캐릭터 외부에서 제거="
            f"{mask_refinement.outside_foreground_rejected_pixel_count:,}px, "
            f"닫기 반경={mask_refinement.closing_radius_pixels}px, "
            f"팽창 반경={mask_refinement.expansion_radius_pixels}px, "
            f"팽창 중 보호 영역 접촉="
            f"{mask_refinement.attempted_protected_overlap_pixels:,}px, "
            f"최종 변경 영역={mask_refinement.safe_change_pixel_count:,}px "
            f"({mask_refinement.safe_change_percent:.3f}%), "
            f"중립 RGB={agnostic_candidate.neutral_rgb}, "
            f"중립화={agnostic_candidate.neutralized_pixel_count:,}px "
            f"({agnostic_candidate.neutralized_percent:.3f}%), "
            f"유효 교체 마스크 포함률="
            f"{agnostic_candidate.raw_mask_coverage_percent:.3f}%, "
            f"기존 의상 탐지="
            f"{removal_verification.detected_clothing_pixel_count:,}px, "
            f"캐릭터 외곽 밖 SCHP 오탐="
            f"{removal_verification.outside_foreground_pixel_count:,}px "
            f"({removal_verification.outside_foreground_percent:.3f}%), "
            f"신체 보호 겹침="
            f"{removal_verification.protected_overlap_pixel_count:,}px, "
            f"제거 검증 대상="
            f"{removal_verification.verifiable_clothing_pixel_count:,}px, "
            f"검증 대상 포함="
            f"{removal_verification.removed_clothing_pixel_count:,}px, "
            f"캐릭터 외곽 안 잔여="
            f"{removal_verification.remaining_clothing_pixel_count:,}px, "
            f"기존 의상 제거율="
            f"{removal_verification.removal_percent if removal_verification.removal_percent is not None else '계산 불가'}, "
            f"범위 판정={removal_verification.status}: {removal_verification.reason_ko}, "
            f"중립화 마스크 밖 변경="
            f"{agnostic_candidate.changed_pixel_count_outside_mask:,}px, "
            f"마스크 안 미중립화="
            f"{agnostic_candidate.inside_not_neutral_pixel_count:,}px, "
            f"Preflight 크기={preflight_candidate.width}x{preflight_candidate.height}, "
            f"이분화 마스크={preflight_candidate.processed_mask_pixel_count:,}px, "
            f"blur={preflight_candidate.blur_factor}, "
            f"실제 model_mask={preflight_candidate.model_mask_pixel_count:,}px, "
            f"약한 침범(1~127)="
            f"{preflight_candidate.soft_overlap_pixel_count:,}px, "
            f"강한 침범(128~255)="
            f"{preflight_candidate.hard_overlap_pixel_count:,}px, "
            f"금지 영역에서 제거="
            f"{preflight_candidate.removed_pixel_count:,}px, "
            f"보호 영역 침범={preflight_candidate.protected_overlap_pixel_count:,}px, "
            f"캐릭터 외곽 밖 침범={preflight_candidate.outside_foreground_pixel_count:,}px, "
            f"Preflight 판정={preflight_candidate.reason_ko}, "
            f"처리 시간={comparison_candidate.elapsed_seconds:.2f}초"
        )
        measurement_label.setWordWrap(True)
        processing_group_layout.addWidget(measurement_label)
        if automatic_repair is not None:
            automatic_repair_label = QLabel(
                "자동 보정: "
                f"원본={automatic_repair.original_pixel_count:,}px, "
                f"최종 하드={automatic_repair.repaired_pixel_count:,}px, "
                f"추가={automatic_repair.added_pixel_count:,}px, "
                f"제거={automatic_repair.removed_pixel_count:,}px, "
                f"MORPH_CLOSE 반경={automatic_repair.closing_radius_pixels}px, "
                f"페더 반경={automatic_repair.feather_radius_pixels}px, "
                f"하드/소프트 보호 침범="
                f"{automatic_repair.hard_protected_overlap_pixel_count:,}/"
                f"{automatic_repair.soft_protected_overlap_pixel_count:,}px, "
                f"하드/소프트 외곽 침범="
                f"{automatic_repair.hard_outside_foreground_pixel_count:,}/"
                f"{automatic_repair.soft_outside_foreground_pixel_count:,}px"
            )
            automatic_repair_label.setWordWrap(True)
            processing_group_layout.addWidget(automatic_repair_label)

        content_layout.addWidget(processing_group)

        guard_group = QGroupBox("C. Human-Agnostic 승인 가드레일 판정")
        guard_group_layout = QVBoxLayout(guard_group)
        severity_labels = {
            GuardSeverity.PASS: "PASS",
            GuardSeverity.WARNING: "WARNING",
            GuardSeverity.BLOCK: "BLOCK",
        }
        for guard_result in self.guard_decision.results:
            measured_text = (
                "계산 불가"
                if guard_result.measured_value is None
                else f"{guard_result.measured_value:,}{guard_result.unit}"
            )
            threshold_text = (
                "계산 불가"
                if guard_result.threshold_value is None
                else f"{guard_result.threshold_value:,}{guard_result.unit}"
            )
            corrected_text = (
                "해당 없음"
                if guard_result.corrected_value is None
                else f"{guard_result.corrected_value:,}{guard_result.unit}"
            )
            guard_label = QLabel(
                f"[{severity_labels[guard_result.severity]}] "
                f"{guard_result.code} | 측정={measured_text}, "
                f"기준={threshold_text}, 보정 후={corrected_text} | "
                f"{guard_result.message_ko}"
            )
            guard_label.setWordWrap(True)
            guard_group_layout.addWidget(guard_label)

        guard_summary_label = QLabel(
            f"가드레일 합계: PASS={len(self.guard_decision.passed_results)}개, "
            f"WARNING={len(self.guard_decision.warning_results)}개, "
            f"BLOCK={len(self.guard_decision.blocking_results)}개, "
            "최종 승인 가능="
            f"{'YES' if self.guard_decision.approval_enabled else 'NO'}"
        )
        guard_summary_label.setWordWrap(True)
        guard_group_layout.addWidget(guard_summary_label)
        content_layout.addWidget(guard_group)
        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area, 1)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("Human-Agnostic Image와 변경 영역 승인")
        approve_button.setEnabled(self.guard_decision.approval_enabled)
        if not self.guard_decision.approval_enabled:
            approve_button.setToolTip(
                "\n".join(
                    f"[{result.code}] {result.message_ko} "
                    f"복구: {result.recovery_action_ko}"
                    for result in self.guard_decision.blocking_results
                )
            )
        elif self.guard_decision.warning_results:
            approve_button.setToolTip(
                "보정 전 경고가 있지만 최종 BLOCK은 0개입니다. "
                "표시된 보정 결과를 확인한 뒤 승인할 수 있습니다."
            )

        reject_button = QPushButton("거절하고 다시 확인")
        approve_button.clicked.connect(self.approve_comparison)
        reject_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(reject_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_comparison(self) -> None:
        if not self.guard_decision.approval_enabled:
            blocking_details = "\n".join(
                f"- [{result.code}] {result.message_ko}\n"
                f"  복구: {result.recovery_action_ko}"
                for result in self.guard_decision.blocking_results
            )
            QMessageBox.warning(
                self,
                "Human-Agnostic 승인 차단",
                "최종 BLOCK 항목이 있어 실행할 수 없습니다.\n"
                f"{blocking_details}",
            )
            return

        self.approved = True
        self.accept()


def create_white_background_clothing_preview(
    extraction_candidate: ClothingExtractionCandidate,
):
    """자동 잘라낸 투명 의상을 흰 배경에 합성해 GUI 확인본을 만든다."""
    cropped_rgba = extraction_candidate.extracted_image.crop(
        extraction_candidate.preview_crop_box
    )
    white_background = Image.new(
        "RGBA",
        cropped_rgba.size,
        (255, 255, 255, 255),
    )
    try:
        return Image.alpha_composite(
            white_background,
            cropped_rgba,
        ).convert("RGB")
    finally:
        cropped_rgba.close()
        white_background.close()


def create_clothing_mask_overlay_image(
    source_image,
    mask_image,
):
    """정규화 원본 위에 선택 마스크를 빨간색 50% 투명도로 겹친다."""
    source_rgba = source_image.convert("RGBA")
    red_layer = Image.new("RGBA", source_rgba.size, (255, 0, 0, 0))
    mask_alpha = mask_image.convert("L").point(
        lambda pixel: 128 if pixel > 0 else 0
    )
    red_layer.putalpha(mask_alpha)
    try:
        return Image.alpha_composite(source_rgba, red_layer).convert("RGB")
    finally:
        source_rgba.close()
        red_layer.close()
        mask_alpha.close()


class ReferencePreparationWorker(QObject):
    """참조 이미지 화질 검사와 필요한 확대 복원을 화면 밖에서 처리한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(self, reference_path: Path, config: dict):
        super().__init__()
        self.reference_path = reference_path
        self.config = config

    @Slot()
    def run(self) -> None:
        try:
            self.status_changed.emit("참조 이미지 화질 확인 중...")
            reference_image = load_reference_image_as_rgb(self.reference_path)
            generation_config = self.config["generation"]
            quality_config = self.config["reference_quality"]
            preparation_result = prepare_reference_image_for_review(
                reference_image=reference_image,
                target_width=int(generation_config["width"]),
                target_height=int(generation_config["height"]),
                quality_config=quality_config,
            )
            reference_image.close()
            self.completed.emit(preparation_result)
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())


class ReferenceEnhancementDialog(QDialog):
    """원본과 확대 복원본을 나란히 보여주고 사용자의 선택을 받는다."""

    def __init__(
        self,
        enhancement_candidate: ReferenceImageEnhancementCandidate,
        parent=None,
    ):
        super().__init__(parent)
        self.use_enhanced_image = False
        self.setWindowTitle("참조 이미지 보정 확인")
        self.resize(900, 700)
        layout = QVBoxLayout(self)
        report = enhancement_candidate.quality_report
        explanation = QLabel(
            f"{report.reason_ko}\n"
            f"원본={report.width}x{report.height}, "
            f"선명도 점수={report.sharpness_score:.1f}"
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        comparison_layout = QHBoxLayout()
        for title, image in (
            ("원본", enhancement_candidate.original_image),
            ("확대·복원 후보", enhancement_candidate.enhanced_image),
        ):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setPixmap(
                create_pil_image_pixmap(image).scaled(
                    400,
                    520,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            column.addWidget(image_label)
            comparison_layout.addLayout(column)

        layout.addLayout(comparison_layout)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("보정 이미지 승인하고 생성")
        reject_button = QPushButton("보정 이미지 거절")
        approve_button.clicked.connect(self.approve_enhanced_image)
        reject_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(reject_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_enhanced_image(self) -> None:
        self.use_enhanced_image = True
        self.accept()


class PoseReferenceApprovalDialog(QDialog):
    """자세 참조 원본과 입력 수치를 보여주고 사용자 승인을 받는다."""

    def __init__(
        self,
        review_candidate: PoseReferenceReviewCandidate,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.is_approved = False
        self.setWindowTitle("자세 참조 이미지 확인")
        self.resize(720, 760)
        layout = QVBoxLayout(self)

        file_size_kib = review_candidate.file_size_bytes / 1024.0
        information_label = QLabel(
            "아직 관절 추출이나 이미지 생성에는 사용하지 않습니다.\n"
            f"파일={review_candidate.source_path.name}, "
            f"형식={review_candidate.image_format}, "
            f"크기={review_candidate.width}x{review_candidate.height}px, "
            f"전체={review_candidate.pixel_count:,}px, "
            f"가로/세로={review_candidate.aspect_ratio:.4f}, "
            f"파일 크기={file_size_kib:.1f}KiB"
        )
        information_label.setWordWrap(True)
        layout.addWidget(information_label)

        preview_label = QLabel()
        preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_label.setPixmap(
            create_pil_image_pixmap(review_candidate.image).scaled(
                620,
                600,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        layout.addWidget(preview_label)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("자세 참조 승인")
        reject_button = QPushButton("거절")
        approve_button.clicked.connect(self.approve_pose_reference)
        reject_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(reject_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_pose_reference(self) -> None:
        """승인 상태만 기록하고 다음 관절 추출은 실행하지 않는다."""
        self.is_approved = True
        self.accept()


class PoseEstimationApprovalDialog(QDialog):
    """자세 원본·관절 확인본·ControlNet 뼈대 지도의 승인을 받는다."""

    def __init__(
        self,
        review_candidate: PoseEstimationReviewCandidate,
        parent=None,
        purpose: str = "pose_reference",
    ) -> None:
        super().__init__(parent)
        self.is_approved = False
        original_body = purpose == "original_body"
        self.setWindowTitle(
            "기준 캐릭터 신체 복원용 DWPose 확인"
            if original_body
            else "DWPose 관절 추출 확인"
        )
        self.resize(1120, 760)
        layout = QVBoxLayout(self)
        information_label = QLabel(
            f"관절={review_candidate.detected_joint_count}/18개, "
            f"누락={review_candidate.missing_joint_count}/18개, "
            f"기준={review_candidate.minimum_pose_confidence * 100.0:.1f}%, "
            f"시간={review_candidate.elapsed_seconds:.2f}초\n"
            "초록 선·점은 기준을 통과한 관절입니다. "
            + (
                "이 결과는 외부 자세와 분리 보관하며, 이번 단계에서는 "
                "ControlNet·Diffusion 호출이 모두 0회입니다."
                if original_body
                else "승인 전 ControlNet 호출은 0회입니다."
            )
        )
        information_label.setWordWrap(True)
        layout.addWidget(information_label)

        comparison_layout = QHBoxLayout()
        for title, image in (
            (
                "1. 기준 캐릭터 원본" if original_body else "1. 자세 원본",
                review_candidate.source_image,
            ),
            ("2. 원본 위 관절 확인", review_candidate.overlay_image),
            ("3. ControlNet용 뼈대 지도", review_candidate.control_map_image),
        ):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setPixmap(
                create_pil_image_pixmap(image).scaled(
                    340,
                    580,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            column.addWidget(image_label)
            comparison_layout.addLayout(column)

        layout.addLayout(comparison_layout)

        button_layout = QHBoxLayout()
        approve_button = QPushButton(
            "신체 복원용 뼈대 지도 승인"
            if original_body
            else "관절과 뼈대 지도 승인"
        )
        reject_button = QPushButton(
            "거절하고 기준 후보 다시 확인"
            if original_body
            else "거절하고 자세 다시 선택"
        )
        approve_button.clicked.connect(self.approve_estimation)
        reject_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(reject_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_estimation(self) -> None:
        """뼈대 지도 승인 상태만 기록하고 ControlNet은 실행하지 않는다."""
        self.is_approved = True
        self.accept()


class PoseFallbackApprovalDialog(QDialog):
    """DWPose 실패 원본과 저장된 승인 자세를 비교해 재승인을 받는다."""

    def __init__(
        self,
        failed_source_image: Image.Image,
        saved_pose: SavedApprovedPose,
        failure_reason: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.is_approved = False
        self.setWindowTitle("저장된 자세 폴백 확인")
        self.resize(1080, 760)
        layout = QVBoxLayout(self)
        information_label = QLabel(
            "요청한 자세는 DWPose 품질 기준을 통과하지 못했습니다.\n"
            f"실패 원인={failure_reason}\n"
            f"폴백 자세 ID={saved_pose.pose_id}, "
            f"관절={saved_pose.approved_pose.detected_joint_count}/18개, "
            f"기준={saved_pose.approved_pose.minimum_pose_confidence * 100.0:.1f}%, "
            f"SHA-256={saved_pose.control_map_sha256[:12]}, "
            f"저장 시각={saved_pose.saved_at}\n"
            "승인 전 ControlNet 호출은 0회이며, 승인하면 요청 자세 대신 "
            "저장된 자세가 적용됩니다."
        )
        information_label.setWordWrap(True)
        layout.addWidget(information_label)

        comparison_layout = QHBoxLayout()
        for title, image in (
            ("1. 추출 실패 자세 원본", failed_source_image),
            ("2. 저장된 승인 자세 원본", saved_pose.source_preview_image),
            ("3. 저장된 ControlNet 뼈대", saved_pose.approved_pose.control_map_image),
        ):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setPixmap(
                create_pil_image_pixmap(image).scaled(
                    330,
                    560,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            column.addWidget(image_label)
            comparison_layout.addLayout(column)

        layout.addLayout(comparison_layout)

        button_layout = QHBoxLayout()
        approve_button = QPushButton("저장된 자세를 적용하고 계속")
        reject_button = QPushButton("거절하고 자세 다시 선택")
        approve_button.clicked.connect(self.approve_fallback)
        reject_button.clicked.connect(self.reject)
        button_layout.addWidget(approve_button)
        button_layout.addWidget(reject_button)
        layout.addLayout(button_layout)

    @Slot()
    def approve_fallback(self) -> None:
        self.is_approved = True
        self.accept()


class DetailCorrectionComparisonDialog(QDialog):
    """보정 전후 후보를 비교하고 최종 후보로 사용할 이미지를 선택한다."""

    def __init__(
        self,
        character_candidate: CharacterGenerationCandidate,
        parent=None,
    ):
        super().__init__(parent)
        self.use_corrected_image = True
        self.setWindowTitle("얼굴·손 보정 결과 비교")
        self.resize(900, 700)
        layout = QVBoxLayout(self)
        summary = QLabel(
            f"얼굴 탐지={character_candidate.detected_face_count}, "
            f"손 탐지={character_candidate.detected_hand_count}, "
            f"보정 영역={character_candidate.corrected_region_count}\n"
            "보정 영역 밖의 픽셀은 원본 후보 그대로 유지했습니다."
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)
        if character_candidate.detail_verification_warning_ko:
            warning = QLabel(
                "확인 필요: "
                f"{character_candidate.detail_verification_warning_ko}"
            )
            warning.setWordWrap(True)
            layout.addWidget(warning)

        comparison_layout = QHBoxLayout()
        images = (
            ("보정 전 후보", character_candidate.original_generated_image),
            ("얼굴·손 보정 후보", character_candidate.image),
        )
        for title, image in images:
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setPixmap(
                create_pil_image_pixmap(image).scaled(
                    400,
                    520,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            column.addWidget(image_label)
            comparison_layout.addLayout(column)

        layout.addLayout(comparison_layout)

        button_layout = QHBoxLayout()
        corrected_button = QPushButton("보정본을 최종 후보로 사용")
        original_button = QPushButton("보정 전 이미지를 최종 후보로 사용")
        corrected_button.clicked.connect(self.choose_corrected_image)
        original_button.clicked.connect(self.choose_original_image)
        button_layout.addWidget(corrected_button)
        button_layout.addWidget(original_button)
        layout.addLayout(button_layout)

    @Slot()
    def choose_corrected_image(self) -> None:
        self.use_corrected_image = True
        self.accept()

    @Slot()
    def choose_original_image(self) -> None:
        self.use_corrected_image = False
        self.accept()


class ClothingTryOnComparisonDialog(QDialog):
    """의상 합성 전후와 변경 허용 마스크를 보여주고 사용자가 선택한다."""

    def __init__(
        self,
        character_candidate: CharacterGenerationCandidate,
        parent=None,
    ):
        super().__init__(parent)
        self.use_clothing_image = True
        self.setWindowTitle("의상 참조 합성 결과 비교")
        self.resize(1180, 820)
        layout = QVBoxLayout(self)
        metrics = character_candidate.clothing_effect_metrics
        metrics_text = "효과 측정값 없음"
        if metrics is not None:
            metrics_text = (
                "원시 model_mask 안 변경="
                f"{metrics.raw_changed_inside_model_mask:,}px, "
                "최종 승인 영역 안 변경="
                f"{metrics.final_changed_inside_approved_mask:,}px, "
                "보호 합성 제거="
                f"{metrics.discarded_by_protection_pixels:,}px, "
                "승인 영역 밖 변경="
                f"{metrics.mask_leakage_pixels:,}px, "
                "RGB L1 평균="
                f"{metrics.mean_rgb_l1_inside:.4f}, "
                f"no_effect={metrics.no_effect}"
            )

        summary = QLabel(
            f"의상 참조={character_candidate.clothing_reference_name}, "
            f"종류={character_candidate.clothing_category}\n"
            "마스크의 흰색 영역 안에서만 의상 합성 결과를 사용했습니다.\n"
            f"{metrics_text}"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)
        if character_candidate.clothing_verification_warning_ko:
            warning = QLabel(
                character_candidate.clothing_verification_warning_ko
            )
            warning.setWordWrap(True)
            layout.addWidget(warning)

        comparison_layout = QGridLayout()
        comparison_images = (
            ("의상 적용 전", character_candidate.before_clothing_image),
            ("CatVTON 원시 출력", character_candidate.raw_clothing_try_on_image),
            ("의상 변경 허용 영역", character_candidate.clothing_change_mask),
            ("최종 보호 합성", character_candidate.image),
            ("변경 차이맵 (4배)", character_candidate.clothing_difference_image),
        )
        visible_index = 0
        for title, image in comparison_images:
            if image is None:
                continue

            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            image_label.setPixmap(
                create_pil_image_pixmap(image).scaled(
                    300,
                    330,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            column.addWidget(image_label)
            comparison_layout.addLayout(
                column,
                visible_index // 3,
                visible_index % 3,
            )
            visible_index += 1

        layout.addLayout(comparison_layout)

        button_layout = QHBoxLayout()
        clothing_button = QPushButton("의상 적용본 사용")
        original_button = QPushButton("의상 적용 전 후보 사용")
        if metrics is not None and metrics.no_effect:
            clothing_button.setEnabled(False)
            clothing_button.setToolTip(
                "최종 승인 영역 안 변경이 0px이므로 적용본을 승인할 수 없습니다."
            )

        clothing_button.clicked.connect(self.choose_clothing_image)
        original_button.clicked.connect(self.choose_original_image)
        button_layout.addWidget(clothing_button)
        button_layout.addWidget(original_button)
        layout.addLayout(button_layout)

    @Slot()
    def choose_clothing_image(self) -> None:
        self.use_clothing_image = True
        self.accept()

    @Slot()
    def choose_original_image(self) -> None:
        self.use_clothing_image = False
        self.accept()


def add_image_review_grid(
    parent_layout: QVBoxLayout,
    preview_items: tuple[tuple[str, Image.Image], ...],
    columns: int = 3,
) -> None:
    """검토 이미지를 3열 스크롤 그리드에 배치한다."""
    grid = QGridLayout()
    for index, (title, image) in enumerate(preview_items):
        label = ClothingMaskReviewDialog.create_preview_label(title)
        label.setMinimumSize(280, 300)
        ClothingMaskReviewDialog.set_preview_image(label, image)
        grid.addWidget(label, index // columns, index % columns)

    parent_layout.addLayout(grid)


class GarmentTpsReviewDialog(QDialog):
    """TPS 조각 대응·좌표·승인 마스크 제한 결과 6개를 공개한다."""

    def __init__(
        self,
        candidate: GarmentWarpReviewCandidate,
        source_garment: Image.Image,
        component_matches: GarmentComponentMatchResult,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("의상 조각 대응과 TPS 좌표 승인")
        available = self.screen().availableGeometry()
        self.resize(
            min(1180, max(760, available.width() - 80)),
            min(860, max(560, available.height() - 80)),
        )
        self.approved = False
        layout = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        add_image_review_grid(
            content_layout,
            (
                ("1. 추출 의상 원본", source_garment),
                ("2. 승인 변경 마스크", candidate.approved_mask_preview),
                ("3. TPS 원본 합성", candidate.raw_combined_rgba),
                ("4. 승인 영역 밖 알파", candidate.outside_approved_mask),
                ("5. 영역 제한 TPS", candidate.protected_combined_rgba),
                ("6. 캐릭터 위 좌표 오버레이", candidate.overlay_preview),
            ),
        )
        proposal_lines = ", ".join(
            f"조각 {proposal.source_component_index}→{proposal.target_slot.value}"
            f"({proposal.rule_fit_score:.3f})"
            for proposal in component_matches.proposals
        )
        metrics = QLabel(
            f"조각={candidate.component_count}개, "
            f"모호={candidate.ambiguous_component_count}개, "
            f"공유 슬롯={candidate.shared_target_slot_component_count}개, "
            f"조각 겹침={candidate.component_hard_overlap_pixels:,}px, "
            f"승인 밖 soft={candidate.outside_soft_alpha_pixels:,}px, "
            f"승인 밖 hard={candidate.outside_hard_alpha_pixels:,}px, "
            f"보호 후 승인 밖={candidate.protected_outside_alpha_pixels:,}px, "
            f"자동 저장={candidate.automatic_save_count}개, "
            f"시간={candidate.elapsed_seconds:.3f}초\n대응: {proposal_lines}"
        )
        metrics.setWordWrap(True)
        content_layout.addWidget(metrics)
        scroll.setWidget(content)
        layout.addWidget(scroll)
        buttons = QHBoxLayout()
        approve = QPushButton("조각 대응과 TPS 승인")
        reject = QPushButton("거절하고 중지")
        approve.setEnabled(
            candidate.component_count >= 1
            and candidate.protected_outside_alpha_pixels == 0
            and candidate.automatic_save_count == 0
        )
        approve.clicked.connect(self._approve)
        reject.clicked.connect(self.reject)
        buttons.addWidget(approve)
        buttons.addWidget(reject)
        layout.addLayout(buttons)

    @Slot()
    def _approve(self) -> None:
        self.approved = True
        self.accept()


class GarmentLineartReviewDialog(QDialog):
    """TPS 의상에서 추출한 Lineart 제어 입력 6개를 공개한다."""

    def __init__(
        self,
        candidate: GarmentLineartReviewCandidate,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("의상 Lineart 제어 입력 승인")
        available = self.screen().availableGeometry()
        self.resize(
            min(1180, max(760, available.width() - 80)),
            min(860, max(560, available.height() - 80)),
        )
        self.approved = False
        layout = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        add_image_review_grid(
            content_layout,
            (
                ("1. 흰 배경 TPS 의상", candidate.white_background_garment_preview),
                ("2. 외곽선", candidate.outer_boundary_mask),
                ("3. 내부 디테일", candidate.internal_detail_mask),
                ("4. 결합 선 마스크", candidate.combined_edge_mask),
                ("5. ControlNet 입력", candidate.control_image),
                ("6. 선 오버레이", candidate.overlay_preview),
            ),
        )
        metrics = QLabel(
            f"의상 알파={candidate.visible_alpha_pixels:,}px, "
            f"외곽선={candidate.raw_outer_boundary_pixels:,}px, "
            f"내부선={candidate.raw_internal_detail_pixels:,}px, "
            f"최종선={candidate.total_edge_pixels:,}px, "
            f"밀도={candidate.edge_density_percent:.3f}%, "
            f"승인 밖 원시선={candidate.raw_edge_pixels_outside_approved_mask:,}px, "
            f"보호 후 승인 밖={candidate.protected_edge_pixels_outside_approved_mask:,}px, "
            f"자동 저장={candidate.automatic_save_count}개, "
            f"시간={candidate.elapsed_seconds:.3f}초"
        )
        metrics.setWordWrap(True)
        content_layout.addWidget(metrics)
        scroll.setWidget(content)
        layout.addWidget(scroll)
        buttons = QHBoxLayout()
        approve = QPushButton("Lineart 입력 승인")
        reject = QPushButton("거절하고 중지")
        approve.setEnabled(
            candidate.total_edge_pixels >= candidate.settings.minimum_edge_pixels
            and candidate.protected_edge_pixels_outside_approved_mask == 0
            and candidate.alpha_consistency_mismatch_pixels == 0
            and candidate.automatic_save_count == 0
        )
        approve.clicked.connect(self._approve)
        reject.clicked.connect(self.reject)
        buttons.addWidget(approve)
        buttons.addWidget(reject)
        layout.addLayout(buttons)

    @Slot()
    def _approve(self) -> None:
        self.approved = True
        self.accept()


class GarmentGeometryWorker(QObject):
    """승인된 입력 복사본으로 좌표 추출·조각 대응·TPS 후보를 만든다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        garment_rgba: Image.Image,
        base_character: Image.Image,
        approved_change_mask: Image.Image,
        approved_pose: PoseEstimationApprovedInput,
        clothing_category: ClothingCategory,
    ) -> None:
        super().__init__()
        self.garment_rgba = garment_rgba.copy()
        self.base_character = base_character.copy()
        self.approved_change_mask = approved_change_mask.copy()
        self.approved_pose = PoseEstimationApprovedInput(
            control_map_image=approved_pose.control_map_image.copy(),
            joint_coordinates=approved_pose.joint_coordinates,
            detected_joint_count=approved_pose.detected_joint_count,
            missing_joint_count=approved_pose.missing_joint_count,
            minimum_pose_confidence=approved_pose.minimum_pose_confidence,
            model_ids=approved_pose.model_ids,
        )
        self.clothing_category = clothing_category

    @Slot()
    def run(self) -> None:
        prepared_pose = None
        try:
            self.status_changed.emit("의상 조각·캐릭터 목표 좌표·TPS 계산 중...")
            source_mask = self.garment_rgba.getchannel("A")
            try:
                source_landmarks = extract_garment_mask_landmarks(source_mask)
            finally:
                source_mask.close()

            prepared_pose = prepare_pose_control_input(
                self.approved_pose,
                self.base_character.width,
                self.base_character.height,
            )
            target_landmarks = extract_character_target_landmarks(
                self.approved_pose.joint_coordinates,
                prepared_pose,
                self.approved_change_mask,
                self.clothing_category,
            )
            component_matches = propose_garment_component_matches(
                source_landmarks,
                self.clothing_category,
            )
            review = create_garment_tps_warp_review(
                self.garment_rgba,
                self.base_character,
                self.approved_change_mask,
                source_landmarks,
                target_landmarks,
                component_matches,
            )
            self.completed.emit((review, component_matches))
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())
        finally:
            if prepared_pose is not None:
                prepared_pose.close()

            self.garment_rgba.close()
            self.base_character.close()
            self.approved_change_mask.close()
            self.approved_pose.close()


class GenerationWorker(QObject):
    """모델 로딩과 이미지 생성을 화면 실행 흐름 밖에서 처리한다."""

    status_changed = Signal(str)
    completed = Signal(object, object)
    failed = Signal(str, str, object)
    inputs_ready = Signal(object)
    character_tags_ready = Signal(object)

    def __init__(
        self,
        config,
        generation_request: CharacterGenerationRequest,
        current_dir,
        run_log: GenerationRunLog,
        clothing_reference_input: ClothingReferenceInput | None,
        catvton_settings: CatVTONLocalSettings | None,
        approved_agnostic_input: CharacterAgnosticApprovedInput | None,
        approved_pose_estimation: PoseEstimationApprovedInput | None,
        existing_candidate: CharacterGenerationCandidate | None = None,
        pipeline=None,
        require_garment_reference: bool = False,
    ):
        super().__init__()
        self.config = config
        self.cancel_requested = Event()
        self.review_done = Event()
        self.inputs_approved = False
        self.character_tags_done = Event()
        self.character_tags_approved = False
        self.generation_request = generation_request
        self.current_dir = current_dir
        self.run_log = run_log
        self.pipeline = pipeline
        self.require_garment_reference = bool(require_garment_reference)
        self.clothing_reference_input = clothing_reference_input
        self.catvton_settings = catvton_settings
        self.approved_agnostic_input = approved_agnostic_input
        self.approved_pose_estimation = (
            PoseEstimationApprovedInput(
                control_map_image=(
                    approved_pose_estimation.control_map_image.copy()
                ),
                joint_coordinates=approved_pose_estimation.joint_coordinates,
                detected_joint_count=(
                    approved_pose_estimation.detected_joint_count
                ),
                missing_joint_count=approved_pose_estimation.missing_joint_count,
                minimum_pose_confidence=(
                    approved_pose_estimation.minimum_pose_confidence
                ),
                model_ids=approved_pose_estimation.model_ids,
            )
            if approved_pose_estimation is not None
            else None
        )
        self.existing_candidate = existing_candidate
        self.orchestrator = GenerationOrchestrator(
            self.config,
            self.generation_request,
            self.current_dir,
            self.run_log,
            cancelled=self.cancel_requested.is_set,
            status_callback=self.status_changed.emit,
            prepare_visual_inputs_fn=prepare_visual_inputs,
            generate_visual_batch_fn=generate_visual_batch,
            save_replay_bundle_fn=save_generation_replay_bundle,
        )

    @Slot()
    def run(self):
        execution_started_at = perf_counter()
        visual_inputs = None
        generation_started_at = None
        generation_finished = False
        try:
            visual_config = self.config.get('clothing_reference_generation', {})
            if (self.require_garment_reference
                    and (not visual_config.get('visual_enabled')
                         or visual_config.get('garment_image') is None)):
                raise ValueError(
                    '의상 참조 전용 모드에는 승인된 의상 이미지와 시각 조건이 필요합니다.')

            if (
                self.existing_candidate is not None
                or self.catvton_settings is not None
                or self.clothing_reference_input is not None
            ):
                raise ValueError('기존 CatVTON 의상 합성 기능은 제거되었습니다. 의상 디자인 참조 생성을 사용하세요.')

            if visual_config.get('visual_enabled'):
                from genai_lab.core.style import prepare_original_image_canvas

                # 마스크 하위 프로세스 전에 캐시된 생성 파이프라인을 해제한다.
                self.pipeline = None
                gc.collect()
                torch.cuda.empty_cache()
                self.status_changed.emit('캐릭터 참조 영역 분석 중 — 중립화·의상 제거 검증 없음')
                with prepare_original_image_canvas(self.generation_request.reference_image,
                        self.generation_request.width, self.generation_request.height) as source:
                    visual_inputs = self.orchestrator.prepare_visual_inputs(
                        source, visual_config['garment_image'])

                if self.cancel_requested.is_set():
                    raise ValueError('후보 생성을 취소했습니다.')

                visual_config['part_color_descriptions'] = visual_inputs.part_color_descriptions
                if visual_config.get('character_tag_review', False):
                    configure_system_certificates()
                    if visual_config.get('require_prompt_approval'):
                        self.status_changed.emit('생성 조건 길이 검사 준비 — 토크나이저만 로드')

                    self.reference_tokenizers = (
                        load_reference_tokenizers(self.config)
                        if visual_config.get('require_prompt_approval') else None)
                    self.status_changed.emit('기준 캐릭터 WD 태그 분석 중 — CPU, 승인 전 생성 없음')
                    tag_started_at = perf_counter()
                    try:
                        result = analyze_character_tags(
                            visual_inputs.source, self.config,
                            face_hair_mask=(
                                visual_inputs.source_identity_mask
                                if visual_inputs.source_identity_mask is not None
                                else visual_inputs.identity_mask),
                            hair_mask=(
                                visual_inputs.hair_source_mask
                                if visual_inputs.hair_source_mask is not None
                                else visual_inputs.hair_mask),
                            face_mask=visual_inputs.face_mask,
                            cancelled=self.cancel_requested.is_set)
                    except BaseException:
                        self.run_log.write_stage(
                            '이미지 태그 변환 시간',
                            f'상태=failed, 소요={perf_counter() - tag_started_at:.3f}초')
                        raise

                    tag_elapsed_seconds = perf_counter() - tag_started_at
                    self.run_log.write_stage(
                        '이미지 태그 변환 시간',
                        f'상태=completed, 소요={tag_elapsed_seconds:.3f}초, '
                        f'후보={len(result.tag_candidates)}개')
                    visual_config['eye_color_report'] = result.eye_color_report
                    visual_config['hair_detail_report'] = getattr(
                        result, 'hair_detail_report', None)
                    self.run_log.write_stage('기준 캐릭터 태그 분석',
                        f'후보={len(result.tag_candidates)}개, 소요={result.elapsed_seconds:.2f}초, 사용자 승인 대기')
                    self.run_log.write_stage('기준 캐릭터 눈색 분석',
                        f"상태={result.eye_color_report['status']}, "
                        f"사유={result.eye_color_report['reasons']}, "
                        f"진단={result.eye_color_report['debug_dir']}")
                    if getattr(result, 'hair_detail_report', None) is not None:
                        self.run_log.write_stage(
                            '기준 캐릭터 헤어 상세 분석',
                            f"상태={result.hair_detail_report['status']}, "
                            f"뷰={result.hair_detail_report.get('view_count', 0)}, "
                            f"추가 후보={result.hair_detail_report.get('optional_detail_tags', [])}, "
                            f"진단={result.hair_detail_report.get('debug_dir')}")
                        self.run_log.write_stage(
                            '기준 캐릭터 헤어 분석 세부',
                            hair_analysis_log_detail(result.hair_detail_report))

                    if self.cancel_requested.is_set():
                        raise ValueError('기준 캐릭터 태그 분석 후 취소했습니다.')

                    self.character_tags_ready.emit(result)
                    while not self.character_tags_done.wait(.2):
                        if self.cancel_requested.is_set():
                            raise ValueError('기준 캐릭터 태그 검토를 취소했습니다.')

                    if not self.character_tags_approved or self.cancel_requested.is_set():
                        raise ValueError('기준 캐릭터 태그가 승인되지 않아 생성을 중단했습니다.')

                    self.run_log.write_stage('기준 캐릭터 태그 승인',
                        str(visual_config.get('approved_character_tags', ())))
                else:
                    self.run_log.write_stage(
                        '이미지 태그 변환 시간',
                        '상태=skipped, 사유=character_tag_review 비활성',
                    )

                if (visual_config.get('require_prompt_approval')
                        and not visual_config.get('approved_prompt_pair')):
                    raise ValueError('생성 프롬프트가 승인되지 않아 모델을 불러오지 않습니다.')
                if self.cancel_requested.is_set():
                    raise ValueError('후보 생성을 취소했습니다.')

                self.inputs_ready.emit(visual_inputs)
                while not self.review_done.wait(0.2):
                    if self.cancel_requested.is_set():
                        raise ValueError('입력 검토를 취소했습니다.')

                if not self.inputs_approved:
                    raise ValueError('참조 입력이 승인되지 않아 생성을 중단했습니다.')

                self.orchestrator.require_approved_inputs(visual_inputs)

            self.run_log.write_stage("환경 검사", "GPU와 필수 도구 확인 시작")
            configure_system_certificates()
            environment = check_environment()
            gpu_memory_gb = environment["vram_bytes"] / (1024**3)
            self.run_log.write_stage(
                "환경 검사",
                f"GPU={environment['gpu']}, GPU 메모리={gpu_memory_gb:.1f}GB",
            )
            pose_control_enabled = (
                self.existing_candidate is None
                and self.approved_pose_estimation is not None
            )
            if self.pipeline is None and self.existing_candidate is None:
                model_started_at = perf_counter()
                self.status_changed.emit("모델과 참조 그림 장치 준비 중...")
                self.run_log.write_stage("모델 준비", "모델 불러오기 시작")
                self.pipeline = prepare_pipeline(
                    self.config, pose_control_enabled=pose_control_enabled,
                )
                self.run_log.write_stage(
                    "모델 준비",
                    f"완료, 소요 시간={perf_counter() - model_started_at:.1f}초",
                )
            elif self.pipeline is not None:
                self.run_log.write_stage("모델 준비", "메모리에 있는 모델 재사용")
            else:
                self.run_log.write_stage(
                    "모델 준비",
                    "승인된 기존 후보의 의상 적용만 실행하므로 베이스 모델 로딩 생략",
                )

            generation_started_at = perf_counter()
            if visual_inputs is not None:
                character_candidate = (
                    self.orchestrator.generate_base_candidates(
                        self.pipeline, visual_inputs)
                )
            elif self.existing_candidate is None:
                self.status_changed.emit("기준 후보 이미지 생성 중...")
                self.run_log.write_stage("이미지 생성", "기준 후보 1번 생성 시작")
                character_candidate = generate_character_candidate(
                    self.pipeline,
                    self.config,
                    self.generation_request,
                    self.current_dir,
                    self.run_log,
                    approved_pose_estimation=self.approved_pose_estimation,
                )
            else:
                raise ValueError("기존 의상 합성은 제거되었습니다. 의상 디자인 참조 생성으로 새 후보를 생성하세요.")

            self.run_log.write_stage(
                "이미지 생성 시간",
                f"상태=completed, 소요={perf_counter() - generation_started_at:.3f}초",
            )
            generation_finished = True
            self.run_log.write_stage(
                "실행 완료",
                (
                    f"전체 소요 시간={perf_counter() - execution_started_at:.1f}초, "
                    + (f"미승인 후보 임시 보관={character_candidate.directory}"
                     if isinstance(character_candidate, CandidateBatch)
                     else "후보 파일 저장 없음, GUI 메모리 전달 완료")
                ),
            )
            self.completed.emit(character_candidate, self.pipeline)
        except Exception as error:
            if generation_started_at is not None and not generation_finished:
                self.run_log.write_stage(
                    "이미지 생성 시간",
                    f"상태=failed, 소요={perf_counter() - generation_started_at:.3f}초",
                )
            elif generation_started_at is None:
                self.run_log.write_stage(
                    "이미지 생성 시간",
                    "상태=skipped, 사유=생성 시작 전 중단",
                )

            details = traceback.format_exc()
            self.run_log.write_failure(
                "이미지 생성 실행",
                error,
                find_recovery_action(error),
            )
            details_with_log = (
                f"로그 파일: {self.run_log.file_path}\n\n{details}"
            )
            self.failed.emit(str(error), details_with_log, self.pipeline)
            self.run_log.close()
        finally:
            if visual_inputs is not None:
                visual_inputs.close()

            garment_input = self.config.get('clothing_reference_generation', {}).pop('garment_image', None)
            if garment_input is not None:
                garment_input.close()
            if self.approved_agnostic_input is not None:
                self.approved_agnostic_input.close()
                self.approved_agnostic_input = None
            if self.approved_pose_estimation is not None:
                self.approved_pose_estimation.close()
                self.approved_pose_estimation = None


class NativeRefinementWorker(QObject):
    """선택된 Base를 공통 GenerationOrchestrator에서 최종화한다."""

    status_changed = Signal(str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        orchestrator: GenerationOrchestrator,
        selection: BaseCandidateSelection,
    ) -> None:
        super().__init__()
        self.orchestrator = orchestrator
        self.selection = selection
        self.cancel_requested = Event()

    @Slot()
    def run(self) -> None:
        try:
            result = self.orchestrator.finalize_selected_candidate(
                self.selection,
                status_callback=self.status_changed.emit,
                cancelled=self.cancel_requested.is_set,
            )
            self.completed.emit(result)
        except Exception as error:
            self.failed.emit(str(error), traceback.format_exc())
