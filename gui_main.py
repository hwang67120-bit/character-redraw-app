if __name__ == "__main__":      # 패키지를 불러오는 10~20초 동안 멈춘 것처럼 보이지 않게
    print("캐릭터 작업실을 여는 중입니다. 창이 뜰 때까지 10~20초 걸립니다...", flush=True)
from genai_lab.infra.local_paths import dev_str
import gc
import sys
import os
import traceback
from genai_lab.infra.child_env import isolate_hf_credentials
isolate_hf_credentials()        # D-172: 사용자 허깅페이스 토큰을 읽지 않는다(라이브러리를 불러오기 전에)
from pathlib import Path
import torch
from PySide6.QtCore import Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QVBoxLayout, QLabel, QFileDialog, QMessageBox, QDialog, QScrollArea,
)
from genai_lab.ui.studio_ui import STEP1_BUTTON, build_studio, refresh_reference_previews
from genai_lab.core.body_comparison import ConfirmedCharacterBodyComparison
from genai_lab.app.generation_orchestrator import GenerationOrchestrator
from genai_lab.core.final_candidate_review import APPROVED, REJECTED, FinalReviewEvidence
from genai_lab.core.clothing import ClothingCategory
from genai_lab.core.clothing_reference import (
    ClothingCombinedMaskCandidate, ClothingDesignAnalysisResult, ClothingDesignSummary,
    ClothingExtractionCandidate, ClothingMaskExtractionResult, ClothingRegionCandidate, NormalizedClothingSource,
)
from genai_lab.core.reference import ApprovedReferenceImage
from genai_lab.core.pose_reference import PoseReferenceApprovedInput
from genai_lab.core.pose_estimation import PoseEstimationApprovedInput
from genai_lab.core.original_body_pose import OriginalBodyPose
from genai_lab.core.garment_warp_review import GarmentWarpApprovedInput
from genai_lab.core.garment_lineart import GarmentLineartApprovedInput
from genai_lab.core.result import CharacterGenerationCandidate
from genai_lab.app.workflow import GenerationWorkflowContext, GenerationWorkflowStage
from genai_lab.ui.legacy_gui_dialogs import CLOTHING_REFERENCE_GENERATION_MODE, FRAMING_OPTIONS
from genai_lab.ui.legacy_gui_workflow import LegacyWorkflowWindow


class GenAILabWindow(LegacyWorkflowWindow):
    """작업실 창. 지금 화면(사용자 화면·개발 화면)이 쓰는 메서드만 여기 두고, 예전 SDXL 생성 연쇄는
    LegacyWorkflowWindow(genai_lab/ui/legacy_gui_workflow.py, QMainWindow 하위 클래스)에서 상속한다."""
    def __init__(self):
        """주 창을 만든다: 상태 변수를 비우고, 작업실 화면과 작업 제어기를 붙인다.

        입력: 없음.
        반환: 없음. 상태는 self에 둔다(캐릭터 그림은 style_path, 의상 그림은 selected_outfit_path).
        흐름: 상태 변수 초기화 → build_studio로 화면 구성 → StudioController 연결 → 개발 모드가 아니면 ProductFlow(사용자 화면) 연결.
        """
        super().__init__()

        # 생성 엔진 및 설정 저장 변수
        self.pipeline = None
        self.config = None
        self.worker = None
        self.worker_thread = None
        self.native_refinement_worker = None
        self.native_refinement_thread = None
        self.pending_native_base_candidate: CharacterGenerationCandidate | None = None
        self.native_refinement_progress = None
        self.reference_worker = None
        self.reference_worker_thread = None
        self.outfit_worker = None
        self.outfit_worker_thread = None
        self.mask_worker = None
        self.mask_worker_thread = None
        self.design_worker = None
        self.design_worker_thread = None
        self.body_comparison_worker = None
        self.body_comparison_worker_thread = None
        self.pose_estimation_worker = None
        self.pose_estimation_worker_thread = None
        self.original_body_pose_worker = None
        self.original_body_pose_worker_thread = None
        self.garment_geometry_worker = None
        self.garment_geometry_worker_thread = None
        self.confirmed_character_body_comparison: ConfirmedCharacterBodyComparison | None = None
        self.body_comparison_clothing_category: ClothingCategory | None = None
        self.pending_clothing_source: NormalizedClothingSource | None = None
        self.selected_clothing_mask: ClothingCombinedMaskCandidate | None = None
        self.clothing_mask_result: ClothingMaskExtractionResult | None = None
        self.pending_clothing_extraction: ClothingExtractionCandidate | None = None
        self.clothing_design_result: ClothingDesignAnalysisResult | None = None
        self.approved_garment_topology = None
        self.confirmed_clothing_design: ClothingDesignSummary | None = None
        self.pending_outfit_path: Path | None = None
        self.clothing_region_candidates: tuple[ClothingRegionCandidate, ...] = ()
        self.clothing_source_size: tuple[int, int] | None = None
        self.clothing_region_measurements = ()
        self.approved_reference_image: ApprovedReferenceImage | None = None
        self.approved_pose_reference: PoseReferenceApprovedInput | None = None
        self.approved_pose_estimation: PoseEstimationApprovedInput | None = None
        self.original_body_pose: OriginalBodyPose | None = None
        self.pending_character_candidate: CharacterGenerationCandidate | None = None
        self.pending_final_review_evidence: FinalReviewEvidence | None = None
        self.pending_final_review_orchestrator: GenerationOrchestrator | None = None
        self.pending_clothing_base_candidate: CharacterGenerationCandidate | None = None
        self.approved_garment_warp: GarmentWarpApprovedInput | None = None
        self.approved_garment_lineart: GarmentLineartApprovedInput | None = None
        self.candidate_is_approved = False
        self.workflow_context: GenerationWorkflowContext | None = None
        self.approval_dialog_open = False
        self.selected_outfit_path: Path | None = None
        self.selected_pose_path: Path | None = None

        # 작업실 입력: 캐릭터는 style_path, 의상은 selected_outfit_path로 전달한다.
        self.style_path = None
        self.outfit_path = None

        user_profile = os.environ.get('USERPROFILE', '')
        self.default_get_dir = os.path.join(user_profile, "Downloads") if user_profile else ""

        build_studio(self, FRAMING_OPTIONS, CLOTHING_REFERENCE_GENERATION_MODE)
        from genai_lab.ui.studio_controller import StudioController
        self.studio = StudioController(self)
        from genai_lab.ui.studio_product import ProductFlow, developer_mode
        self.developer_mode = developer_mode()  # 기본은 사용자 화면(D-151). 개발·평가 화면은 GENAI_STUDIO_DEVELOPER=1 또는 --developer
        if not self.developer_mode:
            self.studio.product = ProductFlow(self.studio)

    def open_qwen_pose_editor(self):
        """설정·완성 이미지·골격 파일을 차례로 고르게 한 뒤 Qwen 자세 편집 창을 연다.

        입력: 없음(파일은 선택 창에서 고른다).
        반환: 없음. 다른 작업이 실행 중이거나 파일 선택을 취소하면 아무것도 하지 않는다. 준비에 실패하면 경고 창만 띄운다.
        """
        if hasattr(self, "studio") and self.studio.occupied:
            QMessageBox.information(self, "작업 확인", "현재 작업을 마치거나 결과를 저장하지 않음으로 정리한 뒤 계속해 주세요.")
            return

        # 실행 중인 생성·분석 작업자와 자원을 경쟁하지 않는다.
        if ((self.workflow_context is not None and self.workflow_context.active)
                or any(value is not None and hasattr(value, 'isRunning') and value.isRunning()
                       for name, value in vars(self).items() if name.endswith('thread'))):
            QMessageBox.information(self, "실행 중", "현재 생성·분석이 끝난 뒤 자세 편집을 시작하세요.")
            return

        from genai_lab.core.qwen_pose_settings import QwenPoseSettings
        from genai_lab.app.qwen_pose_edit import PoseEditWorkflow
        from genai_lab.ui.qwen_pose_gui import QwenPoseDialog
        settings_path, _ = QFileDialog.getOpenFileName(self, "Qwen 런타임 설정 JSON", "", "JSON (*.json)")
        if not settings_path:
            return

        image_path, _ = QFileDialog.getOpenFileName(self, "보존할 완성 이미지", "", "그림 (*.png *.jpg *.webp)")
        if not image_path:
            return

        skeleton_path, _ = QFileDialog.getOpenFileName(self, "정규화된 반전 전 RGB 골격", "", "PNG (*.png)")
        if not skeleton_path:
            return

        try:
            settings = QwenPoseSettings.load(settings_path)

            def release_generation():
                """자세 편집이 GPU를 쓰기 전에 생성 파이프라인을 내려놓고 GPU 캐시를 비운다.

                입력: 없음.
                반환: 없음.
                """
                pipeline = self.pipeline
                self.pipeline = None
                if pipeline is not None:
                    remove = getattr(pipeline, 'remove_all_hooks', None)
                    if callable(remove):
                        remove()

                del pipeline
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

            workflow = PoseEditWorkflow((release_generation,))
            QwenPoseDialog(image_path, skeleton_path, settings, workflow,
                           Path(__file__).resolve().parent / "outputs" / "qwen-pose-edits", self).exec()
        except Exception as error:
            QMessageBox.warning(self, "Qwen 실행 준비 실패", str(error))

    def select_image(self, target_type):
        """입력 그림 하나를 고르게 하고 그 칸에 등록한다.

        입력: target_type — 넣을 칸. "style"(캐릭터), "outfit"(의상), "pose"(자세 참조) 중 하나.
        반환: 없음. 작업이나 분석이 실행 중이면 안내만 하고 끝낸다. 등록하면 그 칸에 딸린 이전 분석·승인 상태를 풀고 화면을 갱신한다.
        """
        if hasattr(self, "studio") and self.studio.occupied:
            QMessageBox.information(self, "작업 확인", "현재 작업을 마치거나 결과를 저장하지 않음으로 정리한 뒤 계속해 주세요.")
            return

        if self.workflow_context is not None and self.workflow_context.active:
            QMessageBox.information(
                self,
                "자동 작업 실행 중",
                "현재 자동 작업이 끝나거나 실패한 뒤 입력 이미지를 변경하세요.",
            )
            return

        if (
            self.reference_worker_thread is not None
            and self.reference_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "현재 참조 이미지의 화질을 확인하고 있습니다.",
            )
            return

        if (
            self.outfit_worker_thread is not None
            and self.outfit_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "현재 의상 영역을 자동 탐지하고 있습니다.",
            )
            return

        if (
            self.mask_worker_thread is not None
            and self.mask_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "현재 SAM2 의상 마스크 후보를 만들고 있습니다.",
            )
            return

        if (
            self.design_worker_thread is not None
            and self.design_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "현재 WD14 의상 디자인을 분석하고 있습니다.",
            )
            return

        if (
            self.body_comparison_worker_thread is not None
            and self.body_comparison_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "현재 캐릭터 신체와 관절을 분석하고 있습니다.",
            )
            return

        if self.pending_character_candidate is not None:
            QMessageBox.information(
                self,
                "안내",
                "현재 후보의 승인 또는 거절을 먼저 선택하세요.",
            )
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "참조 이미지 선택", self.default_get_dir, "이미지 파일 (*.png *.jpg *.jpeg)"
        )
        if file_path:
            file_name = os.path.basename(file_path)
            if target_type == "style":
                self.style_path = file_path
                self.release_approved_reference_image()
                self.release_pending_clothing_base_candidate()
                self.release_confirmed_character_body_comparison()
                self.style_label.setText(
                    f"캐릭터 · {file_name} (등록)"
                )

            elif target_type == "outfit":
                self.release_pending_clothing_base_candidate()
                self.release_clothing_mask_state()
                self.selected_outfit_path = Path(file_path)
                self.outfit_path = None
                self.pending_outfit_path = None
                self.clothing_region_candidates = ()
                self.clothing_source_size = None
                self.clothing_region_measurements = ()
                self.outfit_label.setText(
                    f"의상 · {file_name} (등록)"
                )

            elif target_type == "pose":
                self.release_approved_pose_reference()
                self.release_approved_pose_estimation()
                self.selected_pose_path = Path(file_path)
                self.pose_label.setText(f"3. 자세 참조: {file_name} (등록)")

            self.workflow_context = None
            self.update_input_ready_status()

    def can_start_registered_generation(self, *, require_outfit=True) -> bool:
        """등록하면 시작할 수 있다. 승인은 작업 흐름 안에서 한다."""
        if hasattr(self, "studio") and self.studio.occupied:
            return False

        if not self.style_path or self.pending_character_candidate is not None:
            return False
        if require_outfit and CLOTHING_REFERENCE_GENERATION_MODE and self.selected_outfit_path is None:
            return False
        if self.approval_dialog_open:
            return False
        if self.workflow_context is not None and self.workflow_context.active:
            return False

        return not any(
            thread is not None and thread.isRunning()
            for thread in (
                self.reference_worker_thread, self.outfit_worker_thread,
                self.mask_worker_thread, self.design_worker_thread,
                self.body_comparison_worker_thread, self.pose_estimation_worker_thread,
                self.original_body_pose_worker_thread, self.garment_geometry_worker_thread,
                self.native_refinement_thread, self.worker_thread,
            )
        )

    def update_input_ready_status(self) -> None:
        """등록된 입력 수와 전체 자동 실행 가능 여부를 표시한다."""
        if hasattr(self, "studio") and self.studio.occupied:
            self.studio.controls()
            return

        refresh_reference_previews(self)
        required_input_count = 2 if CLOTHING_REFERENCE_GENERATION_MODE else 3
        registered_input_count = sum(
            (self.style_path is not None, self.selected_outfit_path is not None)
            + (() if CLOTHING_REFERENCE_GENERATION_MODE else (self.selected_pose_path is not None,))
        )
        ready = self.can_start_registered_generation()
        if hasattr(self, "studio"):
            self.studio.controls()           # ② 버튼 문구·사용 가능 여부(승인한 ① 결과가 있는지)는 작업실 제어가 정한다

        self.generate_button.setEnabled(ready)
        if hasattr(self, "studio") and self.studio.product is not None:
            self.studio.product.inputs_changed()   # 사용자 화면: 캐릭터만 있어도 '이미지 생성'(의상은 선택)
            return

        missing_required_outfit = (
            CLOTHING_REFERENCE_GENERATION_MODE
            and self.selected_outfit_path is None
        )
        active_generation_state = (
            self.pending_character_candidate is not None
            or self.approval_dialog_open
            or (self.workflow_context is not None and self.workflow_context.active)
            or any(
                thread is not None and thread.isRunning()
                for thread in (
                    self.reference_worker_thread, self.outfit_worker_thread,
                    self.mask_worker_thread, self.design_worker_thread,
                    self.body_comparison_worker_thread, self.pose_estimation_worker_thread,
                    self.original_body_pose_worker_thread, self.garment_geometry_worker_thread,
                    self.native_refinement_thread, self.worker_thread,
                )
            )
        )
        if self.style_path is not None and not ready and (
            active_generation_state or not missing_required_outfit
        ):
            return  # 진행 중 작업·검토 상태와 버튼 문구를 유지한다.

        self.generate_button.setText(STEP1_BUTTON)
        self.status_label.setText(
            "상태: 입력 등록 "
            f"{registered_input_count}/{required_input_count}개 - "
            + (
                ("옷을 바꾸려면 의상 이미지도 등록하세요. 옷을 그대로 두고 자세·장면만 바꾸려면 ②를 누르세요."
                 if self.style_path is not None else "캐릭터 기준 이미지와 의상 이미지를 모두 등록하세요.")
                if (CLOTHING_REFERENCE_GENERATION_MODE
                    and self.selected_outfit_path is None)
                else ("① 옷 바꾸기 시작을 누르세요. 승인한 뒤 ②로 자세·장면을 이어 만듭니다."
                      if self.style_path is not None
                      else "캐릭터 기준 이미지는 필수입니다.")
            )
        )

    def release_approved_pose_reference(self) -> None:
        """이전 승인 자세 이미지의 메모리 복사본을 해제한다."""
        if self.approved_pose_reference is not None:
            self.approved_pose_reference.close()
            self.approved_pose_reference = None

    def release_approved_pose_estimation(self) -> None:
        """이전 승인 뼈대 지도 복사본을 메모리에서 해제한다."""
        self.release_approved_garment_inputs()
        if self.approved_pose_estimation is not None:
            self.approved_pose_estimation.close()
            self.approved_pose_estimation = None

    def release_original_body_pose(self) -> None:
        """기준 캐릭터에 묶인 신체 복원용 자세만 독립 해제한다."""
        if self.original_body_pose is not None:
            self.original_body_pose.close()
            self.original_body_pose = None

    def release_clothing_mask_state(
        self,
        extraction_result: ClothingMaskExtractionResult | None = None,
    ) -> None:
        """보관 중인 의상 원본·마스크·픽셀 추출 이미지를 메모리에서 해제한다."""
        self.release_approved_garment_inputs()
        result_to_release = extraction_result or self.clothing_mask_result
        if result_to_release is not None:
            self.close_extraction_result_masks(result_to_release)
        if self.selected_clothing_mask is not None:
            self.selected_clothing_mask.mask_image.close()
        if self.pending_clothing_extraction is not None:
            self.pending_clothing_extraction.extracted_image.close()
            self.pending_clothing_extraction.clothing_mask.close()
        if self.pending_clothing_source is not None:
            self.pending_clothing_source.image.close()

        self.pending_clothing_source = None
        self.selected_clothing_mask = None
        self.clothing_mask_result = None
        self.pending_clothing_extraction = None
        self.clothing_design_result = None
        self.approved_garment_detail_tags = ()
        self.approved_garment_topology = None
        self.confirmed_clothing_design = None
        self.release_confirmed_character_body_comparison()
        self.body_comparison_clothing_category = None
        self.body_comparison_button.setEnabled(False)

    @staticmethod
    def close_extraction_result_masks(
        extraction_result: ClothingMaskExtractionResult,
    ) -> None:
        """SAM2 영역별 후보 이미지 전부를 닫는다."""
        for region_group in extraction_result.region_groups:
            for candidate in region_group.candidates:
                candidate.mask_image.close()

    def release_confirmed_character_body_comparison(self) -> None:
        """승인된 중립화 이미지와 변경 마스크를 메모리에서 해제한다."""
        self.release_approved_garment_inputs()
        if self.confirmed_character_body_comparison is not None:
            self.confirmed_character_body_comparison.close()

        self.confirmed_character_body_comparison = None

    def release_approved_garment_inputs(self) -> None:
        """TPS와 Lineart 승인 입력 4개 이미지를 메모리에서 해제한다."""
        if self.approved_garment_lineart is not None:
            self.approved_garment_lineart.close()

        self.approved_garment_lineart = None
        if self.approved_garment_warp is not None:
            self.approved_garment_warp.close()

        self.approved_garment_warp = None

    def release_pending_clothing_base_candidate(self) -> None:
        """의상 적용 전 메모리에 보관한 기준 후보를 해제한다."""
        self.release_original_body_pose()
        candidate = self.pending_clothing_base_candidate
        if candidate is None:
            return

        candidate.image.close()
        if candidate.original_generated_image is not None:
            candidate.original_generated_image.close()
        if candidate.before_clothing_image is not None:
            candidate.before_clothing_image.close()
        if candidate.clothing_change_mask is not None:
            candidate.clothing_change_mask.close()
        if candidate.raw_clothing_try_on_image is not None:
            candidate.raw_clothing_try_on_image.close()
        if candidate.clothing_difference_image is not None:
            candidate.clothing_difference_image.close()

        self.pending_clothing_base_candidate = None

    @Slot()
    def clear_outfit_reference(self) -> None:
        """선택 의상 입력만 해제하고 캐릭터 기준 이미지는 유지한다."""
        if hasattr(self, "studio") and self.studio.occupied:
            QMessageBox.information(self, "작업 확인", "현재 작업을 마치거나 결과를 저장하지 않음으로 정리한 뒤 계속해 주세요.")
            return

        if (
            self.outfit_worker_thread is not None
            and self.outfit_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self, "안내", "의상 영역 자동 탐지가 끝난 뒤 해제하세요."
            )
            return

        if (
            self.mask_worker_thread is not None
            and self.mask_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self, "안내", "SAM2 의상 마스크 생성이 끝난 뒤 해제하세요."
            )
            return

        if (
            self.design_worker_thread is not None
            and self.design_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "WD14 의상 디자인 분석이 끝난 뒤 해제하세요.",
            )
            return

        if (
            self.body_comparison_worker_thread is not None
            and self.body_comparison_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "캐릭터 신체 비교가 끝난 뒤 의상 참조를 해제하세요.",
            )
            return

        if self.pending_character_candidate is not None:
            QMessageBox.information(self, "안내", "현재 후보를 먼저 판단하세요.")
            return

        self.release_pending_clothing_base_candidate()
        self.selected_outfit_path = None
        self.workflow_context = None
        self.outfit_path = None
        self.pending_outfit_path = None
        self.release_clothing_mask_state()
        self.clothing_region_candidates = ()
        self.clothing_source_size = None
        self.clothing_region_measurements = ()
        self.generate_button.setEnabled(self.approved_reference_image is not None)
        self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
        self.update_input_ready_status()

    def release_approved_reference_image(self) -> None:
        """이전 참조 승인 이미지를 메모리에서 해제한다."""
        if self.approved_reference_image is not None:
            self.approved_reference_image.image.close()

        self.approved_reference_image = None
        self.release_pending_clothing_base_candidate()
        self.release_confirmed_character_body_comparison()
        self.body_comparison_clothing_category = None
        self.body_comparison_button.setEnabled(False)

    def start_generation(self) -> None:
        """현재 작업실 진입점. 다음은 studio_controller.py의 start부터 읽는다."""
        self.studio.start()

    def set_workflow_input_buttons_enabled(self, enabled: bool) -> None:
        """자동 실행 중 입력 3개와 화면 범위 변경을 잠근다."""
        self.style_button.setEnabled(enabled)
        self.outfit_button.setEnabled(enabled)
        self.clear_outfit_button.setEnabled(enabled)
        self.pose_button.setEnabled(enabled and not CLOTHING_REFERENCE_GENERATION_MODE)
        self.clear_pose_button.setEnabled(enabled and not CLOTHING_REFERENCE_GENERATION_MODE)
        self.framing_combo.setEnabled(enabled)
        self.refinement_mode_combo.setEnabled(enabled)

    def create_character_candidate_pixmap(
        self,
        character_candidate: CharacterGenerationCandidate,
    ) -> QPixmap:
        """메모리 후보를 파일 저장 없이 Qt 화면 이미지로 변환한다."""
        rgb_image = character_candidate.image.convert("RGB")
        image_bytes = rgb_image.tobytes("raw", "RGB")
        qt_image = QImage(
            image_bytes,
            rgb_image.width,
            rgb_image.height,
            rgb_image.width * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(qt_image)

    @Slot()
    def show_candidate_original_size(self) -> None:
        """저장하지 않은 후보를 100% 크기의 스크롤 화면으로 표시한다."""
        if self.studio.results is not None:
            return self.studio.original()

        if self.pending_character_candidate is None:
            return

        original_size_dialog = QDialog(self)
        original_size_dialog.setWindowTitle(
            "생성 후보 원본 크기 "
            f"({self.pending_character_candidate.image.width}x"
            f"{self.pending_character_candidate.image.height})"
        )
        original_size_dialog.resize(820, 900)
        dialog_layout = QVBoxLayout(original_size_dialog)
        scroll_area = QScrollArea(original_size_dialog)
        original_size_image_label = QLabel()
        original_size_image_label.setPixmap(
            self.create_character_candidate_pixmap(
                self.pending_character_candidate
            )
        )
        scroll_area.setWidget(original_size_image_label)
        dialog_layout.addWidget(scroll_area)
        original_size_dialog.exec()

    @Slot()
    def approve_candidate(self) -> None:
        """'이 결과 확인' 버튼(개발 화면). 작업실 결과면 작업실이 승인하고, 아니면 예전 8단계 비교 창(옛 경로)."""
        if self.studio.results is not None:
            return self.studio.approve()

        self._review_final_candidate(APPROVED)

    @Slot()
    def reject_candidate(self) -> None:
        """'다른 결과 고르기' 버튼(개발 화면). 작업실 결과면 작업실이 거절하고, 아니면 예전 8단계 비교 창(옛 경로)."""
        if self.studio.results is not None:
            return self.studio.reject()

        self._review_final_candidate(REJECTED)

    @Slot()
    def save_approved_candidate(self) -> None:
        """'저장' 버튼(개발 화면 연결). 작업실 결과면 작업실이 저장하고, 아니면 예전 승인 후보 저장(옛 경로)."""
        if self.studio.results is not None:
            return self.studio.save()

        return self._save_legacy_candidate()

    @Slot()
    def discard_approved_candidate(self) -> None:
        """'저장하지 않음' 버튼(개발 화면). 작업실 결과면 작업실이 버리고, 아니면 예전 9단계 기록(옛 경로)."""
        if self.studio.results is not None:
            return self.studio.discard()

        return self._discard_legacy_candidate()

    def release_pending_candidate(self, status_message: str) -> None:
        """현재 후보의 이미지 자원을 해제하고 다음 생성을 준비한다."""
        if self.pending_character_candidate is not None:
            self.pending_character_candidate.image.close()
            if (
                self.pending_character_candidate.original_generated_image
                is not None
            ):
                self.pending_character_candidate.original_generated_image.close()

            if self.pending_character_candidate.before_clothing_image is not None:
                self.pending_character_candidate.before_clothing_image.close()
            if self.pending_character_candidate.clothing_change_mask is not None:
                self.pending_character_candidate.clothing_change_mask.close()

            if (
                self.pending_character_candidate.raw_clothing_try_on_image
                is not None
            ):
                self.pending_character_candidate.raw_clothing_try_on_image.close()

            if (
                self.pending_character_candidate.clothing_difference_image
                is not None
            ):
                self.pending_character_candidate.clothing_difference_image.close()

        self.pending_character_candidate = None
        orchestrator = self.pending_final_review_orchestrator
        if orchestrator is not None:
            orchestrator.close()

        self.pending_final_review_evidence = None
        self.pending_final_review_orchestrator = None
        self.candidate_is_approved = False
        self.candidate_preview.clear()
        self.candidate_preview.setText("생성 후보가 여기에 표시됩니다.")
        self.approve_candidate_button.setEnabled(False)
        self.reject_candidate_button.setEnabled(False)
        self.save_candidate_button.setEnabled(False)
        self.discard_candidate_button.setEnabled(False)
        self.open_original_size_button.setEnabled(False)
        if self.workflow_context is not None:
            self.workflow_context.move_to(GenerationWorkflowStage.COMPLETED)

        self.workflow_context = None
        self.set_workflow_input_buttons_enabled(True)
        self.generate_button.setEnabled(self.can_start_registered_generation())
        self.generate_button.setText(STEP1_BUTTON)
        self.status_label.setText(status_message)

    def closeEvent(self, event) -> None:
        """실행 중 작업을 보호하고 소유한 이미지와 모델 참조를 해제한다."""
        active_threads = tuple(
            thread
            for thread in (
                self.reference_worker_thread,
                self.outfit_worker_thread,
                self.mask_worker_thread,
                self.design_worker_thread,
                self.body_comparison_worker_thread,
                self.pose_estimation_worker_thread,
                self.original_body_pose_worker_thread,
                self.garment_geometry_worker_thread,
                self.native_refinement_thread,
                self.worker_thread,
            )
            if thread is not None and thread.isRunning()
        )
        if active_threads:
            QMessageBox.information(
                self,
                "작업 실행 중",
                f"실행 중인 작업 {len(active_threads)}개가 끝난 뒤 종료하세요.",
            )
            event.ignore()
            return

        if self.pending_character_candidate is not None:
            self.release_pending_candidate(
                "상태: 앱 종료 - 저장하지 않은 후보를 메모리에서 해제했습니다."
            )

        self.release_pending_clothing_base_candidate()
        self.release_approved_garment_inputs()
        self.release_clothing_mask_state()
        self.release_approved_reference_image()
        self.release_approved_pose_reference()
        self.release_approved_pose_estimation()
        self.release_original_body_pose()
        self.pipeline = None
        event.accept()

def open_studio(home=None):
    """작업실 창. home이 있으면 그 모델 폴더(GENAI_MODEL_HOME)로. '이미지 생성' 전 빠른 검사는 그대로 돈다(D-172)."""
    if home is not None:
        os.environ["GENAI_MODEL_HOME"] = str(home)

    window = GenAILabWindow()
    window.show()
    window.raise_()             # 다른 창 뒤에 열려 안 보이는 일을 막는다(2026-10-22 사용자 "UI 화면이 안 나와")
    window.activateWindow()
    return window


def open_install_check(home=None):
    """설치 확인 창(시작 메뉴 'GenAI Lab 설치 확인' = GenAILab.cmd --install-check, docs/INSTALLER_DESIGN.md 6절).
    사용자 화면과 따로 연다. 모델 폴더는 작업실과 같은 규칙으로 정한다."""
    if home is not None:
        os.environ["GENAI_MODEL_HOME"] = str(home)

    from genai_lab.ui.install_check_ui import InstallCheckWindow
    window = InstallCheckWindow()
    window.show()
    window.raise_()
    window.activateWindow()
    return window


if __name__ == "__main__":
    app = QApplication(sys.argv)
    from genai_lab.infra.app_home import app_home
    from genai_lab.app.model_setup import current_paths_pass, startup_decision
    # D-173: 검증된 모델 폴더 기록 → 그 폴더로 작업실. 개발 실행은 기록이 없어도 지금 경로가 빠른 검사를 통과하면 작업실.
    # D-174: 배포판(GENAI_APP_HOME)은 그 우회 없이 기록이 없으면 준비 화면. 그 밖에는(또는 --model-setup) 준비 화면.
    packaged = app_home() is not None
    decision, value = (("setup", "") if "--model-setup" in sys.argv
                       else startup_decision(quick_check=None if packaged else current_paths_pass, packaged=packaged))
    print(f"시작 판단: {decision} · 배포판={packaged} · {value}", flush=True)    # 실행 기록(실행기 검증 D-174)
    windows = []
    open_window = open_install_check if "--install-check" in sys.argv else open_studio    # 모델 준비가 끝난 뒤 열 창
    if decision == "studio":
        windows.append(open_window(value))
    else:
        from genai_lab.ui.model_setup_ui import ModelSetupWindow
        def ready(home):
            """모델 준비가 끝나면 작업실 창을 열고 준비 화면을 닫는다.

            입력: home — 준비 화면이 넘겨 준 값(open_window에 그대로 넘긴다).
            반환: 없음.
            """
            windows.append(open_window(home))
            setup.close()
        setup = ModelSetupWindow(on_ready=ready, reason=value)
        setup.show()
        setup.raise_()
        setup.activateWindow()
    sys.exit(app.exec())
