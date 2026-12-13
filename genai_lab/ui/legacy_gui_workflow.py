"""옛 SDXL 생성 연쇄 — GenAILabWindow가 상속하는 창 기반 클래스(LegacyWorkflowWindow).

리팩터링 3단계(2026-11-24)에 gui_main.py에서 글자 그대로 옮겼다(동작 변경 없음). 보관 여부는 4단계에서 사용자가 정한다.
"""
from genai_lab.infra.local_paths import dev_str
import gc
from dataclasses import replace
from pathlib import Path
from PIL import Image
import torch
from PySide6.QtCore import Qt, QThread, QTimer, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox, QDialog, QScrollArea, QGridLayout,
    QGroupBox, QProgressDialog,
)
from run import load_yaml, validate_config
from genai_lab.core.body_comparison import CharacterBodyComparisonSettings, ConfirmedCharacterBodyComparison
from genai_lab.core.catvton_preflight import CatVTONPreflightSettings
from genai_lab.core.target_masks import ApprovedTargetMasks
from genai_lab.ui.target_mask_review import TargetMaskReviewDialog
from genai_lab.ui.clothing_reference_generation_review import ClothingReferenceGenerationDialog
from genai_lab.core.character_preferences import load_character_gender, save_character_gender
from genai_lab.core.visual_reference import CandidateBatch
from genai_lab.app.generation_orchestrator import BaseCandidateSelection, GenerationOrchestrator
from genai_lab.core.final_candidate_review import REJECTED, write_final_review_decision
from genai_lab.ui.final_candidate_review_gui import FinalCandidateReviewDialog
from genai_lab.core.final_result_storage import DISCARDED, SAVED, create_storage_record, write_storage_record
from genai_lab.ui.visual_reference_review import VisualInputReview, VisualCandidateReview
from genai_lab.ui.character_tag_review import CharacterTagReview
from genai_lab.core.hair_detail_analysis import hair_prompt_delivery_report
from genai_lab.core.clothing_reference_generation import prepare_design_reference_request
from scripts.generation_inputs import resolve_inference_size
from genai_lab.core.clothing import (
    ClothingCategory, ClothingReferenceInput, find_catvton_clothing_type, resolve_clothing_category_from_tags,
)
from genai_lab.core.clothing_reference import (
    ClothingDetectionSettings, ClothingDesignAnalysisResult, ClothingDesignSummary, ClothingMaskExtractionResult,
    ClothingMaskExtractionSettings, ClothingPixelExtractionSettings, ClothingRegionCandidate,
    ClothingRegionDetectionResult, NormalizedClothingSource, combine_clothing_mask_candidates,
    extract_clothing_pixels, measure_clothing_region,
)
from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings
from genai_lab.core.request import (
    CharacterFramingType, CharacterGenerationInput, CharacterGenerationSettings,
    prepare_character_generation_request,
)
from genai_lab.core.reference import (
    ReferenceImagePreparationResult, approve_enhanced_reference_image, approve_original_reference_image,
)
from genai_lab.core.pose_reference import (
    PoseReferenceValidationError, approve_pose_reference_candidate, load_pose_reference_candidate,
)
from genai_lab.core.pose_estimation import (
    PoseEstimationApprovedInput, PoseEstimationReviewCandidate, PoseReferenceEstimationSettings,
    approve_pose_estimation_candidate,
)
from genai_lab.core.pose_fallback import (
    PoseFallbackError, PoseFallbackSettings, evaluate_pose_quality, load_default_approved_pose,
    save_default_approved_pose,
)
from genai_lab.core.original_body_pose import OriginalBodyPoseError, approve_original_body_pose
from genai_lab.core.garment_warp_review import approve_garment_tps_warp_review
from genai_lab.core.garment_lineart import approve_garment_lineart_review, create_garment_lineart_review
from genai_lab.core.result import CharacterGenerationCandidate, save_approved_character_candidate
from genai_lab.core.refinement_result import RefinementExecutionResult
from genai_lab.infra.run_log import GenerationRunLog, create_generation_run_log, find_recovery_action
from genai_lab.app.workflow import GenerationWorkflowContext, GenerationWorkflowStage
from genai_lab.ui.legacy_gui_dialogs import (
    APP_ROOT, CLOTHING_REFERENCE_GENERATION_MODE, CharacterBodyComparisonReviewDialog,
    CharacterBodyComparisonWorker, ClothingCombinedMaskReviewDialog, ClothingDesignAnalysisReviewDialog,
    ClothingDesignAnalysisWorker, ClothingMaskExtractionWorker, ClothingMaskReviewDialog,
    ClothingPixelExtractionReviewDialog, ClothingRegionDetectionWorker, ClothingRegionReviewDialog,
    ClothingTryOnComparisonDialog, DetailCorrectionComparisonDialog, GarmentGeometryWorker,
    GarmentLineartReviewDialog, GarmentTpsReviewDialog, GenerationWorker, NativeRefinementWorker,
    OriginalBodyPoseEstimationWorker, PoseEstimationApprovalDialog, PoseFallbackApprovalDialog,
    PoseReferenceApprovalDialog, PoseReferenceEstimationWorker, ReferenceEnhancementDialog,
    ReferencePreparationWorker, create_pil_image_pixmap,
)


class LegacyWorkflowWindow(QMainWindow):
    """GenAILabWindow가 상속하는 예전 SDXL 생성 연쇄(참조 준비 → 의상 마스크·디자인 분석 → 신체 비교 → 자세 → 생성 →
    정밀화 → 8단계 승인 → 저장). 입구 start_legacy_generation을 부르는 곳이 없어 지금 화면에서는 돌지 않는다(0단계 A).
    메서드는 gui_main.py에서 글자 그대로 옮겼고, 앱 폴더 기준 경로만 APP_ROOT로 바꿨다.
    QMainWindow를 상속하는 이유: Qt 슬롯(@Slot)은 Qt 클래스 정의에 있어야 신호가 원래처럼 바로 전달된다
    (일반 믹스인에 두면 작업자 신호가 창에 닿지 않는 것을 3단계 시험에서 확인)."""

    def review_pose_reference(self, image_path: Path) -> None:
        """자세 원본과 수치를 공개하고 승인된 복사본만 보관한다."""
        try:
            review_candidate = load_pose_reference_candidate(image_path)
        except PoseReferenceValidationError as error:
            self.status_label.setText(
                f"상태: 자세 참조 입력 실패 ({error})"
            )
            QMessageBox.critical(self, "자세 참조 입력 실패", str(error))
            return

        dialog = PoseReferenceApprovalDialog(review_candidate, self)
        self.execute_approval_dialog(dialog)
        if dialog.is_approved:
            approved_pose_reference = approve_pose_reference_candidate(
                review_candidate
            )
            self.release_approved_pose_reference()
            self.release_approved_pose_estimation()
            self.approved_pose_reference = approved_pose_reference
            self.pose_estimation_button.setEnabled(True)
            self.pose_label.setText(
                "3. 자세 참조: "
                f"{image_path.name} (승인, "
                f"{approved_pose_reference.width}x"
                f"{approved_pose_reference.height}px)"
            )
            self.status_label.setText(
                "상태: 자세 참조 입력 승인 완료 - "
                "DWPose 관절 추출을 자동으로 시작합니다."
            )
            if self.workflow_context is not None and self.workflow_context.active:
                self.start_pose_reference_estimation()
        else:
            self.pause_generation_workflow(
                GenerationWorkflowStage.POSE_ESTIMATING,
                "자세 참조 입력 승인이 취소되었습니다.",
            )

        review_candidate.close()

    @Slot()
    def clear_pose_reference(self) -> None:
        """승인 자세 입력을 저장하지 않고 메모리에서 해제한다."""
        if self.pending_character_candidate is not None:
            QMessageBox.information(self, "안내", "현재 후보를 먼저 판단하세요.")
            return

        self.release_approved_garment_inputs()
        self.release_approved_pose_reference()
        self.release_approved_pose_estimation()
        self.selected_pose_path = None
        self.workflow_context = None
        self.pose_estimation_button.setEnabled(False)
        self.pose_label.setText("3. 자세 참조: 선택하지 않음")
        self.update_input_ready_status()

    def get_pose_fallback_settings(self) -> PoseFallbackSettings:
        """설정 파일의 저장 자세 폴백 수치를 하나의 계약 객체로 만든다."""
        current_dir = APP_ROOT
        if self.config is None:
            self.config = load_yaml(current_dir / "configs" / "animagine.yaml")

        fallback_config = self.config.get("pose_fallback", {})
        library_root = Path(str(fallback_config.get(
            "library_root",
            dev_str("genai_cache", "genai-lab/approved-poses"),
        )))
        if not library_root.is_absolute():
            library_root = current_dir / library_root

        return PoseFallbackSettings(
            library_root=library_root,
            enabled=bool(fallback_config.get("enabled", True)),
            default_pose_id=str(fallback_config.get(
                "default_pose_id", "last-approved"
            )),
            minimum_detected_joint_count=int(fallback_config.get(
                "minimum_detected_joint_count", 8
            )),
            require_shoulder=bool(fallback_config.get(
                "require_shoulder", True
            )),
            require_hip=bool(fallback_config.get("require_hip", True)),
            require_knee=bool(fallback_config.get("require_knee", True)),
            require_ankle=bool(fallback_config.get("require_ankle", True)),
            require_user_approval=bool(fallback_config.get(
                "require_user_approval", True
            )),
        )

    def get_pose_reference_estimation_settings(
        self,
    ) -> PoseReferenceEstimationSettings:
        """외부 자세와 원본 신체 자세가 공유하는 DWPose 실행 설정."""
        current_dir = APP_ROOT
        if self.config is None:
            self.config = load_yaml(current_dir / "configs" / "animagine.yaml")

        pose_config = self.config.get("pose_reference_estimation", {})
        runner_path = Path(str(pose_config.get(
            "runner_path", "scripts/pose_reference_runner.py"
        )))
        if not runner_path.is_absolute():
            runner_path = current_dir / runner_path

        return PoseReferenceEstimationSettings(
            python_executable=Path(str(pose_config.get(
                "python_executable",
                dev_str("genai_cache", "catvton-venv/Scripts/python.exe"),
            ))),
            runner_path=runner_path,
            temporary_root=Path(str(pose_config.get(
                "temporary_root", dev_str("genai_cache", "temp/pose-reference")
            ))),
            cache_dir=Path(str(pose_config.get(
                "cache_dir", dev_str("genai_cache", "huggingface")
            ))),
            timeout_seconds=int(pose_config.get("timeout_seconds", 600)),
            pose_device=str(pose_config.get("pose_device", "cpu")),
            minimum_pose_confidence=float(
                pose_config.get("minimum_pose_confidence", 0.30)
            ),
        )

    def offer_saved_pose_fallback(
        self,
        failure_reason: str,
        failed_source_image: Image.Image,
    ) -> tuple[str, str]:
        """검증된 마지막 승인 자세를 공개하고 승인되면 현재 자세로 교체한다."""
        settings = self.get_pose_fallback_settings()
        if not settings.enabled:
            return ("unavailable", "저장 자세 폴백이 설정에서 비활성화됨")

        try:
            saved_pose = load_default_approved_pose(settings)
        except PoseFallbackError as error:
            return ("unavailable", str(error))

        try:
            dialog = PoseFallbackApprovalDialog(
                failed_source_image=failed_source_image,
                saved_pose=saved_pose,
                failure_reason=failure_reason,
                parent=self,
            )
            self.execute_approval_dialog(dialog)
            if not dialog.is_approved:
                return ("rejected", "사용자가 저장 자세 폴백을 거절함")

            self.release_approved_pose_estimation()
            self.approved_pose_estimation = saved_pose.copy_approved_pose()
            self.pose_estimation_button.setEnabled(True)
            self.pose_label.setText(
                "3. 자세 참조: 저장 자세 승인 "
                f"{saved_pose.approved_pose.detected_joint_count}/18개"
            )
            self.status_label.setText(
                "상태: 저장 자세 폴백 승인 완료 - "
                f"ID={saved_pose.pose_id}, "
                f"관절={saved_pose.approved_pose.detected_joint_count}/18개, "
                f"SHA-256={saved_pose.control_map_sha256[:12]}, "
                "ControlNet 기준 후보 생성을 자동으로 이어갑니다."
            )
            return ("approved", "")
        finally:
            saved_pose.close()

    def save_last_approved_pose(
        self,
        approved_pose: PoseEstimationApprovedInput,
        source_preview_image: Image.Image,
    ) -> tuple[bool, str]:
        """현재 사용자 승인 자세를 다음 실패에 사용할 단일 슬롯에 저장한다."""
        settings = self.get_pose_fallback_settings()
        if not settings.enabled:
            return (False, "저장 자세 폴백이 설정에서 비활성화됨")

        try:
            digest = save_default_approved_pose(
                approved_pose=approved_pose,
                source_preview_image=source_preview_image,
                settings=settings,
            )
        except PoseFallbackError as error:
            return (False, str(error))

        return (True, digest)

    @Slot()
    def start_pose_reference_estimation(self) -> None:
        """승인 자세를 DWPose CPU 작업으로 1회 전달한다."""
        if (
            self.pose_estimation_worker_thread is not None
            and self.pose_estimation_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self, "안내", "현재 자세 관절을 추출하고 있습니다."
            )
            return

        if self.approved_pose_reference is None:
            QMessageBox.warning(
                self, "자세 입력 오류", "자세 이미지를 먼저 승인하세요."
            )
            return

        settings = self.get_pose_reference_estimation_settings()
        self.release_approved_pose_estimation()
        self.pose_estimation_button.setEnabled(False)
        self.status_label.setText("상태: DWPose 관절 추출 준비 중...")
        self.pose_estimation_worker_thread = QThread(self)
        self.pose_estimation_worker = PoseReferenceEstimationWorker(
            self.approved_pose_reference,
            settings,
        )
        self.pose_estimation_worker.moveToThread(
            self.pose_estimation_worker_thread
        )
        self.pose_estimation_worker_thread.started.connect(
            self.pose_estimation_worker.run
        )
        self.pose_estimation_worker.status_changed.connect(
            self.show_worker_status
        )
        self.pose_estimation_worker.completed.connect(
            self.pose_reference_estimation_completed
        )
        self.pose_estimation_worker.failed.connect(
            self.pose_reference_estimation_failed
        )
        self.pose_estimation_worker.completed.connect(
            self.pose_estimation_worker_thread.quit
        )
        self.pose_estimation_worker.failed.connect(
            self.pose_estimation_worker_thread.quit
        )
        self.pose_estimation_worker_thread.finished.connect(
            self.pose_estimation_worker.deleteLater
        )
        self.pose_estimation_worker_thread.finished.connect(
            self.pose_estimation_worker_thread.deleteLater
        )
        self.pose_estimation_worker_thread.finished.connect(
            self.clear_pose_estimation_worker
        )
        self.pose_estimation_worker_thread.finished.connect(
            self.resume_generation_workflow
        )
        self.pose_estimation_worker_thread.start()

    @Slot(object)
    def pose_reference_estimation_completed(
        self,
        review_candidate: PoseEstimationReviewCandidate,
    ) -> None:
        """DWPose 중간 결과 3개를 공개하고 사용자 승인을 받는다."""
        try:
            fallback_settings = self.get_pose_fallback_settings()
            quality = evaluate_pose_quality(
                review_candidate,
                fallback_settings,
            )
            if not quality.accepted:
                failure_reason = "; ".join(quality.rejection_reasons)
                fallback_status, fallback_details = (
                    self.offer_saved_pose_fallback(
                        failure_reason=failure_reason,
                        failed_source_image=review_candidate.source_image,
                    )
                )
                if fallback_status == "approved":
                    return

                self.pose_estimation_button.setEnabled(True)
                self.pause_generation_workflow(
                    GenerationWorkflowStage.POSE_ESTIMATING,
                    "DWPose 자세 품질 미달 및 저장 자세 미적용",
                )
                if fallback_status == "unavailable":
                    QMessageBox.warning(
                        self,
                        "저장 자세 폴백 불가",
                        f"요청 자세 실패: {failure_reason}\n\n"
                        f"폴백 불가: {fallback_details}\n\n"
                        "품질 기준을 통과한 자세를 1회 승인하면 이후 "
                        "마지막 승인 자세로 폴백할 수 있습니다.",
                    )

                return

            dialog = PoseEstimationApprovalDialog(review_candidate, self)
            self.execute_approval_dialog(dialog)
            if not dialog.is_approved:
                self.pose_estimation_button.setEnabled(True)
                self.pause_generation_workflow(
                    GenerationWorkflowStage.POSE_ESTIMATING,
                    "DWPose 관절 결과 승인이 취소되었습니다.",
                )
                return

            self.release_approved_pose_estimation()
            self.approved_pose_estimation = approve_pose_estimation_candidate(
                review_candidate
            )
            pose_saved, save_details = self.save_last_approved_pose(
                approved_pose=self.approved_pose_estimation,
                source_preview_image=review_candidate.source_image,
            )
            self.pose_estimation_button.setEnabled(True)
            self.pose_label.setText(
                "3. 자세 참조: 관절 승인 "
                f"{review_candidate.detected_joint_count}/18개"
            )
            self.status_label.setText(
                "상태: DWPose 관절 승인 완료 - "
                f"탐지={review_candidate.detected_joint_count}/18개, "
                f"누락={review_candidate.missing_joint_count}/18개, "
                f"시간={review_candidate.elapsed_seconds:.2f}초, "
                f"폴백 저장={'완료' if pose_saved else '실패'}, "
                f"저장 근거={save_details[:12] if pose_saved else save_details}, "
                "ControlNet 기준 후보 생성을 자동으로 이어갑니다."
            )
        finally:
            review_candidate.close()

    @Slot(str, str)
    def pose_reference_estimation_failed(
        self,
        message: str,
        details: str,
    ) -> None:
        """DWPose 실패 원인과 재시도 행동을 표시한다."""
        self.pose_estimation_button.setEnabled(True)
        if self.approved_pose_reference is not None:
            fallback_status, fallback_details = self.offer_saved_pose_fallback(
                failure_reason=message,
                failed_source_image=self.approved_pose_reference.image,
            )
            if fallback_status == "approved":
                return

            if fallback_status == "rejected":
                self.pause_generation_workflow(
                    GenerationWorkflowStage.POSE_ESTIMATING,
                    "저장 자세 폴백이 사용자에게 거절되었습니다.",
                )
                return
        else:
            fallback_details = "승인 자세 원본이 메모리에 없음"

        self.status_label.setText(f"상태: DWPose 관절 추출 실패 ({message})")
        self.pause_generation_workflow(
            GenerationWorkflowStage.POSE_ESTIMATING,
            f"DWPose 관절 추출 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("DWPose 관절 추출 실패")
        dialog.setText(message)
        dialog.setInformativeText(
            "승인 자세 이미지는 유지합니다. 다른 자세를 선택하거나 다시 실행하세요.\n"
            f"저장 자세 폴백 불가 사유: {fallback_details}"
        )
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_pose_estimation_worker(self) -> None:
        """종료된 DWPose 자세 작업 객체를 해제한다."""
        self.pose_estimation_worker = None
        self.pose_estimation_worker_thread = None

    def start_original_body_pose_estimation(self) -> None:
        """기준 캐릭터 자체를 기존 DWPose 실행기에 한 번 전달한다."""
        if (
            self.original_body_pose_worker_thread is not None
            and self.original_body_pose_worker_thread.isRunning()
        ):
            return

        if self.pending_clothing_base_candidate is None:
            self.pause_generation_workflow(
                GenerationWorkflowStage.POSE_ESTIMATING,
                "신체 복원용 DWPose 원본인 기준 캐릭터 후보가 없습니다.",
            )
            return

        self.release_original_body_pose()
        self.original_body_pose_worker_thread = QThread(self)
        self.original_body_pose_worker = OriginalBodyPoseEstimationWorker(
            self.pending_clothing_base_candidate.image,
            self.get_pose_reference_estimation_settings(),
        )
        self.original_body_pose_worker.moveToThread(
            self.original_body_pose_worker_thread
        )
        self.original_body_pose_worker_thread.started.connect(
            self.original_body_pose_worker.run
        )
        self.original_body_pose_worker.status_changed.connect(
            self.show_worker_status
        )
        self.original_body_pose_worker.completed.connect(
            self.original_body_pose_estimation_completed
        )
        self.original_body_pose_worker.failed.connect(
            self.original_body_pose_estimation_failed
        )
        self.original_body_pose_worker.completed.connect(
            self.original_body_pose_worker_thread.quit
        )
        self.original_body_pose_worker.failed.connect(
            self.original_body_pose_worker_thread.quit
        )
        self.original_body_pose_worker_thread.finished.connect(
            self.original_body_pose_worker.deleteLater
        )
        self.original_body_pose_worker_thread.finished.connect(
            self.original_body_pose_worker_thread.deleteLater
        )
        self.original_body_pose_worker_thread.finished.connect(
            self.clear_original_body_pose_worker
        )
        self.original_body_pose_worker_thread.finished.connect(
            self.resume_generation_workflow
        )
        self.original_body_pose_worker_thread.start()

    @Slot(object)
    def original_body_pose_estimation_completed(
        self,
        review_candidate: PoseEstimationReviewCandidate,
    ) -> None:
        """원본 신체 자세의 수치·그림을 공개하고 별도 상태로 승인한다."""
        try:
            if self.pending_clothing_base_candidate is None:
                raise OriginalBodyPoseError(
                    "DWPose 완료 전에 기준 캐릭터 후보가 해제되었습니다."
                )

            quality = evaluate_pose_quality(
                review_candidate,
                self.get_pose_fallback_settings(),
            )
            if not quality.accepted:
                reason = "; ".join(quality.rejection_reasons)
                self.pause_generation_workflow(
                    GenerationWorkflowStage.POSE_ESTIMATING,
                    f"기준 캐릭터 DWPose 품질 미달: {reason}",
                )
                QMessageBox.warning(
                    self,
                    "기준 캐릭터 DWPose 품질 미달",
                    f"외부 저장 자세로 대체하지 않습니다.\n\n{reason}",
                )
                return

            dialog = PoseEstimationApprovalDialog(
                review_candidate,
                self,
                purpose="original_body",
            )
            self.execute_approval_dialog(dialog)
            if not dialog.is_approved:
                self.pause_generation_workflow(
                    GenerationWorkflowStage.POSE_ESTIMATING,
                    "기준 캐릭터 신체 복원용 DWPose 승인이 취소되었습니다.",
                )
                return

            self.release_original_body_pose()
            self.original_body_pose = approve_original_body_pose(
                self.pending_clothing_base_candidate.image,
                review_candidate,
                self.get_pose_fallback_settings(),
            )
            self.status_label.setText(
                "상태: 기준 캐릭터 신체 복원용 DWPose 승인 완료 - "
                f"관절={review_candidate.detected_joint_count}/18개, "
                f"필수 그룹={quality.required_group_pass_count}/"
                f"{quality.required_group_count}, "
                f"뼈대={quality.non_black_pixel_count:,}px, "
                f"시간={review_candidate.elapsed_seconds:.2f}초, "
                "외부 자세와 분리 보관, ControlNet·Diffusion 호출=0회"
            )
        except OriginalBodyPoseError as error:
            self.release_original_body_pose()
            self.pause_generation_workflow(
                GenerationWorkflowStage.POSE_ESTIMATING,
                str(error),
            )
            QMessageBox.critical(self, "기준 캐릭터 DWPose 승인 실패", str(error))
        finally:
            review_candidate.close()

    @Slot(str, str)
    def original_body_pose_estimation_failed(
        self,
        message: str,
        details: str,
    ) -> None:
        """원본 자세 실패를 외부 저장 자세로 숨기지 않고 중단한다."""
        self.release_original_body_pose()
        self.pause_generation_workflow(
            GenerationWorkflowStage.POSE_ESTIMATING,
            f"기준 캐릭터 DWPose 추출 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("기준 캐릭터 DWPose 추출 실패")
        dialog.setText(message)
        dialog.setInformativeText(
            "신체 복원 비율을 다른 자세로 바꾸지 않기 위해 저장 자세 폴백은 사용하지 않습니다."
        )
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_original_body_pose_worker(self) -> None:
        self.original_body_pose_worker = None
        self.original_body_pose_worker_thread = None

    def start_outfit_region_preparation(self, image_path: Path) -> None:
        """의상 이미지를 정규화하고 자동 위치 탐지를 별도 작업으로 시작한다."""
        if (
            self.outfit_worker_thread is not None
            and self.outfit_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "의상 영역을 자동 탐지하고 있습니다.",
            )
            return

        self.release_clothing_mask_state()
        self.pending_outfit_path = image_path
        self.outfit_path = None
        self.clothing_region_candidates = ()
        self.clothing_source_size = None
        self.clothing_region_measurements = ()
        self.generate_button.setEnabled(False)
        self.outfit_label.setText(
            f"2. 의상 참조: {image_path.name} (영역 확인 중)"
        )
        self.status_label.setText("상태: 의상 영역 자동 탐지 준비 중...")

        current_dir = APP_ROOT
        if self.config is None:
            self.config = load_yaml(current_dir / "configs" / "animagine.yaml")

        detection_config = self.config.get("clothing_preparation", {})
        detection_settings = ClothingDetectionSettings(
            model_id=str(
                detection_config.get(
                    "detector_model_id",
                    "IDEA-Research/grounding-dino-tiny",
                )
            ),
            cache_dir=Path(
                str(
                    detection_config.get(
                        "cache_dir",
                        dev_str("genai_cache", "huggingface"),
                    )
                )
            ),
            inference_device=str(
                detection_config.get("inference_device", "cpu")
            ),
            box_threshold=float(
                detection_config.get("box_threshold", 0.30)
            ),
            text_threshold=float(
                detection_config.get("text_threshold", 0.25)
            ),
            minimum_area_ratio=float(
                detection_config.get("minimum_area_ratio", 0.02)
            ),
            maximum_area_ratio=float(
                detection_config.get("maximum_area_ratio", 0.95)
            ),
        )

        self.outfit_worker_thread = QThread(self)
        self.outfit_worker = ClothingRegionDetectionWorker(
            image_path=image_path,
            settings=detection_settings,
        )
        self.outfit_worker.moveToThread(self.outfit_worker_thread)
        self.outfit_worker_thread.started.connect(self.outfit_worker.run)
        self.outfit_worker.status_changed.connect(self.show_worker_status)
        self.outfit_worker.completed.connect(
            self.outfit_region_preparation_completed
        )
        self.outfit_worker.failed.connect(self.outfit_region_preparation_failed)
        self.outfit_worker.completed.connect(self.outfit_worker_thread.quit)
        self.outfit_worker.failed.connect(self.outfit_worker_thread.quit)
        self.outfit_worker_thread.finished.connect(
            self.outfit_worker.deleteLater
        )
        self.outfit_worker_thread.finished.connect(
            self.outfit_worker_thread.deleteLater
        )
        self.outfit_worker_thread.finished.connect(self.clear_outfit_worker)
        self.outfit_worker_thread.start()

    @Slot(object, object, str)
    def outfit_region_preparation_completed(
        self,
        normalized_source: NormalizedClothingSource,
        detection_result: ClothingRegionDetectionResult | None,
        detection_warning: str,
    ) -> None:
        """승인된 의상 위치를 SAM2 마스크 후보 생성 단계에 전달한다."""
        review_dialog = ClothingRegionReviewDialog(
            normalized_source=normalized_source,
            detection_result=detection_result,
            detection_warning=detection_warning,
            parent=self,
        )
        self.execute_approval_dialog(review_dialog)
        selected_candidates = review_dialog.selected_candidates
        if not selected_candidates or self.pending_outfit_path is None:
            normalized_source.image.close()
            self.pending_outfit_path = None
            self.outfit_path = None
            self.clothing_region_candidates = ()
            self.clothing_source_size = None
            self.clothing_region_measurements = ()
            self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
            self.status_label.setText("상태: 의상 영역 승인이 취소되었습니다.")
            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_MASKING,
                "의상 영역 승인이 취소되었습니다.",
            )
            self.generate_button.setEnabled(
                self.approved_reference_image is not None
            )
            return

        measurements = tuple(
            measure_clothing_region(candidate, normalized_source.image.size)
            for candidate in selected_candidates
        )
        self.outfit_path = str(self.pending_outfit_path)
        self.clothing_region_candidates = selected_candidates
        self.clothing_source_size = normalized_source.image.size
        self.clothing_region_measurements = measurements
        self.pending_clothing_source = normalized_source
        self.pending_outfit_path = None
        self.generate_button.setEnabled(False)
        self.outfit_label.setText(
            f"2. 의상 참조: {Path(self.outfit_path).name} "
            f"(영역 {len(selected_candidates)}개, 마스크 생성 중)"
        )
        self.start_clothing_mask_extraction(
            normalized_source,
            selected_candidates,
        )

    def read_clothing_mask_settings(self) -> ClothingMaskExtractionSettings:
        """참조 의상과 기준 캐릭터 선택이 같은 SAM2 설정을 사용한다."""
        current_dir = APP_ROOT
        if self.config is None:
            self.config = load_yaml(current_dir / "configs" / "animagine.yaml")

        mask_config = self.config.get("clothing_mask_extraction", {})
        return ClothingMaskExtractionSettings(
            model_id=str(
                mask_config.get("model_id", "facebook/sam2.1-hiera-tiny")
            ),
            cache_dir=Path(
                str(mask_config.get("cache_dir", dev_str("genai_cache", "huggingface")))
            ),
            inference_device=str(mask_config.get("inference_device", "cpu")),
            maximum_candidate_count=int(
                mask_config.get("maximum_candidate_count", 3)
            ),
            maximum_region_count=int(
                mask_config.get("maximum_region_count", 8)
            ),
            alpha_empty_probability=float(
                mask_config.get("alpha_empty_probability", 0.01)
            ),
            alpha_solid_probability=float(
                mask_config.get("alpha_solid_probability", 0.99)
            ),
        )

    def start_clothing_mask_extraction(
        self,
        normalized_source: NormalizedClothingSource,
        approved_regions: tuple[ClothingRegionCandidate, ...],
    ) -> None:
        """승인 영역 최대 8개를 입력으로 SAM2 후보 생성을 시작한다."""
        mask_settings = self.read_clothing_mask_settings()
        self.mask_worker_thread = QThread(self)
        self.mask_worker = ClothingMaskExtractionWorker(
            normalized_source=normalized_source,
            approved_regions=approved_regions,
            settings=mask_settings,
        )
        self.mask_worker.moveToThread(self.mask_worker_thread)
        self.mask_worker_thread.started.connect(self.mask_worker.run)
        self.mask_worker.status_changed.connect(self.show_worker_status)
        self.mask_worker.completed.connect(self.clothing_mask_extraction_completed)
        self.mask_worker.failed.connect(self.clothing_mask_extraction_failed)
        self.mask_worker.completed.connect(self.mask_worker_thread.quit)
        self.mask_worker.failed.connect(self.mask_worker_thread.quit)
        self.mask_worker_thread.finished.connect(self.mask_worker.deleteLater)
        self.mask_worker_thread.finished.connect(
            self.mask_worker_thread.deleteLater
        )
        self.mask_worker_thread.finished.connect(self.clear_mask_worker)
        self.mask_worker_thread.start()

    @Slot(object)
    def clothing_mask_extraction_completed(
        self,
        extraction_result: ClothingMaskExtractionResult,
    ) -> None:
        """영역별 SAM2 후보를 받고 합친 마스크의 최종 승인을 받는다."""
        normalized_source = self.pending_clothing_source
        if normalized_source is None:
            self.close_extraction_result_masks(extraction_result)
            return

        review_dialog = ClothingMaskReviewDialog(
            normalized_source=normalized_source,
            extraction_result=extraction_result,
            parent=self,
        )
        self.execute_approval_dialog(review_dialog)
        selected_candidates = review_dialog.selected_candidates
        if not selected_candidates:
            retry_requested = review_dialog.retry_region_selection
            self.release_clothing_mask_state(extraction_result)
            self.outfit_path = None
            self.clothing_region_candidates = ()
            self.clothing_source_size = None
            self.clothing_region_measurements = ()
            self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
            self.generate_button.setEnabled(
                self.approved_reference_image is not None
            )
            if retry_requested:
                self.status_label.setText(
                    "상태: 의상 위치 재선택 요청 - 의상 이미지를 다시 선택하세요."
                )
            else:
                self.status_label.setText("상태: 의상 마스크 선택 취소")

            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_MASKING,
                "의상 마스크 후보 선택이 완료되지 않았습니다.",
            )
            return

        combined_mask = combine_clothing_mask_candidates(
            selected_candidates,
            normalized_source.image.size,
        )
        combined_review_dialog = ClothingCombinedMaskReviewDialog(
            normalized_source=normalized_source,
            combined_mask=combined_mask,
            parent=self,
        )
        self.execute_approval_dialog(combined_review_dialog)
        if not combined_review_dialog.approved:
            retry_requested = combined_review_dialog.retry_region_selection
            combined_mask.mask_image.close()
            self.release_clothing_mask_state(extraction_result)
            self.outfit_path = None
            self.clothing_region_candidates = ()
            self.clothing_source_size = None
            self.clothing_region_measurements = ()
            self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
            self.generate_button.setEnabled(
                self.approved_reference_image is not None
            )
            self.status_label.setText(
                "상태: 의상 영역 재선택 요청 - 의상 이미지를 다시 선택하세요."
                if retry_requested
                else "상태: 합친 의상 마스크 승인 취소"
            )
            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_MASKING,
                "합친 의상 마스크 승인이 완료되지 않았습니다.",
            )
            return

        pixel_config = self.config.get("clothing_pixel_extraction", {})
        pixel_settings = ClothingPixelExtractionSettings(
            maximum_hole_area_pixels=int(
                pixel_config.get("maximum_hole_area_pixels", 4096)
            ),
            maximum_hole_area_ratio=float(
                pixel_config.get("maximum_hole_area_ratio", 0.0025)
            ),
            maximum_rgb_distance=float(
                pixel_config.get("maximum_rgb_distance", 36.0)
            ),
            white_clothing_luminance=float(
                pixel_config.get("white_clothing_luminance", 200.0)
            ),
            maximum_white_luminance_difference=float(
                pixel_config.get(
                    "maximum_white_luminance_difference",
                    48.0,
                )
            ),
        )
        try:
            pixel_extraction_candidate = extract_clothing_pixels(
                normalized_source,
                combined_mask,
                pixel_settings,
            )
        except Exception as error:
            combined_mask.mask_image.close()
            self.release_clothing_mask_state(extraction_result)
            self.outfit_path = None
            self.clothing_region_candidates = ()
            self.clothing_source_size = None
            self.clothing_region_measurements = ()
            self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
            self.generate_button.setEnabled(
                self.approved_reference_image is not None
            )
            self.status_label.setText(
                f"상태: 원본 의상 픽셀 추출 실패 ({error})"
            )
            QMessageBox.critical(
                self,
                "원본 의상 픽셀 추출 실패",
                str(error),
            )
            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_MASKING,
                f"원본 의상 픽셀 추출 실패: {error}",
            )
            return

        pixel_review_dialog = ClothingPixelExtractionReviewDialog(
            normalized_source=normalized_source,
            approved_mask=combined_mask,
            extraction_candidate=pixel_extraction_candidate,
            extraction_settings=pixel_settings,
            parent=self,
        )
        self.execute_approval_dialog(pixel_review_dialog)
        if not pixel_review_dialog.approved:
            retry_requested = pixel_review_dialog.retry_mask_selection
            pixel_extraction_candidate.extracted_image.close()
            pixel_extraction_candidate.clothing_mask.close()
            combined_mask.mask_image.close()
            self.release_clothing_mask_state(extraction_result)
            self.outfit_path = None
            self.clothing_region_candidates = ()
            self.clothing_source_size = None
            self.clothing_region_measurements = ()
            self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
            self.generate_button.setEnabled(
                self.approved_reference_image is not None
            )
            self.status_label.setText(
                "상태: 의상 마스크 재선택 요청 - 의상 이미지를 다시 선택하세요."
                if retry_requested
                else "상태: 원본 의상 픽셀 추출 승인 취소"
            )
            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_MASKING,
                "원본 의상 픽셀 추출 승인이 완료되지 않았습니다.",
            )
            return

        selected_candidate_ids = {id(candidate) for candidate in selected_candidates}
        selected_region_groups = []
        for region_group in extraction_result.region_groups:
            selected_candidate = next(
                candidate
                for candidate in region_group.candidates
                if id(candidate) in selected_candidate_ids
            )
            for candidate in region_group.candidates:
                if candidate is not selected_candidate:
                    candidate.mask_image.close()

            selected_region_groups.append(
                replace(region_group, candidates=(selected_candidate,))
            )

        self.selected_clothing_mask = combined_mask
        self.pending_clothing_extraction = pixel_extraction_candidate
        self.clothing_mask_result = replace(
            extraction_result,
            region_groups=tuple(selected_region_groups),
        )
        self.outfit_label.setText(
            f"2. 의상 참조: {Path(self.outfit_path).name} "
            f"(원본 픽셀 추출 승인, RGB 보존 "
            f"{pixel_extraction_candidate.original_pixel_preservation_percent:.3f}%)"
        )
        self.generate_button.setEnabled(False)
        self.status_label.setText(
            "상태: 원본 의상 픽셀 추출 승인 완료 - "
            f"영역={combined_mask.source_region_count}개, "
            f"알파 픽셀="
            f"{pixel_extraction_candidate.selected_alpha_pixel_count:,}개, "
            f"반투명 경계="
            f"{pixel_extraction_candidate.soft_edge_pixel_count:,}개, "
            f"공백 복원="
            f"{pixel_extraction_candidate.filled_hole_count}개/"
            f"{pixel_extraction_candidate.filled_hole_pixel_count:,}픽셀, "
            "WD14 디자인 분석을 시작합니다."
        )
        self.start_clothing_design_analysis()

    @Slot(str, str)
    def clothing_mask_extraction_failed(
        self,
        message: str,
        details: str,
    ) -> None:
        """SAM2 실패 원인과 상세 로그를 표시하고 의상 생성을 차단한다."""
        self.release_clothing_mask_state()
        self.outfit_path = None
        self.clothing_region_candidates = ()
        self.clothing_source_size = None
        self.clothing_region_measurements = ()
        self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
        self.generate_button.setEnabled(
            self.approved_reference_image is not None
        )
        self.status_label.setText(f"상태: SAM2 의상 마스크 생성 실패 ({message})")
        self.pause_generation_workflow(
            GenerationWorkflowStage.CLOTHING_MASKING,
            f"SAM2 의상 마스크 생성 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("SAM2 의상 마스크 생성 실패")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_mask_worker(self) -> None:
        """종료된 SAM2 작업 객체를 해제한다."""
        self.mask_worker = None
        self.mask_worker_thread = None

    def start_clothing_design_analysis(self) -> None:
        """승인된 픽셀 추출본을 WD14 CPU 작업으로 최대 1회 전달한다."""
        extraction_candidate = self.pending_clothing_extraction
        if extraction_candidate is None:
            QMessageBox.critical(
                self,
                "WD14 입력 오류",
                "승인된 원본 의상 픽셀 추출본이 없습니다.",
            )
            return

        if (
            self.design_worker_thread is not None
            and self.design_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "WD14 의상 디자인을 이미 분석하고 있습니다.",
            )
            return

        design_config = self.config.get("clothing_design_analysis", {})
        design_settings = ClothingDesignAnalysisSettings(
            model_id=str(
                design_config.get(
                    "model_id",
                    "SmilingWolf/wd-vit-tagger-v3",
                )
            ),
            cache_dir=Path(
                str(
                    design_config.get(
                        "cache_dir",
                        dev_str("genai_cache", "huggingface"),
                    )
                )
            ),
            model_filename=str(
                design_config.get("model_filename", "model.onnx")
            ),
            label_filename=str(
                design_config.get(
                    "label_filename",
                    "selected_tags.csv",
                )
            ),
            execution_provider=str(
                design_config.get(
                    "execution_provider",
                    "CPUExecutionProvider",
                )
            ),
            score_threshold=float(
                design_config.get("score_threshold", 0.35)
            ),
            maximum_tag_count=int(
                design_config.get("maximum_tag_count", 30)
            ),
            detail_maximum_views=design_config.get('detail_maximum_views', 3),
            detail_timeout_seconds=float(design_config.get('detail_timeout_seconds', 120)),
        )
        self.generate_button.setEnabled(False)
        self.design_worker_thread = QThread(self)
        self.design_worker = ClothingDesignAnalysisWorker(
            extraction_candidate,
            design_settings,
        )
        self.design_worker.moveToThread(self.design_worker_thread)
        self.design_worker_thread.started.connect(self.design_worker.run)
        self.design_worker.status_changed.connect(self.show_worker_status)
        self.design_worker.completed.connect(
            self.clothing_design_analysis_completed
        )
        self.design_worker.failed.connect(
            self.clothing_design_analysis_failed
        )
        self.design_worker.completed.connect(self.design_worker_thread.quit)
        self.design_worker.failed.connect(self.design_worker_thread.quit)
        self.design_worker_thread.finished.connect(
            self.design_worker.deleteLater
        )
        self.design_worker_thread.finished.connect(
            self.design_worker_thread.deleteLater
        )
        self.design_worker_thread.finished.connect(self.clear_design_worker)
        self.design_worker_thread.finished.connect(
            self.resume_generation_workflow
        )
        self.design_worker_thread.start()

    @Slot(object)
    def clothing_design_analysis_completed(
        self,
        analysis_result: ClothingDesignAnalysisResult,
    ) -> None:
        """WD14 일반 태그를 공개하고 사용자 포함·제외 결과를 확정한다."""
        extraction_candidate = self.pending_clothing_extraction
        if extraction_candidate is None:
            return

        review_dialog = ClothingDesignAnalysisReviewDialog(
            extraction_candidate=extraction_candidate,
            analysis_result=analysis_result,
            parent=self,
        )
        self.execute_approval_dialog(review_dialog)
        if not review_dialog.approved:
            self.outfit_path = None
            self.pending_outfit_path = None
            self.release_clothing_mask_state()
            self.clothing_region_candidates = ()
            self.clothing_source_size = None
            self.clothing_region_measurements = ()
            self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
            self.generate_button.setEnabled(
                self.approved_reference_image is not None
            )
            self.status_label.setText("상태: WD14 의상 분석 승인 취소")
            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_ANALYZING,
                "WD14 의상 디자인 분석 승인이 취소되었습니다.",
            )
            return

        approved_tag_names = review_dialog.approved_tag_names
        self.clothing_design_result = analysis_result
        self.approved_garment_detail_tags = review_dialog.approved_detail_tag_names
        self.approved_garment_topology = review_dialog.approved_garment_topology
        self.confirmed_clothing_design = ClothingDesignSummary(
            dominant_rgb_colors=(),
            design_tags=approved_tag_names,
            unknown_details=(
                ()
                if approved_tag_names
                else ("WD14 승인 태그 0개",)
            ),
        )
        self.outfit_label.setText(
            f"2. 의상 참조: {Path(self.outfit_path).name} "
            f"(WD14 태그 {len(approved_tag_names)}개 승인)"
        )
        self.generate_button.setEnabled(
            self.approved_reference_image is not None
            and not (
                self.workflow_context is not None
                and self.workflow_context.active
            )
        )
        self.release_confirmed_character_body_comparison()
        self.body_comparison_clothing_category = None
        self.body_comparison_button.setEnabled(False)
        self.status_label.setText(
            "상태: WD14 의상 디자인 분석 승인 완료 - "
            f"후보={len(analysis_result.tag_candidates)}개, "
            f"승인={len(approved_tag_names)}개, "
            f"기준={analysis_result.score_threshold * 100.0:.1f}%, "
            f"시간={analysis_result.elapsed_seconds:.2f}초, "
            "다음 자동 단계를 준비합니다."
        )

    @Slot(str, str)
    def clothing_design_analysis_failed(
        self,
        message: str,
        details: str,
    ) -> None:
        """WD14 실패 원인과 재시도 행동을 표시하고 CatVTON을 차단한다."""
        self.generate_button.setEnabled(False)
        self.status_label.setText(f"상태: WD14 의상 디자인 분석 실패 ({message})")
        self.pause_generation_workflow(
            GenerationWorkflowStage.CLOTHING_ANALYZING,
            f"WD14 의상 디자인 분석 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("WD14 의상 디자인 분석 실패")
        dialog.setText(message)
        dialog.setInformativeText(
            "승인된 추출 의상은 메모리에 유지합니다. "
            "의상 이미지를 다시 선택하면 처음부터 재시도할 수 있습니다."
        )
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_design_worker(self) -> None:
        """종료된 WD14 작업 객체를 해제한다."""
        self.design_worker = None
        self.design_worker_thread = None

    def resolve_body_comparison_clothing_category(
        self,
    ) -> ClothingCategory:
        """없어진 화면 분류값을 현재 승인 의상 태그로 계산한다."""
        category = self.body_comparison_clothing_category
        if isinstance(category, ClothingCategory):
            return category

        design = self.confirmed_clothing_design
        category = resolve_clothing_category_from_tags(
            getattr(design, "design_tags", ())
        )
        if category is None:
            raise ValueError(
                "승인된 의상 태그에서 상의·하의·드레스 범위를 확정할 수 없습니다. "
                "현재 의상 분석을 다시 검토하세요."
            )

        return category

    @Slot()
    def review_target_character_masks(
        self, source: Image.Image,
    ) -> ApprovedTargetMasks | None:
        """기준 후보의 실제 교체 영역과 특수 보호를 승인받는다."""
        dialog = TargetMaskReviewDialog(
            source, self.read_clothing_mask_settings(),
            ClothingRegionReviewDialog, ClothingMaskReviewDialog,
            ClothingMaskExtractionWorker, create_pil_image_pixmap, self,
        )
        try:
            accepted = self.execute_approval_dialog(dialog)
            if accepted == QDialog.DialogCode.Accepted and dialog.approved_masks:
                return dialog.approved_masks.copy()

            return None
        finally:
            dialog.close_images()

    def start_character_body_comparison(self) -> None:
        """승인 캐릭터에 SCHP·DensePose·DWPose 신체 비교를 시작한다."""
        if self.approval_dialog_open:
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

        if self.pending_clothing_base_candidate is None:
            QMessageBox.warning(
                self,
                "신체 비교 입력 오류",
                "의상 적용 전 기준 후보 이미지를 먼저 생성하세요.",
            )
            return

        if self.confirmed_clothing_design is None or self.outfit_path is None:
            QMessageBox.warning(
                self,
                "신체 비교 입력 오류",
                "의상 픽셀 추출과 WD14 태그 승인을 먼저 완료하세요.",
            )
            return

        if self.pending_clothing_extraction is None:
            QMessageBox.warning(
                self,
                "신체 비교 입력 오류",
                "승인된 의상 픽셀 추출본이 없습니다.",
            )
            return

        current_dir = APP_ROOT
        if self.config is None:
            self.config = load_yaml(current_dir / "configs" / "animagine.yaml")

        body_config = self.config.get("character_body_comparison", {})
        runner_path = Path(str(body_config.get(
            "runner_path",
            "scripts/body_comparison_runner.py",
        )))
        if not runner_path.is_absolute():
            runner_path = current_dir / runner_path

        comparison_settings = CharacterBodyComparisonSettings(
            python_executable=Path(str(body_config.get(
                "python_executable",
                dev_str("genai_cache", "catvton-venv/Scripts/python.exe"),
            ))),
            repository_path=Path(str(body_config.get(
                "repository_path",
                dev_str("genai_cache", "tools/CatVTON"),
            ))),
            runner_path=runner_path,
            temporary_root=Path(str(body_config.get(
                "temporary_root",
                dev_str("genai_cache", "temp/body-comparison"),
            ))),
            cache_dir=Path(str(body_config.get(
                "cache_dir",
                dev_str("genai_cache", "huggingface"),
            ))),
            width=int(body_config.get("width", 576)),
            height=int(body_config.get("height", 1024)),
            timeout_seconds=int(body_config.get("timeout_seconds", 1800)),
            mask_expansion_ratio=float(
                body_config.get("mask_expansion_ratio", 0.01)
            ),
            minimum_mask_expansion_pixels=int(
                body_config.get("minimum_mask_expansion_pixels", 5)
            ),
            maximum_mask_expansion_pixels=int(
                body_config.get("maximum_mask_expansion_pixels", 15)
            ),
            mask_closing_radius_pixels=int(
                body_config.get("mask_closing_radius_pixels", 2)
            ),
            foreground_model_id=str(
                body_config.get("foreground_model_id", "isnet-anime")
            ),
            foreground_expansion_pixels=int(
                body_config.get("foreground_expansion_pixels", 15)
            ),
        )

        clothing_config = self.config.get("clothing_try_on", {})
        preflight_settings = CatVTONPreflightSettings(
            python_executable=Path(str(clothing_config["python_executable"])),
            repository_path=Path(str(clothing_config["repository_path"])),
            runner_path=current_dir / "scripts" / "catvton_preflight_runner.py",
            temporary_root=Path(str(clothing_config["temporary_root"])),
            cache_dir=Path(str(clothing_config["cache_dir"])),
            width=int(clothing_config["width"]),
            height=int(clothing_config["height"]),
            timeout_seconds=int(clothing_config["timeout_seconds"]),
            mask_blur_factor=int(clothing_config.get("mask_blur_factor", 9)),
        )
        approved_target_masks = self.review_target_character_masks(
            self.pending_clothing_base_candidate.image,
        )
        if approved_target_masks is None:
            self.pause_generation_workflow(
                GenerationWorkflowStage.BODY_MASKING,
                "기존 의상·특수 보호 선택을 취소했습니다. 다시 시도할 수 있습니다.",
            )
            return

        try:
            clothing_category = (
                self.resolve_body_comparison_clothing_category()
            )
            clothing_type = find_catvton_clothing_type(clothing_category)
        except BaseException:
            approved_target_masks.close()
            raise

        preflight_clothing_input = ClothingReferenceInput(
            image_path=Path(self.outfit_path),
            category=clothing_category,
            approved_image=(
                self.pending_clothing_extraction.extracted_image.copy()
            ),
        )

        self.release_confirmed_character_body_comparison()
        self.body_comparison_clothing_category = clothing_category
        self.generate_button.setEnabled(False)
        self.body_comparison_button.setEnabled(False)
        self.body_comparison_worker_thread = QThread(self)
        self.body_comparison_worker = CharacterBodyComparisonWorker(
            character_image=self.pending_clothing_base_candidate.image,
            clothing_type=clothing_type,
            settings=comparison_settings,
            clothing_reference_input=preflight_clothing_input,
            preflight_settings=preflight_settings,
            approved_target_masks=approved_target_masks,
        )
        approved_target_masks.close()
        self.body_comparison_worker.moveToThread(
            self.body_comparison_worker_thread
        )
        self.body_comparison_worker_thread.started.connect(
            self.body_comparison_worker.run
        )
        self.body_comparison_worker.status_changed.connect(
            self.show_worker_status
        )
        self.body_comparison_worker.completed.connect(
            self.character_body_comparison_completed
        )
        self.body_comparison_worker.failed.connect(
            self.character_body_comparison_failed
        )
        self.body_comparison_worker.completed.connect(
            self.body_comparison_worker_thread.quit
        )
        self.body_comparison_worker.failed.connect(
            self.body_comparison_worker_thread.quit
        )
        self.body_comparison_worker_thread.finished.connect(
            self.body_comparison_worker.deleteLater
        )
        self.body_comparison_worker_thread.finished.connect(
            self.body_comparison_worker_thread.deleteLater
        )
        self.body_comparison_worker_thread.finished.connect(
            self.clear_body_comparison_worker
        )
        self.body_comparison_worker_thread.finished.connect(
            self.resume_generation_workflow
        )
        self.body_comparison_worker_thread.start()

    @Slot(object)
    def character_body_comparison_completed(
        self,
        completed_result: object,
    ) -> None:
        """신체 마스크와 CatVTON 실제 전처리 입력을 공개하고 승인받는다."""
        comparison_candidate, input_snapshot, preflight_candidate = completed_result
        comparison_dialog = CharacterBodyComparisonReviewDialog(
            comparison_candidate,
            input_snapshot,
            preflight_candidate,
            self,
        )
        try:
            self.execute_approval_dialog(comparison_dialog)
            if not comparison_dialog.approved:
                self.release_confirmed_character_body_comparison()
                self.generate_button.setEnabled(False)
                self.body_comparison_button.setEnabled(True)
                self.pause_generation_workflow(
                    GenerationWorkflowStage.BODY_MASKING,
                    "Human-Agnostic Image와 변경 영역 승인이 취소되었습니다.",
                )
                return

            mask_refinement = comparison_candidate.mask_refinement
            agnostic_candidate = comparison_candidate.human_agnostic_candidate
            self.release_confirmed_character_body_comparison()
            self.confirmed_character_body_comparison = (
                ConfirmedCharacterBodyComparison(
                    clothing_type=find_catvton_clothing_type(
                        self.body_comparison_clothing_category
                    ),
                    approved_human_agnostic_image=(
                        agnostic_candidate.neutralized_image.copy()
                    ),
                    approved_change_mask=mask_refinement.safe_change_mask.copy(),
                    approved_composite_mask=(
                        comparison_candidate.automatic_mask_repair
                        .composite_mask.copy()
                        if comparison_candidate.automatic_mask_repair is not None
                        else mask_refinement.safe_change_mask.copy()
                    ),
                    approved_model_mask=(
                        preflight_candidate.model_mask_image.copy()
                    ),
                    neutral_rgb=agnostic_candidate.neutral_rgb,
                    neutralized_pixel_count=agnostic_candidate.neutralized_pixel_count,
                    neutralized_percent=agnostic_candidate.neutralized_percent,
                    raw_mask_coverage_percent=agnostic_candidate.raw_mask_coverage_percent,
                    outside_foreground_pixel_count=(
                        comparison_candidate.clothing_removal_verification
                        .outside_foreground_pixel_count
                    ),
                    outside_foreground_percent=(
                        comparison_candidate.clothing_removal_verification
                        .outside_foreground_percent
                    ),
                    remaining_clothing_pixel_count=(
                        comparison_candidate.clothing_removal_verification
                        .remaining_clothing_pixel_count
                    ),
                    clothing_removal_percent=(
                        comparison_candidate.clothing_removal_verification
                        .removal_percent
                    ),
                    changed_pixel_count_outside_mask=agnostic_candidate.changed_pixel_count_outside_mask,
                    expansion_radius_pixels=(
                        mask_refinement.expansion_radius_pixels
                    ),
                    closing_radius_pixels=mask_refinement.closing_radius_pixels,
                    attempted_protected_overlap_pixels=(
                        mask_refinement.attempted_protected_overlap_pixels
                    ),
                    safe_change_pixel_count=(
                        mask_refinement.safe_change_pixel_count
                    ),
                    safe_change_percent=mask_refinement.safe_change_percent,
                    model_ids=comparison_candidate.model_ids,
                    preflight_person_sha256=preflight_candidate.person_sha256,
                    preflight_binary_mask_sha256=(
                        preflight_candidate.binary_mask_sha256
                    ),
                    preflight_model_mask_sha256=(
                        preflight_candidate.model_mask_sha256
                    ),
                    preflight_clothing_sha256=(
                        preflight_candidate.clothing_sha256
                    ),
                    preflight_protected_overlap_pixel_count=(
                        preflight_candidate.protected_overlap_pixel_count
                    ),
                    preflight_outside_foreground_pixel_count=(
                        preflight_candidate.outside_foreground_pixel_count
                    ),
                    preflight_soft_overlap_pixel_count=(
                        preflight_candidate.soft_overlap_pixel_count
                    ),
                    preflight_hard_overlap_pixel_count=(
                        preflight_candidate.hard_overlap_pixel_count
                    ),
                    preflight_removed_pixel_count=(
                        preflight_candidate.removed_pixel_count
                    ),
                    approved_foreground_mask=(
                        mask_refinement.expanded_foreground_mask.copy()
                    ),
                    approved_protection_mask=(
                        mask_refinement.identity_protection_mask.copy()
                    ),
                )
            )
            self.generate_button.setEnabled(True)
            self.body_comparison_button.setEnabled(True)
            self.status_label.setText(
                "상태: Human-Agnostic Image 승인 완료 - "
                f"닫기={mask_refinement.closing_radius_pixels}px, "
                f"팽창={mask_refinement.expansion_radius_pixels}px, "
                f"변경={mask_refinement.safe_change_pixel_count:,}px "
                f"({mask_refinement.safe_change_percent:.3f}%), "
                f"유효 교체 마스크 포함률="
                f"{agnostic_candidate.raw_mask_coverage_percent:.3f}%, "
                f"외곽 밖 SCHP 오탐="
                f"{comparison_candidate.clothing_removal_verification.outside_foreground_pixel_count:,}px "
                f"({comparison_candidate.clothing_removal_verification.outside_foreground_percent:.3f}%), "
                f"기존 의상 잔여="
                f"{comparison_candidate.clothing_removal_verification.remaining_clothing_pixel_count:,}px, "
                f"기존 의상 제거율="
                f"{comparison_candidate.clothing_removal_verification.removal_percent:.3f}%, "
                f"영역 밖 변경={agnostic_candidate.changed_pixel_count_outside_mask}px"
            )
        finally:
            comparison_candidate.close()
            input_snapshot.close()
            preflight_candidate.close()

    @Slot(str, str)
    def character_body_comparison_failed(
        self,
        message: str,
        details: str,
    ) -> None:
        """신체 비교 실패 원인과 재시도 행동을 표시한다."""
        self.release_confirmed_character_body_comparison()
        self.generate_button.setEnabled(False)
        self.body_comparison_button.setEnabled(True)
        self.status_label.setText(f"상태: 캐릭터 신체 비교 실패 ({message})")
        self.pause_generation_workflow(
            GenerationWorkflowStage.BODY_MASKING,
            f"캐릭터 신체 비교 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("캐릭터 신체 비교 실패")
        dialog.setText(message)
        dialog.setInformativeText(
            "의상과 캐릭터 승인은 유지합니다. 원인을 확인한 뒤 다시 실행하세요."
        )
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_body_comparison_worker(self) -> None:
        """종료된 신체 비교 작업 객체를 해제한다."""
        self.body_comparison_worker = None
        self.body_comparison_worker_thread = None

    def start_garment_geometry_preparation(self) -> None:
        """승인 4종 입력으로 조각 대응과 TPS 검토 후보를 1회 만든다."""
        if (
            self.garment_geometry_worker_thread is not None
            and self.garment_geometry_worker_thread.isRunning()
        ):
            return

        if (
            self.pending_clothing_base_candidate is None
            or self.pending_clothing_extraction is None
            or self.confirmed_character_body_comparison is None
        ):
            self.pause_generation_workflow(
                GenerationWorkflowStage.GARMENT_GEOMETRY,
                "TPS 입력이 없습니다: 기준 후보·추출 의상·승인 변경 마스크가 필요합니다.",
            )
            return

        if self.approved_pose_estimation is None:
            self.pause_generation_workflow(
                GenerationWorkflowStage.GARMENT_GEOMETRY,
                "의상 좌표를 추측하지 않습니다. DWPose 자세 승인이 필요합니다.",
            )
            return

        self.release_approved_garment_inputs()
        clothing_category = self.require_approved_legacy_clothing_category()
        self.garment_geometry_worker_thread = QThread(self)
        self.garment_geometry_worker = GarmentGeometryWorker(
            self.pending_clothing_extraction.extracted_image,
            self.pending_clothing_base_candidate.image,
            self.confirmed_character_body_comparison.approved_change_mask,
            self.approved_pose_estimation,
            clothing_category,
        )
        self.garment_geometry_worker.moveToThread(
            self.garment_geometry_worker_thread
        )
        self.garment_geometry_worker_thread.started.connect(
            self.garment_geometry_worker.run
        )
        self.garment_geometry_worker.status_changed.connect(
            self.show_worker_status
        )
        self.garment_geometry_worker.completed.connect(
            self.garment_geometry_completed
        )
        self.garment_geometry_worker.failed.connect(
            self.garment_geometry_failed
        )
        self.garment_geometry_worker.completed.connect(
            self.garment_geometry_worker_thread.quit
        )
        self.garment_geometry_worker.failed.connect(
            self.garment_geometry_worker_thread.quit
        )
        self.garment_geometry_worker_thread.finished.connect(
            self.garment_geometry_worker.deleteLater
        )
        self.garment_geometry_worker_thread.finished.connect(
            self.garment_geometry_worker_thread.deleteLater
        )
        self.garment_geometry_worker_thread.finished.connect(
            self.clear_garment_geometry_worker
        )
        self.garment_geometry_worker_thread.finished.connect(
            self.resume_generation_workflow
        )
        self.garment_geometry_worker_thread.start()

    @Slot(object)
    def garment_geometry_completed(self, completed_result: object) -> None:
        review_candidate, component_matches = completed_result
        dialog = GarmentTpsReviewDialog(
            review_candidate,
            self.pending_clothing_extraction.extracted_image,
            component_matches,
            self,
        )
        try:
            self.execute_approval_dialog(dialog)
            if not dialog.approved:
                self.release_approved_garment_inputs()
                self.pause_generation_workflow(
                    GenerationWorkflowStage.GARMENT_GEOMETRY,
                    "사용자가 조각 대응 또는 TPS 좌표 후보를 거절했습니다.",
                )
                return

            self.approved_garment_warp = approve_garment_tps_warp_review(
                review_candidate
            )
            self.status_label.setText(
                "상태: 진단용 TPS 의상 워핑 - "
                f"TPS 승인, 조각={review_candidate.component_count}개, "
                f"승인 밖={review_candidate.protected_outside_alpha_pixels:,}px"
            )
        except Exception as error:
            self.release_approved_garment_inputs()
            self.pause_generation_workflow(
                GenerationWorkflowStage.GARMENT_GEOMETRY,
                f"TPS 승인 실패: {error}",
            )
            QMessageBox.critical(self, "TPS 승인 실패", str(error))
        finally:
            review_candidate.close()

    @Slot(str, str)
    def garment_geometry_failed(self, message: str, details: str) -> None:
        self.release_approved_garment_inputs()
        self.pause_generation_workflow(
            GenerationWorkflowStage.GARMENT_GEOMETRY,
            f"의상 좌표/TPS 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("의상 좌표/TPS 실패")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_garment_geometry_worker(self) -> None:
        self.garment_geometry_worker = None
        self.garment_geometry_worker_thread = None

    def review_garment_lineart(self) -> None:
        """TPS 승인본에서 만든 6개 Lineart 중간 자료를 승인받는다."""
        if (
            self.approved_garment_warp is None
            or self.confirmed_character_body_comparison is None
        ):
            self.pause_generation_workflow(
                GenerationWorkflowStage.GARMENT_LINEART,
                "Lineart 입력이 없습니다: TPS와 변경 마스크 승인이 필요합니다.",
            )
            return

        review_candidate = None
        try:
            review_candidate = create_garment_lineart_review(
                self.approved_garment_warp,
                self.confirmed_character_body_comparison.approved_change_mask,
            )
            dialog = GarmentLineartReviewDialog(review_candidate, self)
            self.execute_approval_dialog(dialog)
            if not dialog.approved:
                self.pause_generation_workflow(
                    GenerationWorkflowStage.GARMENT_LINEART,
                    "사용자가 Lineart 제어 입력을 거절했습니다.",
                )
                return

            self.approved_garment_lineart = approve_garment_lineart_review(
                review_candidate
            )
            self.status_label.setText(
                "상태: 진단용 Garment Lineart - "
                f"Lineart 승인, 선={review_candidate.total_edge_pixels:,}px, "
                f"승인 밖={review_candidate.protected_edge_pixels_outside_approved_mask:,}px"
            )
        except Exception as error:
            self.pause_generation_workflow(
                GenerationWorkflowStage.GARMENT_LINEART,
                f"Lineart 생성/승인 실패: {error}",
            )
            QMessageBox.critical(self, "Lineart 실패", str(error))
        finally:
            if review_candidate is not None:
                review_candidate.close()

    @Slot(str, str)
    def outfit_region_preparation_failed(
        self,
        message: str,
        details: str,
    ) -> None:
        """의상 이미지 정규화 실패를 표시하고 생성 입력에서 제외한다."""
        self.pending_outfit_path = None
        self.outfit_path = None
        self.clothing_region_candidates = ()
        self.clothing_source_size = None
        self.clothing_region_measurements = ()
        self.outfit_label.setText("2. 의상 참조: 선택하지 않음")
        self.generate_button.setEnabled(
            self.approved_reference_image is not None
        )
        self.pause_generation_workflow(
            GenerationWorkflowStage.CLOTHING_MASKING,
            f"의상 이미지 준비 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("의상 이미지 준비 실패")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_outfit_worker(self) -> None:
        """종료된 의상 탐지 작업 객체를 해제한다."""
        self.outfit_worker = None
        self.outfit_worker_thread = None

    def start_reference_preparation(self, reference_path: Path) -> None:
        """참조 이미지 화질 검사와 필요한 확대 복원을 별도 작업으로 시작한다."""
        if (
            self.reference_worker_thread is not None
            and self.reference_worker_thread.isRunning()
        ):
            QMessageBox.information(
                self,
                "안내",
                "참조 이미지 화질을 확인하고 있습니다.",
            )
            return

        self.release_approved_reference_image()
        self.generate_button.setEnabled(False)
        self.status_label.setText("상태: 참조 이미지 화질 확인 준비 중...")
        try:
            current_dir = APP_ROOT
            self.config = load_yaml(current_dir / "configs" / "animagine.yaml")
            self.config["style"]["enabled"] = True
            self.config["style"]["reference_image"] = str(reference_path)
            validate_config(self.config)
        except Exception as error:
            self.status_label.setText(f"상태: 참조 이미지 설정 오류 ({error})")
            QMessageBox.critical(self, "참조 이미지 설정 오류", str(error))
            self.pause_generation_workflow(
                GenerationWorkflowStage.REFERENCE_PREPARING,
                f"참조 이미지 설정 오류: {error}",
            )
            return

        self.reference_worker_thread = QThread(self)
        self.reference_worker = ReferencePreparationWorker(
            reference_path,
            self.config,
        )
        self.reference_worker.moveToThread(self.reference_worker_thread)
        self.reference_worker_thread.started.connect(self.reference_worker.run)
        self.reference_worker.status_changed.connect(self.show_worker_status)
        self.reference_worker.completed.connect(
            self.reference_preparation_completed
        )
        self.reference_worker.failed.connect(self.reference_preparation_failed)
        self.reference_worker.completed.connect(self.reference_worker_thread.quit)
        self.reference_worker.failed.connect(self.reference_worker_thread.quit)
        self.reference_worker_thread.finished.connect(
            self.reference_worker.deleteLater
        )
        self.reference_worker_thread.finished.connect(
            self.reference_worker_thread.deleteLater
        )
        self.reference_worker_thread.finished.connect(
            self.clear_reference_worker
        )
        self.reference_worker_thread.finished.connect(
            self.resume_generation_workflow
        )
        self.reference_worker_thread.start()

    @Slot(object)
    def reference_preparation_completed(
        self,
        preparation_result: ReferenceImagePreparationResult,
    ) -> None:
        """화질 검사 결과를 표시하고 보정본이 있으면 사용자 승인을 받는다."""
        quality_report = preparation_result.quality_report
        enhancement_candidate = preparation_result.enhancement_candidate
        source_name = Path(self.style_path).name

        if enhancement_candidate is None:
            self.approved_reference_image = approve_original_reference_image(
                preparation_result.original_image,
                source_name,
                quality_report,
            )
            preparation_result.original_image.close()
            self.generate_button.setEnabled(
                self.outfit_path is None
                or self.confirmed_clothing_design is not None
            )
            self.body_comparison_button.setEnabled(False)
            self.status_label.setText(
                "상태: 원본 참조 이미지 사용 가능 - "
                + (
                    "기준 후보 생성 필요"
                    if self.outfit_path
                    else "생성 준비 완료"
                )
            )
            return

        comparison_dialog = ReferenceEnhancementDialog(
            enhancement_candidate,
            self,
        )
        self.execute_approval_dialog(comparison_dialog)
        if comparison_dialog.use_enhanced_image:
            self.approved_reference_image = approve_enhanced_reference_image(
                enhancement_candidate,
                source_name,
            )
            self.generate_button.setEnabled(
                self.outfit_path is None
                or self.confirmed_clothing_design is not None
            )
            self.body_comparison_button.setEnabled(False)
            self.status_label.setText(
                "상태: 보정 참조 이미지 승인 - "
                + (
                    "기준 후보 생성 필요"
                    if self.outfit_path
                    else "생성 준비 완료"
                )
            )
        else:
            self.approved_reference_image = None
            self.generate_button.setEnabled(False)
            self.pause_generation_workflow(
                GenerationWorkflowStage.REFERENCE_PREPARING,
                "보정 이미지 승인이 취소되었습니다.",
            )

        preparation_result.original_image.close()
        enhancement_candidate.original_image.close()
        enhancement_candidate.enhanced_image.close()

    @Slot(str, str)
    def reference_preparation_failed(self, message: str, details: str) -> None:
        """참조 이미지 준비 실패를 표시하고 생성을 막는다."""
        self.release_approved_reference_image()
        self.generate_button.setEnabled(False)
        self.status_label.setText(f"상태: 참조 이미지 준비 실패 ({message})")
        self.pause_generation_workflow(
            GenerationWorkflowStage.REFERENCE_PREPARING,
            f"참조 이미지 준비 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("참조 이미지 준비 실패")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_reference_worker(self) -> None:
        """종료된 참조 이미지 준비 작업 객체를 해제한다."""
        self.reference_worker = None
        self.reference_worker_thread = None

    def start_legacy_generation(self) -> None:
        """이전 생성 경로. 현재 만들기 버튼은 위의 start_generation을 사용한다."""
        if self.pending_character_candidate is not None:
            QMessageBox.information(
                self,
                "안내",
                "현재 후보의 승인 또는 거절을 먼저 선택하세요.",
            )
            return

        if not self.style_path:
            QMessageBox.warning(self, "입력 오류", "캐릭터 기준 이미지를 선택하세요.")
            return

        if CLOTHING_REFERENCE_GENERATION_MODE and self.selected_outfit_path is None:
            QMessageBox.warning(
                self, "입력 오류",
                "의상 참조 전용 모드에는 의상 이미지가 필요합니다.")
            return

        if self.workflow_context is None:
            self.workflow_context = GenerationWorkflowContext(
                character_image_path=Path(self.style_path),
                clothing_image_path=self.selected_outfit_path,
                pose_image_path=self.selected_pose_path,
                reference_generation=CLOTHING_REFERENCE_GENERATION_MODE,
            )
        elif self.workflow_context.current_stage is GenerationWorkflowStage.FAILED:
            self.workflow_context.retry()
        elif self.workflow_context.active:
            QMessageBox.information(
                self,
                "자동 작업 실행 중",
                "현재 단계가 끝나면 다음 단계가 자동으로 시작됩니다.",
            )
            return
        else:
            self.workflow_context = GenerationWorkflowContext(
                character_image_path=Path(self.style_path),
                clothing_image_path=self.selected_outfit_path,
                pose_image_path=self.selected_pose_path,
                reference_generation=CLOTHING_REFERENCE_GENERATION_MODE,
            )

        self.set_workflow_input_buttons_enabled(False)
        self.generate_button.setEnabled(False)
        self.pipeline_stage_label.setText(
            "실행 단계: Animagine Base 입력 분석 및 후보 생성 중"
        )
        self.advance_generation_workflow()

    def execute_approval_dialog(self, dialog: QDialog) -> int:
        """승인 창을 동시에 1개만 열고 닫힌 뒤 자동 흐름을 1회 재개한다."""
        if self.approval_dialog_open:
            return int(QDialog.DialogCode.Rejected)

        self.approval_dialog_open = True
        try:
            return int(dialog.exec())
        finally:
            self.approval_dialog_open = False
            QTimer.singleShot(0, self.resume_generation_workflow)

    def advance_generation_workflow(self) -> None:
        """완료된 승인 상태를 확인하고 다음 작업 하나만 자동 시작한다."""
        if self.approval_dialog_open:
            return

        workflow_context = self.workflow_context
        if workflow_context is None:
            return

        if (CLOTHING_REFERENCE_GENERATION_MODE
                and workflow_context.clothing_image_path is None):
            self.pause_generation_workflow(
                GenerationWorkflowStage.CLOTHING_MASKING,
                "의상 참조 전용 모드에는 의상 이미지가 필요합니다.")
            return

        if any(
            thread is not None and thread.isRunning()
            for thread in (
                self.reference_worker_thread,
                self.outfit_worker_thread,
                self.mask_worker_thread,
                self.design_worker_thread,
                self.pose_estimation_worker_thread,
                self.original_body_pose_worker_thread,
                self.body_comparison_worker_thread,
                self.garment_geometry_worker_thread,
                self.native_refinement_thread,
                self.worker_thread,
            )
        ):
            return

        if self.approved_reference_image is None:
            self.move_generation_workflow(
                GenerationWorkflowStage.REFERENCE_PREPARING,
                "캐릭터 기준 이미지 화질 확인",
            )
            self.start_reference_preparation(
                workflow_context.character_image_path
            )
            return

        if (
            workflow_context.clothing_image_path is not None
            and self.confirmed_clothing_design is None
        ):
            if self.pending_clothing_extraction is not None:
                self.move_generation_workflow(
                    GenerationWorkflowStage.CLOTHING_ANALYZING,
                    "WD14 의상 디자인 분석",
                )
                self.start_clothing_design_analysis()
            else:
                self.move_generation_workflow(
                    GenerationWorkflowStage.CLOTHING_MASKING,
                    "의상 영역 탐지와 SAM2 마스크 생성",
                )
                self.start_outfit_region_preparation(
                    workflow_context.clothing_image_path
                )

            return

        if (
            not CLOTHING_REFERENCE_GENERATION_MODE
            and
            workflow_context.pose_image_path is not None
            and self.approved_pose_estimation is None
        ):
            self.move_generation_workflow(
                GenerationWorkflowStage.POSE_ESTIMATING,
                "DWPose 관절 18개 추출",
            )
            if self.approved_pose_reference is None:
                self.review_pose_reference(workflow_context.pose_image_path)
            else:
                self.start_pose_reference_estimation()

            return

        if self.pending_clothing_base_candidate is not None:
            self.pause_generation_workflow(GenerationWorkflowStage.BASE_GENERATING,
                '이전 합성 후보가 남아 있습니다. 입력을 다시 선택한 뒤 참조 생성을 시작하세요.')
            return

        self.move_generation_workflow(
            GenerationWorkflowStage.BASE_GENERATING,
            "캐릭터·의상 디자인 참조 생성" if CLOTHING_REFERENCE_GENERATION_MODE and self.confirmed_clothing_design is not None
            else "기준 캐릭터 후보 생성",
        )
        self._start_model_generation()

    @Slot()
    def resume_generation_workflow(self) -> None:
        """Worker가 완전히 종료된 뒤 보관된 승인 상태에서 다음 단계를 찾는다."""
        if (
            self.approval_dialog_open
            or self.workflow_context is None
            or not self.workflow_context.active
        ):
            return

        self.advance_generation_workflow()

    def move_generation_workflow(
        self,
        stage: GenerationWorkflowStage,
        detail: str,
    ) -> None:
        """자동 진행 위치와 활성 8단계 수치를 GUI에 표시한다."""
        if self.workflow_context is None:
            return

        self.workflow_context.move_to(stage)
        current_step, total_steps = self.workflow_context.progress
        self.status_label.setText(
            f"상태: 전체 진행 {current_step}/{total_steps} - {detail}"
        )

    def pause_generation_workflow(
        self,
        failed_stage: GenerationWorkflowStage,
        reason: str,
    ) -> None:
        """성공한 이전 결과를 유지하고 실패·취소 위치에서 자동 진행을 멈춘다."""
        if self.workflow_context is None:
            return

        self.workflow_context.fail(failed_stage)
        current_step, total_steps = self.workflow_context.progress
        self.set_workflow_input_buttons_enabled(True)
        self.generate_button.setEnabled(self.style_path is not None)
        self.generate_button.setText("실패 단계 다시 시도")
        self.status_label.setText(
            f"상태: 전체 진행 {current_step}/{total_steps} 중지 - {reason}"
        )

    def _start_model_generation(self):
        if self.pending_character_candidate is not None:
            QMessageBox.information(
                self,
                "안내",
                "현재 후보의 승인 또는 거절을 먼저 선택하세요.",
            )
            return

        if not self.style_path:
            QMessageBox.warning(self, "경고", "캐릭터 기준 이미지를 선택하세요.")
            return

        if CLOTHING_REFERENCE_GENERATION_MODE and self.outfit_path is None:
            QMessageBox.warning(
                self,
                "의상 참조 필요",
                "의상 영역·마스크·디자인 승인을 완료한 뒤 생성하세요.",
            )
            return

        if self.approved_reference_image is None:
            QMessageBox.warning(
                self,
                "경고",
                "참조 이미지 화질 확인과 보정 이미지 승인을 먼저 완료하세요.",
            )
            return

        if (
            not CLOTHING_REFERENCE_GENERATION_MODE
            and
            self.approved_pose_reference is not None
            and self.approved_pose_estimation is None
        ):
            QMessageBox.warning(
                self,
                "자세 승인 필요",
                "자세 이미지를 선택했습니다. 관절 추출과 뼈대 지도 승인을 먼저 완료하세요.",
            )
            return

        if self.worker_thread is not None and self.worker_thread.isRunning():
            QMessageBox.information(self, "안내", "이미지를 생성하고 있습니다.")
            return

        run_log: GenerationRunLog | None = None
        try:
            current_dir = APP_ROOT
            run_log = create_generation_run_log(current_dir)
            run_log.write_stage(
                "사용자 입력",
                f"참조 이미지={Path(self.style_path).name}",
            )
            config_path = current_dir / "configs" / "animagine.yaml"
            self.config = load_yaml(config_path)
            selected_refinement_mode = str(
                self.refinement_mode_combo.currentData()
            )
            self.config.setdefault("refinement_execution", {})[
                "enabled"
            ] = True
            self.config["refinement_execution"][
                "mode"
            ] = selected_refinement_mode
            self.config["style"]["enabled"] = True
            self.config["style"]["reference_image"] = self.style_path
            validate_config(self.config)

            model_config = self.config["model"]
            generation_config = self.config["generation"]
            style_config = self.config["style"]
            generation_settings = CharacterGenerationSettings(
                model_id=str(model_config["id"]),
                reference_adapter_id="/".join(
                    (
                        str(style_config["adapter_repository"]),
                        str(style_config["adapter_subfolder"]),
                        str(style_config["adapter_weight"]),
                    )
                ),
                inference_steps=int(generation_config["steps"]),
                guidance_scale=float(generation_config["guidance_scale"]),
                original_image_change_strength=float(
                    generation_config["original_image_change_strength"]
                ),
                reference_image_strength=float(style_config["scale"]),
                default_negative_prompt=str(
                    generation_config.get("default_negative_prompt", "")
                ),
            )

            # CharacterGenerationInput(캐릭터 생성 입력)
            # - 포함: 사용자가 고른 참조 이미지와 화면 범위.
            # - 생성: GUI 선택값을 읽어 만든다.
            # - 처리: 규칙 검사만 수행하며 AI 모델은 실행하지 않는다.
            # - 저장: 저장하지 않고 생성 요청을 만드는 데만 사용한다.
            # - 다음 사용처: request.py에서 CharacterGenerationRequest로 변환한다.
            selected_framing_type = CharacterFramingType(
                self.framing_combo.currentData()
            )
            generation_input = CharacterGenerationInput(
                reference_image_path=Path(self.style_path),
                framing_type=selected_framing_type,
                approved_reference_image=self.approved_reference_image.image,
                reference_enhancement_applied=(
                    self.approved_reference_image.enhancement_applied
                ),
                reference_enhancement_model_id=(
                    self.approved_reference_image.enhancement_model_id
                ),
                reference_quality_status=self.approved_reference_image.quality_status.value,
            )
            generation_request = prepare_character_generation_request(
                generation_input,
                generation_settings,
                candidate_number=1,
            )
            if CLOTHING_REFERENCE_GENERATION_MODE and self.outfit_path is not None:
                if self.confirmed_clothing_design is None:
                    raise ValueError('의상 디자인 분석을 먼저 승인하세요.')
                if self.pending_clothing_extraction is None:
                    raise ValueError('승인된 참조 의상 추출 이미지가 없습니다.')

                tags = self.confirmed_clothing_design.design_tags
                if not tags:
                    raise ValueError('승인된 의상 태그가 없습니다. 디자인 분석 결과를 다시 확인하세요.')

                dialog = ClothingReferenceGenerationDialog(
                    (generation_request.width, generation_request.height), tags,
                    getattr(self, 'last_reference_generation_width', None), self,
                    previous_gender=load_character_gender(self.style_path),
                )
                if self.execute_approval_dialog(dialog) != QDialog.DialogCode.Accepted:
                    generation_request.reference_image.close()
                    run_log.close()
                    self.pause_generation_workflow(GenerationWorkflowStage.BASE_GENERATING,
                                                   '의상 디자인 참조 생성 설정을 취소했습니다.')
                    return

                if dialog.character_gender not in ('male', 'female', 'unspecified'):
                    raise ValueError('캐릭터 성별 조건을 먼저 선택하세요.')

                save_character_gender(self.style_path, dialog.character_gender)
                run_log.write_stage('성별 설정 승인', f'기준={self.style_path}, 지정={dialog.character_gender}')
                self.last_reference_generation_width = dialog.inference_width
                width, height = resolve_inference_size(
                    (generation_request.width, generation_request.height), dialog.inference_width)
                generation_request = replace(generation_request, width=width, height=height)
                from genai_lab.core.native_pipeline_contract import (
                    native_pipeline_enabled,
                )
                native_v2_enabled = native_pipeline_enabled(self.config)
                self.config['clothing_reference_generation'] = {
                    'enabled': True, 'approved_tags': tuple(tags),
                    'approved_detail_tags': getattr(self, 'approved_garment_detail_tags', ()),
                    'approved_garment_topology': getattr(self, 'approved_garment_topology', None),
                    'garment_detail_report': getattr(self.clothing_design_result, 'garment_detail_report', None),
                    'source_name': Path(self.outfit_path).name,
                    'visual_enabled': True,
                    'character_tag_review': True,
                    'require_prompt_approval': True,
                    'character_gender': dialog.character_gender,
                    'candidate_count': dialog.candidate_count_input.value(),
                    'without_initial_image': False,
                    'identity_reference_scale': dialog.identity_scale_input.value(),
                    'garment_reference_scale': (
                        0.0 if native_v2_enabled
                        else dialog.garment_scale_input.value()
                    ),
                    'native_base_profile': (
                        'character_only' if native_v2_enabled else 'legacy'
                    ),
                    'garment_prompt_policy': self.config.get(
                        'garment_prompt_policy', {}),
                    'garment_image': self.pending_clothing_extraction.extracted_image.copy(),
                }

                # 자동 마스크 실행기가 캐시된 SDXL 모델과 자원을 경쟁하지 않게 한다.
                self.pipeline = None
                gc.collect()
                torch.cuda.empty_cache()
                self.config['detail_correction'] = {'enabled': False}
                self.config.setdefault('pose_control', {})['enabled'] = False

            clothing_reference_input = None
            catvton_settings = None
            approved_agnostic_input = None



            active_pose_estimation = (
                None
                if CLOTHING_REFERENCE_GENERATION_MODE
                else self.approved_pose_estimation
            )
            run_log.write_stage(
                "요청 준비",
                (
                    f"화면 범위={generation_request.framing_type.value}, "
                    f"원본 크기={generation_request.reference_image.width}x"
                    f"{generation_request.reference_image.height}, "
                    f"크기={generation_request.width}x{generation_request.height}, "
                    f"시드={generation_request.seed}, "
                    f"원본 이미지 변경 강도="
                    f"{generation_request.original_image_change_strength:.2f}, "
                    f"참조 이미지 반영 강도="
                    f"{generation_request.reference_image_strength:.2f}, "
                    f"모델={generation_request.model_id}, "
                    "자세 제어="
                    f"{'사용' if active_pose_estimation is not None else '미사용'}"
                ),
            )

            requested_pose_pipeline = (
                self.pending_clothing_base_candidate is None
                and active_pose_estimation is not None
            )
            if (
                self.pending_clothing_base_candidate is None
                and self.pipeline is not None
                and bool(
                getattr(
                    self.pipeline,
                    "_genai_lab_pose_control_enabled",
                    False,
                )
                ) != requested_pose_pipeline
            ):
                run_log.write_stage(
                    "모델 전환",
                    (
                        "기존 모델의 자세 제어 상태와 요청이 달라 재사용하지 않음, "
                        f"새 자세 제어={'사용' if requested_pose_pipeline else '미사용'}"
                    ),
                )
                if hasattr(self.pipeline, "maybe_free_model_hooks"):
                    self.pipeline.maybe_free_model_hooks()

                self.pipeline = None

                torch.cuda.empty_cache()

            self.generate_button.setEnabled(False)
            self.status_label.setText("상태: 생성 작업 준비 중...")

            self.worker_thread = QThread(self)
            self.worker = GenerationWorker(
                self.config,
                generation_request,
                current_dir,
                run_log,
                clothing_reference_input,
                catvton_settings,
                approved_agnostic_input,
                active_pose_estimation,
                self.pending_clothing_base_candidate,
                self.pipeline,
                require_garment_reference=CLOTHING_REFERENCE_GENERATION_MODE,
            )
            self.worker.moveToThread(self.worker_thread)
            self.worker_thread.started.connect(self.worker.run)
            self.worker.status_changed.connect(self.show_worker_status)
            self.worker.completed.connect(self.generation_completed)
            if self.config.get('clothing_reference_generation', {}).get('visual_enabled'):
                self.worker.inputs_ready.connect(self.review_visual_generation_inputs)
                self.worker.character_tags_ready.connect(self.review_character_generation_tags)
                self.visual_progress = QProgressDialog('자동 마스크 준비 중...',
                    '현재 작업 후 중단', 0, 0, self)
                self.visual_progress.setWindowTitle('참조 후보 생성')
                self.visual_progress.setAutoClose(False)
                self.visual_progress.canceled.connect(self.worker.cancel_requested.set)
                self.worker.status_changed.connect(self.visual_progress.setLabelText)
                self.worker.completed.connect(self.visual_progress.close)
                self.worker.failed.connect(self.visual_progress.close)
                self.visual_progress.show()

            self.worker.failed.connect(self.generation_failed)
            self.worker.completed.connect(self.worker_thread.quit)
            self.worker.failed.connect(self.worker_thread.quit)
            self.worker_thread.finished.connect(self.worker.deleteLater)
            self.worker_thread.finished.connect(self.worker_thread.deleteLater)
            self.worker_thread.finished.connect(self.clear_worker)
            self.worker_thread.start()
            run_log = None
        except Exception as error:
            if (
                "approved_agnostic_input" in locals()
                and approved_agnostic_input is not None
            ):
                approved_agnostic_input.close()

            error_message = str(error)
            if run_log is not None:
                run_log.write_failure(
                    "요청 준비",
                    error,
                    find_recovery_action(error),
                )
                error_message += f"\n\n로그 파일: {run_log.file_path}"
                run_log.close()

            self.generate_button.setEnabled(True)
            self.status_label.setText(f"상태: 설정 오류 ({error})")
            failed_stage = (
                self.workflow_context.current_stage
                if self.workflow_context is not None
                and self.workflow_context.current_stage
                is not GenerationWorkflowStage.FAILED
                else GenerationWorkflowStage.BASE_GENERATING
            )
            self.pause_generation_workflow(
                failed_stage,
                f"생성 요청 준비 실패: {error}",
            )
            QMessageBox.critical(self, "설정 오류", error_message)

    @Slot(str)
    def show_worker_status(self, message):
        self.status_label.setText(f"상태: {message}")
        route = "Animagine Base"
        self.pipeline_stage_label.setText(f"실행 단계: {route} - {message}")

    @Slot(object)
    def review_character_generation_tags(self, result):
        worker = self.worker
        try:
            if not worker.cancel_requested.is_set():
                from genai_lab.core.native_pipeline_contract import (
                    native_pipeline_enabled,
                    prepare_character_only_base_request,
                )
                section = worker.config['clothing_reference_generation']
                prompt_builder = None
                if section.get('require_prompt_approval'):
                    def prompt_builder(tags, approved_part_color_names=()):
                        if native_pipeline_enabled(worker.config):
                            return prepare_character_only_base_request(
                                worker.generation_request,
                                worker.reference_tokenizers,
                                character_tags=tags,
                                character_gender=section.get(
                                    'character_gender', 'unspecified'),
                            )

                        from genai_lab.core.part_color_descriptions import (
                            select_color_descriptions,
                        )
                        approved_colors = select_color_descriptions(
                            section.get('part_color_descriptions', ()),
                            approved_part_color_names)
                        return prepare_design_reference_request(
                            worker.generation_request, section['approved_tags'],
                            worker.reference_tokenizers, character_tags=tags,
                            character_gender=section.get('character_gender', 'unspecified'),
                            approved_detail_tags=section.get('approved_detail_tags', ()),
                            part_color_descriptions=section.get(
                                'part_color_descriptions', ()),
                            approved_part_color_descriptions=approved_colors,
                            garment_prompt_policy=section.get('garment_prompt_policy', {}),
                            long_prompt_settings=worker.config.get(
                                'long_prompt_embedding', {}))

                dialog = CharacterTagReview(
                    worker.generation_request.reference_image, result, self,
                    character_gender=worker.config['clothing_reference_generation'].get(
                        'character_gender', 'unspecified'),
                    prompt_builder=prompt_builder,
                    outfit_tags=(
                        ()
                        if native_pipeline_enabled(worker.config)
                        else section.get('approved_tags', ())
                    ),
                    part_color_descriptions=section.get('part_color_descriptions', ()))
                if self.execute_approval_dialog(dialog) == QDialog.DialogCode.Accepted:
                    if section.get('require_prompt_approval'):
                        if dialog.prepared_request is None:
                            raise ValueError('실행 가능한 생성 조건이 승인되지 않았습니다.')

                        section['approved_prompt_pair'] = (
                            dialog.prepared_request.prompt, dialog.prepared_request.negative_prompt)
                        section['approved_prompt_record'] = dialog.prompt_record
                        from genai_lab.core.part_color_descriptions import (
                            select_color_descriptions,
                        )
                        section['approved_part_color_descriptions'] = (
                            select_color_descriptions(
                                section.get('part_color_descriptions', ()),
                                dialog.approved_part_color_names))
                        section['character_feature_routing'] = dialog.feature_route
                        hair_delivery = hair_prompt_delivery_report(
                            dialog.approved_tags,
                            dialog.prepared_request.prompt,
                            getattr(result, 'hair_detail_report', None))
                        section['hair_prompt_delivery'] = hair_delivery
                        worker.run_log.write_stage(
                            '헤어 승인 조건 전달',
                            f"승인={hair_delivery['approved_hair_tags']}, "
                            f"실제 프롬프트 전달={hair_delivery['delivered_hair_tags']}, "
                            f"승인 후 누락={hair_delivery['missing_approved_hair_tags']}, "
                            f"분석 후 미전달={hair_delivery['analyzed_but_not_delivered']}, "
                            f"시각 참조={hair_delivery['visual_reference_scope']}")
                        worker.run_log.write_stage('생성 조건 사전 승인',
                            f"실제 토큰={dialog.prompt_record['positive']['effective_token_counts']}, "
                            f"선택 표현 제외={dialog.prompt_record['positive']['omitted_optional']}, "
                            f"prompt={dialog.prepared_request.prompt}")

                    worker.config['clothing_reference_generation']['approved_character_tags'] = dialog.approved_tags
                    worker.character_tags_approved = True
        finally:
            worker.character_tags_done.set()

    @Slot(object)
    def review_visual_generation_inputs(self, inputs):
        try:
            if not self.worker.cancel_requested.is_set():
                dialog = VisualInputReview(inputs, self)
                self.worker.inputs_approved = False
                if self.execute_approval_dialog(dialog) == QDialog.DialogCode.Accepted:
                    self.worker.orchestrator.approve_visual_inputs(inputs)
                    self.worker.inputs_approved = True
        finally:
            self.worker.review_done.set()

    @Slot(object, object)
    def generation_completed(
        self,
        character_candidate: CharacterGenerationCandidate,
        pipeline,
    ):
        self.pipeline = pipeline
        generation_worker = self.worker
        generation_orchestrator = getattr(
            generation_worker, "orchestrator", None
        )
        if isinstance(character_candidate, CandidateBatch):
            batch = character_candidate
            from genai_lab.core.native_pipeline_contract import (
                final_refinement_enabled as final_refinement_is_enabled,
            )
            native_refinement_enabled = bool(
                self.config
                and final_refinement_is_enabled(self.config)
                and batch.review_stage == "native_base"
            )
            selected_base_path = None
            native_orchestrator = generation_orchestrator
            native_selection = None
            try:
                if hasattr(self, 'visual_progress'):
                    self.visual_progress.close()

                dialog = VisualCandidateReview(batch, self)
                if self.execute_approval_dialog(dialog) != QDialog.DialogCode.Accepted:
                    if native_orchestrator is not None:
                        native_orchestrator.close_request(
                            reason="base_candidate_not_selected",
                            pipeline=self.pipeline,
                        )

                    self.pause_generation_workflow(
                        GenerationWorkflowStage.FINAL_REVIEW,
                        f'Base 후보 미선택. 미승인 임시 파일: {batch.directory}',
                    )
                    return

                index = dialog.selection.currentData()
                selected_base_path = batch.paths[index]
                if native_refinement_enabled:
                    if native_orchestrator is None:
                        raise RuntimeError(
                            "Base 생성 오케스트레이터가 없습니다."
                        )

                    native_selection = (
                        native_orchestrator.select_base_candidate(
                            batch, index
                        )
                    )

                with Image.open(selected_base_path) as saved:
                    character_candidate = replace(
                        batch.candidates[index],
                        image=saved.convert('RGB'),
                    )
            finally:
                batch.close()

            if native_refinement_enabled:
                self.start_native_refinement(
                    character_candidate,
                    orchestrator=native_orchestrator,
                    selection=native_selection,
                )
                return

        if generation_orchestrator is not None:
            self.pending_final_review_orchestrator = generation_orchestrator
            self.pending_final_review_evidence = (
                generation_orchestrator.final_review_evidence
            )

        if character_candidate.original_generated_image is not None:
            comparison_dialog = DetailCorrectionComparisonDialog(
                character_candidate,
                self,
            )
            dialog_result = self.execute_approval_dialog(comparison_dialog)
            use_corrected_image = (
                dialog_result == QDialog.DialogCode.Accepted
                and comparison_dialog.use_corrected_image
            )
            if use_corrected_image:
                character_candidate.original_generated_image.close()
                character_candidate = replace(
                    character_candidate,
                    original_generated_image=None,
                )
            else:
                character_candidate.image.close()
                character_candidate = replace(
                    character_candidate,
                    image=character_candidate.original_generated_image,
                    original_generated_image=None,
                    detail_correction_status="rejected_by_user",
                    detail_verification_warning_ko=(
                        "사용자가 부분 보정 전 이미지를 선택했습니다."
                    ),
                )

        if (
            not CLOTHING_REFERENCE_GENERATION_MODE
            and self.outfit_path is not None
            and self.confirmed_character_body_comparison is None
            and character_candidate.before_clothing_image is None
        ):
            self.release_pending_clothing_base_candidate()
            self.pending_clothing_base_candidate = character_candidate
            self.show_character_candidate(character_candidate)
            self.body_comparison_button.setEnabled(True)
            self.generate_button.setEnabled(False)
            self.status_label.setText(
                "상태: 기준 후보 생성 완료 - 같은 후보의 신체 비교 시작"
            )
            self.move_generation_workflow(
                GenerationWorkflowStage.BODY_MASKING,
                "생성 후보 신체와 기존 의상 마스크 추출",
            )
            self.start_character_body_comparison()
            return

        if self.pending_clothing_base_candidate is not None:
            self.pending_clothing_base_candidate = None

        if character_candidate.before_clothing_image is not None:
            clothing_dialog = ClothingTryOnComparisonDialog(
                character_candidate,
                self,
            )
            dialog_result = self.execute_approval_dialog(clothing_dialog)
            use_clothing_image = (
                dialog_result == QDialog.DialogCode.Accepted
                and clothing_dialog.use_clothing_image
            )
            if use_clothing_image:
                character_candidate.before_clothing_image.close()
                if character_candidate.clothing_change_mask is not None:
                    character_candidate.clothing_change_mask.close()
                if character_candidate.raw_clothing_try_on_image is not None:
                    character_candidate.raw_clothing_try_on_image.close()
                if character_candidate.clothing_difference_image is not None:
                    character_candidate.clothing_difference_image.close()

                character_candidate = replace(
                    character_candidate,
                    before_clothing_image=None,
                    clothing_change_mask=None,
                    raw_clothing_try_on_image=None,
                    clothing_difference_image=None,
                )
            else:
                character_candidate.image.close()
                if character_candidate.clothing_change_mask is not None:
                    character_candidate.clothing_change_mask.close()
                if character_candidate.raw_clothing_try_on_image is not None:
                    character_candidate.raw_clothing_try_on_image.close()
                if character_candidate.clothing_difference_image is not None:
                    character_candidate.clothing_difference_image.close()

                character_candidate = replace(
                    character_candidate,
                    image=character_candidate.before_clothing_image,
                    before_clothing_image=None,
                    clothing_change_mask=None,
                    raw_clothing_try_on_image=None,
                    clothing_difference_image=None,
                    clothing_try_on_status="rejected_by_user",
                    clothing_verification_warning_ko=(
                        "사용자가 의상 적용 전 후보를 선택했습니다."
                    ),
                )
        elif character_candidate.clothing_try_on_status == "failed":
            QMessageBox.warning(
                self,
                "의상 참조 적용 실패",
                (
                    character_candidate.clothing_verification_warning_ko
                    or "의상 합성에 실패해 기본 생성 후보를 유지합니다."
                ),
            )

        self.save_candidate_button.setEnabled(False)
        self.discard_candidate_button.setEnabled(False)
        self.open_original_size_button.setEnabled(True)
        self.pending_character_candidate = character_candidate
        self.candidate_is_approved = False
        self.show_character_candidate(character_candidate)
        self.approve_candidate_button.setEnabled(True)
        self.reject_candidate_button.setEnabled(True)
        self.move_generation_workflow(
            GenerationWorkflowStage.FINAL_REVIEW,
            "최종 후보 승인 대기 - 자동 저장 0개",
        )

    def set_refinement_diagnostics(self, result) -> None:
        report = getattr(result, "report", {}) or {}
        images = dict(report.get("diagnostic_images", {}))
        person = report.get("person_count_diagnostic", {})
        overlay_path = person.get("overlay_path")
        if overlay_path:
            images["person_count_overlay"] = overlay_path

        local = report.get("local_refinement", {})
        outside = local.get("outside_change", {})
        mode = report.get(
            "refinement_mode",
            self.refinement_mode_combo.currentData(),
        )
        person_count = person.get("detected_count")
        person_text = (
            "계산 불가" if person_count is None else str(person_count)
        )
        outside_ratio = outside.get("outside_changed_ratio")
        outside_text = (
            "해당 없음"
            if outside_ratio is None
            else f"{float(outside_ratio) * 100:.4f}%"
        )
        self.refinement_diagnostic_paths = {
            name: str(path)
            for name, path in images.items()
            if Path(str(path)).is_file()
        }
        self.refinement_diagnostic_summary = (
            f"모드={mode}, 상태={getattr(result, 'status', 'unknown')}, "
            f"검출 인물={person_text}, 최대 유도 범위 외 RGB 변화={outside_text}, "
            f"보고서={getattr(result, 'report_path', '기록 없음')}"
        )
        self.refinement_diagnostics_label.setText(
            "정밀화 진단: " + self.refinement_diagnostic_summary
        )
        self.refinement_diagnostics_button.setEnabled(
            bool(self.refinement_diagnostic_paths)
        )

    @Slot()
    def show_refinement_diagnostics(self) -> None:
        if not self.refinement_diagnostic_paths:
            QMessageBox.information(
                self, "정밀화 진단", "표시할 진단 이미지가 없습니다."
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("정밀화 마스크·인물 수 진단")
        dialog.resize(980, 760)
        outer = QVBoxLayout(dialog)
        summary = QLabel(self.refinement_diagnostic_summary)
        summary.setWordWrap(True)
        outer.addWidget(summary)
        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        container = QWidget(scroll)
        grid = QGridLayout(container)
        labels = {
            "target_garment_coverage": "새 의상 예상 범위",
            "hard_edit_domain": "최대 유도 범위 (하위 호환 이름)",
            "soft_guidance": "Soft 공간 유도",
            "hard_protection": "보호 감쇠 대상",
            "conditional_protection": "꼬리 조건부 보호",
            "mask_conflict": "편집·보호 충돌",
            "overlay": "편집 계획 오버레이",
            "person_count_overlay": "인물 수 검출",
        }
        for index, (name, path) in enumerate(
            self.refinement_diagnostic_paths.items()
        ):
            panel = QGroupBox(labels.get(name, name))
            panel_layout = QVBoxLayout(panel)
            image_label = QLabel()
            image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pixmap = QPixmap(path)
            if pixmap.isNull():
                image_label.setText(path)
            else:
                image_label.setPixmap(
                    pixmap.scaled(
                        280, 420,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

            panel_layout.addWidget(image_label)
            path_label = QLabel(path)
            path_label.setWordWrap(True)
            panel_layout.addWidget(path_label)
            grid.addWidget(panel, index // 3, index % 3)

        scroll.setWidget(container)
        outer.addWidget(scroll)
        close_button = QPushButton("닫기")
        close_button.clicked.connect(dialog.accept)
        outer.addWidget(close_button)
        dialog.exec()

    def start_native_refinement(
        self,
        base_candidate: CharacterGenerationCandidate,
        *,
        orchestrator: GenerationOrchestrator,
        selection: BaseCandidateSelection,
    ) -> None:
        """선택한 승인 Base를 공통 오케스트레이터에서 최종화한다."""
        self.pending_native_base_candidate = base_candidate
        self.pending_final_review_orchestrator = orchestrator
        self.pending_final_review_evidence = None

        mode = orchestrator.refinement_mode
        mode_label = "SDXL 국소 정밀화"
        gc.collect()
        torch.cuda.empty_cache()

        self.set_workflow_input_buttons_enabled(False)
        self.generate_button.setEnabled(False)
        self.pipeline_stage_label.setText(
            f"실행 단계: 승인 Animagine Base → {mode_label}"
        )
        self.status_label.setText(
            f"상태: 승인 Base를 {mode_label} 경로로 전달합니다."
        )

        self.native_refinement_progress = QProgressDialog(
            f"{mode_label} 준비 중...",
            "중단",
            0,
            0,
            self,
        )
        self.native_refinement_progress.setWindowTitle(mode_label)
        self.native_refinement_progress.setAutoClose(False)
        self.native_refinement_progress.show()

        self.native_refinement_thread = QThread(self)
        self.native_refinement_worker = NativeRefinementWorker(
            orchestrator,
            selection,
        )
        self.native_refinement_progress.canceled.connect(
            self.native_refinement_worker.cancel_requested.set
        )
        self.native_refinement_worker.moveToThread(
            self.native_refinement_thread
        )
        self.native_refinement_thread.started.connect(
            self.native_refinement_worker.run
        )
        self.native_refinement_worker.status_changed.connect(
            self.show_native_refinement_status
        )
        self.native_refinement_worker.completed.connect(
            self.native_refinement_completed
        )
        self.native_refinement_worker.failed.connect(
            self.native_refinement_failed
        )
        self.native_refinement_worker.completed.connect(
            self.native_refinement_thread.quit
        )
        self.native_refinement_worker.failed.connect(
            self.native_refinement_thread.quit
        )
        self.native_refinement_thread.finished.connect(
            self.native_refinement_worker.deleteLater
        )
        self.native_refinement_thread.finished.connect(
            self.native_refinement_thread.deleteLater
        )
        self.native_refinement_thread.finished.connect(
            self.clear_native_refinement_worker
        )
        self.native_refinement_thread.start()

    @Slot(str)
    def show_native_refinement_status(self, message: str) -> None:
        self.status_label.setText(f"상태: {message}")
        self.pipeline_stage_label.setText(
            f"실행 단계: 로컬 정밀화 - {message}"
        )
        if self.native_refinement_progress is not None:
            self.native_refinement_progress.setLabelText(message)

    def _present_native_candidate(
        self,
        candidate: CharacterGenerationCandidate,
        *,
        status_message: str,
        stage_message: str,
    ) -> None:
        self.pending_character_candidate = candidate
        self.candidate_is_approved = False
        self.save_candidate_button.setEnabled(False)
        self.discard_candidate_button.setEnabled(False)
        self.open_original_size_button.setEnabled(True)
        self.show_character_candidate(candidate)
        self.approve_candidate_button.setEnabled(True)
        self.reject_candidate_button.setEnabled(True)
        self.generate_button.setEnabled(False)
        self.status_label.setText(status_message)
        self.pipeline_stage_label.setText(stage_message)
        self.move_generation_workflow(
            GenerationWorkflowStage.FINAL_REVIEW,
            stage_message,
        )

    @Slot(object)
    def native_refinement_completed(
        self,
        result: RefinementExecutionResult,
    ) -> None:
        if self.native_refinement_progress is not None:
            self.native_refinement_progress.close()
            self.native_refinement_progress = None

        base = self.pending_native_base_candidate
        self.pending_native_base_candidate = None
        if base is None:
            QMessageBox.critical(
                self,
                "정밀화 결과 오류",
                "정밀화 결과에 대응하는 승인 Base가 없습니다.",
            )
            return

        record = dict(base.design_reference_record or {})
        orchestrator = self.pending_final_review_orchestrator
        evidence = (
            orchestrator.final_review_evidence
            if orchestrator is not None
            else None
        )
        self.pending_final_review_evidence = evidence
        record["native_refinement"] = {
            "status": result.status,
            "refinement_mode": result.report.get("refinement_mode"),
            "selected_engine": result.selected_engine,
            "report_path": str(result.report_path),
            "output_directory": str(result.output_directory),
            "image_merge_used": False,
            "report": result.report,
        }
        if evidence is not None:
            record["final_review_evidence"] = evidence.record()

        self.set_refinement_diagnostics(result)
        if result.status == "PASS":
            with Image.open(result.selected_image_path) as opened:
                refined_image = opened.convert("RGB").copy()

            base.image.close()
            engine = result.selected_engine or "unknown"
            selected_attempt = (
                result.report.get("attempts", {}).get(engine, {})
            )
            quality_gate = selected_attempt.get("gate", {})
            overall_percentage = quality_gate.get(
                "overall_similarity_percentage")
            refinement_required = bool(
                quality_gate.get("refinement_required", False))
            refinement_targets = list(
                quality_gate.get("refinement_targets", ()))
            percentage_text = (
                "계산 불가"
                if overall_percentage is None
                else f"{float(overall_percentage):.1f}%"
            )
            quality_warning = (
                "구조 안전 진단 통과. 전체 유사도 지표 "
                f"{percentage_text}; 미세 조정 필요: "
                + ", ".join(refinement_targets)
                if refinement_required
                else f"구조 안전 및 유사도 목표 통과: {percentage_text}"
            )
            candidate = replace(
                base,
                image=refined_image,
                original_generated_image=None,
                model_id=engine,
                reference_adapter_id="native_multi_reference",
                detail_correction_status=(
                    f"native_refinement_{engine}_final_gate_passed"
                ),
                clothing_try_on_status="native_refinement_final_gate_passed",
                clothing_verification_warning_ko=(
                    quality_warning if refinement_required else None),
                detail_verification_warning_ko=(
                    quality_warning if refinement_required else None),
                design_reference_record=record,
            )
            self._present_native_candidate(
                candidate,
                status_message=(
                    f"상태: {engine} 결과 준비 - 유사도 {percentage_text}"
                ),
                stage_message=(
                    f"최종 검토: {engine} {quality_warning}"
                ),
            )
            return

        candidate = replace(
            base,
            original_generated_image=None,
            detail_correction_status="native_refinement_base_locked",
            clothing_try_on_status="native_refinement_candidates_rejected",
            clothing_verification_warning_ko=(
                "선택한 정밀화 결과가 구조 안전 진단에 실패해 승인 Base를 표시합니다."
            ),
            detail_verification_warning_ko=(
                "정밀화 실패 후보는 반환하지 않았습니다."
            ),
            design_reference_record=record,
        )
        self._present_native_candidate(
            candidate,
            status_message=(
                "상태: 정밀화 진단 실패 - 승인 Animagine Base 표시"
            ),
            stage_message=(
                "최종 검토: 실패 정밀화 결과 반환 금지, 승인 Base·Seed 고정"
            ),
        )

    @Slot(str, str)
    def native_refinement_failed(self, message: str, details: str) -> None:
        if self.native_refinement_progress is not None:
            self.native_refinement_progress.close()
            self.native_refinement_progress = None

        base = self.pending_native_base_candidate
        self.pending_native_base_candidate = None
        if base is not None:
            # 원시 실행 자료는 디스크에 보존하되 기준 이미지를 최종 결과로 승격하지 않는다.
            self.pending_character_candidate = None
            self.pending_final_review_evidence = None

        self.pause_generation_workflow(GenerationWorkflowStage.CLOTHING_COMPOSITING, message)
        self.candidate_preview.clear()
        self.candidate_preview.setText("의상 적용을 완료하지 못했습니다. 완성된 결과가 없습니다.")
        self.status_label.setText("상태: 의상 적용 실패 · 완성된 결과 없음")
        for button in (self.approve_candidate_button, self.reject_candidate_button,
                       self.save_candidate_button, self.open_original_size_button):
            button.setEnabled(False)

        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("로컬 정밀화 실행 실패")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_native_refinement_worker(self) -> None:
        self.native_refinement_worker = None
        self.native_refinement_thread = None

    def show_character_candidate(
        self,
        character_candidate: CharacterGenerationCandidate,
    ) -> None:
        """메모리에 있는 생성 후보를 GUI 미리보기로 표시한다."""
        candidate_pixmap = self.create_character_candidate_pixmap(
            character_candidate
        )
        self.candidate_preview.setPixmap(candidate_pixmap)

    def _review_final_candidate(self, initial_decision: str) -> None:
        """8단계 근거를 보여주고 명시적인 사용자 결정 하나를 저장한다."""
        candidate = self.pending_character_candidate
        evidence = self.pending_final_review_evidence
        if candidate is None:
            return

        if evidence is None:
            QMessageBox.warning(
                self,
                "8단계 비교 증거 없음",
                "이 후보에는 공통 오케스트레이터의 8단계 비교 증거가 없습니다. "
                "기존 외부 후보는 8단계 승인 대상으로 처리하지 않습니다.",
            )
            return

        dialog = FinalCandidateReviewDialog(
            evidence,
            candidate.image,
            character_reference=self.style_path,
            garment_reference=self.selected_outfit_path,
            initial_decision=initial_decision,
            parent=self,
        )
        if self.execute_approval_dialog(dialog) != QDialog.DialogCode.Accepted:
            return

        decision = dialog.selected_decision
        if decision is None:
            return

        orchestrator = self.pending_final_review_orchestrator
        try:
            if orchestrator is not None:
                decision_path = orchestrator.record_final_review_decision(
                    decision
                )
            else:
                decision_path = write_final_review_decision(
                    decision,
                    evidence.output_directory,
                )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "8단계 결정 기록 실패", str(error))
            return

        record = dict(candidate.design_reference_record or {})
        record["approval"] = (
            "user_rejected"
            if decision.decision == REJECTED
            else (
                "user_approved_with_refinement"
                if decision.refinement_targets
                else "user_approved"
            )
        )
        record["final_review_decision"] = {
            **decision.record(),
            "path": str(decision_path),
        }
        self.pending_character_candidate = replace(
            candidate,
            design_reference_record=record,
        )

        if decision.decision == REJECTED:
            action_messages = {
                "retry_new_seed": (
                    "거절 후보 제외 완료. 전체 로컬 파이프라인 실행을 누르면 "
                    "새 Seed 후보를 생성합니다."
                ),
                "retry_same_seed_guidance": (
                    "동일 Base·Seed 부분 재유도 요청을 기록했습니다. "
                    "1~7단계 유도 실행 연결 전에는 자동 GPU 재시도를 시작하지 않습니다."
                ),
                "return_to_input_review": (
                    "거절 후보 제외 완료. 참조 분석·태그·마스크를 수정한 뒤 다시 실행하세요."
                ),
                "stop": "거절 후보 제외 완료. 현재 실행을 종료했습니다.",
            }
            self.release_pending_candidate(
                "상태: " + action_messages.get(
                    decision.next_action,
                    "거절 후보를 최종 선택에서 제외했습니다.",
                )
            )
            return

        self.candidate_is_approved = True
        self.approve_candidate_button.setEnabled(False)
        self.reject_candidate_button.setEnabled(False)
        self.save_candidate_button.setEnabled(True)
        self.discard_candidate_button.setEnabled(True)
        if decision.refinement_targets:
            targets = ", ".join(decision.refinement_targets)
            self.status_label.setText(
                "상태: 조건부 승인 - 결과를 보존하고 미세조정 대상 "
                f"{targets}을 기록했습니다. 저장 여부를 선택하세요."
            )
        else:
            self.status_label.setText(
                "상태: 최종 승인 - 저장 또는 저장하지 않음을 선택하세요."
            )

    @Slot(str, str, object)
    def generation_failed(self, message, details, pipeline):
        self.pipeline = pipeline
        self.generate_button.setEnabled(True)
        self.status_label.setText(f"상태: 이미지 생성 실패 ({message})")
        failed_stage = (
            self.workflow_context.current_stage
            if self.workflow_context is not None
            and self.workflow_context.current_stage
            is not GenerationWorkflowStage.FAILED
            else GenerationWorkflowStage.BASE_GENERATING
        )
        self.pause_generation_workflow(
            failed_stage,
            f"이미지 생성 실패: {message}",
        )
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle("이미지 생성 실패")
        dialog.setText(message)
        dialog.setDetailedText(details)
        dialog.exec()

    @Slot()
    def clear_worker(self):
        self.worker = None
        self.worker_thread = None

    def _save_legacy_candidate(self) -> None:
        """예전 8단계 승인 후보를 사용자가 고른 폴더에 저장한다(옛 경로)."""
        candidate = self.pending_character_candidate
        evidence = self.pending_final_review_evidence
        if candidate is None or not self.candidate_is_approved:
            return

        if evidence is None:
            QMessageBox.warning(
                self,
                "9단계 저장 증거 없음",
                "8단계 비교 증거가 없어 결과를 저장할 수 없습니다.",
            )
            return

        record = dict(candidate.design_reference_record or {})
        decision_record = record.get("final_review_decision")
        if not isinstance(decision_record, dict):
            QMessageBox.warning(
                self,
                "9단계 승인 결정 없음",
                "8단계 사용자 승인 결정이 없어 결과를 저장할 수 없습니다.",
            )
            return

        current_dir = APP_ROOT
        configured = Path(
            str(
                (self.config or {}).get("paths", {}).get(
                    "output_dir",
                    "outputs",
                )
            )
        )
        default_output_root = (
            configured if configured.is_absolute() else current_dir / configured
        )
        initial_directory = (
            default_output_root
            if default_output_root.is_dir()
            else current_dir
        )
        selected_directory = QFileDialog.getExistingDirectory(
            self,
            "9단계 결과 저장 위치 선택",
            str(initial_directory),
            QFileDialog.Option.ShowDirsOnly,
        )
        if not selected_directory:
            self.status_label.setText(
                "상태: 저장 위치 선택 취소 - 현재 후보를 유지합니다."
            )
            return

        output_root = Path(selected_directory)

        try:
            save_result = save_approved_character_candidate(
                candidate,
                output_root,
                character_reference_path=(
                    Path(self.style_path) if self.style_path else None
                ),
                clothing_reference_path=self.selected_outfit_path,
                final_review_evidence=evidence,
                final_review_decision=decision_record,
            )
            storage_record = create_storage_record(
                candidate_id=evidence.candidate_id,
                stage8_decision=str(decision_record.get("decision")),
                status=SAVED,
                storage_class=save_result.storage_class,
                selected_output_root=save_result.output_root,
                image_path=save_result.image_path,
                metadata_path=save_result.metadata_path,
            )
            storage_path = write_storage_record(
                storage_record,
                evidence.output_directory,
            )
            orchestrator = self.pending_final_review_orchestrator
            if orchestrator is not None:
                orchestrator.record_final_result_storage(
                    storage_record,
                    storage_path,
                )
        except (OSError, ValueError, RuntimeError) as error:
            self.status_label.setText(f"상태: 저장 실패 ({error})")
            QMessageBox.critical(self, "저장 실패", str(error))
            return

        saved_image_path = save_result.image_path
        storage_label = (
            "미세조정 대기 결과"
            if save_result.storage_class == "refinement_checkpoint"
            else "최종 승인 결과"
        )
        self.release_pending_candidate(
            f"상태: {storage_label} 저장 완료 - {saved_image_path}"
        )
        QMessageBox.information(
            self,
            "저장 완료",
            f"{storage_label}를 저장했습니다.\n{saved_image_path}",
        )

    def _discard_legacy_candidate(self) -> None:
        """예전 9단계 '저장하지 않음' 결정을 그림 없이 기록한다(옛 경로)."""
        candidate = self.pending_character_candidate
        evidence = self.pending_final_review_evidence
        if candidate is None:
            return

        record = dict(candidate.design_reference_record or {})
        decision_record = record.get("final_review_decision")
        if evidence is None or not isinstance(decision_record, dict):
            QMessageBox.warning(
                self,
                "9단계 저장 결정 없음",
                "8단계 증거와 사용자 결정이 없어 저장하지 않음을 기록할 수 없습니다.",
            )
            return

        try:
            storage_record = create_storage_record(
                candidate_id=evidence.candidate_id,
                stage8_decision=str(decision_record.get("decision")),
                status=DISCARDED,
            )
            storage_path = write_storage_record(
                storage_record,
                evidence.output_directory,
            )
            orchestrator = self.pending_final_review_orchestrator
            if orchestrator is not None:
                orchestrator.record_final_result_storage(
                    storage_record,
                    storage_path,
                )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(
                self,
                "저장하지 않음 기록 실패",
                str(error),
            )
            return

        self.release_pending_candidate(
            "상태: 저장하지 않음 - 이미지 파일을 만들지 않았습니다."
        )
