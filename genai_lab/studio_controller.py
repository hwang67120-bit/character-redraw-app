"""작업실 이미지 생성의 읽기 시작점.

gui_main.GenAILabWindow.start_generation → StudioController.start
주 흐름: start → inputs_ready → generated → select → approve → save.
분석·생성은 launch로 작업 스레드에 맡기고 finished가 GUI에서 다음 단계로 연결한다.
사용자 확인에서 취소하면 생성하지 않고, 실패하면 완성 후보를 제공하지 않는다.

이 파일은 주 흐름 → 실행 보조 → 확인창 순서로 읽는다.
모델·태그 계산의 세부 구현은 studio_generation, 전체 지도는 docs/CODE_FLOW.md.
"""

from pathlib import Path
from dataclasses import replace
import threading
import logging
import traceback
import uuid
from types import SimpleNamespace
from PySide6.QtCore import QThread, Qt, Signal, QObject
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
    QComboBox, QPlainTextEdit, QLineEdit, QWidget, QPushButton, QMessageBox, QFileDialog, QScrollArea)
from genai_lab.studio_generation import (StudioRuntime, StudioResults, analyze_inputs,
    build_request, generate_onepass_request, record)
from genai_lab.onepass_generation import OnePassCancelled, validate_local_models
from genai_lab.generation_cleanup import (
    CancelledGeneration, GenerationCleanupError, detach_error_frames, release_cuda_cache,
)
from genai_lab.studio_background import prepare_backgrounds
from genai_lab.studio_optional_finishing import finish_selected
from genai_lab.studio_finishing_gui import choose_finished, NOTICE as FINISHING_NOTICE
from genai_lab.studio_proportion import prepare_studio_pose, prepare_studio_head, confirmed_options
from genai_lab.studio_proportion_gui import select_head_region, review_head_outline
from genai_lab.studio_garment_warnings import garment_warnings, garment_review
from genai_lab.character_features import features_text, parse_features_text, tag_features, weak_note
from genai_lab.character_preferences import (load_character_features, save_character_features,
                                             load_character_body_parts, load_character_gender, save_character_body_parts,
                                             save_character_gender)
from genai_lab.outfit_support import support_summary, support_warnings
from genai_lab.onepass_prompt import AppearanceOverrides, PartAppearance, appendage_tags

class StudioController(QObject):
    """한 요청의 입력 확인부터 승인·저장까지 연결한다. 자동 승인은 하지 않는다."""

    def __init__(self, window):
        """작업실의 작업 제어기를 만든다: 한 번에 하나의 뒤 작업만 돌리고, 결과를 화면에 넘기는 일을 맡는다.

        입력: window — 주 창.
        반환: 없음. 상태(task·results·runtime·run_directory 등)는 모두 비운 채 시작한다.
        """
        super().__init__(window)
        self.window = window
        self.task = None
        self.cleanup_blocked = False
        self.last_cleanup_report = None
        self.analysis = None
        self.results = None
        self.runtime = None
        self.proportion_enabled = False
        self.shoulder_enabled = False
        self.proportion_pending = None
        self.prepared_proportion_pose = None
        self.run_directory = None
        self.confirming = False
        self.pending_action = None
        self.pending_error = None
        self.tail_context = None
        self.tail_settings_path = remembered_qwen_settings() or str(StudioRuntime().qwen_settings)
        self.pending_tail_recognition = None
        self.finishing_context = None
        self.outfit_edit_enabled = False
        self.head_accessories = "keep"
        self.last_saved = None
        self.character_memory = None          # 캐릭터 기억(H1-B). None이면 기본 위치(character_memory.default_root)
        self.character_id = None              # 이번 실행이 연결된 캐릭터(승인 저장 때 등록)
        self.approved_edit = None             # ① 승인한 옷 바꾸기 결과(저장 경로, 그때의 캐릭터 그림) — ②가 이어 쓴다
        self.product = None                   # 사용자 화면(studio_product.ProductFlow, D-151). None이면 개발·평가 화면
        self.output_root = Path(__file__).resolve().parents[1] / "outputs" / "studio-runs"
        window.studio_candidate_combo.currentIndexChanged.connect(self.select)
        window.studio_cancel_button.clicked.connect(self.cancel)
        window.tail_edit_button.clicked.connect(self.edit_tail)
        window.studio_finish_button.clicked.connect(self.finish_selected_image)
        window.studio_raw_button.clicked.connect(lambda: self.original(raw=True))
        window.studio_before_head_button.clicked.connect(self.toggle_before_head)
        from genai_lab.studio_identity_report import IdentityReportController
        self.identity_report_controller = IdentityReportController(self)
        from genai_lab.studio_head_paste_gui import HeadPasteController
        self.head_paste_controller = HeadPasteController(self)

    @property
    def occupied(self):
        """지금 다른 일을 시작하면 안 되는 상태인지.

        반환: bool — 작업 중, 확인 창이 열려 있음, 결과가 아직 처리되지 않음, GPU 정리 미완료 중 하나라도 해당하면 True.
        """
        return self.task is not None or self.confirming or self.results is not None or self.cleanup_blocked

    # 1. 입력 준비: CPU 분석 완료 후 inputs_ready로 이어진다.

    def start(self):
        """개발 화면의 '이미지 생성' 시작점. 실행 폴더와 실행 설정을 만들고 입력 분석을 시작한다.

        입력: 없음(화면에서 고른 방식·선택 칸을 읽는다).
        반환: 없음. 바쁘거나 입력이 준비되지 않았으면 시작하지 않는다. 준비에 실패하면 오류 안내로 넘긴다.
        """
        w = self.window
        if self.occupied or not w.can_start_registered_generation():
            return

        try:
            # 새 사전 검사 실패로 이전 실행 상태를 덮어쓰지 않는다.
            self.run_directory = self.output_root / uuid.uuid4().hex
            self.run_directory.mkdir(parents=True)
            self.runtime = StudioRuntime.from_environment()
            self.outfit_edit_enabled = w.studio_method_combo.currentData() == "edit"
            self.proportion_enabled = not self.outfit_edit_enabled and w.studio_proportion_checkbox.isChecked()
            self.shoulder_enabled = self.proportion_enabled and w.studio_shoulder_checkbox.isChecked()
            self.head_accessories = "keep"  # D-105: 머리 장식은 항상 원본대로 유지(자동)
            self.proportion_pending = None
            self.prepared_proportion_pose = None
            self.head_paste_controller.generation_context = None
            if not self.outfit_edit_enabled:  # 원본 편집형은 SDXL 생성 모델을 쓰지 않는다
                validate_local_models(self.runtime.generation)

            w.candidate_preview.clear()
            w.candidate_preview.setText("선택한 캐릭터와 옷을 준비하고 있습니다.")
            w.status_label.setText("상태: 캐릭터와 옷 확인 중")
            character, garment = Path(w.style_path), Path(w.selected_outfit_path)
            require_face = not self.outfit_edit_enabled       # 얼굴 크롭은 예전 4장 생성만 쓴다
            self.launch(lambda cancel, progress: analyze_inputs(character, garment,
                self.run_directory / "inputs", self.runtime, cancelled=cancel, require_face=require_face), self.inputs_ready)
        except Exception as error:
            self.fail(error, traceback.format_exc())
            self.controls()

    def edit_result_ready(self):
        """화면의 ① 결과를 사람이 승인했는가(저장 전이어도). 자유 생성 결과는 ①이 아니다."""
        results = self.results
        return (results is not None and getattr(results, "edit_mode", False) and not getattr(results, "free_mode", False)
                and results.status == "user_approved")

    def chain_base(self):
        """②가 이어 쓸 ① 승인 결과 파일(같은 캐릭터 그림일 때만). 없으면 None."""
        if not self.approved_edit:
            return None

        path, character = self.approved_edit
        if (
            str(character) != str(self.window.style_path)
            or not Path(path).is_file()
            or not Path(path).with_suffix(".review.json").is_file()
        ):
            return None

        return Path(path)

    def start_staging(self):
        """② 자세·장면(한 줄 흐름). ① 결과를 승인했으면 저장·다시 열기 없이 그 결과(편집본)를 기준으로, 아니면 캐릭터 그림 그대로."""
        if self.task is not None or self.confirming or self.cleanup_blocked:
            return

        if self.edit_result_ready():
            try:        # 승인한 같은 바이트를 승인 기록(.review.json)과 함께 실행 폴더에 저장한다 — 편집본 기준의 승인 근거
                saved = self.results.export(self.run_directory / "approved-edit.png")
            except Exception as error:
                QMessageBox.warning(self.window, "② 자세·장면", "승인한 옷 바꾸기 결과를 준비하지 못했습니다.\n" + str(error))
                return

            note = self.register_saved(saved)
            self.approved_edit = (saved, str(self.window.style_path))
            self.results = None
            self.window.status_label.setText(f"상태: ① 결과를 {saved}에 저장했습니다{note} · ② 입력 확인으로 이어 갑니다.")

        base = self.chain_base()
        self.start_free_generation(source=base)

    def start_free_generation(self, source=None):
        """자유 생성(자세·장면 새로 만들기)의 시작점. 기준 그림 분석을 뒤에서 시작한다.

        입력: source — 기준 그림 경로. 없으면 화면에 등록된 캐릭터 그림을 쓴다.
        반환: 없음. 분석이 끝나면 free_inputs_ready가 불린다.
        """
        from genai_lab.studio_free_generation import analyze_base
        if self.occupied or not self.window.can_start_registered_generation(require_outfit=False):
            return

        try:
            self.runtime = StudioRuntime.from_environment()
            self.run_directory = self.output_root / uuid.uuid4().hex
            self.run_directory.mkdir(parents=True)
            source = Path(source or self.window.style_path)
            self.launch(lambda cancel, progress: analyze_base(source, self.runtime), self.free_inputs_ready)
        except Exception as error:
            self.fail(error, traceback.format_exc())
            self.controls()

    def free_inputs_ready(self, analysis):
        """기준 그림 분석이 끝나면 입력 확인 창을 띄우고, 확인되면 자유 생성을 뒤에서 시작한다.

        입력: analysis — 기준 그림 분석 결과.
        반환: 없음. 설정을 읽지 못하면 오류 안내로 넘기고, 확인을 취소하면 생성하지 않는다.
        """
        from genai_lab.studio_free_generation import confirm_free_inputs
        from genai_lab.qwen_outfit_edit import load_qwen_settings
        self.analysis = analysis
        try:  # 편집 경로와 같이 설정 문제는 작업실 오류 안내로 보여 준다(검토 6번)
            settings = load_qwen_settings(self.runtime.qwen_settings)
        except (ValueError, OSError, TypeError) as error:
            self.fail(error, traceback.format_exc())
            self.controls()
            return

        self.confirming = True
        self.controls()
        try:
            decision = confirm_free_inputs(self.window, analysis, self.memory())
        finally:
            self.confirming = False

        if decision is None:
            self.window.status_label.setText("상태: 자유 생성 입력 확인 취소 · 생성하지 않았습니다.")
            self.controls()
            return

        source = Path(analysis["source"])
        link = decision.pop("character_link", None)
        save_character_features(source, decision["character_features"])
        save_character_gender(source, decision["gender"])
        save_character_body_parts(source, decision["body_parts"])
        self.apply_character_link(
            source, link, decision["gender"], decision["body_parts"], decision["character_features"]
        )

        def operation(cancel, progress):
            """뒤에서 도는 자유 생성 본체(run_free_generation 호출).

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: run_free_generation의 결과.
            """
            from genai_lab.free_generation_pipeline import run_free_generation
            return run_free_generation(source, settings=settings, runtime=self.runtime,
                                       directory=self.run_directory / "free-generation", cancelled=cancel,
                                       progress=progress, **decision)

        self.launch(operation, self.free_generated)

    def free_generated(self, outcome):
        """자유 생성이 끝났을 때 시도 목록과 미리보기를 채운다.

        입력: outcome — 자유 생성 결과.
        반환: 없음.
        """
        from genai_lab.free_generation_results import FreeGenerationResults
        self.results = FreeGenerationResults(outcome)
        combo = self.window.studio_candidate_combo
        combo.blockSignals(True)
        combo.clear()
        for candidate in self.results.candidates:      # 두 시도가 있으면 사람이 바꿔 보고 고른다(D-126 ⑤)
            score = candidate.get("violation_score")
            combo.addItem(f"자유 생성 시도 {candidate['attempt']}" + (" · 머리색 보정" if candidate.get("variant") == "hair_restored" else (" · 머리색 자동 보정(추천)" if candidate.get("variant") == "hair_auto" else ""))
                          + ("" if score is None else f" · 자동 위반 관찰 {score}"))

        combo.setCurrentIndex(self.results.selected)
        combo.blockSignals(False)
        self.select(self.results.selected)
        self.window.status_label.setText("상태: 자유 생성 완료 · 사람 품질 검토 대기 · 머리 픽셀 합성 없음")
        self.controls()

    # 2. 사용자 확인: 승인한 조건만 생성 요청으로 만들고, 완료 후 generated로 이어진다.

    def inputs_ready(self, analysis):
        """입력 분석이 끝났을 때 다음 단계로 넘긴다: 옷 바꾸기면 begin_outfit_edit, 아니면 입력 확인 창을 띄운다.

        입력: analysis — 입력 분석 결과.
        반환: 없음. 확인을 취소하면 생성하지 않는다.
        """
        self.analysis = analysis
        if self.outfit_edit_enabled:
            self.begin_outfit_edit(analysis)
            return

        self.confirming = True
        self.controls()
        try:
            decision = confirm_inputs(self.window, analysis,
                self.runtime.prompt.enable_ear_override if self.runtime else False, self.runtime)
        finally:
            self.confirming = False

        if decision is None:
            self.window.status_label.setText("상태: 입력 확인을 취소했습니다. 다른 이미지를 선택할 수 있습니다.")
            self.window.candidate_preview.clear()
            self.window.candidate_preview.setText("아직 생성하지 않았습니다.")
            return

        if self.proportion_enabled:
            self.proportion_pending = decision
            self.window.status_label.setText("상태: 원본 자세 준비 중 · CPU 분석")
            self.launch(lambda cancel, progress: prepare_studio_pose(analysis, self.runtime,
                self.run_directory / "proportion-inputs/pose", cancelled=cancel), self.proportion_pose_ready)
        else:
            self.begin_generation(decision)

    def proportion_pose_ready(self, pose):
        """원본 비율 생성 준비 1단계: 사용자가 머리 영역을 고르게 한 뒤 머리 윤곽 준비를 뒤에서 시작한다.

        입력: pose — 준비된 원본 자세 정보.
        반환: 없음. 머리 영역 선택을 취소하면 비율 준비를 취소한다.
        """
        self.prepared_proportion_pose = pose
        self.confirming = True
        self.controls()
        try:
            selection = select_head_region(self.window, pose)
        finally:
            self.confirming = False
            self.controls()

        if selection is None:
            self.cancel_proportion_setup()
            return

        self.window.status_label.setText("상태: 머리 윤곽 준비 중 · CPU 분석 · 아직 생성하지 않았습니다.")
        directory = self.run_directory / "proportion-inputs" / ("head-" + uuid.uuid4().hex)
        self.launch(lambda cancel, progress: prepare_studio_head(pose, selection, self.runtime,
            directory, cancelled=cancel), self.proportion_head_ready)

    def proportion_head_ready(self, draft):
        """원본 비율 생성 준비 2단계: 머리 윤곽을 사용자가 검토하게 하고, 결과에 따라 다시 고르거나 생성을 시작한다.

        입력: draft — 머리 윤곽 준비 결과(dict). 어깨 보정을 켰으면 여기에 보정 정보를 더한다.
        반환: 없음.
        """
        pose = self.prepared_proportion_pose
        if self.shoulder_enabled:
            from genai_lab.shoulder_control import prepare_shoulder_control
            from genai_lab.studio_proportion import restore_head
            draft["shoulder_correction"] = prepare_shoulder_control(pose["control_file"], pose["control_sha256"],
                pose["joints"], restore_head(draft), Path(draft["head"]["contour_file"]).parent / "shoulder")

        self.confirming = True
        self.controls()
        try:
            choice = review_head_outline(self.window, pose, draft)
        finally:
            self.confirming = False
            self.controls()

        if choice == "retry":
            self.proportion_pose_ready(pose)
        elif choice == "confirm":
            options = confirmed_options(pose, draft, self.runtime)
            if self.shoulder_enabled:
                from genai_lab.proportion_inputs import sha
                path = Path(draft["head"]["contour_file"]).parent / "shoulder/shoulder.json"
                options = replace(
                    options, shoulder_pull="0.85", shoulder_record_file=path, shoulder_record_sha256=sha(path)
                )

            self.head_paste_controller.prepare_generation(self.proportion_pending, pose, options)
        else:
            self.cancel_proportion_setup()

    def cancel_proportion_setup(self):
        """비율 준비를 취소한다. 취소 기록(gui-status.json)을 남기고 화면을 처음 상태로 돌린다.

        입력: 없음.
        반환: 없음.
        """
        self.proportion_pending = None
        self.prepared_proportion_pose = None
        record(self.run_directory / "gui-status.json", {"status": "cancelled", "stage": "proportion_confirmation"})
        self.window.candidate_preview.setText("머리 확인을 취소했습니다. 이미지를 생성하지 않았습니다.")
        self.window.status_label.setText("상태: 비율 확인 취소 · 설정을 바꾸거나 다시 시작할 수 있습니다.")
        self.controls()

    def begin_generation(self, decision, *, pose=None, options=None):
        """확인된 입력으로 그림 4장 생성을 뒤에서 시작한다.

        입력: decision — 입력 확인 결과 (성별, 태그 묶음, 외형 문구), pose — 원본 자세 정보(비율 생성일 때만), options — 비율 생성 옵션(있으면 2단계 생성).
        반환: 없음. 끝나면 generated가 불린다.
        """
        gender, tags, appearance = decision
        kwargs = {"proportion_pose": pose} if pose is not None else {}

        # 선택 저장소는 화면 스레드에서 접근한다. 토크나이저는 로컬 파일만 읽는다.
        request = build_request(self.analysis, tags, gender, confirmed=True, runtime=self.runtime,
                                appearance=appearance, **kwargs)
        self.window.status_label.setText("상태: 2단계 비율 생성 중 · 먼저 1단계 4장을 만듭니다." if options
                                         else "상태: 이미지 만드는 중 · 0/4")
        cancellation = CancelledGeneration(self.run_directory)

        def generate(cancel, progress):
            """뒤에서 도는 생성 본체: 4장을 만들고 방식에 따라 머리 붙이기·마무리·배경 정리까지 한다.

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: 뒤처리까지 끝난 생성 묶음.
            """
            count = [0]

            def on_image(candidate):
                """그림이 한 장 만들어질 때마다 불린다. 의상 검토 기록을 저장하고 진행 수를 화면에 알린다.

                입력: candidate — 방금 만들어진 후보.
                반환: 없음.
                """
                record(candidate.path.parent / "garment-review.json",
                       garment_review(tags, request.inputs.prompt.negative, self.runtime.garment_warnings))
                count[0] += 1
                progress(f"상태: {'2단계 결과 준비' if options else '이미지 만드는 중'} · {count[0]}/4 · 아직 결과 확인 전")

            generation_options = {"proportion": options} if options is not None else {}
            batch = generate_onepass_request(request, cancellation.directory,
                                             cancelled=cancel, on_image=on_image,
                                             on_directory_created=cancellation.claim, **generation_options)
            if options is not None:
                return self.head_paste_controller.apply_automatically(batch, cancel, progress)

            if self.runtime.finishing:
                from genai_lab.studio_finishing import finish_batch
                finish_batch(
                    batch,
                    request.inputs.prompt,
                    replace(self.runtime, finishing_face_reference=True),
                    cancelled=cancel,
                    progress=progress
                )
                return prepare_backgrounds(
                    batch, self.runtime.model_cache, cancelled=cancel, progress=progress, finishing=True
                )

            # CPU 외곽 모델을 로드하기 전에 생성 실행기를 닫는다.
            return prepare_backgrounds(batch, self.runtime.model_cache, cancelled=cancel, progress=progress)

        self.launch(generate, self.generated, on_cancel=cancellation.cleanup)

    # 원본 편집형 의상 교체(D-094): 입력 확인 → Qwen 편집 → 머리·팔 검사 → 결과 1장 검토.

    def begin_outfit_edit(self, analysis):
        """옷 바꾸기(원본 편집)의 시작점: 저장된 캐릭터 정보를 불러와 확인 창을 띄우고, 확인되면 편집을 뒤에서 시작한다.

        입력: analysis — 입력 분석 결과.
        반환: 없음. 설정을 읽지 못하면 오류 안내로 넘기고, 확인을 취소하면 시작하지 않는다.
        """
        from genai_lab.qwen_outfit_edit import load_qwen_settings
        try:  # 실행 환경은 작업실 기본 설정(configs/qwen_edit_settings.json)이다. 사용자가 고르지 않는다(D-101).
            settings = load_qwen_settings(self.runtime.qwen_settings)
        except (ValueError, OSError, TypeError) as error:
            self.fail(error, traceback.format_exc())
            return

        source = character_source(analysis)
        saved = load_character_gender(source) if source else None
        saved_parts = load_character_body_parts(source) if source else None
        saved_features = load_character_features(source) if source else None
        link_info, memory = None, None
        if source and Path(source).is_file():     # 캐릭터 기억(H1-B): 연결된 캐릭터가 있으면 그 확정값을 미리 채운다
            from genai_lab.studio_free_generation import character_link_info
            link_info, identity, _, memory = character_link_info(Path(source), self.memory())
            if link_info is not None and link_info["source"] == "memory":
                saved, saved_parts, saved_features = identity["gender"], identity["body_parts"], identity["features"]

        self.confirming = True
        self.controls()
        try:
            confirmed = confirm_outfit_edit(self.window, analysis, self.head_accessories, saved_gender=saved,
                                            saved_body_parts=saved_parts, saved_features=saved_features,
                                            link_info=link_info, memory=memory)
        finally:
            self.confirming = False

        if not confirmed:
            self.window.status_label.setText("상태: 옷 바꾸기를 취소했습니다. 다른 이미지를 선택할 수 있습니다.")
            self.window.candidate_preview.clear()
            self.window.candidate_preview.setText("아직 생성하지 않았습니다.")
            self.controls()
            return

        gender, body_parts = confirmed["gender"], confirmed["body_parts"]
        features = confirmed.get("features")
        provenance = confirmation_provenance(analysis, saved, saved_parts, body_parts)
        provenance["character_features"] = dict(source="user_confirmed", prefill="saved" if saved_features else "tags")
        if source and gender != saved:
            save_character_gender(source, gender)  # 한 번 고른 성별은 다음부터 자동으로 쓴다
        if source and body_parts != saved_parts:
            save_character_body_parts(source, body_parts)
        if source and features is not None and features != saved_features:
            save_character_features(source, features)   # 한 번 확정한 특징표는 다음부터 미리 채운다(D-120)
        if source:
            self.apply_character_link(Path(source), confirmed.get("character_link"), gender, body_parts, features)

        self.release_tail_predecessor()
        directory = self.run_directory / "outfit-edit"
        inputs = Path(analysis["directory"])
        accessories, runtime = self.head_accessories, self.runtime

        def operation(cancel, progress):
            """뒤에서 도는 옷 바꾸기 본체(run_outfit_pipeline 호출).

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: run_outfit_pipeline의 결과.
            """
            from genai_lab.outfit_edit_pipeline import run_outfit_pipeline
            return run_outfit_pipeline(inputs / "character.png", inputs / "garment.png", settings=settings,
                                       head_accessories=accessories, runtime=runtime, directory=directory,
                                       gender=gender, body_parts=body_parts, provenance=provenance,
                                       character_features=features, cancelled=cancel, progress=progress)

        self.window.status_label.setText("상태: 옷 바꾸기 준비 중 · 약 30분 걸릴 수 있습니다.")
        self.launch(operation, self.outfit_edited)

    def memory(self):
        """캐릭터 기억 저장소를 준다.

        입력: 없음.
        반환: CharacterMemory — 따로 지정된 저장소가 있으면 그것, 없으면 기본 저장소.
        """
        from genai_lab.character_memory import CharacterMemory
        return self.character_memory if self.character_memory is not None else CharacterMemory()

    def apply_character_link(self, source, link, gender, body_parts, features):
        """확인 창에서 고른 캐릭터 연결을 적용(H1-B). 기억 저장 실패는 생성을 막지 않고 알린다 — 이번 실행은 연결 없이 진행."""
        self.character_id = None
        if not link or features is None:
            return

        from genai_lab.character_memory import apply_link
        try:
            self.character_id = apply_link(self.memory(), source, link, gender=gender, body_parts=body_parts, features=features,
                                           path_record_used=link.get("path_record_used", False))
        except Exception as error:  # noqa: BLE001 — 기억은 편의 기능이다
            QMessageBox.warning(self.window, "캐릭터 기억", "캐릭터 연결을 저장하지 못해 이번에는 연결 없이 진행합니다.\n" + str(error))

    def outfit_edited(self, outcome):
        """옷 바꾸기가 끝났을 때 결과 1장을 화면에 올린다.

        입력: outcome — 옷 바꾸기 결과.
        반환: 없음.
        """
        from genai_lab.outfit_edit_results import OutfitEditResults
        self.results = OutfitEditResults(outcome, appendage_review_required=bool(
            self.analysis and any(appendage_tags(self.analysis["groups"]["fixed"]).values())))
        combo = self.window.studio_candidate_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("옷 바꾼 결과")
        combo.blockSignals(False)
        self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
        self.window.status_label.setText("상태: 결과 1장 준비됨 · 확인해 주세요. " + self.results.head_notice)
        self.controls()

    # 3. 생성 완료: 원시 결과를 검토 대기로 표시한다. 아직 승인·저장 상태가 아니다.

    def generated(self, batch):
        """생성이 끝났을 때 결과 목록을 채우고 첫 결과를 보여 준다.

        입력: batch — 생성 묶음.
        반환: 없음.
        """
        self.results = StudioResults(batch, appendage_review_required=bool(
            self.analysis and any(appendage_tags(self.analysis["groups"]["fixed"]).values())))
        combo = self.window.studio_candidate_combo
        combo.blockSignals(True)
        combo.clear()
        for i in range(len(batch.candidates)):
            combo.addItem(f"결과 {i+1}")

        combo.blockSignals(False)
        self.select(0)
        self.window.status_label.setText("상태: 결과 4장 준비됨 · 마음에 드는 결과를 골라 확인해 주세요. " + self.results.head_notice)
        self.controls()

    # 4. 결과 선택: 후보를 바꾸면 기존 승인은 해제된다.

    def select(self, index):
        """결과를 바꿔 고르고 미리보기와 상태 글을 맞춘다.

        입력: index — 결과 번호(0부터). 결과가 없거나 음수면 아무것도 하지 않는다.
        반환: 없음.
        """
        if self.results is None or index < 0:
            return

        self.results.select(index)
        self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
        self.window.status_label.setText(f"상태: 결과 {index+1} 확인 전 · 다른 결과와 비교할 수 있습니다. " + self.results.head_notice)
        self.controls()

    # 5. 사용자 승인: 캐릭터·의상·노출 확인을 저장한다.

    def approve(self):
        """지금 결과에 대한 확인 창을 띄우고, 사용자가 확인 항목을 체크하면 승인한다.

        입력: 없음.
        반환: 없음. 취소하면 그대로 둔다.
        """
        if self.results is None:
            return

        candidate = (SimpleNamespace(path=self.results.current_path, edit_mode=True) if getattr(self.results, "edit_mode", False)
                     else replace(self.results.candidate, path=self.results.current_path))
        if getattr(self.results, "free_mode", False):
            from genai_lab.studio_free_generation import confirm_free_result
            checks = confirm_free_result(self.window, self.results)
        else:
            checks = confirm_result(self.window, candidate, self.analysis)

        if checks is not None:
            try:
                self.results.approve(checks)
                self.window.status_label.setText("상태: 결과 확인 완료 · 저장 위치를 선택해 주세요.")
            except Exception as error:
                QMessageBox.warning(self.window, "확인 필요", str(error))

        self.controls()

    # 6. 내보내기: 승인한 이미지와 동일한 파일만 지정 위치에 저장한다.

    def save(self):
        """승인한 결과를 사용자가 고른 위치에 PNG로 저장한다.

        입력: 없음(위치는 저장 창에서 고른다).
        반환: 없음. 취소하면 그대로 둔다. 저장하면 결과 화면을 비운다. 옷 바꾸기 결과는 ② 자세·장면이 이어 쓸 수 있게 기억한다.
        """
        if self.results is None:
            return

        path, _ = QFileDialog.getSaveFileName(self.window, "이미지 저장", "character.png", "PNG (*.png)")
        if not path:
            return

        try:
            edit_result = getattr(self.results, "edit_mode", False) and not getattr(self.results, "free_mode", False)
            self.last_saved = self.results.export(path)
            if edit_result:                     # 저장한 ① 결과도 ②가 이어 쓸 수 있다
                self.approved_edit = (self.last_saved, str(self.window.style_path))

            self.window.status_label.setText(f"상태: 저장 완료 · {path}" + self.register_saved(self.last_saved)
                                             + (" · ②로 자세·장면을 이어 만들 수 있습니다" if edit_result else ""))
            self.results = None
            self.controls()
        except Exception as error:
            QMessageBox.warning(self.window, "저장하지 못했습니다", str(error))

    def register_saved(self, saved):
        """승인·저장한 결과를 연결된 캐릭터에 등록(근거: 같은 그림의 '같은 캐릭터' 승인 기록). 반환: 상태 줄에 붙일 말."""
        if not self.character_id or saved is None:
            return ""

        try:
            record = self.memory().register_approved(self.character_id, saved, Path(saved).with_suffix(".review.json"))
            return f" · 캐릭터 '{record['name']}'의 승인 결과로 기억했습니다"
        except Exception as error:  # noqa: BLE001 — 저장은 이미 끝났다
            return " · 캐릭터 기억 등록 실패: " + str(error)[:120]

    # 다른 선택: 재검토·폐기·취소·원본 보기는 자동 재생성을 요청하지 않는다.

    def reject(self):
        """지금 결과를 승인하지 않고 다음 결과를 보여 준다.

        입력: 없음.
        반환: 없음.
        """
        if self.results is not None:
            index = self.results.reject_and_next()
            combo = self.window.studio_candidate_combo
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
            self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
            self.window.status_label.setText(f"상태: 이전 결과 승인 안 함 · 결과 {index+1}을 표시합니다. " + self.results.head_notice)

        self.controls()

    def toggle_before_head(self):
        """머리 붙이기 전·후 보기를 바꾼다.

        입력: 없음.
        반환: 없음. 결과가 없거나 작업 중이면 아무것도 하지 않는다.
        """
        if self.results is None or self.task is not None or self.confirming:
            return

        self.results.toggle_head_view()
        self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
        self.window.status_label.setText("상태: " + self.results.head_notice + " · 저장 전 다시 확인해 주세요.")
        self.controls()

    def discard(self):
        """결과를 저장하지 않고 버린다. '버림' 상태를 기록하고 화면을 비운다.

        입력: 없음.
        반환: 없음.
        """
        if self.results is not None:
            self.results.status = "discarded"
            self.results.persist()

        self.results = None
        self.window.candidate_preview.clear()
        self.window.candidate_preview.setText("결과를 저장하지 않았습니다.")
        self.window.status_label.setText("상태: 새 이미지를 만들 수 있습니다.")
        self.controls()

    def cancel(self):
        """실행 중인 작업에 취소를 요청한다. 취소는 현재 단계가 안전하게 끝난 뒤 이뤄진다.

        입력: 없음.
        반환: 없음.
        """
        if self.task and self.task.request_cancel():
            self.window.status_label.setText("상태: 취소 중 · 현재 단계를 안전하게 마칠 때까지 기다려 주세요.")

    def original(self, *, raw=False):
        """결과를 원본 크기로 보는 창을 띄운다.

        입력: raw — True면 배경 정리 전의 처음 생성 그림, False면 지금 결과.
        반환: 없음. 결과가 없으면 아무것도 하지 않는다.
        """
        if self.results is None:
            return

        dialog = QDialog(self.window)
        dialog.setWindowTitle("생성 원본(raw) · 배경 정리 전" if raw else "결과 원본 크기")
        dialog.resize(850, 800)
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea()
        image = QLabel()
        image.setPixmap(QPixmap(str(self.results.raw_path if raw else self.results.current_path)))
        scroll.setWidget(image)
        layout.addWidget(scroll)
        dialog.exec()

    def finish_selected_image(self):
        """지금 결과에 고화질 마무리를 뒤에서 시작한다.

        입력: 없음.
        반환: 없음. 결과가 없거나 작업 중이거나 마무리를 쓸 수 없는 상태면 시작하지 않는다.
        """
        if self.results is None or self.task is not None or self.confirming:
            return
        if self.results.finishing_unavailable_reason:
            return

        if any(value is not None and hasattr(value, "isRunning") and value.isRunning()
               for name, value in vars(self.window).items() if name.endswith("thread")):
            QMessageBox.information(self.window, "실행 중", "현재 작업이 끝난 뒤 마무리해 주세요.")
            return

        try:
            before_sha = self.results.verify_current()
            destination = self.results.batch.directory / "optional-finishing" / uuid.uuid4().hex
            context = {"selected": self.results.selected, "before": str(self.results.current_path),
                       "before_sha256": before_sha, "directory": str(destination)}
            self.finishing_context = context

            # 원본 비율 참고 결과는 지금 보는 그림(머리 붙이기 또는 붙이기 전)의 전체 원본을 마무리한다.
            candidate = self.results.finishing_candidate(destination.parent / (destination.name + "-source"))
            runtime = self.runtime or StudioRuntime.from_environment()
            self.release_tail_predecessor()
            self.window.status_label.setText("상태: 선택한 한 장 고화질 마무리 중 · 원본은 그대로 보관합니다.")
            self.launch(lambda cancel, progress: finish_selected(candidate, context["before"], before_sha,
                destination, runtime, cancelled=cancel, progress=progress), self.finishing_ready,
                on_error=self.finishing_failed)
        except Exception as error:
            self.finishing_failed(error, traceback.format_exc())

    def finishing_ready(self, info):
        """마무리가 끝났을 때 결과를 검증하고, 사용자가 전후를 비교해 채택할지 고르게 한다.

        입력: info — 마무리 결과 기록.
        반환: 없음. 그사이 선택이나 기준 그림·기록이 바뀌었으면 ValueError.
        """
        context = self.finishing_context
        if (not context or self.results is None or self.results.selected != context["selected"]
                or self.results.verify_current() != context["before_sha256"]):
            raise ValueError("마무리 중 선택한 기준 이미지가 변경됐습니다.")

        self.confirming = True
        self.controls()
        try:
            # 파생 결과를 보여주기 전에 화면 스레드에서 검증한다.
            from genai_lab.studio_optional_finishing import finishing_info
            verified = finishing_info(context["directory"], self.results.finishing_raw_sha(), context["before_sha256"])
            if verified != info:
                raise ValueError("마무리 결과 기록이 변경됐습니다.")

            adopted = choose_finished(self.window, context["before"], info)
            record(Path(context["directory"]) / "selection.json",
                   {"selection": "finished" if adopted else "original", "reviewer": "user"})
            if adopted:
                self.results.adopt_finishing(context["directory"])

            self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
            self.window.status_label.setText("상태: 마무리본 선택 · 저장 전 결과를 확인해 주세요." if adopted
                                            else "상태: 마무리 전 원본을 유지합니다.")
            self.finishing_context = None
        finally:
            self.confirming = False
            self.controls()

    def finishing_failed(self, error, details=""):
        """마무리가 실패하거나 취소됐을 때 기록을 남기고 원래 결과를 그대로 보여 준다.

        입력: error — 일어난 예외, details — 자세한 내용(글).
        반환: 없음.
        """
        cancelled = isinstance(error, OnePassCancelled)
        context, self.finishing_context = self.finishing_context, None
        if context:
            try:
                record(Path(context["directory"]) / "gui-status.json",
                       {"status": "cancelled" if cancelled else "failed", "error": str(error), "detail": details})
            except Exception:
                logging.getLogger(__name__).exception("마무리 실패 기록 저장 실패")

        if self.results is not None:
            self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))

        self.window.status_label.setText("상태: 마무리 취소 · 원본 유지" if cancelled else "상태: 마무리 실패 · 원본 유지")
        if not cancelled:
            QMessageBox.warning(self.window, "원본을 유지합니다", str(error))

        self.controls()

    # 선택적 꼬리 보정: 정상 완료 후보만 사용하며, 실패해도 후보 묶음을 버리지 않는다.

    def edit_tail(self):
        """지금 결과의 꼬리 고치기 시작점: 입력 창을 띄우고 꼬리 인식을 뒤에서 시작한다.

        입력: 없음.
        반환: 없음. 결과가 없거나 작업 중이거나 캐릭터에 꼬리가 없으면 아무것도 하지 않는다.
        """
        if (self.results is None or self.task is not None or self.confirming or not self.analysis
                or not appendage_tags(self.analysis["groups"]["fixed"])["tail"]):
            return

        if any(value is not None and hasattr(value, "isRunning") and value.isRunning()
               for name, value in vars(self.window).items() if name.endswith("thread")):
            QMessageBox.information(self.window, "실행 중", "현재 작업이 끝난 뒤 꼬리를 고쳐 주세요.")
            return

        from genai_lab.qwen_tail_gui import TailInputDialog
        from genai_lab.qwen_tail_edit import prepare_tail_spec
        from genai_lab.qwen_preservation import file_sha
        self.confirming = True
        self.controls()
        try:
            basis_sha = self.results.verify_basis()
            source = self.analysis["source"]
            source_sha = self.analysis["references"].get("character", {}).get("sha256") or file_sha(source)
            dialog = TailInputDialog(source, source_sha, self.window, settings_path=self.tail_settings_path)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return

            self.tail_settings_path = dialog.settings_path
            root = self.results.batch.directory / "tail-edits" / uuid.uuid4().hex
            spec = prepare_tail_spec(self.results.basis_path, source, dialog.canvas.box,
                pattern=dialog.pattern.currentData(), tip=dialog.tip.text(), confirmed=dialog.confirm.isChecked(),
                directory=root / "inputs", source_sha256=source_sha, image_sha256=basis_sha)
            from genai_lab.tail_complexity import persist_advisory
            advisory = persist_advisory(root / "complexity", spec, getattr(dialog, "complexity_result", None))
            self.tail_context = {"directory": root / "edit", "source": spec.source_path,
                                 "tail_complexity": advisory,
                                 "before": spec.image_path, "basis_sha256": basis_sha,
                                 "selected": self.results.selected}
            self.release_tail_predecessor()
            recognition = getattr(dialog, "recognition_enabled", None)
            if recognition is not None and recognition.isChecked():
                from genai_lab.tail_recognition import RecognitionSettings, recognize_tail
                config = RecognitionSettings.load(dialog.recognition_settings_path)
                self.pending_tail_recognition = (spec, dialog.settings)

                def analyze(cancel, progress):
                    """뒤에서 도는 꼬리 인식 본체(recognize_tail 호출).

                    입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
                    반환: recognize_tail의 결과(인식 보고서).
                    """
                    return recognize_tail(spec, config, root / "recognition", cancelled=cancel, progress=progress)

                self.launch(analyze, self.tail_recognized, on_error=self.tail_failed)
            else:
                self.launch_tail_edit(spec, dialog.settings)
        except Exception as error:
            self.tail_failed(error, traceback.format_exc())
        finally:
            self.confirming = False
            self.controls()

    def release_tail_predecessor(self):
        """인식이나 편집 시작 전에 이전 생성 모델을 해제한다."""
        pipeline = getattr(self.window, "pipeline", None)
        self.window.pipeline = None
        if pipeline is not None:
            remove = getattr(pipeline, "remove_all_hooks", None)
            if callable(remove):
                remove()

            del remove

        del pipeline

    def tail_recognized(self, report):
        """꼬리 인식이 끝났을 때 사용자가 인식 결과를 검토하게 하고, 채택하면 편집을 시작한다.

        입력: report — 꼬리 인식 보고서.
        반환: 없음. 검토 결과는 recognition-review.json에 남긴다. 채택하지 않으면 편집하지 않는다.
        """
        from genai_lab.qwen_tail_gui import review_tail_recognition
        from genai_lab.qwen_record_io import write_json
        spec, settings = self.pending_tail_recognition
        self.pending_tail_recognition = None
        self.confirming = True
        self.controls()
        try:
            if self.results.selected != self.tail_context["selected"]:
                raise ValueError("인식 중 선택 이미지가 변경됐습니다.")

            approval = review_tail_recognition(self.window, spec, report)
            root = self.tail_context["directory"].parent
            write_json(root / "recognition-review.json", {"adopted": approval is not None, "approval": approval})
            if approval is None:
                self.tail_context = None
                self.window.status_label.setText("상태: 이미지 인식 내용 미채택 · 편집하지 않았습니다.")
                return

            self.launch_tail_edit(replace(spec, recognition=approval), settings)
        finally:
            self.confirming = False
            self.controls()

    def launch_tail_edit(self, spec, settings):
        """꼬리 편집을 뒤에서 시작한다.

        입력: spec — 꼬리 편집 명세, settings — 편집 실행 설정.
        반환: 없음.
        """
        from genai_lab.qwen_tail_edit import make_tail_request, TailEditWorkflow, run_tail_edit
        request = make_tail_request(spec, settings=settings)
        flow = TailEditWorkflow(spec)
        directory = self.tail_context["directory"]
        advisory = self.tail_context.get("tail_complexity")

        def operation(cancel, progress):
            """뒤에서 도는 꼬리 편집 본체(run_tail_edit 호출). 끝나면 꼬리 분석 부가 기록을 덧붙인다(실패해도 편집 결과는 유지).

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: run_tail_edit의 결과.
            """
            def report(data):
                """편집 진행 단계 수를 상태 글로 알린다.

                입력: data — 진행 기록(dict, "steps" 목록).
                반환: 없음.
                """
                progress(f"상태: 꼬리 고치는 중 · {len(data.get('steps', []))}/40 · 고치기 전 결과는 보관 중")

            try:
                return run_tail_edit(request, directory, flow, cancelled=cancel, on_progress=report)
            finally:
                if advisory is not None:
                    from genai_lab.tail_complexity import annotate_finished_run
                    try:
                        annotate_finished_run(directory, advisory)
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "꼬리 분석 부가 기록 저장 실패: %s (편집 결과는 유지)", directory, exc_info=True)

        self.window.status_label.setText("상태: 꼬리 편집 준비 중 · 약 30분 걸릴 수 있습니다.")
        self.launch(operation, self.tail_edited, on_error=self.tail_failed)

    def tail_edited(self, product):
        """꼬리 편집이 끝났을 때 결과를 검증하고, 사용자가 전후를 비교해 채택할지 고르게 한다.

        입력: product — 편집된 그림 경로.
        반환: 없음. 그사이 선택이 바뀌었거나 실행 기록과 다른 그림이면 ValueError.
        """
        from genai_lab.qwen_tail_gui import review_tail_result
        from genai_lab.qwen_tail_edit import tail_product_info
        from genai_lab.qwen_record_io import write_json
        context = self.tail_context
        if self.results is None or self.results.selected != context["selected"]:
            raise ValueError("편집을 시작한 후보가 현재 선택과 다릅니다.")

        info = tail_product_info(context["directory"], self.results.verify_basis())
        if Path(product).resolve() != (context["directory"] / "product.png").resolve():
            raise ValueError("실행 기록과 다른 편집 미리보기입니다.")

        self.confirming = True
        self.controls()
        try:
            checks = review_tail_result(self.window, context["source"], context["before"], product)
            write_json(context["directory"] / "tail-review.json", {
                **info, "adopted": checks is not None, "checks": checks or {},
                "reviewer": "user", "automatic_verdict": False})
            if checks is not None:
                self.results.adopt_tail_edit(context["directory"])
                self.results.approve(checks)
                self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
                self.window.status_label.setText("상태: 꼬리 편집본 확인 완료 · 저장 위치를 선택해 주세요.")
            else:
                self.window.status_label.setText("상태: 편집본을 사용하지 않았습니다. 이전 결과를 유지합니다.")
        finally:
            self.confirming = False
            self.tail_context = None
            self.controls()

    def tail_failed(self, error, details=""):
        """꼬리 편집이 실패했을 때 오류 기록을 남기고 이전 결과를 그대로 보여 준다(결과 묶음은 지우지 않는다).

        입력: error — 일어난 예외, details — 자세한 내용(글).
        반환: 없음.
        """
        self.pending_tail_recognition = None

        # 선택적 편집 실패는 후보 묶음을 지우는 fail()로 전달하지 않는다.
        context = self.tail_context
        if context is not None:
            from genai_lab.qwen_record_io import write_json
            try:
                write_json(context["directory"].parent / "gui-error.json", {"error": str(error), "detail": details})
            except OSError as record_error:
                details += f"\n편집 화면 오류 기록 실패: {record_error}"
                error = RuntimeError(f"{error}\n편집 화면 오류 기록도 저장하지 못했습니다: {record_error}")

        self.tail_context = None
        self.window.status_label.setText("상태: 꼬리 편집을 마치지 못했습니다. 이전 결과는 그대로 남아 있습니다.")
        if self.results is not None:
            self.window.candidate_preview.setPixmap(QPixmap(str(self.results.current_path)))
        if not isinstance(error, OnePassCancelled):
            QMessageBox.warning(self.window, "꼬리 편집 중단", str(error))

    # 실행 보조: 아래 코드는 버튼 상태와 비동기 실행·실패 처리를 담당한다.

    def controls(self):
        """버튼·선택 상자의 켜짐·보임을 지금 상태(실행 중·결과 있음·고른 입력)에 맞춘다.
        사용자 화면이면 마지막에 product.refresh가 개발 위젯을 다시 숨기고 '이미지 생성'·'저장'만 다룬다."""
        w = self.window
        active = self.task is not None or self.confirming
        ready = self.results is not None and not active
        self._input_controls(w)
        self._staging_controls(w, active)
        self._review_controls(w, active, ready)
        self._result_tool_controls(w, ready)
        self.head_paste_controller.refresh(ready)
        self.identity_report_controller.refresh()
        if self.product is not None:
            self.product.refresh()

    def _input_controls(self, w):
        """입력 고르기·생성 방식: 실행 중이거나 결과가 남아 있으면 바꾸지 못하게 한다."""
        free = not self.occupied
        for control in (w.style_button, w.outfit_button, w.clear_outfit_button, w.qwen_pose_button):
            control.setEnabled(free)

        edit_method = w.studio_method_combo.currentData() == "edit"
        w.studio_method_combo.setEnabled(free)
        w.studio_proportion_checkbox.setEnabled(free and not edit_method)
        w.studio_head_accessory_checkbox.setEnabled(free and edit_method)
        w.studio_shoulder_checkbox.setEnabled(free and w.studio_proportion_checkbox.isChecked())
        w.generate_button.setEnabled(free and bool(w.style_path and w.selected_outfit_path))

    def _staging_controls(self, w, active):
        """② 자세·장면 버튼: ① 승인 결과가 있으면 '이어 가기', 없으면 캐릭터 그림 그대로."""
        from genai_lab.studio_ui import STEP2_ALONE, STEP2_CHAIN
        chain = self.edit_result_ready() or self.chain_base() is not None
        w.free_generation_button.setText(STEP2_CHAIN if chain else STEP2_ALONE)
        w.free_generation_button.setEnabled(not active and not self.cleanup_blocked and bool(w.style_path) and (
            chain or (self.results is None and w.can_start_registered_generation(require_outfit=False))))

    def _review_controls(self, w, active, ready):
        """취소·후보 고르기·승인·거절·저장·원본 보기."""
        w.studio_cancel_button.setVisible(self.task is not None)
        w.studio_candidate_combo.setVisible(self.results is not None)
        w.studio_candidate_combo.setEnabled(not active)
        for button in (w.approve_candidate_button, w.reject_candidate_button, w.discard_candidate_button):
            button.setEnabled(ready)

        w.save_candidate_button.setEnabled(ready and self.results.status == "user_approved")
        w.open_original_size_button.setEnabled(ready)
        w.studio_raw_button.setEnabled(ready)
        w.studio_raw_button.setVisible(self.results is not None)

    def _result_tool_controls(self, w, ready):
        """결과에 붙는 도구(개발 화면): 머리 붙이기 전후, 배경 안내, 꼬리 고치기, 고화질 마무리. 옷 바꾸기 결과에는 꼬리·마무리를 쓰지 않는다."""
        results = self.results
        has_results = results is not None
        edit_result = bool(getattr(results, "edit_mode", False))
        w.studio_before_head_button.setVisible(bool(results and results.auto_head))
        w.studio_before_head_button.setEnabled(ready and bool(results.active_head))
        w.studio_before_head_button.setText("붙인 결과 보기" if results and results.show_before_head else "붙이기 전 보기")
        w.studio_background_notice.setVisible(has_results)
        if has_results:
            w.studio_background_notice.setText(results.background_notice)

        has_tail = bool(self.analysis and appendage_tags(self.analysis["groups"]["fixed"])["tail"])
        w.tail_edit_button.setVisible(has_results and has_tail and not edit_result)
        w.tail_edit_button.setEnabled(ready and has_tail and not edit_result)
        reason = results.finishing_unavailable_reason if results else ""
        w.studio_finish_button.setVisible(has_results and not edit_result)
        w.studio_finish_button.setEnabled(ready and not reason)
        w.studio_finish_button.setToolTip(reason or FINISHING_NOTICE)
        w.studio_finish_notice.setText(reason or FINISHING_NOTICE)
        w.studio_finish_notice.setVisible(has_results and not edit_result)

    def launch(self, action, complete, *, on_error=None, on_cancel=None):
        """작업 하나를 뒤 스레드에서 시작한다. 이 제어기의 모든 뒤 작업이 여기를 거친다.

        입력: action — 뒤에서 돌릴 함수 action(cancel, progress), complete — 성공하면 결과를 받아 화면 스레드에서 불릴 함수, on_error — 실패하면 (error, details)로 불릴 함수(없으면 fail), on_cancel — 취소 요청 때 불릴 함수.
        반환: 없음. 이미 작업 중이거나 GPU 정리를 마치지 못했으면 RuntimeError.
        """
        if self.task is not None or self.cleanup_blocked:
            raise RuntimeError("실행 중이거나 GPU 정리를 마치지 못했습니다.")

        task = StudioTask(action, self.window, on_cancel=on_cancel)
        self.task = task

        # 기존 앱 종료·GPU 동시 사용 방지 검사에도 이 작업을 포함한다.
        self.window.worker_thread = task
        task.progress.connect(self.window.status_label.setText)
        self.pending_action = complete
        self.pending_error = on_error or self.fail
        task.finished.connect(self.finished)
        self.controls()
        task.start()

    # 작업 스레드 종료 신호가 도착하면 GUI 스레드에서 다음 단계 함수를 호출한다.

    def finished(self):
        """뒤 작업이 끝났을 때 화면 스레드에서 불린다. 메모리 기록을 남기고, 성공이면 complete, 실패면 오류 처리 함수를 부른다.

        입력: 없음.
        반환: 없음.
        """
        task = self.task
        complete = self.pending_action
        failed = self.pending_error or self.fail
        self.last_cleanup_report = task.cleanup_report
        self.task = None
        self.window.worker_thread = None
        self.pending_action = None
        self.pending_error = None
        try:
            if self.run_directory and task.end_memory is not None:
                record(self.run_directory / "task-memory.json", task.end_memory)

            if task.error:
                failed(task.error, task.detail)
            else:
                complete(task.result)
        except Exception as error:
            failed(error, traceback.format_exc())
        finally:
            task.result = None
            task.deleteLater()
            self.controls()

    def fail(self, error, details=""):
        """작업이 실패하거나 취소됨: 결과를 버리고(완성 후보로 제시하지 않음) 상태 줄과 실행 기록(gui-status.json)을 남긴다.
        취소가 아니면 오류 창을 띄운다. GPU 정리에 실패했으면 앱을 다시 시작할 때까지 새 작업을 막는다(cleanup_blocked)."""
        cancelled = isinstance(error, OnePassCancelled)
        self.cleanup_blocked = self.cleanup_blocked or isinstance(error, GenerationCleanupError)
        self.results = None
        self.window.candidate_preview.clear()
        self.window.candidate_preview.setText("취소되었습니다." if cancelled else "완성된 결과가 없습니다.")
        self.window.status_label.setText(failure_status_text(cancelled, self.cleanup_blocked, self.last_cleanup_report))
        if self.run_directory:
            self.run_directory.mkdir(parents=True, exist_ok=True)
            record(self.run_directory / "gui-status.json", {"status": failure_record_status(cancelled, self.cleanup_blocked),
                   "error": str(error), "detail": details, "cleanup": self.last_cleanup_report})

        if not cancelled:
            box = QMessageBox(self.window)
            box.setWindowTitle("작업을 마치지 못했습니다")
            box.setText(str(error))
            box.setDetailedText(details)
            box.exec()


def failure_status_text(cancelled, cleanup_blocked, cleanup_report):
    """실패·취소 뒤 상태 줄 문구."""
    if cancelled:
        return "상태: 취소됨 · 생성 결과와 GPU 자원 정리 완료" if cleanup_report else "상태: 취소됨"
    if cleanup_blocked:
        return "상태: 정리 실패 · 앱을 다시 시작해 주세요."

    return "상태: 생성하지 못했습니다. 입력과 실행 정보를 확인해 주세요."


def failure_record_status(cancelled, cleanup_blocked):
    """gui-status.json의 status 값(저장 기록 키라 바꾸지 않는다)."""
    if cleanup_blocked:
        return "cancel_cleanup_failed"

    return "cancelled" if cancelled else "failed"


# 작업 실행기: 화면을 직접 바꾸지 않고 결과·오류·진행 신호를 돌려준다.

class StudioTask(QThread):
    progress = Signal(str)

    def __init__(self, action, parent, *, on_cancel=None):
        """뒤에서 함수 하나를 돌리는 작업 스레드를 만든다.

        입력: action — 돌릴 함수 action(cancel, progress), parent — 부모 객체, on_cancel — 취소 요청 때 불릴 함수.
        반환: 없음. 끝난 뒤 result(결과), error·detail(실패 내용), cleanup_report(GPU 정리 기록)를 읽을 수 있다.
        """
        super().__init__(parent)
        self.action = action
        self.on_cancel = on_cancel
        self.cleanup_report = None
        self.end_memory = None
        self.stop = threading.Event()
        self.cancel_lock = threading.Lock()
        self.accepting_cancel = True
        self.result = None
        self.error = None
        self.detail = ""

    def run(self):
        """스레드 본체: action을 돌려 결과나 오류를 간직하고, 끝난 뒤 GPU 정리를 한다.

        입력: 없음.
        반환: 없음. 취소 요청이 있었으면 결과를 취소(OnePassCancelled)로 처리한다.
        """
        try:
            self.result = self.action(self.stop.is_set, self.progress.emit)
            if self.stop.is_set():
                raise OnePassCancelled("요청을 취소했습니다.")
        except Exception as error:
            self.error = error
            self.detail = traceback.format_exc()
            detach_error_frames(error)
        finally:
            self.action = None  # 완료된 작업의 클로저에 모델·중간 결과가 남지 않게 한다.

        with self.cancel_lock:
            self.accepting_cancel = False
            cancelled = isinstance(self.error, OnePassCancelled) or self.stop.is_set()

        if cancelled:
            self.discard_cancelled_result()

        self.on_cancel = None

        # 종료 신호 전에 정리해 완료 콜백에서 시작할 다음 GPU 작업과 겹치지 않는다.
        try:
            import sys
            self.end_memory = release_cuda_cache(sys.modules.get("torch"))
        except Exception as error:
            self.error = GenerationCleanupError("작업 종료 GPU 정리 실패: " + str(error))
            detach_error_frames(error)
            self.result = None

    def request_cancel(self):
        """완료 판정과 같은 잠금으로 취소를 받는다. 이미 완료된 작업에는 취소를 표시하지 않는다."""
        with self.cancel_lock:
            if not self.accepting_cancel:
                return False

            self.stop.set()
            return True

    def discard_cancelled_result(self):
        """작업과 참조를 해제한 뒤 결과를 폐기한다. 정리 실패는 정상 취소로 바꾸지 않는다."""
        self.result = None
        if self.on_cancel is None:
            return

        self.progress.emit("상태: 취소 정리 중 · GPU 자원과 생성 결과를 폐기합니다.")
        try:
            self.cleanup_report = self.on_cancel()
        except Exception as error:
            self.error = error
            self.detail += "\n취소 정리 오류:\n" + traceback.format_exc()
            detach_error_frames(error)
            return

        if isinstance(self.error, GenerationCleanupError):
            self.cleanup_report["status"] = "cancel_cleanup_failed"
        else:
            self.error = OnePassCancelled("생성을 취소하고 결과와 GPU 자원을 정리했습니다.")

# 확인창의 배치 세부사항: 주 흐름에서는 confirm_inputs / confirm_result만 읽으면 된다.

def picture(path, label, width=200, height=220):
    """이름표가 붙은 작은 그림 칸을 만든다.

    입력: path — 그림 경로, label — 이름표 글, width·height — 그림을 맞춰 줄일 크기.
    반환: QVBoxLayout — 이름표와 그림이 든 배치.
    """
    box = QVBoxLayout()
    box.addWidget(QLabel(label))
    image = QLabel()
    image.setAlignment(Qt.AlignmentFlag.AlignCenter)
    image.setPixmap(QPixmap(str(path)).scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
    box.addWidget(image)
    return box

# 화면 표시용 번역. 생성에는 승인된 원문 태그를 그대로 전달한다.

NAMES = {"shirt": "셔츠", "camisole": "캐미솔", "tank top": "민소매 상의", "crop top": "짧은 상의",
    "shorts": "반바지", "pants": "바지", "skirt": "치마", "dress": "원피스", "jacket": "재킷",
    "coat": "코트", "bodysuit": "바디슈트", "gloves": "장갑", "sweater": "스웨터",
    "necktie": "넥타이", "long sleeves": "긴 소매", "short sleeves": "짧은 소매",
    "thighhighs": "허벅지 길이 양말", "elbow gloves": "팔꿈치 길이 장갑",
    "jeans": "청바지", "leggings": "레깅스", "pantyhose": "스타킹", "long skirt": "긴 치마",
    "hoodie": "후드 상의", "blazer": "블레이저", "t-shirt": "티셔츠", "sweatshirt": "맨투맨",
    "cardigan": "카디건", "suspenders": "멜빵", "vest": "조끼", "shrug": "짧은 걸침옷"}

def appearance_field(layout, part, detected, enabled):
    """선택적인 사용자 설명 하나를 받는다. 문구를 바꾸면 확인은 무효가 된다."""
    title = "꼬리" if part == "tail" else "귀"
    label = QLabel(f"{title} · 자동으로 읽은 내용: {', '.join(detected)}")
    label.setWordWrap(True)
    layout.addWidget(label)
    text = QLineEdit()
    text.setObjectName(f"{part}_appearance_text")
    text.setPlaceholderText("예: light blue tail, striped tail" if part == "tail" else "영어 외형 문구 (현재 적용 안 함)")
    text.setEnabled(enabled)
    layout.addWidget(text)
    confirmed = QCheckBox(f"이 {title} 설명을 확인했고 생성에 적용합니다.")
    confirmed.setObjectName(f"{part}_appearance_confirmed")
    confirmed.setEnabled(False)
    layout.addWidget(confirmed)
    hint = QLabel("입력 후 확인한 문구만 적용합니다." if enabled else "귀 외형 변경은 현재 적용하지 않습니다.")
    hint.setWordWrap(True)
    layout.addWidget(hint)

    def changed():
        """외형 문구가 바뀔 때마다 확인 체크를 풀고, 문구가 올바른지에 따라 체크 칸과 안내 글을 맞춘다.

        입력: 없음.
        반환: 없음.
        """
        confirmed.setChecked(False)
        try:
            PartAppearance(text.text(), True)
        except (TypeError, ValueError) as error:
            confirmed.setEnabled(False)
            hint.setText(str(error) if text.text().strip() else "문구 없음 · 기존 태그를 그대로 사용합니다.")
        else:
            confirmed.setEnabled(enabled)
            hint.setText("아직 적용하지 않습니다. 내용을 확인한 뒤 체크해 주세요.")

    text.textChanged.connect(changed)
    confirmed.toggled.connect(lambda checked: hint.setText(
        "확인한 문구를 적용합니다." if checked else "문구 미확인 · 기존 태그를 그대로 사용합니다."))
    return text, confirmed


def confirm_inputs(window, analysis, enable_ear_override=False, runtime=None):
    """생성 전에 성별·태그·외형 문구를 사용자가 확인·수정하는 창을 띄운다.

    입력: window — 주 창, analysis — 입력 분석 결과, enable_ear_override — 귀 문구 수정 칸을 켤지, runtime — 실행 설정.
    반환: 확인하면 (성별, 태그 묶음, 외형 문구), 취소하면 None.
    """
    from genai_lab.onepass_garment_vocabulary import garment_nouns
    dialog = QDialog(window)
    dialog.setWindowTitle("만들 이미지 확인")
    dialog.resize(780, 650)
    outer = QVBoxLayout(dialog)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    content = QWidget()
    layout = QVBoxLayout(content)
    scroll.setWidget(content)
    outer.addWidget(scroll)
    mode = bool(window and window.studio_proportion_checkbox.isChecked())
    note = QLabel("이 캐릭터에 선택한 옷을 입힌 이미지 4장을 만듭니다. " +
                  ("이후 원본 자세와 머리 윤곽을 확인해 2단계 생성합니다." if mode
                   else "이번 생성에서는 자세를 지정하지 않습니다."))
    note.setWordWrap(True)
    layout.addWidget(note)
    pictures = QHBoxLayout()
    directory = Path(analysis["directory"])
    for filename, title in (("character.png", "캐릭터"), ("face.png", "생성에 사용할 얼굴"), ("garment.png", "입힐 옷")):
        pictures.addLayout(picture(directory / filename, title))

    layout.addLayout(pictures)
    nouns = garment_nouns(analysis["garment_tags"])
    summary = ", ".join(NAMES.get(n.name, n.name) for n in nouns)
    layout.addWidget(QLabel("읽어낸 옷: " + (summary or "아래 상세 설명을 확인해 주세요.")))
    gender = QComboBox()
    gender.addItem("캐릭터 성별을 선택해 주세요", None)
    for label, value in (("남성", "male"), ("여성", "female"), ("지정 안 함", "unspecified")):
        gender.addItem(label, value)

    saved = load_character_gender(analysis["source"])
    if saved is not None:
        gender.setCurrentIndex(gender.findData(saved))

    layout.addWidget(gender)
    details = QCheckBox("옷 설명 자세히 보기·수정 (선택)")
    layout.addWidget(details)
    tags = QPlainTextEdit(", ".join(analysis["garment_tags"]))
    tags.setObjectName("garment_tags_editor")
    tags.setMaximumHeight(85)
    tags.hide()
    details.toggled.connect(tags.setVisible)
    layout.addWidget(tags)
    runtime = runtime or StudioRuntime()
    warning_label = QLabel()
    warning_label.setObjectName("garment_warnings")
    warning_label.setWordWrap(True)
    warning_label.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(warning_label)

    def show_warnings():
        """지금 적힌 태그로 의상 주의 글을 다시 계산해 보여 준다.

        입력: 없음.
        반환: 없음.
        """
        current = tuple(t.strip() for t in tags.toPlainText().split(",") if t.strip())
        warnings = garment_warnings(current, runtime.prompt.negative_template, runtime.garment_warnings)
        warning_label.setText("\n".join(w["message"] + " (" + ", ".join(w["tags"]) + ")" for w in warnings))
        warning_label.setVisible(bool(warnings))

    tags.textChanged.connect(show_warnings)
    show_warnings()
    from genai_lab.studio_skin_tone import skin_tone_field
    skin_choice = skin_tone_field(layout, analysis, runtime.skin_recommendation)
    fields = {}
    for part, detected in appendage_tags(analysis["groups"]["fixed"]).items():
        if detected:
            fields[part] = appearance_field(layout, part, detected,
                part == "tail" or enable_ear_override)

    if "tail" in fields:
        notice = QLabel("꼬리 색·모양을 적지 않으면 종 대표 색이나 머리색으로 그려질 수 있습니다.")
        notice.setWordWrap(True)
        layout.addWidget(notice)

    checked = QCheckBox("얼굴에 팔·몸이 남지 않았고, 읽어낸 옷이 선택한 옷과 맞습니다.")
    layout.addWidget(checked)
    buttons = QHBoxLayout()
    back = QPushButton("다른 이미지 선택")
    back.clicked.connect(dialog.reject)
    create = QPushButton("이 조건으로 만들기")
    create.setEnabled(False)
    update = lambda: create.setEnabled(
        checked.isChecked() and gender.currentData() is not None and bool(tags.toPlainText().strip())
    )
    checked.toggled.connect(update)
    gender.currentIndexChanged.connect(update)
    tags.textChanged.connect(lambda: checked.setChecked(False))
    tags.textChanged.connect(update)
    create.clicked.connect(dialog.accept)
    buttons.addWidget(back)
    buttons.addWidget(create)
    outer.addLayout(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None

    appearance = AppearanceOverrides(skin_tone=skin_choice(), **{
        part: PartAppearance(text.text(), confirmed.isChecked())
        for part, (text, confirmed) in fields.items()
    })
    return gender.currentData(), tuple(t.strip() for t in tags.toPlainText().split(",") if t.strip()), appearance

def remembered_qwen_settings(store=None):
    """한 번 고른 Qwen 실행 환경 설정 파일을 기억한다(꼬리 편집과 옷 바꾸기 공용). 파일이 없어졌으면 비운다."""
    from PySide6.QtCore import QSettings
    store = store if store is not None else QSettings("GenAILab", "QwenEdit")
    path = str(store.value("settings_path", "") or "")
    return path if path and Path(path).is_file() else ""


def remember_qwen_settings(path, store=None):
    """마지막으로 쓴 편집 설정 파일 경로를 기억해 둔다.

    입력: path — 설정 파일 경로, store — 저장소(없으면 QSettings "GenAILab"/"QwenEdit").
    반환: 없음.
    """
    from PySide6.QtCore import QSettings
    store = store if store is not None else QSettings("GenAILab", "QwenEdit")
    store.setValue("settings_path", str(path))
    store.sync()


def character_source(analysis):
    """성별 저장 키로 쓰는 원래 캐릭터 파일 경로."""
    return analysis.get("references", {}).get("character", {}).get("source") or analysis.get("source")


def guessed_gender(analysis):
    """자동 분석(태그 점수)으로 미리 채울 값. 틀릴 수 있어(남성 캐릭터를 1girl 0.88로 읽은 사례) 사용자가 확인한다."""
    scores = analysis.get("character_scores", {})
    boy, girl = scores.get("1boy", 0.0), scores.get("1girl", 0.0)
    if max(boy, girl) < 0.5:
        return "unspecified"

    return "male" if boy > girl else "female"


def guessed_body_parts(analysis):
    """자동 분석(태그 점수)으로 미리 채울 동물 귀·꼬리·날개. 틀릴 수 있어 사용자가 확인한다(D-111)."""
    scores = analysis.get("character_scores", {})
    not_animal = ("pointy_ears", "long_pointy_ears", "fake_animal_ears")   # 엘프 귀·가짜 귀는 동물 귀가 아니다(머리는 원본 픽셀로 붙는다)

    def hit(exact, suffix):
        """태그 점수에서 해당 부위 태그가 0.5 이상으로 있는지 본다.

        입력: exact — 정확히 일치할 태그 이름, suffix — 이 글자로 끝나는 태그도 인정.
        반환: bool.
        """
        return any(v >= 0.5 and (k == exact or k.endswith(suffix)) and k not in not_animal for k, v in scores.items())

    found = []
    if hit("animal_ears", "_ears"):
        found.append("ears")
    if hit("tail", "_tail"):
        found.append("tail")
    if hit("wings", "_wings"):
        found.append("wings")

    return tuple(found)


def confirmation_provenance(analysis, saved_gender, saved_body_parts, body_parts=None):
    """확인 창 값의 출처(D-112): 사용자가 확인했고, 미리 채운 값은 저장값인지 태그 점수인지. 태그 점수는 근거로 함께 남긴다.
    지원 범위 경고(D-113)도 입력 사실의 일부로 기록한다."""
    scores = analysis.get("character_scores", {})
    part_scores = {k: round(v, 3) for k, v in scores.items()
                   if v >= 0.3 and (k in ("animal_ears", "tail", "wings") or k.endswith(("_ears", "_tail", "_wings")))}
    return dict(gender=dict(source="user_confirmed", prefill="saved" if saved_gender else "tags",
                            tag_guess=guessed_gender(analysis),
                            scores={k: round(scores.get(k, 0.0), 3) for k in ("1boy", "1girl")}),
                body_parts=dict(source="user_confirmed", prefill="saved" if saved_body_parts is not None else "tags",
                                tag_guess=list(guessed_body_parts(analysis)), scores=part_scores),
                support=dict(status="measured", source="tags", warnings=support_warnings(scores, body_parts)))


def confirm_outfit_edit(window, analysis, head_accessories, saved_gender=None, saved_body_parts=None, saved_features=None,
                        link_info=None, memory=None):
    """옷 바꾸기 시작 전 확인. 실행 환경은 작업실 기본 설정을 쓰므로 고르지 않는다.
    성별과 동물 귀·꼬리·날개는 저장된 값이 있으면 그대로 쓰고(표시만), 없으면 자동 분석 값을 미리 채워 한 번 고르게 한다.
    캐릭터 특징표(머리 길이·모양·색, 눈 색, 머리 장식, 피부; D-120)도 같은 방식 — 저장값 또는 태그 값으로 미리 채운 글 상자를 사람이 고친다.
    시작하면 dict(gender=..., body_parts=확인한 부위 튜플, features={항목: [값]}), 취소하면 None."""
    from genai_lab.qwen_outfit_edit import LIMITATIONS
    from PySide6.QtWidgets import QPlainTextEdit
    dialog = QDialog(window)
    dialog.setWindowTitle("원본 그림에서 옷 바꾸기")
    dialog.resize(640, 760)
    layout = QVBoxLayout(dialog)
    row = QHBoxLayout()
    for name, label in (("character.png", "원래 캐릭터"), ("garment.png", "입힐 옷")):
        row.addLayout(picture(Path(analysis["directory"]) / name, label, 260, 360))

    layout.addLayout(row)
    accessory = ("머리 장식(머리띠·헤드셋·귀걸이·안경)은 원본대로 유지합니다." if head_accessories == "keep"
                 else "머리 장식(머리띠·헤드셋·귀걸이·안경)은 지웁니다. 머리 모양이 바뀌면 원본 머리를 붙이지 않습니다.")
    for text in (accessory, "무기 등 들고 있는 소품과 배경은 지웁니다.", LIMITATIONS):
        note = QLabel(text)
        note.setWordWrap(True)
        layout.addWidget(note)

    labels = {"male": "남성", "female": "여성", "unspecified": "지정 안 함"}
    gender_row = QHBoxLayout()
    gender_row.addWidget(QLabel("캐릭터 성별(몸 모양 유지에 씁니다)"))
    gender_combo = QComboBox()
    gender_combo.setObjectName("outfit_edit_gender")
    for value in ("male", "female", "unspecified"):
        gender_combo.addItem(labels[value], value)

    initial = saved_gender or guessed_gender(analysis)
    gender_combo.setCurrentIndex(gender_combo.findData(initial))
    gender_row.addWidget(gender_combo)
    layout.addLayout(gender_row)
    gender_note = QLabel("이 캐릭터에 저장된 성별입니다. 다르면 바꿔 주세요." if saved_gender
                         else "자동 분석으로 채운 값입니다. 틀릴 수 있으니 확인해 주세요. 한 번 고르면 다음부터 자동으로 씁니다.")
    gender_note.setWordWrap(True)
    layout.addWidget(gender_note)
    support = QLabel()
    support.setObjectName("outfit_edit_support")
    support.setWordWrap(True)
    layout.addWidget(support)
    parts_row = QHBoxLayout()
    parts_row.addWidget(QLabel("캐릭터에 있는 것(있는 것만 유지하고, 없는 것은 그리지 않습니다)"))
    initial_parts = guessed_body_parts(analysis) if saved_body_parts is None else saved_body_parts
    part_boxes = {}
    for value, label in (("ears", "동물 귀"), ("tail", "꼬리"), ("wings", "날개")):
        box = QCheckBox(label)
        box.setObjectName(f"outfit_edit_part_{value}")
        box.setChecked(value in initial_parts)
        parts_row.addWidget(box)
        part_boxes[value] = box

    layout.addLayout(parts_row)

    def refresh_support():  # D-113: 알려진 실패 유형의 특징이 보이면 시작 전에 알린다(조건은 바꾸지 않는다)
        """고른 몸 부위로 지원 범위 주의 글을 다시 계산해 보여 준다.

        입력: 없음.
        반환: 없음.
        """
        chosen = tuple(v for v, b in part_boxes.items() if b.isChecked())
        text = support_summary(support_warnings(analysis.get("character_scores", {}), chosen))
        support.setText(text or "알려진 실패 유형의 특징은 보이지 않습니다.")
        support.setStyleSheet("color: #b00020;" if "지원 범위 밖" in text else "")

    for box in part_boxes.values():
        box.toggled.connect(refresh_support)

    refresh_support()
    guessed = tag_features(analysis.get("character_scores", {}))
    features_label = QLabel("이 캐릭터의 특징(" + ("저장된 값입니다. 다르면 고쳐 주세요." if saved_features
                                           else "자동 분석으로 채웠습니다. 틀리면 고쳐 주세요. 한 번 확정하면 다음부터 미리 채웁니다.") + ")")
    features_label.setWordWrap(True)
    layout.addWidget(features_label)
    features_edit = QPlainTextEdit()
    features_edit.setObjectName("outfit_edit_features")
    features_edit.setPlainText(
        features_text({k: dict(values=v) for k, v in saved_features.items()} if saved_features else guessed)
    )
    features_edit.setFixedHeight(130)
    layout.addWidget(features_edit)
    features_note = QLabel(weak_note(guessed))
    features_note.setObjectName("outfit_edit_features_note")
    features_note.setWordWrap(True)
    layout.addWidget(features_note)
    link = None
    if link_info is not None:       # 캐릭터 기억(H1-B): 입힐 옷은 기억에 없으므로 이 줄이 바꾸지 않는다
        from genai_lab.studio_character_link import CharacterLinkRow, Prefill
        fallback = dict(gender=gender_combo.currentData(), body_parts=tuple(initial_parts),
                        features=dict(saved_features) if saved_features else {k: v["values"] for k, v in guessed.items()})
        filler = Prefill(
            gender_combo,
            part_boxes,
            features_edit,
            lambda f: features_text({k: dict(values=v) for k, v in f.items()}),
            fallback
        )
        link = CharacterLinkRow(layout, link_info, memory, "outfit_edit", filler.apply, lambda *_: refresh())

    confirm = QCheckBox("캐릭터와 옷을 확인했고, 약 30분 걸리는 것을 이해했습니다.")
    confirm.setObjectName("outfit_edit_confirm")
    layout.addWidget(confirm)
    run = QPushButton("옷 바꾸기 시작")
    back = QPushButton("취소")
    hint = QLabel()
    hint.setWordWrap(True)
    hint.setObjectName("outfit_edit_hint")
    parsed = {}

    def refresh():
        """특징표 글과 확인 체크 상태를 보고 안내 글과 시작 버튼을 맞춘다.

        입력: 없음.
        반환: 없음.
        """
        try:
            parsed["features"] = parse_features_text(features_edit.toPlainText())
            problem = ""
        except ValueError as error:
            parsed.pop("features", None)
            problem = "특징표: " + str(error)

        if not problem and link is not None and not link.ready():
            problem = "캐릭터 연결: 같은 캐릭터인지 확인 체크를 해 주세요."

        hint.setText(problem or ("준비됐습니다. 시작하면 약 30분 걸립니다." if confirm.isChecked() else "확인 체크를 해 주세요."))
        run.setEnabled(confirm.isChecked() and not problem)

    confirm.toggled.connect(refresh)
    features_edit.textChanged.connect(refresh)
    refresh()
    run.clicked.connect(dialog.accept)
    back.clicked.connect(dialog.reject)
    layout.addWidget(hint)
    layout.addWidget(run)
    layout.addWidget(back)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None

    refresh()
    if "features" not in parsed or (link is not None and not link.ready()):
        return None

    result = dict(gender=gender_combo.currentData(),
                  body_parts=tuple(value for value, box in part_boxes.items() if box.isChecked()),
                  features=parsed["features"])
    if link is not None:
        result["character_link"] = dict(link.choice(), path_record_used=link_info["source"] == "path_record")

    return result


def confirm_result(window, candidate, analysis):
    """저장 전에 원래 캐릭터·선택한 옷·결과를 나란히 보여 주고 확인 항목을 체크받는 창을 띄운다.

    입력: window — 주 창, candidate — 저장할 결과(path가 있다), analysis — 입력 분석 결과(directory에 character.png·garment.png가 있다).
    반환: 확인하면 dict {항목 이름: 체크 여부}, 취소하면 None.
    """
    dialog = QDialog(window)
    dialog.setWindowTitle("저장할 결과 확인")
    dialog.resize(800, 670)
    layout = QVBoxLayout(dialog)
    row = QHBoxLayout()
    for path, name in ((Path(analysis["directory"]) / "character.png", "원래 캐릭터"),
                       (Path(analysis["directory"]) / "garment.png", "선택한 옷"), (candidate.path, "저장할 결과")):
        row.addLayout(picture(path, name, 235, 380))

    layout.addLayout(row)
    checks = {}
    for key, text in (("character", "원하는 캐릭터로 보입니다."), ("garment", "옷의 모양과 색이 마음에 듭니다."),
                      ("exposure", "원치 않는 노출이나 잘못 그려진 부분이 없습니다.")):
        checks[key] = QCheckBox(text)
        layout.addWidget(checks[key])

    if any(appendage_tags(analysis["groups"]["fixed"]).values()):
        checks["appendages"] = QCheckBox("꼬리·귀의 개수·종류·색이 원래 캐릭터와 같습니다.")
        layout.addWidget(checks["appendages"])
    if getattr(candidate, "edit_mode", False):  # D-114: 완성 기준(D-109)의 "기존 의상 잔존 = 실패"를 사람이 확인한다
        checks["original_outfit_gone"] = QCheckBox("원래 입고 있던 옷(걸친 코트·넥타이·장갑 등)이 남아 있지 않습니다.")
        layout.addWidget(checks["original_outfit_gone"])

    accept = QPushButton("이 결과 사용")
    accept.setEnabled(False)
    for check in checks.values():
        check.toggled.connect(lambda: accept.setEnabled(all(c.isChecked() for c in checks.values())))

    accept.clicked.connect(dialog.accept)
    back = QPushButton("다시 비교하기")
    back.clicked.connect(dialog.reject)
    layout.addWidget(accept)
    layout.addWidget(back)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return {key: check.isChecked() for key, check in checks.items()}

    return None
