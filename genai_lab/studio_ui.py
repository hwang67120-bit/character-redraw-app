"""기존 생성·승인 흐름의 화면 표시만 담당한다. 크기를 바꿔도 각 작업은 유지하고 입력 상세는 별도로 스크롤한다. 생성 설정·승인·모델 수명은 관리하지 않는다."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFont, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QListView, QFrame, QHBoxLayout, QLabel, QPushButton, QCheckBox, QScrollArea,
    QSizePolicy, QSplitter, QToolButton, QVBoxLayout, QWidget,
)

# 한 줄 흐름(2026-10-22): ① 옷 바꾸기 → ② 자세·장면. gui_main·작업실 제어가 같은 문구를 쓴다.
STEP1_BUTTON = "① 옷 바꾸기 시작"
STEP1_TOOLTIP = "선택한 캐릭터와 의상으로 원본 그림의 옷을 바꿉니다(결과 1장, 약 30분). 승인하면 ② 자세·장면으로 이어 갈 수 있습니다."
STEP2_CHAIN = "② 승인한 옷 바꾸기 결과로 자세·장면 만들기"
STEP2_ALONE = "② 옷은 그대로 두고 자세·장면 만들기"


class ImagePreview(QLabel):
    """원본 이미지를 보관해 크기 변경 때 작은 사본을 다시 확대하지 않게 한다."""

    def __init__(self, text="", parent=None):
        """창 크기에 맞춰 그림을 줄여 보여 주는 미리보기 칸을 만든다.

        입력: text — 그림이 없을 때 보일 글, parent — 부모 위젯.
        반환: 없음.
        """
        super().__init__(text, parent)
        self._original = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def setPixmap(self, pixmap):
        """보여 줄 그림을 바꾼다. 원본을 따로 간직하고 지금 칸 크기에 맞춰 그린다.

        입력: pixmap — 보여 줄 그림(QPixmap).
        반환: 없음.
        """
        self._original = QPixmap(pixmap)
        self._fit()

    def _fit(self):
        """간직한 원본 그림을 지금 칸 크기에 맞게(가로세로 비율 유지) 줄여 그린다.

        입력: 없음.
        반환: 없음. 그림이 없으면 아무것도 하지 않는다.
        """
        if not self._original.isNull():
            super().setPixmap(self._original.scaled(
                self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):
        """칸 크기가 바뀌면 그림을 새 크기에 맞춰 다시 그린다.

        입력: event — Qt 크기 변경 이벤트.
        반환: 없음.
        """
        super().resizeEvent(event)
        self._fit()

    def clear(self):
        """그림과 간직한 원본을 모두 지운다.

        입력: 없음.
        반환: 없음.
        """
        self._original = QPixmap()
        super().clear()

    def setText(self, text):
        """그림을 지우고 글을 보여 준다.

        입력: text — 보여 줄 글.
        반환: 없음.
        """
        self.clear()
        super().setText(text)


class ReferencePreview(ImagePreview):
    """파일 미리보기 크기를 제한한다. 미리보기 실패가 입력 검증을 바꾸지 않는다."""

    def __init__(self, title):
        """입력 그림(캐릭터·의상)의 작은 고정 크기 미리보기 칸을 만든다.

        입력: title — 그림이 없을 때 보일 이름(접근성 이름에도 쓴다).
        반환: 없음.
        """
        super().__init__(title)
        self.setFixedSize(76, 90)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setObjectName("referencePreview")
        self.setAccessibleName(title + " 미리보기")
        self._key = None
        self._placeholder = title

    def show_path(self, path):
        """파일 경로의 그림을 작게 읽어 보여 준다. 같은 파일(경로·수정 시각·크기가 같음)이면 다시 읽지 않는다.

        입력: path — 그림 파일 경로. 비어 있으면 이름만 보여 준다.
        반환: 없음. 읽지 못하면 '미리보기 불가'를 보여 준다.
        """
        try:
            stat = Path(path).stat() if path else None
            key = (str(path), stat.st_mtime_ns, stat.st_size) if stat else None
        except OSError:
            key = (str(path), None, None)

        if key == self._key:
            return

        self._key = key
        self.setToolTip(str(path) if path else "")
        if not path:
            self.setText(self._placeholder)
            return

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(QSize(240, 240), Qt.AspectRatioMode.KeepAspectRatio))

        image = reader.read()
        if image.isNull():
            self.setText("미리보기\n불가")
        else:
            self.setPixmap(QPixmap.fromImage(image))


def _label(text, role=None):
    """줄바꿈되는 일반 글 라벨을 만든다.

    입력: text — 보일 글, role — 스타일 이름(objectName). 없으면 기본 모양.
    반환: QLabel.
    """
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    if role:
        label.setObjectName(role)

    return label


def _button(text, action, *, enabled=True, primary=False):
    """눌렀을 때 할 일을 연결한 버튼을 만든다.

    입력: text — 버튼 글, action — 눌렀을 때 부를 함수, enabled — 처음에 누를 수 있는지, primary — 강조 버튼 모양으로 할지.
    반환: QPushButton.
    """
    button = QPushButton(text)
    button.clicked.connect(action)
    button.setEnabled(enabled)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if primary:
        button.setObjectName("primaryAction")

    return button


def _card(title, subtitle=None):
    """제목(과 부제목)이 든 카드 틀을 만든다.

    입력: title — 카드 제목, subtitle — 흐린 글씨의 부제목(없어도 됨).
    반환: (frame, layout) — 카드 위젯과, 내용을 더 넣을 세로 배치.
    """
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    layout.addWidget(_label(title, "sectionTitle"))
    if subtitle:
        layout.addWidget(_label(subtitle, "muted"))

    return frame, layout


def _reference_row(layout, preview, label, select, clear=None):
    """미리보기·이름·선택(·해제) 버튼을 한 줄로 묶어 카드에 넣는다.

    입력: layout — 줄을 넣을 배치, preview — 미리보기 칸, label — 이름 라벨, select — 선택 버튼, clear — 해제 버튼(없어도 됨).
    반환: 없음.
    """
    row = QHBoxLayout()
    row.setSpacing(12)
    row.addWidget(preview)
    content = QVBoxLayout()
    content.addWidget(label)
    actions = QHBoxLayout()
    actions.addWidget(select)
    if clear:
        actions.addWidget(clear)

    content.addLayout(actions)
    row.addLayout(content, 1)
    layout.addLayout(row)


def build_studio(window, framing_options, clothing_mode):
    """기존 제어기 위젯 이름을 두 영역의 스크롤 가능한 작업실에 연결한다."""
    central = QWidget()
    central.setObjectName("studio")
    central.setFont(QFont("Malgun Gothic", 10))
    central.setStyleSheet(STUDIO_STYLE)
    window.setCentralWidget(central)
    window.setWindowTitle("GenAI Lab · 캐릭터 작업실")
    window.resize(1280, 860)
    window.setMinimumSize(880, 620)
    screen = window.screen()
    if screen:
        available = screen.availableGeometry()
        window.resize(min(1280, available.width() - 40), min(860, available.height() - 80))

    root = QVBoxLayout(central)
    root.setContentsMargins(24, 18, 24, 18)
    root.setSpacing(16)
    header = QHBoxLayout()
    heading = QVBoxLayout()
    heading.addWidget(_label("GenAI Lab", "brand"))
    heading.addWidget(_label("캐릭터 작업실", "windowTitle"))
    header.addLayout(heading, 1)
    window.studio_steps_label = QLabel("캐릭터·옷 선택  →  만들기  →  결과 선택  →  저장")
    header.addWidget(window.studio_steps_label)
    root.addLayout(header)

    window.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
    window.workspace_splitter.setChildrenCollapsible(False)
    window.workspace_splitter.setHandleWidth(12)
    root.addWidget(window.workspace_splitter, 1)
    left = QWidget()
    left.setMinimumWidth(330)
    left.setMaximumWidth(520)
    left_layout = QVBoxLayout(left)
    left_layout.setContentsMargins(0, 0, 0, 0)
    left_layout.setSpacing(12)
    window.input_scroll = QScrollArea()
    window.input_scroll.setWidgetResizable(True)
    window.input_scroll.setFrameShape(QFrame.Shape.NoFrame)
    window.input_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    inputs = QWidget()
    input_layout = QVBoxLayout(inputs)
    input_layout.setContentsMargins(0, 0, 4, 0)
    input_layout.setSpacing(12)

    card, box = _card("참조 이미지", "캐릭터와 적용할 의상을 선택해 주세요.")
    window.style_label = _label("캐릭터 · 선택되지 않음")
    window.style_button = _button("캐릭터 선택", lambda: window.select_image("style"))
    window.style_preview = ReferencePreview("캐릭터")
    _reference_row(box, window.style_preview, window.style_label, window.style_button)
    window.outfit_label = _label("의상 · 선택되지 않음")
    window.outfit_button = _button("의상 선택", lambda: window.select_image("outfit"))
    window.clear_outfit_button = _button("해제", window.clear_outfit_reference)
    window.clear_outfit_button.setToolTip("선택한 의상만 해제합니다.")
    window.outfit_preview = ReferencePreview("의상")
    _reference_row(box, window.outfit_preview, window.outfit_label,
                   window.outfit_button, window.clear_outfit_button)
    input_layout.addWidget(card)

    card, box = _card("만드는 순서")
    window.framing_combo = QComboBox()
    window.framing_combo.setAccessibleName("화면 범위")
    for framing_type, label in framing_options:
        window.framing_combo.addItem(label, framing_type.value)

    window.framing_combo.setParent(window)
    window.framing_combo.hide()

    # D-100·D-105: 옷 바꾸기는 이 프로젝트의 기본 기능이고 설정은 모두 자동이다. 원본 편집만 쓴다.
    # 새로 그리기(SDXL)·머리 장식·비율 참고·어깨 보정 위젯은 기존 경로·시험을 위해 만들지만 화면에는 두지 않는다.
    window.studio_method_combo = QComboBox()
    window.studio_method_combo.setObjectName("studio_method_combo")
    window.studio_method_combo.setAccessibleName("만드는 방식")
    window.studio_method_combo.addItem("원본 그림에서 옷 바꾸기 (기본 · 결과 1장 · 약 30분)", "edit")
    window.studio_method_combo.addItem("새로 그리기 (결과 4장)", "generate")
    window.studio_method_combo.setParent(window)
    window.studio_method_combo.hide()
    window.studio_head_accessory_checkbox = QCheckBox("머리 장식 유지 (머리띠·헤드셋·귀걸이·안경)")
    window.studio_head_accessory_checkbox.setObjectName("studio_head_accessory_checkbox")
    window.studio_head_accessory_checkbox.setChecked(True)
    window.studio_head_accessory_checkbox.setToolTip("끄면 머리 장식만 지웁니다. 다른 소품(무기 등)은 항상 지웁니다.")
    window.studio_head_accessory_checkbox.setParent(window)
    window.studio_head_accessory_checkbox.hide()
    window.studio_proportion_checkbox = QCheckBox("원본 비율 참고 (2단계 생성)")
    window.studio_proportion_checkbox.setObjectName("studio_proportion_checkbox")
    window.studio_proportion_checkbox.setChecked(False)
    window.studio_proportion_checkbox.setEnabled(False)
    window.studio_proportion_checkbox.setParent(window)
    window.studio_proportion_checkbox.hide()
    window.studio_shoulder_checkbox = QCheckBox("어깨 보정(마른 체형 각진 어깨 줄이기)")
    window.studio_shoulder_checkbox.setObjectName("studio_shoulder_checkbox")
    window.studio_shoulder_checkbox.setChecked(False)
    window.studio_shoulder_checkbox.setEnabled(False)
    window.studio_shoulder_checkbox.setToolTip("모델이 어깨를 넓게 그리는 경향을 줄입니다. 어깨가 넓은 캐릭터에는 효과가 없거나 좁아질 수 있습니다.")
    window.studio_proportion_checkbox.toggled.connect(window.studio_shoulder_checkbox.setEnabled)
    window.studio_proportion_checkbox.toggled.connect(
        lambda enabled: None if enabled else window.studio_shoulder_checkbox.setChecked(False)
    )
    window.studio_shoulder_checkbox.setParent(window)
    window.studio_shoulder_checkbox.hide()
    window.studio_mode_note = _label("", "muted")
    box.addWidget(window.studio_mode_note)

    def update_method(*_):
        """고른 방식(옷 바꾸기·새로 그리기)에 맞춰 선택 칸을 켜고 끄고 안내 글을 바꾼다.

        입력: 받지 않는다(Qt 신호가 주는 값은 버린다).
        반환: 없음.
        """
        edit = window.studio_method_combo.currentData() == "edit"
        window.studio_head_accessory_checkbox.setEnabled(edit)
        window.studio_proportion_checkbox.setEnabled(not edit)
        if edit:
            window.studio_proportion_checkbox.setChecked(False)

        if edit:
            text = ("① 옷 바꾸기: 원본 그림에서 옷을 바꿔 결과 1장을 만듭니다(약 30분). 설정은 자동입니다: 얼굴·머리·머리 장식은 원본 그대로, "
                    "무기 등 소품과 배경은 지웁니다. 검사(머리 위치·형태, 팔)에 걸리면 자동으로 한 번 더 그립니다(최대 약 1시간). "
                    "자세는 바뀔 수 있습니다.")
        elif window.studio_proportion_checkbox.isChecked():
            text = "원본 비율과 머리 영역을 확인하고 4장을 만듭니다. 짧은 머리는 자동으로 붙입니다. 생성량은 2배이며 머리 처리 시간이 추가됩니다."
        else:
            text = "캐릭터와 옷을 참고해 새로 4장을 그립니다. 자세는 따로 지정하지 않습니다."

        window.studio_mode_note.setText(text)

    window.studio_method_combo.currentIndexChanged.connect(update_method)
    window.studio_proportion_checkbox.toggled.connect(update_method)
    update_method()

    # ② 자세·장면(자유 생성, D-123). ① 결과를 승인하면 그 결과로 이어 가고, 없으면 선택한 캐릭터 그림의 옷 그대로(D-094 흐름)
    window.free_generation_button = _button(STEP2_ALONE, lambda: window.studio.start_staging(), enabled=False)
    box.addWidget(window.free_generation_button)
    window.studio_staging_note = _label("② 자세·장면: ①의 결과를 승인하면 그 결과(바뀐 옷)로 자세·구도·배경을 만듭니다. "
                                        "승인한 결과가 없으면 선택한 캐릭터 그림의 옷을 그대로 두고 자세·장면만 바꿉니다.", "muted")
    box.addWidget(window.studio_staging_note)
    input_layout.addWidget(card)

    window.qwen_pose_button = _button("저장한 이미지 자세 바꾸기", window.open_qwen_pose_editor)
    window.qwen_pose_button.setToolTip("실행 설정, 승인한 완성 이미지, 자세 골격을 선택합니다.")

    # D-077: 처리 경로는 보존하되 이번 배포에서는 자세 편집을 표시하지 않는다.
    window.qwen_pose_button.setParent(window)
    window.qwen_pose_button.hide()

    window.diagnostics_toggle = QToolButton()
    window.diagnostics_toggle.setText("실행 정보·진단")
    window.diagnostics_toggle.setCheckable(True)
    window.diagnostics_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    window.diagnostics_toggle.setArrowType(Qt.ArrowType.RightArrow)
    window.diagnostics_toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    input_layout.addWidget(window.diagnostics_toggle)
    window.diagnostics_panel, box = _card("실행 경로와 상세 진단")
    window.refinement_mode_combo = QComboBox()
    window.refinement_mode_combo.setAccessibleName("정밀화 모드")
    window.refinement_mode_combo.addItem("SDXL 국소 정밀화", "sdxl_local")
    window.refinement_mode_combo.setParent(window)
    window.refinement_mode_combo.hide()
    window.framing_help = _label(
        "실행 경로: CPU 입력 분석 → without_pose 1회 생성(4개 seed) → 사용자 확인 → 저장. "
        "자동 품질·노출 게이트는 미실행이며 사용자 확인을 별도로 기록합니다.", "muted")
    window.local_engine_status_label = _label("실행 엔진: SDXL 1회 생성 · 자세 미적용", "muted")
    window.pipeline_stage_label = _label("실행 단계: 입력 → 분석 → 확인 → 생성 → 결과 선택 → 저장", "muted")
    window.refinement_diagnostics_label = _label("실행 기록: outputs/studio-runs/ · 입력·생성·사용자 확인 기록", "muted")
    for label in (window.framing_help, window.local_engine_status_label,
                  window.pipeline_stage_label, window.refinement_diagnostics_label):
        box.addWidget(label)

    window.refinement_diagnostics_button = _button("정밀화 마스크·진단 보기", window.show_refinement_diagnostics, enabled=False)
    box.addWidget(window.refinement_diagnostics_button)
    window.refinement_diagnostic_paths = {}
    window.refinement_diagnostic_summary = ""

    # 비활성 자세 경로를 포함해 호환 위젯의 제어기 연결 규칙을 유지한다.
    window.body_comparison_button = _button("캐릭터 신체 비교 시작", window.start_character_body_comparison, enabled=False)
    window.body_comparison_button.setParent(window)
    window.body_comparison_button.hide()
    window.pose_label = _label("자세 참조: 선택하지 않음")
    window.pose_button = _button("자세 이미지 선택", lambda: window.select_image("pose"), enabled=not clothing_mode)
    window.clear_pose_button = _button("자세 선택 해제", window.clear_pose_reference, enabled=not clothing_mode)
    window.pose_estimation_button = _button("관절 추출 시작", window.start_pose_reference_estimation, enabled=False)
    window.pose_estimation_button.setParent(window)
    window.pose_estimation_button.hide()
    if clothing_mode:
        window.pose_label.setText("자세 변경은 향후 외부 연동 단계에서 제공합니다. 원본 비율 참고는 유지합니다.")

    box.addWidget(window.pose_label)
    for button in (window.pose_button, window.clear_pose_button):
        box.addWidget(button)

    input_layout.addWidget(window.diagnostics_panel)
    window.diagnostics_panel.hide()

    def toggle_diagnostics(checked):
        """진단 영역을 펴거나 접고 화살표 방향을 맞춘다.

        입력: checked — 펼쳤으면 True.
        반환: 없음.
        """
        window.diagnostics_panel.setVisible(checked)
        window.diagnostics_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    window.diagnostics_toggle.toggled.connect(toggle_diagnostics)
    input_layout.addStretch()
    window.input_scroll.setWidget(inputs)
    left_layout.addWidget(window.input_scroll, 1)
    window.generate_button = _button(STEP1_BUTTON, window.start_generation, enabled=False, primary=True)
    window.generate_button.setMinimumHeight(46)
    window.generate_button.setToolTip(STEP1_TOOLTIP)
    left_layout.addWidget(window.generate_button)
    window.studio_cancel_button = QPushButton("현재 작업 취소")
    window.studio_cancel_button.hide()
    left_layout.addWidget(window.studio_cancel_button)
    left_layout.addWidget(_label("결과는 검토·승인한 뒤 저장할 수 있습니다.", "muted"))
    window.workspace_splitter.addWidget(left)

    right, result = _card("결과 미리보기")
    right.setMinimumWidth(420)
    window.candidate_preview = ImagePreview("아직 생성한 이미지가 없습니다.\n\n왼쪽에서 캐릭터와 의상을 선택한 뒤\n이미지 생성을 시작해 주세요.")
    window.candidate_preview.setObjectName("canvas")
    window.candidate_preview.setMinimumSize(240, 160)
    window.candidate_preview.setContentsMargins(16, 16, 16, 16)
    window.candidate_preview.setAccessibleName("생성 결과 미리보기")
    window.studio_candidate_combo = QComboBox()

    # Windows 테마의 별도 팝업 창에도 항목 글자색을 명시한다.
    candidate_view = QListView(window.studio_candidate_combo)
    candidate_view.setStyleSheet("QListView { background: white; color: #243148; selection-background-color: #365ec2; selection-color: white; } QListView::item { min-height: 28px; padding: 4px 8px; }")
    window.studio_candidate_combo.setView(candidate_view)
    window.studio_candidate_combo.setAccessibleName("생성 결과 선택")
    window.studio_candidate_combo.hide()
    result.addWidget(window.studio_candidate_combo)
    result.addWidget(window.candidate_preview, 1)
    window.open_original_size_button = _button("원본 크기로 보기", window.show_candidate_original_size, enabled=False)
    window.studio_raw_button = QPushButton("원본(raw) 보기")
    window.studio_raw_button.setEnabled(False)
    window.studio_raw_button.hide()
    image_actions = QHBoxLayout()
    image_actions.addStretch(1)
    image_actions.addWidget(window.open_original_size_button)
    image_actions.addWidget(window.studio_raw_button)
    window.studio_before_head_button = QPushButton("붙이기 전 보기")
    window.studio_before_head_button.hide()
    image_actions.addWidget(window.studio_before_head_button)
    result.addLayout(image_actions)
    window.identity_report_label = _label("", "muted")
    window.identity_report_label.setWordWrap(True)
    window.identity_report_label.hide()
    window.identity_report_button = QPushButton("측정 자세히 보기")
    window.identity_report_button.hide()
    image_actions.addWidget(window.identity_report_button)  # 미리보기 동작과 같은 행에 둬 1024×700에서 미리보기 높이를 유지한다.
    result.addWidget(window.identity_report_label)
    window.studio_background_notice = _label("", "muted")
    window.studio_background_notice.setWordWrap(True)
    window.studio_background_notice.hide()
    result.addWidget(window.studio_background_notice)
    window.studio_finish_button = QPushButton("고화질 마무리")
    window.studio_finish_button.setObjectName("studio_finish_button")
    window.studio_finish_button.setEnabled(False)
    window.studio_finish_button.hide()
    window.studio_finish_notice = _label("", "muted")
    window.studio_finish_notice.setWordWrap(True)
    window.studio_finish_notice.hide()
    result.addWidget(window.studio_finish_notice)
    window.tail_edit_button = QPushButton("꼬리 고치기")
    window.tail_edit_button.setObjectName("tail_edit_button")
    window.tail_edit_button.hide()
    optional_actions = QHBoxLayout()
    optional_actions.addWidget(window.studio_finish_button)
    optional_actions.addWidget(window.tail_edit_button)
    window.studio_head_paste_button = QPushButton("원본 머리 붙이기")
    window.studio_head_paste_button.setObjectName("studio_head_paste_button")
    window.studio_head_paste_button.hide()
    window.studio_head_paste_button.setEnabled(False)
    optional_actions.addWidget(window.studio_head_paste_button)
    result.addLayout(optional_actions)
    window.status_label = _label("상태: 캐릭터와 의상 이미지를 선택해 주세요.", "status")
    window.status_label.setAccessibleName("현재 작업 상태")
    window.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    result.addWidget(window.status_label)
    result.addWidget(_label("결과를 비교·승인하면 저장 버튼이 활성화됩니다.", "muted"))
    window.approve_candidate_button = _button("이 결과 확인", window.approve_candidate, enabled=False, primary=True)
    window.reject_candidate_button = _button("다른 결과 고르기", window.reject_candidate, enabled=False)
    window.save_candidate_button = _button("저장 위치 선택 후 저장", window.save_approved_candidate, enabled=False, primary=True)
    window.discard_candidate_button = _button("저장하지 않음", window.discard_approved_candidate, enabled=False)
    for buttons in ((window.approve_candidate_button, window.reject_candidate_button),
                    (window.save_candidate_button, window.discard_candidate_button)):
        row = QHBoxLayout()
        for button in buttons:
            row.addWidget(button, 1)

        result.addLayout(row)

    window.workspace_splitter.addWidget(right)
    window.workspace_splitter.setStretchFactor(0, 0)
    window.workspace_splitter.setStretchFactor(1, 1)
    window.workspace_splitter.setSizes([380, 820])


def refresh_reference_previews(window):
    """캐릭터·의상 미리보기를 지금 등록된 파일로 맞춘다.

    입력: window — 주 창(style_path, selected_outfit_path를 읽는다).
    반환: 없음.
    """
    window.style_preview.show_path(window.style_path)
    window.outfit_preview.show_path(window.selected_outfit_path)


STUDIO_STYLE = """
QWidget#studio { background: #f3f5f8; color: #243148; }
QWidget#studio QLabel { color: #243148; background: transparent; }
QWidget#studio QLabel#brand { color: #4166b7; font-size: 12px; font-weight: 700; }
QWidget#studio QLabel#windowTitle { font-size: 24px; font-weight: 700; }
QWidget#studio QLabel#sectionTitle { font-size: 15px; font-weight: 700; }
QWidget#studio QLabel#muted { color: #617086; font-size: 12px; }
QWidget#studio QFrame#card { background: white; border: 1px solid #dce2eb; border-radius: 12px; }
QWidget#studio QLabel#canvas { background: #edf0f5; border: 1px solid #e1e6ed; border-radius: 10px; color: #68758a; }
QWidget#studio QLabel#referencePreview { background: #f0f3f8; border: 1px dashed #c8d2e2; border-radius: 8px; color: #758297; }
QWidget#studio QLabel#status { background: #edf3ff; color: #294c87; padding: 12px; border-radius: 8px; }
QWidget#studio QPushButton, QWidget#studio QToolButton { background: white; color: #33445f; border: 1px solid #cdd6e4; border-radius: 7px; padding: 8px 12px; }
QWidget#studio QPushButton:hover, QWidget#studio QToolButton:hover { background: #edf3ff; border-color: #8faadb; }
QWidget#studio QPushButton:pressed { background: #dce8ff; }
QWidget#studio QPushButton#primaryAction { background: #365ec2; border-color: #365ec2; color: white; font-weight: 600; }
QWidget#studio QPushButton#primaryAction:hover { background: #284daa; }
QWidget#studio QPushButton:disabled, QWidget#studio QPushButton#primaryAction:disabled { background: #edf0f5; border-color: #e2e7ef; color: #8b96a8; }
QWidget#studio QPushButton:focus, QWidget#studio QToolButton:focus, QWidget#studio QComboBox:focus { border: 2px solid #365ec2; }
QWidget#studio QComboBox { background: white; color: #243148; border: 1px solid #cdd6e4; border-radius: 6px; padding: 8px; }
QWidget#studio QCheckBox { color: #243148; background: transparent; }
QWidget#studio QCheckBox:disabled { color: #8b96a8; }
QWidget#studio QScrollArea, QWidget#studio QScrollArea > QWidget > QWidget { background: transparent; }
QWidget#studio QSplitter::handle { background: #f3f5f8; }
QWidget#studio QSplitter::handle:hover { background: #dce6f8; }
"""
