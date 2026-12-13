"""사용자 화면(D-151, 2026-10-22 사용자 "사용자한테 필요한 건 참조 이미지와 이미지 생성, 결과 미리보기에는 생성되는 과정만").

화면: 참조 이미지(캐릭터 · 의상은 선택) → '이미지 생성' 한 번 → 미리보기에 생성 과정 → 후보(기본 3장, 사용자가 3~6장 선택) 중 고르기 → '저장'.
2026-10-31 FLUX 한 경로(D-222, 사용자 "Qwen 제외 확정"): 옷 바꾸기·자세·장면·목표 그림체(S4w)를 FLUX.2-klein 한 단계로
(style_redraw_pipeline.run_style_redraw). 예전 Qwen ①→② 흐름은 화면에서 뺐다(코드·모델 파일은 D-218대로 남김).
나머지는 자동이다:
- 성별·부위: 저장된 캐릭터 기억·파일 저장값이 있으면 확정값으로 넘기고, 없으면 준비 단계가 태그로 추정한다(사람 확인 창 없음).
- 장면(D-153): 입력 칸이 비면 장면 자동 조합(scene_composer — 장소·동작·빛·날씨·카메라 무작위, 전신, 얼굴 보이는 자세만),
  쓰면 그 문장(배경 말이 없으면 장소·빛을 덧붙임). 외형·의상을 바꾸는 말은 막는다.
- 의상을 골랐으면 그 옷으로 갈아입히고, 안 골랐으면 캐릭터 그림의 옷 그대로. 안전 태그 자동 차단(캐릭터·옷 그림)은 그대로.
개발·평가 화면(확인 창·체크 판정·진단)은 GENAI_STUDIO_DEVELOPER=1 또는 --developer로 연다.
"""
import hashlib
import json
import os
import sys
import traceback
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QMovie, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QInputDialog, QLabel, QLineEdit, QListView, QMessageBox, QProgressBar,
                               QPushButton, QSpinBox)

GENERATE = "이미지 생성"
GENERATE_TIP = "캐릭터 그림(과 의상 그림)으로 새 장면의 그림 후보를 고른 수만큼(기본 3장) 만듭니다. 후보가 많을수록 오래 걸립니다."
READY = "상태: '이미지 생성'을 누르세요. 의상 이미지를 고르면 그 옷으로 바꿔 입히고, 안 고르면 지금 옷 그대로 새 자세·장면을 만듭니다."
NEED_ADULT = "상태: 성인 캐릭터만 만들 수 있습니다. '이 캐릭터는 성인입니다'를 확인하면 '이미지 생성'을 누를 수 있습니다."
ADULT_LABEL = "이 캐릭터는 성인입니다"
ADULT_HINT = "성인 캐릭터만 만들 수 있습니다. 미성년 설정이거나 아이처럼 보이는 캐릭터는 넣지 마세요. 캐릭터를 바꾸면 다시 확인합니다."
NEED_CHARACTER = "상태: 캐릭터 이미지를 골라 주세요."
EMPTY_PREVIEW = "아직 만든 이미지가 없습니다.\n\n왼쪽에서 캐릭터(와 의상)를 고른 뒤\n'이미지 생성'을 눌러 주세요."
DONE = "상태: 후보 {count}장을 만들었습니다. 결과 목록에서 골라 보고, 마음에 들면 '저장'을 누르세요. 다시 만들려면 '이미지 생성'을 누르세요."
BODY_CHECK = " · 인체 확인 필요"         # 후보 목록 표시(11/26 사용자): 인체 검사가 팔·손 이상을 잡은 후보. 숨기지 않고 표시만
BODY_CHECK_DONE = " 그중 {flagged}장은 '인체 확인 필요'(팔·손 이상 감지)로 표시했습니다."
OUTFIT_CHECK = " · 옷 확인 필요"         # 12/02: 옷 그림에 없는 옷(원래 옷 소매·신발 등)이 그려진 후보. 숨기지 않고 표시만
EAR_CHECK = " · 귀 확인 필요"            # 3.2(D-260): 머리 확대 귀 종류가 원본과 다른 후보. 숨기지 않고 표시만
# 후보 수(11/25 사용자, 2.0 → 숫자 직접 입력): 3장이 기본(seed 42·43·44 — 설치 확인 기준과 같음), 늘리면 seed 45·46·47을 이어 그린다.
CANDIDATE_DEFAULT = 3
CANDIDATE_HINT = "3~6장 중 숫자로 입력하세요(기본 3장). 1장 늘 때마다 약 1~2분 더 걸립니다."
# 원본 성별(11/25 사용자 "남성 중성 여성"). 중성은 미지정과 같이 생성 문장에 성별 낱말을 쓰지 않고(D-257), 반대 성별 옷 안내도 띄우지 않는다.
GENDER_CHOICES = (("미지정 — 원본 그림에 맡김", None), ("남성", "male"), ("중성", "androgynous"), ("여성", "female"))
GENDER_HINT = "원본을 보고 골라 주세요. 중성은 성별 낱말 없이 만듭니다. 중성적인 남성 캐릭터를 남성으로 만들고 싶으면 '남성'을 고르세요."
# Windows 테마의 별도 팝업 창에서 목록 글자가 안 보이던 문제(결과 목록과 같은 처리, studio_ui)
POPUP_STYLE = ("QListView { background: white; color: #243148; selection-background-color: #365ec2; selection-color: white; }"
               " QListView::item { min-height: 28px; padding: 4px 8px; }")
STEPS = "참조 이미지 고르기  →  이미지 생성  →  저장"
SCENE_HINT = "비워 두면 매번 새 장면(장소·자세·빛)을 자동으로 만듭니다. 예: 비 오는 밤거리에 서서 하늘을 올려다보는"
# 2D 라이브(부가 기능, docs/LIVE_ILLUSTRATION_DESIGN.md): 저장한 그림 한 장 → 5초 반복 영상. 이미지 생성과 따로, 차례로 실행한다.
LIVE_BUTTON = "2D 라이브 생성"
LIVE_TIP = "선택한 후보 또는 저장한 그림으로 5초 반복 영상(mp4, gif)을 만듭니다. 약 1~2분 걸립니다(GPU를 쓰지 않음)."
LIVE_SAVE = "영상 저장"
LIVE_READY_TIP = "현재 선택한 후보로 영상을 만듭니다. 이미지 저장은 선택입니다."
LIVE_WAIT_TIP = "이미지를 생성하고 후보를 선택하거나, 저장한 이미지가 있어야 합니다."
LIVE_STAGES = {"prepare": "그림을 나누는 중(준비)", "eyes": "눈 감는 그림을 그리는 중", "paste": "눈을 붙이는 중", "render": "영상을 만드는 중"}
LIVE_DONE = "상태: 2D 라이브를 생성했습니다. '영상 저장'을 누르면 mp4와 gif를 저장합니다."
# 체형 선택 칸(11/18 추가)은 사용자 화면에서 숨긴다(11/25 사용자 "숨기기"): 이름이 헷갈리고, PC방 시험에서 가는 체형을 골라도
# 근육·복근이 생겨 효과가 보이지 않았다. 코드는 남기고 생성에는 미지정(원본 그림에 맡김)으로 넘긴다.
BODY_BUILD_CHOICE_SHOWN = False
DEVELOPER_LABELS = ("결과는 검토·승인한 뒤 저장할 수 있습니다.", "결과를 비교·승인하면 저장 버튼이 활성화됩니다.")


def developer_mode():
    """개발·평가 화면으로 열지 알려 준다.

    입력: 없음(환경 변수 GENAI_STUDIO_DEVELOPER=1 또는 실행 인자 --developer를 본다).
    반환: bool — 개발 화면이면 True, 사용자 화면이면 False.
    """
    return os.environ.get("GENAI_STUDIO_DEVELOPER") == "1" or "--developer" in sys.argv


def auto_identity(source, analysis, memory):
    """확인 창 없이 쓸 성별·부위·특징표. 저장된 캐릭터 기억·파일 저장값이 있으면 그 값, 없으면 자동 분석."""
    from genai_lab.core.character_features import DISTINCTIVE, TAG_ITEMS, tag_features
    from genai_lab.ui.studio_controller import guessed_body_parts, guessed_gender
    from genai_lab.ui.studio_free_generation import character_link_info
    info, identity, error, _ = character_link_info(Path(source), memory)
    guessed = tag_features(analysis.get("character_scores", {}))
    features = dict(identity.get("features") or {k: guessed[k]["values"] for k in TAG_ITEMS})
    features = {**{k: None for k in TAG_ITEMS}, DISTINCTIVE: None, **features}
    parts = identity.get("body_parts")
    return dict(gender=identity.get("gender") or guessed_gender(analysis),
                body_parts=tuple(guessed_body_parts(analysis) if parts is None else parts), features=features,
                prefill=(info or {}).get("source") or "automatic", memory_error=error or None,
                confirmed_gender=identity.get("gender"), confirmed_body_parts=None if parts is None else tuple(parts))


def automatic_edit_base(results, directory):
    """① 자동 결과를 ② 기준으로: 같은 바이트 + 승인 기록. reviewer automatic_chain — 사람 승인이 아님을 그대로 적는다."""
    data = Path(results.current_path).read_bytes()
    target = Path(directory) / "edit-result.png"
    target.write_bytes(data)
    record = dict(mode="outfit_edit", reviewer="automatic_chain", sha256=hashlib.sha256(data).hexdigest(),
                  source_run=str(results.directory), trace=results.outcome.get("trace"), composited=results.composited,
                  reason=results.outcome.get("reason"), checks=dict(automatic=True),
                  note="사용자 화면 자동 흐름(D-151): 사람 승인 없이 ② 자세·장면으로 이어 감")
    target.with_suffix(".review.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


class ProductFlow:
    """작업실 제어(StudioController)에 얹는 사용자 화면. 개발 화면 위젯은 지우지 않고 숨긴다."""

    def __init__(self, studio):
        """사용자 화면의 흐름을 작업실에 붙인다: 버튼을 이 흐름의 동작에 다시 연결하고, 숨길 개발용 칸을 정하고, 입력 카드들을 만든다.

        입력: studio — 작업 제어기(StudioController). 주 창은 studio.window로 얻는다.
        반환: 없음.
        """
        self.studio, self.window = studio, studio.window
        w = self.window
        self.identity = self.character = self.garment = None
        self.preview_seen = None
        self.timer = QTimer(w)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.poll_preview)
        w.generate_button.clicked.disconnect()
        w.generate_button.clicked.connect(self.start)
        w.save_candidate_button.clicked.disconnect()
        w.save_candidate_button.clicked.connect(self.save)
        w.save_candidate_button.setText("저장")
        w.reject_candidate_button.clicked.disconnect()
        w.reject_candidate_button.setText("거절하고 같은 시드로 수정")
        w.reject_candidate_button.clicked.connect(self.reject)
        w.discard_candidate_button.clicked.disconnect()
        w.discard_candidate_button.setText("저장하지 않음")       # 11/25 사용자: 저장하지 않는 선택지
        w.discard_candidate_button.clicked.connect(self.discard)
        self.hidden = [w.free_generation_button.parentWidget(), w.diagnostics_toggle, w.diagnostics_panel,
                       w.approve_candidate_button, w.reject_candidate_button,
                       w.studio_raw_button, w.studio_before_head_button, w.identity_report_button,
                       w.identity_report_label, w.studio_background_notice, w.studio_finish_button, w.studio_finish_notice,
                       w.tail_edit_button, w.studio_head_paste_button]
        self.hidden += [label for label in w.findChildren(QLabel) if label.text() in DEVELOPER_LABELS]
        self.hand_reference_path = None
        self.active_hand_reference = None
        self.auto_caution = ""
        self.scene_input, self.scene_note = self.build_scene_card()
        self.build_hand_reference_card()
        self.adult_check, self.adult_for = self.build_adult_check(), None
        self.body_build_source = None
        self.body_build_combo = self.build_body_build_card()
        self.active_body_build = None
        if not BODY_BUILD_CHOICE_SHOWN:
            self.hidden.append(self.body_build_combo.parentWidget())

        self.gender_source = None
        self.gender_combo = self.build_gender_card()
        self.active_gender = None
        self.candidate_count_input = self.build_candidate_count_card()
        self.active_candidate_count = CANDIDATE_DEFAULT
        self.busy_bar = self.build_busy_bar()
        self.memory_card, self.memory_note = self.build_memory_note()
        self.memory_state = None
        self.garment_card, self.garment_note = self.build_garment_note()
        self.garment_check_key, self.garment_checks, self.garment_future, self.garment_pool = None, {}, None, None
        self.garment_timer = QTimer(self.window)
        self.garment_timer.setInterval(200)
        self.garment_timer.timeout.connect(self.collect_garment_check)
        self.live_source = self.live_outcome = self.live_movie = None
        self.live_button, self.live_save_button = self.build_live_buttons()
        self.scene = None
        w.candidate_preview.setText(EMPTY_PREVIEW)
        w.studio_steps_label.setText(STEPS)
        self.refresh()

    def build_scene_card(self):
        """참조 이미지 아래 '장면(선택)' 칸. 연출(자세·배경·상황)만 — 외형·의상을 바꾸는 말은 기존 규칙으로 막는다."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("장면 (선택)")
        field = QLineEdit()
        field.setObjectName("product_scene")
        field.setPlaceholderText("비워 두면 자동으로 새 장면을 만듭니다")
        field.setAccessibleName("장면 설명")
        box.addWidget(field)
        note = _label(SCENE_HINT, "muted")
        note.setWordWrap(True)
        box.addWidget(note)
        layout = self.window.input_scroll.widget().layout()
        layout.insertWidget(1, card)            # 참조 이미지 카드 바로 아래
        self.scene_card = card
        field.textChanged.connect(lambda *_: self.inputs_changed())
        return field, note

    def build_hand_reference_card(self):
        """검토한 손 자료를 이번 장면에만 선택한다. 일반 입력에는 자동 적용하지 않는다."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("손 자세 참조 (선택 · 시험 기능)")
        self.hand_pick = QPushButton("손·손목 그림 선택")
        self.hand_pick.setObjectName("product_hand_pick")
        self.hand_clear = QPushButton("손 참조 해제")
        self.hand_label = _label("선택 없음. 손·손목 중심의 그림을 사용하세요.", "muted")
        self.hand_label.setWordWrap(True)
        self.hand_approved = QCheckBox("손 모양을 확인했고 이번 장면에 사용합니다")
        self.hand_approved.setObjectName("product_hand_approved")
        for widget in (self.hand_pick, self.hand_clear, self.hand_label, self.hand_approved):
            box.addWidget(widget)

        note = _label("장면 설명에 같은 손동작을 적어 주세요. 처음부터 함께 생성하는 데 사용하며, 결과의 손이 정상인지 별도 확인해야 합니다.", "muted")
        note.setWordWrap(True)
        box.addWidget(note)
        self.window.input_scroll.widget().layout().insertWidget(2, card)
        self.hidden.append(card)  # 사용자 화면에서는 시험용 손 참조를 제공하지 않는다.
        self.hand_pick.clicked.connect(self.pick_hand_reference)
        self.hand_clear.clicked.connect(lambda: self.set_hand_reference(None))
        self.hand_approved.toggled.connect(lambda *_: self.inputs_changed())
        self.scene_input.textChanged.connect(lambda *_: self.hand_approved.setChecked(False))

    def pick_hand_reference(self):
        """손·손목 참고 그림을 고르게 하고 등록한다.

        입력: 없음(파일은 선택 창에서 고른다).
        반환: 없음. 취소하면 그대로 둔다.
        """
        path, _ = QFileDialog.getOpenFileName(self.window, "검토한 손·손목 그림 선택", "", "그림 (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.set_hand_reference(path)

    def set_hand_reference(self, path):
        """손 참고 그림을 등록하거나 해제한다. 승인 체크는 항상 풀린다.

        입력: path — 그림 경로. 비어 있으면 해제.
        반환: 없음.
        """
        self.hand_reference_path = Path(path) if path else None
        self.hand_approved.setChecked(False)
        self.hand_label.setText(str(self.hand_reference_path) if path else "선택 없음")
        self.inputs_changed()

    def build_live_buttons(self):
        """'저장' 버튼 옆에 2D 라이브 버튼 둘. 선택 후보 또는 저장한 그림이 있으면 켜진다."""
        row = self.window.save_candidate_button.parentWidget().layout()
        make = QPushButton(LIVE_BUTTON)
        make.setObjectName("product_live_button")
        make.setToolTip(LIVE_TIP)
        make.clicked.connect(self.start_live)
        save = QPushButton(LIVE_SAVE)
        save.setObjectName("product_live_save")
        save.clicked.connect(self.save_live)
        for button in (make, save):
            button.setEnabled(False)
            row.addWidget(button)

        return make, save

    def build_memory_note(self):
        """메모리 안내(2026-11-11): 예약 가능한 메모리나 남은 RAM이 모자라 보일 때만 나타난다. 시작을 막지 않는다(genai_lab/infra/memory_check.py)."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("메모리 안내")
        note = _label("", "muted")
        note.setObjectName("product_memory_note")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8a5a00;")
        box.addWidget(note)
        self.window.input_scroll.widget().layout().addWidget(card)
        card.hide()
        return card, note

    def refresh_memory_note(self):
        """쉬고 있을 때만 다시 잰다 — 생성 중에는 우리 작업 프로세스가 메모리를 쓰고 있어 값이 줄어 보인다."""
        from genai_lab.infra import memory_check
        try:
            self.memory_state = memory_check.check()
        except Exception:  # noqa: BLE001 — 안내를 못 만들어도 생성은 막지 않는다
            self.memory_state = None

        message = (self.memory_state or {}).get("message", "")
        self.memory_note.setText(message)
        self.memory_card.setVisible(bool(message))

    def build_garment_note(self):
        """의상 그림 안내(2026-11-19): 의상을 고르는 즉시 캐릭터와 반대 성별의 착용자·마네킹이 보이는지 CPU 태그 분석기로 확인해 알린다.
        시작을 막지 않는다."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("의상 그림 안내")
        note = _label("", "muted")
        note.setObjectName("product_garment_note")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8a5a00;")
        box.addWidget(note)
        self.window.input_scroll.widget().layout().insertWidget(2, card)
        card.hide()
        return card, note

    def build_gender_card(self):
        """원본 성별 확인(2026-11-19). 사용자가 고른 값만 쓴다(D-198). 중성 캐릭터는 태그가 여성으로 읽을 수 있어(T05 1girl 0.99)
        여기서 확인해 두어야 반대 성별 착용자 경고와 생성 문장의 성별이 맞게 된다. 고른 값은 캐릭터별로 저장해 다음에 미리 채운다."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("원본 성별 확인 (선택)")
        combo = QComboBox()
        combo.setObjectName("product_gender")
        combo.setAccessibleName("원본 성별 확인")
        view = QListView(combo)
        view.setStyleSheet(POPUP_STYLE)
        combo.setView(view)
        for label, value in GENDER_CHOICES:
            combo.addItem(label, value)

        box.addWidget(combo)
        note = _label(GENDER_HINT, "muted")
        note.setWordWrap(True)
        box.addWidget(note)
        self.window.input_scroll.widget().layout().insertWidget(2, card)
        combo.currentIndexChanged.connect(self.gender_chosen)
        return combo

    def build_candidate_count_card(self):
        """후보 수 직접 입력(11/25 사용자 "수기로"). 3~6장(style_redraw_flux.CANDIDATE_COUNTS), 기본 3장 = 지금까지와 같은 결과.
        실행 중에는 바꾸지 못한다."""
        from genai_lab.ui.studio_ui import _card, _label
        from genai_lab.core.style_redraw_flux import CANDIDATE_COUNTS
        card, box = _card("후보 수")
        field = QSpinBox()
        field.setObjectName("product_candidate_count")
        field.setAccessibleName("후보 수")
        field.setRange(min(CANDIDATE_COUNTS), max(CANDIDATE_COUNTS))
        field.setValue(CANDIDATE_DEFAULT)
        field.setSuffix("장")
        field.setStyleSheet("QSpinBox { background: white; color: #243148; border: 1px solid #cdd6e4; border-radius: 6px; padding: 6px 8px; }"
                            " QSpinBox:focus { border: 2px solid #365ec2; } QSpinBox:disabled { color: #8a94a6; background: #f1f4f9; }")
        box.addWidget(field)
        note = _label(CANDIDATE_HINT, "muted")
        note.setWordWrap(True)
        box.addWidget(note)
        layout = self.window.input_scroll.widget().layout()
        layout.insertWidget(layout.indexOf(self.scene_card) + 1, card)        # 장면 칸 바로 아래('이미지 생성'에 가깝게)
        return field

    def build_busy_bar(self):
        """작업 중 움직이는 막대(11/25 사용자 "렉인지 움직이는지 모르니까"). 미리보기 바로 아래, 실행 중에만 보인다."""
        bar = QProgressBar()
        bar.setObjectName("product_busy")
        bar.setRange(0, 0)                      # 끝을 모르는 작업: 막대가 계속 왕복한다
        bar.setTextVisible(False)
        bar.setFixedHeight(8)
        bar.setAccessibleName("작업 중")
        bar.setStyleSheet("QProgressBar { border: none; border-radius: 4px; background: #e3e8f2; }"
                          " QProgressBar::chunk { border-radius: 4px; background: #365ec2; }")
        layout = self.window.candidate_preview.parentWidget().layout()
        layout.insertWidget(layout.indexOf(self.window.candidate_preview) + 1, bar)
        bar.hide()
        return bar

    def saved_character_gender(self):
        """캐릭터 기억·파일 저장값의 성별(male·female), 없으면 None."""
        try:
            from genai_lab.ui.studio_free_generation import character_link_info
            _, identity, _, _ = character_link_info(Path(self.window.style_path), self.studio.memory())
            gender = (identity or {}).get("gender")
        except Exception:  # noqa: BLE001 — 기억을 못 읽으면 미지정으로 둔다
            return None

        return gender if gender in ("male", "female") else None

    def saved_character_choice(self):
        """다음에 미리 채울 값: '중성'으로 확인했으면 androgynous, 아니면 저장된 male·female, 없으면 None."""
        try:
            from genai_lab.core.character_preferences import load_character_androgynous
            if load_character_androgynous(self.window.style_path):
                return "androgynous"
        except Exception:  # noqa: BLE001 — 못 읽으면 성별 저장값으로
            pass

        return self.saved_character_gender()

    def gender_chosen(self, *_):
        """사용자가 성별을 고르면 그 캐릭터 그림에 저장한다(다음에 미리 채움). 미지정은 성별을 저장하지 않고 중성 표시만 푼다."""
        value = self.gender_combo.currentData()
        if self.window.style_path:
            try:
                from genai_lab.core.character_preferences import save_character_androgynous, save_character_gender
                save_character_androgynous(self.window.style_path, value == "androgynous")
                if value in ("male", "female"):
                    save_character_gender(self.window.style_path, value)
            except Exception:  # noqa: BLE001 — 저장 실패여도 이번 실행에는 화면 값이 쓰인다
                pass

        self.inputs_changed()

    def confirmed_character_gender(self):
        """생성 문장에 쓸 성별(male·female). 미지정·중성이면 None — 성별 낱말 없이 'Adult.'(D-257)."""
        value = self.gender_combo.currentData()
        return value if value in ("male", "female") else None

    def update_garment_check(self):
        """의상이나 캐릭터가 바뀌면 백그라운드에서 한 번 검사한다(같은 조합은 다시 검사하지 않음).
        캐릭터와 반대 성별의 착용자·마네킹일 때만 알린다(사용자 11/19)."""
        w = self.window
        gender = self.confirmed_character_gender()
        choice = self.gender_combo.currentData()
        key = (
            str(w.selected_outfit_path) if w.selected_outfit_path else None,
            str(w.style_path) if w.style_path else None,
            choice
        )
        if key == self.garment_check_key:
            return

        self.garment_check_key = key                   # 의상·캐릭터·확인한 성별 중 하나라도 바뀌면 다시 판단
        pair = key[:2]
        if pair[0] is None or pair[1] is None or choice == "androgynous":     # 중성에는 '반대 성별' 옷이 없다
            self.garment_card.hide()
            return
        if key in self.garment_checks:
            self.show_garment_check(self.garment_checks[key])
            return

        from concurrent.futures import ThreadPoolExecutor
        from genai_lab.core.garment_wearer import check_garment_file
        if self.garment_pool is None:
            self.garment_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="garment-check")

        runtime = getattr(self.studio, "runtime", None)
        cache = getattr(runtime, "model_cache", None)
        self.garment_note.setText("의상 그림을 확인하는 중입니다…")
        self.garment_card.show()
        self.garment_future = (key, self.garment_pool.submit(check_garment_file, pair[0], cache, pair[1], gender))
        self.garment_timer.start()

    def collect_garment_check(self):
        """뒤에서 돌린 의상 확인이 끝났는지 보고, 끝났으면 결과를 간직하고 화면에 알린다(타이머가 주기적으로 부른다).

        입력: 없음.
        반환: 없음. 확인에 실패해도 생성은 막지 않는다. 그사이 입력이 바뀌었으면 화면에는 표시하지 않는다.
        """
        if self.garment_future is None:
            self.garment_timer.stop()
            return

        key, future = self.garment_future
        if not future.done():
            return

        self.garment_future = None
        self.garment_timer.stop()
        try:
            warnings = future.result()
        except Exception:  # noqa: BLE001 — 확인을 못 해도 생성은 막지 않는다(결과 화면에서 다시 알림)
            warnings = None

        self.garment_checks[key] = warnings
        if key == self.garment_check_key:              # 그사이 의상·캐릭터·성별을 바꿨으면 표시하지 않는다
            self.show_garment_check(warnings)

    def show_garment_check(self, warnings):
        """의상 확인에서 나온 주의 글을 카드에 보여 준다.

        입력: warnings — 주의 목록(항목마다 "message"가 있는 dict). 없거나 비면 카드를 숨긴다.
        반환: 없음.
        """
        message = " ".join(w["message"] for w in warnings or [])
        self.garment_note.setText(message)
        self.garment_card.setVisible(bool(message))

    def build_adult_check(self):
        """성인 확인(D-227): 태그 분석기는 노출 없는 미성년·아이 캐릭터를 걸러내지 못한다(D-226) → 사용자가 확인해야 시작한다.
        확인은 그때 고른 캐릭터 그림에만 붙고, 캐릭터를 바꾸면 풀린다."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("성인 확인 (필수)")
        check = QCheckBox(ADULT_LABEL)
        check.setObjectName("product_adult")
        check.setAccessibleName(ADULT_LABEL)
        box.addWidget(check)
        hint = _label(ADULT_HINT, "muted")
        hint.setWordWrap(True)
        box.addWidget(hint)
        self.window.input_scroll.widget().layout().insertWidget(1, card)     # 참조 이미지 카드 바로 아래
        check.toggled.connect(self.adult_toggled)
        return check

    def build_body_build_card(self):
        """사용자가 원본에서 확인한 체형만 선택한다. 성별에서 자동으로 정하지 않는다."""
        from genai_lab.ui.studio_ui import _card, _label
        card, box = _card("원본 체형 확인 (선택)")
        combo = QComboBox()
        combo.setObjectName("product_body_build")
        combo.setAccessibleName("원본 체형 확인")
        for label, value in (("미지정 — 원본 그림에 맡김", None),
                             ("원본은 가는 체형", "slender"),
                             ("원본은 여성적인 가는 체형", "feminine_slender")):
            combo.addItem(label, value)

        box.addWidget(combo)
        note = _label("성별은 바꾸지 않습니다. 원본을 보고 선택하세요. 자동 체형 측정이나 결과 보장은 아닙니다.", "muted")
        note.setWordWrap(True)
        box.addWidget(note)
        self.window.input_scroll.widget().layout().insertWidget(2, card)
        return combo

    def adult_toggled(self, checked):
        """성인 확인 체크가 바뀌면, 어느 캐릭터 그림에 대한 확인인지 함께 적어 둔다.

        입력: checked — 체크했으면 True.
        반환: 없음.
        """
        self.adult_for = str(self.window.style_path) if checked and self.window.style_path else None
        self.inputs_changed()

    def adult_confirmed(self):
        """지금 고른 캐릭터에 대해 성인 확인이 되어 있는지 알려 준다.

        입력: 없음.
        반환: bool — 체크되어 있고 그 확인이 지금 캐릭터 그림에 대한 것이면 True.
        """
        return (
            self.adult_check.isChecked()
            and self.adult_for is not None
            and self.adult_for == str(self.window.style_path)
        )

    def scene_problem(self):
        """장면 칸 문장이 연출 범위를 벗어나면 이유, 아니면 빈 문자열."""
        from genai_lab.core.free_generation import FreeGenerationRejected, check_request
        text = self.scene_input.text().strip()
        if not text:
            return ""

        try:
            checked = check_request(text)
        except FreeGenerationRejected as error:
            return str(error)

        if checked["ok"]:
            return ""
        if checked["code"] == "outfit_place":        # D-249 옷 × 장소
            return checked["reason"] + " (" + ", ".join(checked["matched"]) + ")"

        return "장면에는 자세·배경·상황만 적어 주세요(외형·의상을 바꾸는 말은 쓸 수 없습니다): " + ", ".join(checked["matched"])

    def choose_scene(self):
        """이번 실행의 장면: 칸이 비면 자동 조합, 쓰면 그 문장(+ 필요하면 장소·빛)."""
        import secrets
        from genai_lab.core.scene_composer import complete_user_scene, compose_scene
        seed = secrets.randbelow(2**31)
        text = self.scene_input.text().strip()
        return complete_user_scene(text, seed) if text else compose_scene(seed)

    # 화면

    def refresh(self):
        """사용자 화면 상태 맞추기: 개발 위젯 숨기기 → 캐릭터별 확인값(체형·성별) → 의상 확인·기억 안내 → 후보 목록
        → 장면 안내 → '이미지 생성'·2D 라이브·'저장' 버튼. 실행 중(active)에는 입력을 바꾸지 못하게 한다."""
        s, w = self.studio, self.window
        for widget in self.hidden:
            widget.hide()

        active = s.task is not None or s.confirming
        self.busy_bar.setVisible(s.task is not None)
        self.refresh_character_choices(active)
        self.update_garment_check()
        if not active:
            self.refresh_memory_note()

        for widget in (self.hand_pick, self.hand_clear, self.hand_approved):
            widget.setEnabled(not active)

        from genai_lab.core.style_redraw_results import StyleRedrawResults
        redraw = isinstance(s.results, StyleRedrawResults)
        choosing = redraw and len(s.results.candidates) > 1
        w.studio_candidate_combo.setVisible(choosing)
        w.studio_candidate_combo.setEnabled(choosing and not active)
        w.generate_button.setText(GENERATE)
        w.generate_button.setToolTip(GENERATE_TIP)
        problem = self.refresh_scene_note()
        w.generate_button.setEnabled(not active and not s.cleanup_blocked and bool(w.style_path)
                                     and w.pending_character_candidate is None and not problem and self.adult_confirmed())
        source = self.selected_live_source()
        self.live_button.setEnabled(
            not active and not s.cleanup_blocked and source is not None and Path(source["image"]).is_file()
        )
        self.live_save_button.setEnabled(not active and bool(self.live_outcome and self.live_outcome.get("files")))
        w.reject_candidate_button.hide()
        w.reject_candidate_button.setEnabled(False)
        self.live_button.setToolTip(LIVE_READY_TIP if source else LIVE_WAIT_TIP)
        rejected = redraw and s.results.user_rejected()
        w.save_candidate_button.setEnabled(not rejected and not active and s.results is not None
                                           and getattr(s.results, "free_mode", False))
        w.discard_candidate_button.setEnabled(not active and s.results is not None)

    def refresh_character_choices(self, active):
        """캐릭터를 바꾸면 체형은 처음 값으로, 성별은 저장해 둔 확인값으로 미리 채운다."""
        w = self.window
        source_key = str(w.style_path) if w.style_path else None
        if self.body_build_source != source_key:
            self.body_build_combo.setCurrentIndex(0)
            self.body_build_source = source_key

        self.body_build_combo.setEnabled(not active and bool(w.style_path))
        if self.gender_source != source_key:
            self.gender_source = source_key
            saved = max(0, self.gender_combo.findData(self.saved_character_choice())) if source_key else 0
            self.gender_combo.blockSignals(True)
            self.gender_combo.setCurrentIndex(saved)
            self.gender_combo.blockSignals(False)

        self.gender_combo.setEnabled(not active and bool(w.style_path))
        self.candidate_count_input.setEnabled(not active)

    def refresh_scene_note(self):
        """장면 칸 아래 안내: 막는 문제(빨강) > 막지 않는 주의(주황) > 기본 안내. 반환: 막는 문제(없으면 빈 값)."""
        from genai_lab.core.scene_composer import direct_request_warning
        problem = self.scene_problem()
        typed = self.scene_input.text().strip()
        if problem:
            warning = ""
        elif typed:
            warning = direct_request_warning(typed)
        else:
            warning = self.auto_caution

        self.scene_note.setText(problem or warning or SCENE_HINT)
        if problem:
            colour = "color: #b00020;"
        elif warning:
            colour = "color: #8a5a00;"
        else:
            colour = ""

        self.scene_note.setStyleSheet(colour)
        return problem

    def inputs_changed(self):
        """입력이 바뀔 때마다 부른다. 캐릭터가 바뀌었으면 성인 확인을 풀고, 화면과 상태 글을 다시 맞춘다.

        입력: 없음.
        반환: 없음.
        """
        if self.adult_check.isChecked() and self.adult_for != str(self.window.style_path):
            self.adult_check.blockSignals(True)          # 다른 캐릭터를 골랐으면 확인을 푼다
            self.adult_check.setChecked(False)
            self.adult_check.blockSignals(False)
            self.adult_for = None
            self.hand_approved.setChecked(False)

        self.refresh()
        s = self.studio
        if s.task is None and not s.confirming and s.results is None:
            self.window.status_label.setText(
                READY if self.adult_confirmed() else NEED_ADULT if self.window.style_path else NEED_CHARACTER
            )

    def poll_preview(self):
        """FLUX 작업 프로세스가 후보마다 쓰는 result-raw-seed*.png 중 가장 새것을 미리보기에, progress.json을 상태 줄에."""
        directory = self.studio.run_directory
        if directory is None:
            return

        flux = Path(directory) / "flux"
        try:
            progress = json.loads((flux / "progress.json").read_text(encoding="utf-8"))
            doing = {"autofix": "빠진 특징을 다시 그리는 중(자동 보정)", "face": "얼굴을 다듬는 중", "furry": "털 수인 특징을 다시 그리는 중"}.get(
                progress.get("phase"), "이미지 만드는 중"
            )
            self.window.status_label.setText(f"상태: {doing} · 후보 {progress['candidate']}/{progress['candidates']}")
        except (OSError, ValueError, KeyError):
            pass

        raws = sorted(flux.glob("result-raw-seed*.png"), key=lambda p: p.stat().st_mtime) if flux.is_dir() else []
        if not raws:
            return

        latest = raws[-1]
        stamp = (str(latest), latest.stat().st_mtime)
        if stamp != self.preview_seen:
            pixmap = QPixmap(str(latest))
            if not pixmap.isNull():
                self.preview_seen = stamp
                self.window.candidate_preview.setPixmap(pixmap)

    # 흐름

    def start(self):
        """'이미지 생성'을 눌렀을 때의 시작점. 조건을 확인하고 실행 폴더를 만든 뒤 캐릭터 분석을 뒤에서 시작한다.

        입력: 없음(화면에서 고른 캐릭터·의상·성별·후보 수·장면을 읽는다).
        반환: 없음. 실행 중이거나 캐릭터·성인 확인이 없거나 장면 입력에 문제가 있으면 시작하지 않는다.
        흐름: 모델 확인 → 실행 폴더 생성 → 장면·메모리 상태·성인 확인 기록 저장 → 캐릭터 분석(끝나면 analysis_ready).
        """
        s, w = self.studio, self.window
        if (
            s.task is not None
            or s.confirming
            or s.cleanup_blocked
            or not w.style_path
            or not self.adult_confirmed()
            or self.scene_problem()
        ):
            return

        from genai_lab.core import model_check
        from genai_lab.ui import studio_free_generation
        from genai_lab.app import studio_generation
        try:
            s.runtime = studio_generation.StudioRuntime.from_environment()

            # D-172 필수 모델 공통 검사(D-222 FLUX 목록): 빠진 모델을 한 번에 알리고, 없거나 다르면 분석·생성을 시작하지 않는다
            model_check.require_flux_models(s.runtime)
            s.results = None
            s.run_directory = s.output_root / uuid.uuid4().hex
            s.run_directory.mkdir(parents=True)
        except Exception as error:  # noqa: BLE001 — 설정 문제는 작업실 오류 안내로
            s.fail(error, traceback.format_exc())
            return

        self.character = Path(w.style_path)
        self.active_body_build = self.body_build_combo.currentData() if BODY_BUILD_CHOICE_SHOWN else None
        self.active_gender = self.confirmed_character_gender()
        self.active_candidate_count = self.candidate_count_input.value()
        self.garment = Path(w.selected_outfit_path) if w.selected_outfit_path else None
        self.stop_live_preview()
        self.live_source = self.live_outcome = None
        self.scene = self.choose_scene()
        from genai_lab.core.scene_composer import composed_scene_caution
        self.auto_caution = composed_scene_caution(self.scene)        # 자동 장면이 손이 어려운 동작이면 알린다(막지 않음)
        self.active_hand_reference = None  # 손 참조 실험 기능은 제품 입력에서 제외.
        (s.run_directory / "scene.json").write_text(
            json.dumps(self.scene, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 시작 직전의 메모리 상태를 남긴다(메모리 부족으로 실패했을 때 원인을 가리기 위해). 모자라도 시작은 한다.
        (s.run_directory / "memory-check.json").write_text(
            json.dumps(self.memory_state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (s.run_directory / "adult-confirmation.json").write_text(json.dumps(dict(
            confirmed=True, source="user_checkbox", label=ADULT_LABEL, character=str(self.character),
            character_sha256=hashlib.sha256(self.character.read_bytes()).hexdigest()), ensure_ascii=False, indent=2), encoding="utf-8")
        self.preview_seen = None
        w.candidate_preview.setText("캐릭터를 읽는 중입니다…")
        w.status_label.setText("상태: 캐릭터를 읽는 중")
        self.timer.start()
        s.launch(lambda cancel, progress: studio_free_generation.analyze_base(self.character, s.runtime),
                 self.analysis_ready, on_error=self.failed)

    def analysis_ready(self, analysis):
        """캐릭터 분석이 끝나면 이어서 그림 생성을 뒤에서 시작한다.

        입력: analysis — 캐릭터 분석 결과.
        반환: 없음. 생성이 끝나면 done, 실패하면 failed가 불린다.
        """
        s = self.studio
        s.analysis = analysis
        self.identity = ident = auto_identity(self.character, analysis, s.memory())
        character, garment, scene, runtime = self.character, self.garment, self.scene, s.runtime
        gender, count = self.active_gender, self.active_candidate_count
        directory = s.run_directory / "flux"

        def operation(cancel, progress):
            """뒤에서 도는 생성 작업 본체(run_style_redraw 호출).

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: run_style_redraw의 결과(dict).
            """
            from genai_lab.app.style_redraw_pipeline import run_style_redraw
            progress(f"상태: 이미지 만드는 중 · 후보 {count}장")

            # 확정값(캐릭터 기억·파일 저장값)만 넘긴다. 없으면 준비 단계가 태그로 추정한다(자동 성별 낱말은 문장에 쓰지 않음, D-198).
            # 성별은 화면의 '원본 성별 확인' 값(사용자 확인)만 쓴다. 미지정이면 None — 자동 추정 낱말은 문장에 쓰지 않는다(D-198).
            return run_style_redraw(character, directory, runtime, confirmed_gender=gender,
                                    confirmed_body_parts=ident["confirmed_body_parts"], confirmed_body_build=self.active_body_build,
                                    garment_path=garment, scene=scene["text"],
                                    cancelled=cancel, adult_confirmed=True, hand_reference=self.active_hand_reference,
                                    candidate_count=count)

        s.launch(operation, self.done, on_error=self.failed)

    def done(self, outcome):
        """생성이 끝났을 때 후보 목록과 미리보기를 채운다.

        입력: outcome — 생성 결과(dict). "state"가 "review_pending"이어야 성공.
        반환: 없음. 성공이 아니면 failed로 넘긴다. 인체·귀·옷 검사에 걸린 후보는 이름에 표시하고 이유를 도움말로 단다.
        """
        from genai_lab.core.style_redraw_results import StyleRedrawResults
        self.timer.stop()
        s, w = self.studio, self.window
        if outcome.get("state") != "review_pending":
            self.failed(
                RuntimeError(outcome.get("message") or "이미지를 만들지 못했습니다."),
                json.dumps(outcome, ensure_ascii=False)[:2000]
            )
            return

        s.results = StyleRedrawResults(outcome)
        combo = w.studio_candidate_combo
        combo.blockSignals(True)
        combo.clear()
        from genai_lab.core.style_redraw_anatomy import body_check_reasons
        flagged = 0
        for i, candidate in enumerate(s.results.candidates):
            reasons = body_check_reasons(candidate.get("anatomy"))
            flagged += bool(reasons)
            ear = (candidate.get("ear_check") or {}).get("state") == "changed"
            outfit = (candidate.get("outfit_extra") or {}).get("state") == "extra_clothing"
            combo.addItem(f"후보 {i + 1}" + (BODY_CHECK if reasons else "") + (EAR_CHECK if ear else "") + (OUTFIT_CHECK if outfit else ""))
            tips = list(reasons) + ([candidate["ear_check"].get("message", "")] if ear else []) + (
                [candidate["outfit_extra"].get("message", "")] if outfit else [])
            if tips:
                combo.setItemData(i, "\n".join(tips), Qt.ItemDataRole.ToolTipRole)

        combo.setCurrentIndex(s.results.selected)
        combo.blockSignals(False)
        w.candidate_preview.setPixmap(QPixmap(str(s.results.current_path)))
        message = "같은 시드로 수정한 후보입니다. 결과를 확인해 주세요." if outcome.get("feedback") else DONE.format(count=self.active_candidate_count)
        if flagged and not outcome.get("feedback"):
            message += BODY_CHECK_DONE.format(flagged=flagged)

        w.status_label.setText(message + " " + s.results.head_notice)
        s.controls()

    def discard(self):
        """'저장하지 않음': 후보를 저장하지 않고 닫는다. 실행 폴더의 기록은 남기고 상태만 discarded로(작업실 discard)."""
        s = self.studio
        if s.task is not None or s.confirming or s.results is None:
            return

        self.stop_live_preview()
        self.live_source = self.live_outcome = None
        s.discard()

    def failed(self, error, details=""):
        """미리보기 확인 타이머를 멈추고 작업실의 오류 안내로 넘긴다.

        입력: error — 일어난 예외, details — 자세한 내용(글).
        반환: 없음.
        """
        self.timer.stop()
        self.studio.fail(error, details)

    def reject(self):
        """지금 후보를 거절하고, 고른 이유를 반영해 같은 시드로 다시 만든다.

        입력: 없음(이유는 선택 창에서 고른다).
        반환: 없음. 취소하면 그대로 둔다. 다시 만들기에 실패하면 이전 후보 화면으로 되돌린다.
        """
        from genai_lab.app.style_redraw_pipeline import REJECTION_INSTRUCTIONS, retry_rejected_candidate
        s, w = self.studio, self.window
        if s.task or not w.reject_candidate_button.isEnabled():
            return

        previous = s.results
        reason, accepted = QInputDialog.getItem(w, "후보 거절", "이 후보에서 무엇을 고쳐야 하나요?",
                                                list(REJECTION_INSTRUCTIONS), 0, False)
        if not accepted:
            return

        parent_directory = s.run_directory
        s.run_directory = s.output_root / uuid.uuid4().hex
        directory = s.run_directory / "flux"
        self.preview_seen = None
        self.timer.start()

        def failed(error, details=""):
            """다시 만들기에 실패했을 때 오류를 알리고 이전 후보와 실행 폴더로 되돌린다.

            입력: error — 일어난 예외, details — 자세한 내용(글).
            반환: 없음.
            """
            self.failed(error, details)
            s.results, s.run_directory = previous, parent_directory
            w.candidate_preview.setPixmap(QPixmap(str(previous.current_path)))
            s.controls()

        def complete(outcome):
            """다시 만든 결과를 받는다. 후보가 없으면 실패로 처리하고, 있으면 done으로 넘긴다.

            입력: outcome — 다시 만든 결과(dict).
            반환: 없음.
            """
            if outcome.get("state") != "review_pending":
                failed(RuntimeError(outcome.get("message", "수정 후보가 없습니다.")))
                return

            self.done(outcome)

        def operation(cancel, progress):
            """뒤에서 도는 다시 만들기 본체(retry_rejected_candidate 호출).

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: retry_rejected_candidate의 결과(dict).
            """
            progress(f"거절한 후보를 같은 시드 {previous.candidate['seed']}로 수정하고 있습니다.")
            return retry_rejected_candidate(previous, reason, directory, s.runtime, cancelled=cancel)

        s.launch(operation, complete, on_error=failed)

    def save(self):
        """저장 = 이 결과를 쓰겠다는 사용자 결정. 품질 항목 판정은 아니므로 그렇게 기록한다(approve_saved_by_user)."""
        results = self.studio.results
        if results is None or not getattr(results, "free_mode", False):
            return
        if results.status != "user_approved":
            results.approve_saved_by_user()

        # 저장에 성공하면 그 그림이 2D 라이브의 입력이 된다. 감은 눈도 그 그림과 같은 그림체 세기로 그린다(털 수인이면 0, D-255).
        weight = (results.candidate or {}).get("style_lora_weight", 1.0)
        self.studio.save()
        saved = getattr(self.studio, "last_saved", None)
        if saved is not None and self.studio.results is None:
            self.live_source = dict(image=str(saved), style_lora_weight=1.0 if weight is None else float(weight))
            self.live_outcome = None
            self.refresh()

    # 2D 라이브

    def stop_live_preview(self):
        """미리보기 칸에서 재생 중인 움직이는 그림을 멈추고 뗀다.

        입력: 없음.
        반환: 없음.
        """
        if self.live_movie is not None:
            self.live_movie.stop()
            self.window.candidate_preview.setMovie(None)
            self.live_movie = None

    def selected_live_source(self):
        """현재 후보를 우선 사용하고, 후보가 없으면 마지막 저장 그림을 사용한다."""
        from genai_lab.core.style_redraw_results import StyleRedrawResults
        results = self.studio.results
        if isinstance(results, StyleRedrawResults):
            if results.user_rejected():
                return None

            weight = results.candidate.get("style_lora_weight", 1.0)
            return dict(image=str(results.current_path), style_lora_weight=1.0 if weight is None else float(weight))

        return self.live_source

    def start_live(self):
        """고른 그림으로 5초짜리 움직이는 그림(2D 라이브) 만들기를 뒤에서 시작한다.

        입력: 없음(대상 그림은 selected_live_source로 정한다).
        반환: 없음. 실행 중이거나 대상 그림이 없으면 시작하지 않는다. 준비에 실패하면 안내만 하고 화면은 그대로 둔다.
        """
        s, w = self.studio, self.window
        source = self.selected_live_source()
        if (
            s.task is not None
            or s.confirming
            or s.cleanup_blocked
            or source is None
            or not Path(source["image"]).is_file()
        ):
            return

        from genai_lab.core import model_check
        from genai_lab.app import studio_generation
        try:
            runtime = s.runtime or studio_generation.StudioRuntime.from_environment()
            from genai_lab.app.live_illustration import constants as live_constants
            if live_constants.CLOSED_EYES:                    # 눈 감는 그림을 FLUX로 그릴 때만 생성과 같은 모델 검사가 필요하다
                model_check.require_flux_models(runtime)

            directory = s.output_root / uuid.uuid4().hex / "live"
            directory.mkdir(parents=True)
        except Exception as error:  # noqa: BLE001 — 설정·모델 문제는 안내만 하고 저장한 그림과 화면은 그대로 둔다
            self.live_failed(error)
            return

        self.stop_live_preview()
        self.live_outcome = None
        w.candidate_preview.setText("2D 라이브를 생성하는 중입니다…")
        w.status_label.setText("상태: 2D 라이브 준비 중")

        def operation(cancel, progress):
            """뒤에서 도는 움직이는 그림 생성 본체(run_live_illustration 호출).

            입력: cancel — 취소 여부를 알려 주는 함수, progress — 상태 글을 화면에 보내는 함수.
            반환: run_live_illustration의 결과(dict).
            """
            from genai_lab.app.live_illustration.pipeline import run_live_illustration
            return run_live_illustration(source["image"], directory, runtime, seconds=5, style_lora_weight=source["style_lora_weight"],
                                         cancelled=cancel, progress=lambda stage: progress("상태: " + LIVE_STAGES.get(stage, stage)))

        s.launch(operation, self.live_done, on_error=lambda error, details="": self.live_failed(error, details))

    def live_done(self, outcome):
        """움직이는 그림 생성이 끝났을 때 결과를 재생하거나 상태를 알린다.

        입력: outcome — 결과(dict). "state"가 "done"·"needs_review"면 성공, "cancelled"면 취소, 그 밖은 실패.
        반환: 없음.
        """
        w = self.window
        state = (outcome or {}).get("state")
        if state == "cancelled":
            w.candidate_preview.setText("취소되었습니다.")
            w.status_label.setText("상태: 2D 라이브를 취소했습니다. 저장한 그림은 그대로 있습니다.")
            return

        if state not in ("done", "needs_review"):
            self.live_failed(RuntimeError((outcome or {}).get("message") or "2D 라이브를 생성하지 못했습니다."),
                             json.dumps(outcome, ensure_ascii=False)[:2000])
            return

        self.live_outcome = outcome
        movie = QMovie(str(outcome["files"]["gif"]))
        if movie.isValid():
            self.live_movie = movie
            w.candidate_preview.setMovie(movie)
            movie.start()
        else:
            w.candidate_preview.setText("영상을 만들었습니다. '영상 저장'으로 저장해 확인해 주세요.")

        w.status_label.setText(LIVE_DONE + (" " + outcome["message"] if outcome.get("message") else ""))

    def live_failed(self, error, details=""):
        """실패해도 저장한 그림과 이미 만든 결과는 건드리지 않는다(공용 실패 처리는 결과를 지우므로 쓰지 않는다)."""
        w = self.window
        w.candidate_preview.setText("2D 라이브를 생성하지 못했습니다.")
        w.status_label.setText("상태: 2D 라이브를 생성하지 못했습니다. 저장한 그림은 그대로 있습니다.")
        box = QMessageBox(w)
        box.setWindowTitle("2D 라이브를 생성하지 못했습니다")
        box.setText(str(error))
        box.setDetailedText(details)
        box.exec()

    def save_live(self):
        """mp4와 gif를 고른 자리에 복사하고, AI 생성 표시 기록(.live.json)을 함께 둔다. 이미 있는 파일은 덮어쓰지 않는다."""
        outcome = self.live_outcome
        if not outcome or not outcome.get("files"):
            return

        path, _ = QFileDialog.getSaveFileName(self.window, "영상 저장", "live.mp4", "MP4 (*.mp4)")
        if not path:
            return

        import shutil
        from genai_lab.infra.ai_label import FLUX_MODEL, label_record
        target = Path(path)
        if target.suffix.lower() != ".mp4":
            target = target.with_suffix(".mp4")

        gif, record = target.with_suffix(".gif"), target.with_suffix(".live.json")
        try:
            existing = [str(item) for item in (target, gif, record) if item.exists()]
            if existing:
                raise FileExistsError("이미 있는 파일입니다: " + ", ".join(existing))

            shutil.copyfile(outcome["files"]["mp4"], target)
            shutil.copyfile(outcome["files"]["gif"], gif)
            record.write_text(json.dumps(dict(
                mode="live_illustration", ai_label=label_record("generated", model=FLUX_MODEL), source_image=outcome.get("image"),
                state=outcome.get("state"), loop_seconds=outcome.get("loop_seconds"), size=outcome.get("size"),
                closed_eye_seed=outcome.get("closed_eye_seed"), files=dict(mp4=target.name, gif=gif.name),
                sha256=dict(mp4=hashlib.sha256(target.read_bytes()).hexdigest(), gif=hashlib.sha256(gif.read_bytes()).hexdigest())),
                ensure_ascii=False, indent=2), encoding="utf-8")
            self.window.status_label.setText(f"상태: 영상 저장 완료 · {target} · {gif.name}")
        except Exception as error:  # noqa: BLE001
            QMessageBox.warning(self.window, "저장하지 못했습니다", str(error))
