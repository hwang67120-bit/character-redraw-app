"""접근 가능한 화면 조작과 승인 흐름 보존을 CPU로 검사한다."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QFileDialog

from gui_main import GenAILabWindow
from genai_lab.ui.studio_ui import ImagePreview


def create_window():
    app = QApplication.instance() or QApplication([])
    window = GenAILabWindow()
    window.show()
    app.processEvents()
    return app, window


def test_studio_small_window_keeps_generation_and_review_actions_reachable():
    app, window = create_window()
    try:
        window.resize(1024, 700)
        app.processEvents()
        for control in (window.generate_button, window.approve_candidate_button,
                        window.save_candidate_button, window.open_original_size_button):
            origin = control.mapTo(window.centralWidget(), QPoint(0, 0))
            assert window.centralWidget().rect().contains(origin)
            assert window.centralWidget().rect().contains(origin + QPoint(control.width() - 1, control.height() - 1))

        assert not window.generate_button.isEnabled()
        assert not window.save_candidate_button.isEnabled()
        assert window.style_label.x() >= window.style_preview.geometry().right()
        window.diagnostics_toggle.click()
        app.processEvents()
        assert window.diagnostics_panel.isVisible()
        window.input_scroll.ensureWidgetVisible(window.refinement_diagnostics_button)
        app.processEvents()
        assert window.generate_button.isVisible()
        assert not window.refinement_diagnostics_button.isEnabled()
    finally:
        window.close()


def test_reference_selection_and_clear_update_previews_without_generation(tmp_path, monkeypatch):
    app, window = create_window()
    character, outfit = tmp_path / "character.png", tmp_path / "outfit.png"
    Image.new("RGB", (40, 80), "red").save(character)
    Image.new("RGB", (60, 60), "blue").save(outfit)
    paths = iter((character, outfit))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(next(paths)), ""))
    try:
        window.style_button.click()
        window.outfit_button.click()
        app.processEvents()
        assert window.style_preview.pixmap().toImage().pixelColor(0, 0) == QColor("red")
        assert window.outfit_preview.pixmap().toImage().pixelColor(0, 0) == QColor("blue")
        assert "2/2" in window.status_label.text()
        assert window.generate_button.isEnabled()
        assert window.pipeline is None
        window.clear_outfit_button.click()
        app.processEvents()
        assert window.outfit_preview.pixmap().isNull()
        assert not window.style_preview.pixmap().isNull()
        assert "1/2" in window.status_label.text()
        assert not window.generate_button.isEnabled()
        assert not window.save_candidate_button.isEnabled()
    finally:
        window.close()


def test_image_preview_resize_uses_source_and_clear_stays_empty():
    app = QApplication.instance() or QApplication([])
    preview = ImagePreview()
    original = QPixmap(400, 800)
    original.fill(QColor("blue"))
    preview.resize(200, 200)
    preview.show()
    preview.setPixmap(original)
    app.processEvents()
    assert preview.pixmap().size().height() == 200
    preview.resize(500, 600)
    app.processEvents()
    assert preview.pixmap().size().height() == 600
    assert preview.pixmap().size().width() == 300
    preview.clear()
    preview.setText("empty")
    preview.resize(400, 500)
    app.processEvents()
    assert preview.pixmap().isNull()
    assert preview.text() == "empty"
    preview.close()


def test_studio_generation_and_optional_actions_keep_existing_routes(monkeypatch):
    calls = []

    def recorder(name):
        def action(self):
            calls.append(name)

        return action

    for method in ("start_generation", "open_qwen_pose_editor"):
        monkeypatch.setattr(GenAILabWindow, method, recorder(method))

    app, window = create_window()
    try:
        window.style_path = "character.png"
        window.selected_outfit_path = Path("outfit.png")
        window.update_input_ready_status()
        window.generate_button.click()
        assert window.qwen_pose_button.isHidden()
        assert not window.qwen_pose_button.isVisible()

        # 화면 진입 버튼이 없어도 보존된 호출 경로를 시험할 수 있다.
        window.qwen_pose_button.click()
        assert calls == ["start_generation", "open_qwen_pose_editor"]
        assert not hasattr(window, "external_candidate_button")              # D-102: 쓰지 않던 외부 결과 불러오기 제거
        assert not window.save_candidate_button.isEnabled()
        assert not window.pose_button.isEnabled()
    finally:
        window.close()


def test_generation_checkbox_labels_stay_readable_under_dark_system_palette():
    # 2026-10-09 화면에서 Windows 어두운 테마의 선택란 글자가 흰색을 이어받아 흰 카드 위에서 사라졌다.
    from PySide6.QtGui import QPalette, QColor
    app = QApplication.instance() or QApplication([])
    previous = app.palette()
    dark = QPalette(previous)
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        dark.setColor(role, QColor("white"))

    app.setPalette(dark)
    try:
        _, window = create_window()

        # D-105: 생성 설정은 자동이라 화면의 선택란은 없다. 남은 안내 문구가 어두운 테마에서도 읽히는지 본다.
        assert window.studio_proportion_checkbox.isHidden() and window.studio_shoulder_checkbox.isHidden()
        image = window.studio_mode_note.grab().toImage()
        dark_pixels = sum(1 for x in range(image.width()) for y in range(image.height())
                          if QColor(image.pixel(x, y)).lightness() < 140)
        assert dark_pixels > 20  # 글자를 흰색이 아닌 어두운 색으로 그리는지 확인한다.
        window.close()
    finally:
        app.setPalette(previous)
