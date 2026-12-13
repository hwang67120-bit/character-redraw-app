import pytest


@pytest.fixture(autouse=True)
def isolate_removal_diagnostic_files(tmp_path, monkeypatch):
    """테스트 기록과 실제 사용자 실행 기록을 섞지 않는다."""
    monkeypatch.setattr("genai_lab.core.removal_diagnostics.DIAGNOSTIC_ROOT",
                        tmp_path / "removal_logs")
    monkeypatch.setenv("GENAI_CHARACTER_MEMORY", str(tmp_path / "character-memory"))   # 실제 사용자 캐릭터 기억과 섞지 않는다
    monkeypatch.delenv("GENAI_MODEL_HOME", raising=False)    # 모델 폴더 설정이 켜진 PC에서도 기존 경로 기준으로 시험한다
    monkeypatch.setenv("GENAI_STUDIO_DEVELOPER", "1")        # 기존 시험은 개발·평가 화면 기준. 사용자 화면 시험은 이 값을 지운다


def _dispose_test_qt_widgets():
    """시험이 만든 창을 Python 종료 전에 Qt의 정상 삭제 경로로 정리한다."""
    import sys

    widgets = sys.modules.get("PySide6.QtWidgets")
    if widgets is None or widgets.QApplication.instance() is None:
        return None

    from PySide6.QtCore import QCoreApplication, QEvent, QThread
    import shiboken6

    app = widgets.QApplication.instance()
    windows = list(app.topLevelWidgets())
    before = len(app.allWidgets())

    # 앱/창에 소속된 작업이 살아 있으면 객체를 강제로 삭제하지 않는다.
    owners = [app, *windows]
    running = [thread for owner in owners for thread in owner.findChildren(QThread)
               if shiboken6.isValid(thread) and thread.isRunning()]
    if running:
        raise RuntimeError(f"Qt 시험 정리 막힘: 실행 중인 자식 스레드 {len(running)}개")

    for window in windows:
        if shiboken6.isValid(window):
            window.deleteLater()

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    remaining = len(app.allWidgets())
    if remaining:
        raise RuntimeError(f"Qt 시험 정리 미완료: 위젯 {remaining}/{before}개 남음")

    return before, remaining


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """항목 실패를 유지하며, 종료 정리 실패도 정상 종료로 숨기지 않는다."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    try:
        counts = _dispose_test_qt_widgets()
    except Exception as exc:
        if reporter is not None:
            reporter.write_line(f"Qt 시험 정리 실패: {exc}", red=True)
        if int(session.exitstatus) == 0:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

        return

    if counts is not None and reporter is not None:
        reporter.write_line(f"Qt 시험 정리: 위젯 {counts[0]} -> {counts[1]}")
