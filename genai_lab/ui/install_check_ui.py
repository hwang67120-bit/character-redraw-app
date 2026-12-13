"""설치 확인 창(docs/INSTALLER_DESIGN.md 6절). 시작 메뉴 'GenAI Lab 설치 확인'(GenAILab.cmd --install-check)으로 연다.

사용자 화면(이미지 생성)과 따로 연다. 확인은 별도 프로세스(python -m genai_lab.app.install_check run)에서 돌아 창이 멈추지 않고,
취소하면 그 프로세스와 생성 작업 프로세스를 함께 끝낸다. 결과는 같음 / 허용 범위 / 다름과 숫자로 보여 주고 결과 폴더에 남긴다.
"""
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
from shiboken6 import isValid

from genai_lab.infra.child_env import child_environment
from genai_lab.app.install_check import APP_ROOT, LABELS, SIMILAR_CHANGED, SIMILAR_MEAN_ABS

INTRO = ("이 PC에서 앱이 개발 PC와 같은 그림을 그리는지 확인합니다. 정해 둔 캐릭터 그림 한 장과 장면으로 후보 3장을 그려\n"
         "기준 결과와 비교합니다. 일반 생성과 같은 시간(약 3~8분)이 걸리고, 그동안 그래픽카드를 씁니다.")
MEANING = {
    "identical": "개발 PC와 바이트까지 같은 그림입니다.",
    "similar": "그래픽카드·드라이버 차이로 아주 조금 다르지만 같은 그림으로 봅니다"
               f"(평균 차이 {SIMILAR_MEAN_ABS:g} 이하, 바뀐 화소 {SIMILAR_CHANGED:.0%} 이하).",
    "different": "기준과 눈에 띄게 다릅니다. 결과 폴더의 sheet.jpg(왼쪽 기준, 오른쪽 이번 결과)를 확인해 주세요.",
}


def default_out_root():
    """설치 확인 결과를 둘 기본 폴더.

    입력: 없음.
    반환: Path — 사용자 폴더 아래 GenAILab/install-check.
    """
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "GenAILab" / "install-check"


def default_command(out):
    """설치 확인 작업을 실행할 명령을 만든다.

    입력: out — 결과 폴더.
    반환: list — 명령줄.
    """
    return [sys.executable, "-X", "utf8", "-m", "genai_lab.app.install_check", "run", str(out)]


def summary_text(report):
    """보고서 → 화면 글(판정·후보별 숫자·PC 정보). 생성 실패·기준 없음도 그대로 알린다."""
    state = report.get("state")
    if state == "no_reference":
        return "기준 결과가 없어 비교하지 못했습니다.\n" + report.get("message", "")
    if state == "generation_failed":
        return "그림을 그리지 못해 비교하지 못했습니다.\n" + str(report.get("message", ""))

    lines = [f"결과: {LABELS[report['overall']]} — {MEANING[report['overall']]}", ""]
    for row in report.get("candidates", []):
        detail = ""
        if row.get("difference"):
            detail = f" (평균 차이 {row['difference']['mean_abs']}, 바뀐 화소 {row['difference']['changed_fraction']:.2%})"

        lines.append(
            f"· 후보 seed {row['seed']}: {LABELS[row['verdict']]}{detail}{' · ' + row['note'] if row.get('note') else ''}"
        )

    system = report.get("system", {})
    lines += ["", f"이 PC: {system.get('gpu') or '그래픽카드 정보 없음'} · 걸린 시간 {report.get('seconds')}초"]
    recorded = (report.get("reference_recorded_on") or {}).get("gpu")
    if recorded:
        lines.append(f"기준을 기록한 PC: {recorded}")

    return "\n".join(lines)


class InstallCheckWindow(QWidget):
    def __init__(self, *, command=default_command, out_root=None):
        """'설치 확인' 창(시작·취소·결과 폴더 열기)을 만든다.

        입력: command — 명령을 만드는 함수, out_root — 결과를 둘 폴더(없으면 기본 폴더).
        반환: 없음.
        """
        super().__init__()
        self.command, self.out_root = command, Path(out_root) if out_root else default_out_root()
        self.process, self.out, self.run_dir, self.run_id, self.cancelled = None, None, None, None, set()
        self.output_buffer = ""
        self.setWindowTitle("GenAI Lab 설치 확인")
        self.resize(720, 460)
        layout = QVBoxLayout(self)
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        buttons = QHBoxLayout()
        self.start_button = QPushButton("확인 시작")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("취소")
        self.cancel_button.clicked.connect(self.cancel)
        self.open_button = QPushButton("결과 폴더 열기")
        self.open_button.clicked.connect(self.open_folder)
        for button in (self.start_button, self.cancel_button, self.open_button):
            buttons.addWidget(button)

        layout.addLayout(buttons)
        self.status = QLabel("상태: '확인 시작'을 누르세요.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        layout.addWidget(self.result, 1)
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.poll_progress)
        self.refresh()

    def running(self):
        """설치 확인이 돌고 있는지.

        입력: 없음.
        반환: bool.
        """
        return self.process is not None

    def refresh(self):
        """돌고 있는지에 따라 버튼들을 켜고 끈다.

        입력: 없음.
        반환: 없음.
        """
        self.start_button.setEnabled(not self.running())
        self.cancel_button.setEnabled(self.running())
        self.open_button.setEnabled(self.out is not None and self.out.is_dir())

    def start(self):
        """설치 확인을 따로 도는 작업으로 시작한다. 결과 폴더 이름은 시작 시각이다.

        입력: 없음.
        반환: bool — 시작했으면 True, 이미 돌고 있으면 False.
        """
        if self.running():
            return False

        self.out = self.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir, self.run_id, self.output_buffer = None, uuid.uuid4().hex, ""
        process = QProcess(self)
        environment = QProcessEnvironment()
        for key, value in child_environment(PYTHONIOENCODING="utf-8").items():
            environment.insert(key, value)

        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(str(APP_ROOT))
        run_id = self.run_id
        process.readyReadStandardOutput.connect(lambda p=process: self.on_output(p))
        process.finished.connect(lambda code, status, run_id=run_id: self.on_finished(run_id, code))
        process.errorOccurred.connect(lambda error, run_id=run_id: self.on_finished(run_id, -1)
                                      if error == QProcess.ProcessError.FailedToStart else None)
        self.process = process
        self.status.setText("상태: 준비 중(그림 분석) — 몇 분 걸립니다.")
        self.result.setText("")
        command = self.command(self.out)
        process.start(command[0], command[1:])
        self.timer.start()
        self.refresh()
        return True

    def on_output(self, process):
        """작업이 내보낸 줄에서 실행 폴더("RUN_DIR "로 시작하는 줄)를 읽는다.

        입력: process — 작업 프로세스.
        반환: 없음.
        """
        if not isValid(self.status):
            return

        self.output_buffer += bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        lines = self.output_buffer.split("\n")
        self.output_buffer = lines.pop()
        for line in lines:
            if line.startswith("RUN_DIR "):
                self.run_dir = Path(line[len("RUN_DIR "):].strip())

    def poll_progress(self):
        """생성 작업 프로세스가 쓰는 progress.json → 몇 번째 후보를 그리는지."""
        if self.run_dir is None:
            return

        try:
            progress = json.loads((self.run_dir / "progress.json").read_text(encoding="utf-8"))
            self.status.setText(f"상태: 후보 {progress['candidate']}/{progress['candidates']} 그리는 중")
        except (OSError, ValueError, KeyError):
            pass

    def cancel(self):
        """돌고 있는 설치 확인을 끝낸다. Windows에서는 생성 작업 프로세스까지 함께 끝낸다.

        입력: 없음.
        반환: bool — 끝냈으면 True, 돌고 있지 않았으면 False.
        """
        if not self.running():
            return False

        self.cancelled.add(self.run_id)
        pid = self.process.processId()
        if os.name == "nt" and pid:             # 생성 작업 프로세스(GPU)까지 함께 끝낸다
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        else:
            self.process.kill()

        return True

    def on_finished(self, run_id, exit_code):
        """설치 확인이 끝났을 때 보고 파일(report.json)을 읽어 결과를 화면에 보인다.

        입력: run_id — 실행 번호, exit_code — 종료 코드.
        반환: 없음. 이전 실행의 늦은 신호는 무시한다.
        """
        if run_id != self.run_id or not isValid(self.status):
            return

        self.process = None
        self.timer.stop()
        report_file = self.out / "report.json"
        if run_id in self.cancelled:
            self.status.setText("상태: 취소했습니다.")
        elif not report_file.is_file():
            self.status.setText(f"상태: 확인이 중간에 끝났습니다(종료 코드 {exit_code}).")
        else:
            report = json.loads(report_file.read_text(encoding="utf-8"))
            self.status.setText(f"상태: 끝났습니다. 결과 폴더: {self.out}")
            self.result.setText(summary_text(report))

        self.refresh()

    def open_folder(self):
        """결과 폴더를 탐색기로 연다.

        입력: 없음.
        반환: 없음.
        """
        if self.out is not None and self.out.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out)))

    def closeEvent(self, event):            # noqa: N802 — 창을 닫으면 돌던 확인도 끝낸다
        """창을 닫을 때 돌던 설치 확인도 끝낸다.

        입력: event — Qt 닫기 이벤트.
        반환: 없음.
        """
        self.cancel()
        if self.process is not None:
            self.process.waitForFinished(5000)

        super().closeEvent(event)
