"""최초 모델 준비 화면(D-173): 기존 로컬 모델 폴더 선택 → 공통 깊은 검사(별도 프로세스) → 결과 안내 → 재검사 → 작업실 열기.

화면은 검사 중에도 멈추지 않는다. 검사 중에는 폴더 선택·검사 버튼을 막고(중복 실행·폴더 바뀜 방지), 끝난 결과도
실행 번호와 폴더가 지금 것과 같을 때만 받는다. 취소·중단은 저장하지 않는다.
'모델 파일 검증 완료'와 'GPU 생성 검증'은 따로 보여 준다(후자는 이 화면에서 하지 않는다).
"""
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment
from shiboken6 import isValid
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout,
                               QWidget)

from genai_lab.app import model_setup
from genai_lab.infra.child_env import child_environment

GPU_NOT_VERIFIED = "GPU 생성 검증: 아직 안 됨 — 이 화면은 파일만 확인합니다. 첫 '이미지 생성'에서 실제로 확인됩니다."


def download_command(home, out, run_id):
    """모델 받기 작업을 실행할 명령을 만든다.

    입력: home — 모델 폴더, out — 결과 파일, run_id — 실행 번호.
    반환: list — 명령줄.
    """
    return [sys.executable, "-m", "genai_lab.app.model_download", str(home), str(out), run_id]


def default_command(home, out, run_id):
    """모델 파일 검사 작업을 실행할 명령을 만든다.

    입력: home — 모델 폴더, out — 결과 파일, run_id — 실행 번호.
    반환: list — 명령줄.
    """
    return [sys.executable, "-m", "genai_lab.app.model_setup", "check", str(home), str(out), run_id]


class ModelSetupWindow(QWidget):
    def __init__(
        self, on_ready=None, *, command=default_command, download=download_command, record_file=None, reason=""
    ):
        """'모델 준비' 창(폴더 고르기·모델 받기·검사·취소·작업실 열기)을 만든다.

        입력: on_ready — 준비가 끝나 작업실을 열 때 부를 함수, command — 검사 명령을 만드는 함수, download — 받기 명령을 만드는 함수, record_file — 검증 기록 파일, reason — 이 창이 뜬 까닭(안내 글).
        반환: 없음.
        """
        super().__init__()
        self.setWindowTitle("모델 준비")
        self.resize(760, 560)
        self.on_ready, self.command, self.record_file = on_ready, command, record_file
        self.download_command = download
        self.operation = "검사"
        self.output_buffer = ""
        self.folder = None
        self.process = self.run_id = self.run_home = self.result_file = None
        self.cancelled_runs = set()
        self.last_record = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("모델 준비 — 필요한 모델과 기본 그림체를 함께 받거나, 기존 폴더를 검사합니다."))
        notice = QLabel("학습한 기본 그림체 포함 · 모델 약 7.2GB. 원본 모델의 이용 조건을 확인한 뒤 받기를 시작하세요.\n"
                        "다운로드 주소가 아직 등록되지 않은 파일은 받기 전에 안내합니다. 준비 후 생성은 오프라인입니다.")
        notice.setWordWrap(True)
        layout.addWidget(notice)
        row = QHBoxLayout()
        self.folder_field = QLineEdit()
        self.folder_field.setReadOnly(True)
        self.folder_field.setPlaceholderText("모델 폴더를 고르세요")
        self.choose_button = QPushButton("폴더 선택")
        self.choose_button.clicked.connect(self.choose_folder)
        row.addWidget(self.folder_field)
        row.addWidget(self.choose_button)
        layout.addLayout(row)
        buttons = QHBoxLayout()
        self.check_button = QPushButton("검사")
        self.check_button.clicked.connect(self.start_check)
        self.download_button = QPushButton("모델과 기본 그림체 받기")
        self.download_button.clicked.connect(self.start_download)
        self.cancel_button = QPushButton("취소")
        self.cancel_button.clicked.connect(self.cancel)
        self.open_button = QPushButton("작업실 열기")
        self.open_button.clicked.connect(self.open_studio)
        for button in (self.download_button, self.check_button, self.cancel_button, self.open_button):
            buttons.addWidget(button)

        layout.addLayout(buttons)
        self.status = QLabel("상태: 폴더를 고르세요.")
        self.files_status = QLabel("모델 파일 검증: 아직 안 됨")
        self.gpu_status = QLabel(GPU_NOT_VERIFIED)
        for label in (self.status, self.files_status, self.gpu_status):
            label.setWordWrap(True)
            layout.addWidget(label)

        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details)
        saved = model_setup.load_record(record_file)
        if saved and Path(saved["model_home"]).is_dir():
            self.set_folder(saved["model_home"])
        if reason:                         # 시작 판단의 이유(처음·옮긴 폴더·목록 바뀜·지난 실패)를 먼저 보인다
            self.status.setText("상태: " + reason)

        self.refresh()

    # 상태
    def running(self):
        """받기나 검사가 돌고 있는지.

        입력: 없음.
        반환: bool.
        """
        return self.process is not None

    def verified_for_current(self):
        """지금 고른 폴더가 지금 목록 기준으로 검증된 기록이 있는지.

        입력: 없음.
        반환: bool — 기록의 상태·폴더·목록 지문이 모두 맞으면 True.
        """
        record = self.last_record or model_setup.load_record(self.record_file)
        return bool(record and self.folder and record.get("status") == model_setup.FILES_VERIFIED
                    and Path(record["model_home"]).resolve() == self.folder.resolve()
                    and record.get("fingerprint") == model_setup.manifest_fingerprint())

    def refresh(self):
        """돌고 있는지와 검증 여부에 따라 버튼들을 켜고 끈다.

        입력: 없음.
        반환: 없음.
        """
        busy = self.running()
        self.choose_button.setEnabled(not busy)
        self.download_button.setEnabled(not busy)
        self.check_button.setEnabled(not busy and self.folder is not None)
        self.check_button.setText("재검사" if self.verified_for_current() else "검사")
        self.cancel_button.setEnabled(busy)
        verified = self.verified_for_current() and not busy
        self.open_button.setEnabled(verified)
        self.files_status.setText("모델 파일 검증: 완료(있음·크기·SHA)" if verified else "모델 파일 검증: 아직 안 됨")

    # 폴더
    def choose_folder(self):
        """모델 폴더를 고르는 창을 띄운다(작업 중에는 띄우지 않는다).

        입력: 없음.
        반환: 없음.
        """
        if self.running():
            return

        path = QFileDialog.getExistingDirectory(self, "모델 폴더 선택", str(self.folder or ""))
        if path:
            self.set_folder(path)

    def set_folder(self, path):
        """모델 폴더를 정하고, 그 폴더의 지난 검증 기록이 있으면 보여 준다.

        입력: path — 폴더 경로.
        반환: bool — 정했으면 True, 작업 중이라 바꾸지 않았으면 False.
        """
        if self.running():                 # 검사 중에는 폴더를 바꾸지 않는다(결과 혼동 방지)
            return False

        self.folder = Path(path)
        self.folder_field.setText(str(self.folder))
        self.last_record = None
        record = model_setup.load_record(self.record_file)
        if record and Path(record["model_home"]).resolve() == self.folder.resolve():
            self.last_record = record
            self.show_record(record)
        else:
            self.status.setText("상태: 검사 전입니다.")
            self.details.setPlainText("")

        self.refresh()
        return True

    # 받기와 검사는 같은 실행 번호·취소·결과 검증 경로를 쓴다.
    def start_download(self):
        """모델 받기를 시작한다. 폴더를 고르지 않았으면 사용자 폴더 아래 기본 자리를 쓴다.

        입력: 없음.
        반환: bool — 시작했으면 True.
        """
        if self.running():
            return False
        if self.folder is None:
            base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
            self.set_folder(base / "GenAILab" / "models")

        return self.start_preparation(self.download_command, "모델 받기")

    def start_check(self):
        """모델 파일 검사를 시작한다.

        입력: 없음.
        반환: bool — 시작했으면 True.
        """
        return self.start_preparation(self.command, "검사")

    def start_preparation(self, command_builder, operation):
        """받기 또는 검사를 따로 도는 작업으로 시작한다.

        입력: command_builder — 명령을 만드는 함수, operation — 화면에 보일 작업 이름.
        반환: bool — 시작했으면 True. 이미 돌고 있거나 폴더가 없으면 False.
        """
        if self.running() or self.folder is None:   # 중복 실행 방지
            return False

        self.operation = operation
        self.output_buffer = ""
        self.run_id, self.run_home = uuid.uuid4().hex, self.folder.resolve()
        self.result_file = Path(tempfile.gettempdir()) / f"genai-model-setup-{self.run_id}.json"
        process = QProcess(self)
        environment = QProcessEnvironment()
        for key, value in child_environment(PYTHONIOENCODING="utf-8").items():   # 진행 문장(한국어)을 UTF-8로 받는다
            environment.insert(key, value)

        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(str(model_setup.ROOT))
        command = command_builder(self.run_home, self.result_file, self.run_id)
        run_id = self.run_id
        process.readyReadStandardOutput.connect(lambda p=process: self.on_output(p))
        process.finished.connect(lambda code, status, run_id=run_id: self.on_finished(run_id, code))
        process.errorOccurred.connect(lambda error, run_id=run_id: self.on_start_error(run_id, error))
        self.process = process
        self.status.setText(f"상태: {operation} 중 — 완료 후 파일 검사까지 진행합니다.")
        self.details.setPlainText("")
        self.refresh()
        process.start(command[0], command[1:])
        return True

    def on_start_error(self, run_id, error):
        """작업이 시작조차 못 했을 때 끝난 것으로 처리한다.

        입력: run_id — 실행 번호, error — Qt 프로세스 오류.
        반환: 없음.
        """
        if error == QProcess.ProcessError.FailedToStart:
            self.on_finished(run_id, -1)

    def on_output(self, process):
        """작업이 내보낸 줄을 읽어 진행 상황을 화면에 보인다("progress "로 시작하는 줄).

        입력: process — 작업 프로세스.
        반환: 없음.
        """
        if not isValid(self.status):
            return

        text = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.output_buffer += text
        lines = self.output_buffer.split("\n")
        self.output_buffer = lines.pop()
        for line in lines:
            if line.startswith("progress "):
                self.status.setText(f"상태: {self.operation} 중 · " + line[len("progress "):])

    def cancel(self):
        """돌고 있는 작업을 끝낸다.

        입력: 없음.
        반환: bool — 끝냈으면 True, 돌고 있지 않았으면 False.
        """
        if not self.running():
            return False

        self.cancelled_runs.add(self.run_id)
        self.process.kill()
        return True

    def on_finished(self, run_id, exit_code):
        """작업이 끝났을 때 결과 파일을 읽어 검증 기록으로 저장하고 화면에 보인다.

        입력: run_id — 실행 번호, exit_code — 종료 코드.
        반환: 없음. 취소했거나 중간에 끝났으면 저장하지 않는다. 이전 실행의 늦은 신호는 무시한다.
        """
        if run_id != self.run_id or not isValid(self.status):   # 이전 실행·이미 닫힌 창의 늦은 신호는 무시
            return

        result_file, run_home = self.result_file, self.run_home
        self.process = None
        if run_id in self.cancelled_runs:
            self.status.setText("상태: 작업을 취소했습니다. 검증 완료로 저장하지 않았습니다. 받던 파일은 다음에 이어받습니다.")
        elif exit_code != 0 or not result_file.is_file():
            self.status.setText(f"상태: 검사가 중간에 끝났습니다(종료 코드 {exit_code}). 저장하지 않았습니다.")
        else:
            try:
                result = json.loads(result_file.read_text(encoding="utf-8"))
                if (
                    result.get("schema") != model_setup.SCHEMA
                    or not all(k in result for k in ("home", "finished", "ok", "seconds", "fingerprint"))
                ):
                    raise ValueError("불완전한 준비 결과")
            except (OSError, ValueError, AttributeError):
                self.status.setText("상태: 결과 기록이 불완전합니다. 완료로 저장하지 않았습니다.")
                self.refresh()
                return

            if result.get("run_id") != run_id or Path(result["home"]).resolve() != run_home or self.folder is None \
                    or self.folder.resolve() != run_home:
                self.status.setText("상태: 다른 실행·다른 폴더의 결과라 버렸습니다. 다시 검사하세요.")
            else:
                self.last_record = model_setup.save_result(result, path=self.record_file)
                self.show_record(self.last_record)

        if result_file is not None and result_file.exists():
            result_file.unlink()

        self.refresh()

    def show_record(self, record):
        """검증 기록의 내용을 상태 글과 자세한 안내로 보인다.

        입력: record — 검증 기록(dict).
        반환: 없음.
        """
        if record["status"] == model_setup.FILES_VERIFIED:
            self.status.setText(f"상태: 모델 파일 검증 완료({record['checked_at']}, {record['seconds']}초). '작업실 열기'를 누르세요.")
            self.details.setPlainText("이 폴더의 모델 파일이 목록과 같습니다(있음·크기·SHA).\n" + GPU_NOT_VERIFIED)
        else:
            self.status.setText("상태: 모델 파일에 문제가 있어 시작할 수 없습니다. 아래 안내를 확인한 뒤 '재검사'를 누르세요.")
            self.details.setPlainText(record.get("message", ""))

    def closeEvent(self, event):            # noqa: N802 — 창을 닫으면 돌던 검사도 끝낸다(저장하지 않음)
        """창을 닫을 때 돌던 작업도 끝낸다(저장하지 않음).

        입력: event — Qt 닫기 이벤트.
        반환: 없음.
        """
        self.cancel()
        if self.process is not None:
            self.process.waitForFinished(5000)

        super().closeEvent(event)

    def open_studio(self):
        """검증된 폴더로 작업실을 연다.

        입력: 없음.
        반환: bool — 열었으면 True. 검증되지 않았거나 작업 중이면 False.
        """
        if not self.verified_for_current() or self.running():
            return False

        import os
        os.environ[model_setup.ENV] = str(self.folder)
        if self.on_ready is not None:
            self.on_ready(self.folder)

        return True
