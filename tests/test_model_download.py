"""대용량 모델 없이 전송·검증·화면 계약을 확인한다."""
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from genai_lab.app import model_download as download
from genai_lab.app import model_setup
from genai_lab.app.model_download_manifest import DownloadError, catalogue, inline_row, safe_relative, https_url


def row(data=b"test model", path="flux/model.bin"):
    return dict(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                component="test", url="https://example.test/fixed/model.bin")


class Response(io.BytesIO):
    def __init__(self, data, status=200, content_range=""):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": content_range}


def test_catalogue_includes_exact_default_style_and_pinned_original_detectors():
    from genai_lab.infra.model_home import LAYOUT
    c = catalogue()
    style = next(r for r in c["files"] if r["component"] == "style_lora")
    spec = json.loads((model_setup.ROOT / "configs/flux_nf4_model_files.json").read_text(encoding="utf-8"))
    assert style["path"] == LAYOUT["flux_style_lora"]
    assert (style["sha256"], style["size"]) == (spec["style_lora"]["sha256"], spec["style_lora"]["size"])
    published = "https://huggingface.co/mahwa1/genai-lab-models/resolve/002a6770dc8e6cb2fb6023c95375680fc641106f/"
    assert c["unpublished"] == [] and style["url"] == published + LAYOUT["flux_style_lora"]     # 사용자 게시 저장소(11/13 연결)
    assert all(r["url"].startswith(published) for r in c["files"] if r["component"] in ("flux_nf4", "style_lora"))
    for r in c["files"]:
        if r["component"] in ("head_detection", "hand_detection") and r.get("url"):
            assert "/resolve/" in r["url"] and "deepghs/" in r["url"]
            assert "/main/" not in r["url"]


@pytest.mark.parametrize("path", ["../x", "C:/x", "/x", "a//b", "a/./b", "NUL.txt", "a./b", "a\\b", "a:b", "a?b"])
def test_unsafe_destination_rejected(path):
    with pytest.raises(DownloadError):
        safe_relative(path)


@pytest.mark.parametrize("url", ["http://example.test/a", "https://user:pass" + "@" + "example.test/a", "https://example.test/a?token=x"])
def test_source_needs_fixed_public_https(url):
    with pytest.raises(DownloadError):
        https_url(url)


def test_unpublished_stops_before_any_transfer_or_directory_creation(tmp_path):
    home = tmp_path / "new"
    missing = dict(row(), url=None, component="style_lora")
    with pytest.raises(DownloadError, match="등록"):
        download.install_files(home, [row(path="a"), missing],
                               opener=lambda *a: pytest.fail("내려받으면 안 됨"))

    assert not home.exists()


def test_existing_matching_files_need_no_url_and_wrong_file_preserved(tmp_path):
    item = row()
    dest = tmp_path / item["path"]
    dest.parent.mkdir()
    dest.write_bytes(b"test model")
    assert download.install_files(tmp_path, [dict(item, url=None)]) == dict(downloaded=0, reused=1)
    dest.write_bytes(b"old data")
    with pytest.raises(DownloadError, match="보존"):
        download.install_files(tmp_path, [item])

    assert dest.read_bytes() == b"old data"


def test_resume_valid_range_and_verify_before_install(tmp_path):
    data = b"first-second"
    item = row(data)
    state = tmp_path / ".download-state"
    state.mkdir()
    part = state / (item["sha256"] + ".part")
    part.write_bytes(data[:6])
    calls = []

    def opener(url, offset):
        calls.append(offset)
        assert not (tmp_path / item["path"]).exists()
        return Response(data[offset:], 206, f"bytes {offset}-{len(data)-1}/{len(data)}")

    result = download.install_files(tmp_path, [item], opener=opener)
    assert calls == [6] and result["downloaded"] == 1
    assert (tmp_path / item["path"]).read_bytes() == data and not part.exists()


def test_interrupted_stream_keeps_partial_then_next_action_resumes(tmp_path):
    item = row(b"abcdefgh")

    class Interrupted(Response):
        def read(self, n):
            if self.tell():
                raise OSError("disconnected")

            return super().read(4)

    with pytest.raises(OSError):
        download.install_files(tmp_path, [item], opener=lambda *a: Interrupted(b"abcdefgh"))

    assert not (tmp_path / item["path"]).exists()
    offsets = []

    def opener(url, offset):
        offsets.append(offset)
        return Response(b"efgh", 206, "bytes 4-7/8")

    download.install_files(tmp_path, [item], opener=opener)
    assert offsets == [4] and (tmp_path / item["path"]).read_bytes() == b"abcdefgh"


def test_server_ignoring_range_restarts_partial(tmp_path):
    item = row(b"abcdef")
    state = tmp_path / ".download-state"
    state.mkdir()
    (state / (item["sha256"] + ".part")).write_bytes(b"abc")
    download.install_files(tmp_path, [item], opener=lambda *a: Response(b"abcdef"))
    assert (tmp_path / item["path"]).read_bytes() == b"abcdef"


def test_wrong_range_does_not_append_or_install(tmp_path):
    item = row(b"abcdef")
    state = tmp_path / ".download-state"
    state.mkdir()
    part = state / (item["sha256"] + ".part")
    part.write_bytes(b"abc")
    with pytest.raises(DownloadError, match="범위"):
        download.install_files(tmp_path, [item], opener=lambda *a: Response(b"def", 206, "bytes 2-5/6"))

    assert part.read_bytes() == b"abc" and not (tmp_path / item["path"]).exists()


def test_sha_mismatch_never_installs_corrupt_model(tmp_path):
    item = row(b"good")
    with pytest.raises(DownloadError, match="SHA"):
        download.install_files(tmp_path, [item], opener=lambda *a: Response(b"evil"))

    assert not (tmp_path / item["path"]).exists()
    assert not list((tmp_path / ".download-state").glob("*.part"))


def test_insufficient_space_is_detected_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr(download.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(DownloadError, match="공간"):
        download.install_files(tmp_path, [row()], opener=lambda *a: pytest.fail("내려받으면 안 됨"))


def test_redirect_to_plain_http_rejected():
    from urllib.request import Request
    with pytest.raises(DownloadError, match="리디렉션"):
        download.SecureRedirect().redirect_request(
            Request("https://example.test/a"), None, 302, "", {}, "http://example.test/b"
        )


def test_concurrent_installer_is_refused_and_lock_reusable(tmp_path):
    with download.exclusive_download(tmp_path):
        with pytest.raises(DownloadError, match="다른"):
            with download.exclusive_download(tmp_path):
                pass

    with download.exclusive_download(tmp_path):
        pass


def test_nf4_marker_is_not_a_partial_file_and_matches_manifest(tmp_path):
    c = catalogue()
    marker = next(r for r in c["files"] if r["component"] == "flux_marker")
    download.install_files(tmp_path, [marker])
    data = json.loads((tmp_path / marker["path"]).read_text(encoding="utf-8"))
    expected = {r["path"].split("FLUX.2-klein-4B-nf4/", 1)[1] for r in c["files"] if r["component"] == "flux_nf4"}
    assert set(data["files"]) == expected


def test_worker_runs_shared_deep_check_after_download(tmp_path, monkeypatch):
    item = inline_row("tiny.bin", b"tiny", "tiny")
    monkeypatch.setattr(download, "catalogue", lambda: {"files": [item]})
    seen = []

    def check(home, run_id, **kwargs):
        assert (Path(home) / "tiny.bin").read_bytes() == b"tiny"
        seen.append(run_id)
        return dict(ok=True)

    monkeypatch.setattr(model_setup, "run_check", check)
    output = tmp_path / "result.json"
    assert download.main([str(tmp_path / "home"), str(output), "run"]) == 0
    assert seen == ["run"] and json.loads(output.read_text(encoding="utf-8"))["ok"]


def test_worker_failure_is_not_files_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "catalogue", lambda: {"files": [dict(row(), url=None)]})
    output = tmp_path / "result.json"
    download.main([str(tmp_path / "home"), str(output), "run"])
    result = json.loads(output.read_text(encoding="utf-8"))
    record = model_setup.save_result(result, path=tmp_path / "record.json")
    assert record["status"] == model_setup.FILES_CHECK_FAILED
    assert "등록" in record["message"] and not record["gpu_generation_verified"]


def test_ui_real_unpublished_download_shows_reason_and_keeps_studio_closed(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    # 실제 설정은 게시 저장소가 연결돼 있어 진짜로 받기 시작한다. 이 시험은 게시 주소가 자리 표시인 사본으로 '미등록' 안내를 본다.
    from genai_lab.app.model_download_manifest import SOURCES, SOURCES_ENV
    placeholder = json.loads(SOURCES.read_text(encoding="utf-8"))
    placeholder["publisher"].update(repo_id="<OWNER>/<MODEL_REPOSITORY>", revision="<FULL_COMMIT_SHA>")
    sources = tmp_path / "sources-unpublished.json"
    sources.write_text(json.dumps(placeholder, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv(SOURCES_ENV, str(sources))
    from PySide6.QtWidgets import QApplication
    from genai_lab.ui.model_setup_ui import ModelSetupWindow
    app = QApplication.instance() or QApplication([])
    w = ModelSetupWindow(record_file=tmp_path / "record.json")
    w.set_folder(tmp_path / "home")
    assert w.start_download() and not w.download_button.isEnabled()
    assert not w.start_download() and not w.start_check()
    deadline = time.monotonic() + 20
    while w.running() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)

    try:
        assert not w.running()
        assert "등록" in w.details.toPlainText()
        assert not w.open_button.isEnabled()
        assert not (tmp_path / "home").exists()
    finally:
        w.close()


def test_ui_failed_start_releases_busy_state(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from genai_lab.ui.model_setup_ui import ModelSetupWindow
    app = QApplication.instance() or QApplication([])
    w = ModelSetupWindow(download=lambda *a: [str(tmp_path / "missing.exe")], record_file=tmp_path / "record.json")
    w.set_folder(tmp_path / "home")
    w.start_download()
    deadline = time.monotonic() + 10
    while w.running() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)

    try:
        assert not w.running() and w.download_button.isEnabled()
        assert not (tmp_path / "record.json").exists()
    finally:
        w.close()


def test_real_http_transport_with_range_on_loopback(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.request import Request, urlopen
    data = b"download-test" * 128
    observed = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            observed.append(self.headers.get("Range"))
            offset = int(self.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
            self.send_response(206 if offset else 200)
            if offset:
                self.send_header("Content-Range", f"bytes {offset}-{len(data)-1}/{len(data)}")

            self.send_header("Content-Length", str(len(data) - offset))
            self.end_headers()
            self.wfile.write(data[offset:])

    server = ThreadingHTTPServer(("localhost", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    item = row(data)
    state = tmp_path / ".download-state"
    state.mkdir()
    (state / (item["sha256"] + ".part")).write_bytes(data[:40])

    def test_transport(url, offset):
        return urlopen(Request(f"http://localhost:{server.server_port}/model",
                               headers={"Range": f"bytes={offset}-"}), timeout=3)

    try:
        download.install_files(tmp_path, [item], opener=test_transport)
        assert observed == ["bytes=40-"]
        assert (tmp_path / item["path"]).read_bytes() == data
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_ui_download_can_complete_and_cancel_through_same_result_contract(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from genai_lab.ui.model_setup_ui import ModelSetupWindow
    app = QApplication.instance() or QApplication([])
    worker = tmp_path / "fake_worker.py"
    worker.write_text(
        "import json,sys,time\n"
        "home,out,run_id,delay,fingerprint=sys.argv[1:]\n"
        "print('progress 테스트 받기',flush=True)\n"
        "time.sleep(float(delay))\n"
        "result=dict(schema='model_setup/1',home=home,run_id=run_id,finished='done',"
        "ok=True,seconds=0.1,fingerprint=json.loads(fingerprint))\n"
        "open(out,'w',encoding='utf-8').write(json.dumps(result))\n", encoding="utf-8")
    for delay in (0, 30):
        record = tmp_path / f"record-{delay}.json"

        def command(home, out, run_id):
            return [sys.executable, str(worker), str(home), str(out), run_id, str(delay),
                    json.dumps(model_setup.manifest_fingerprint())]

        w = ModelSetupWindow(download=command, record_file=record)
        w.set_folder(tmp_path / "home")
        w.start_download()
        deadline = time.monotonic() + 15
        cancelled = False
        while w.running() and time.monotonic() < deadline:
            app.processEvents()
            if delay and "테스트 받기" in w.status.text() and not cancelled:
                assert w.cancel()
                cancelled = True

            time.sleep(.01)

        try:
            assert not w.running()
            if delay:
                assert cancelled and not record.exists() and not w.open_button.isEnabled()
            else:
                assert w.open_button.isEnabled()
                assert not json.loads(record.read_text(encoding="utf-8"))["gpu_generation_verified"]
        finally:
            w.close()


def converted_row(data=b"first\nsecond\n"):
    item = row(data.replace(b"\n", b"\r\n"), path="see-through/code.py")
    item.update(component="see_through_code", transform="lf_to_crlf",
                download=dict(size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    return item


def test_lf_download_verified_then_converted_and_reused(tmp_path):
    raw = b"first\nsecond\n"
    item = converted_row(raw)
    assert download.install_files(tmp_path, [item], opener=lambda *a: Response(raw))["downloaded"] == 1
    assert (tmp_path / item["path"]).read_bytes() == raw.replace(b"\n", b"\r\n")
    assert download.install_files(tmp_path, [item], opener=lambda *a: pytest.fail("네트워크 금지"))["reused"] == 1
    assert not list((tmp_path / ".download-state").glob("*.part"))
    assert not list((tmp_path / ".download-state").glob("*.ready"))


def test_lf_resume_uses_source_size_and_source_hash(tmp_path):
    raw = b"first\nsecond\n"
    item = converted_row(raw)
    state = tmp_path / ".download-state"
    state.mkdir()
    part = state / (item["download"]["sha256"] + ".part")
    part.write_bytes(raw[:6])
    offsets = []

    def opener(url, offset):
        offsets.append(offset)
        return Response(raw[offset:], 206, f"bytes {offset}-{len(raw)-1}/{len(raw)}")

    download.install_files(tmp_path, [item], opener=opener)
    assert offsets == [6]
    assert download.matches(tmp_path / item["path"], item)


def test_lf_raw_sha_failure_never_installs(tmp_path):
    raw = b"first\nsecond\n"
    item = converted_row(raw)
    with pytest.raises(DownloadError, match="SHA"):
        download.install_files(tmp_path, [item], opener=lambda *a: Response(raw.replace(b"first", b"wrong")))

    assert not (tmp_path / item["path"]).exists()


def test_lf_installed_sha_failure_preserves_verified_source(tmp_path):
    raw = b"first\nsecond\n"
    item = dict(converted_row(raw), sha256="0" * 64)
    with pytest.raises(DownloadError, match="설치 SHA"):
        download.install_files(tmp_path, [item], opener=lambda *a: Response(raw))

    assert not (tmp_path / item["path"]).exists()
    assert (tmp_path / ".download-state" / (item["download"]["sha256"] + ".part")).read_bytes() == raw


@pytest.mark.parametrize("raw", [b"a\r\nb\n", b"a\0b\n", b"\xff\n"])
def test_lf_rejects_crlf_binary_or_non_utf8_even_with_matching_hash(tmp_path, raw):
    with pytest.raises(DownloadError, match="텍스트"):
        download.install_files(tmp_path, [converted_row(raw)], opener=lambda *a: Response(raw))

    assert not (tmp_path / "see-through/code.py").exists()


@pytest.mark.parametrize("change", [
    {"transform": "auto"}, {"component": "flux_nf4"}, {"download": None},
    {"download": {"size": True, "sha256": "0" * 64}},
    {"download": {"size": 9 * 1024 * 1024, "sha256": "0" * 64}},
    {"download": {"size": 5, "sha256": "bad"}},
    {"download": {"size": 5, "sha256": "0" * 64, "extra": 1}},
    {"content": "first\r\nsecond\r\n"},
])
def test_lf_invalid_contract_blocks_before_network(tmp_path, change):
    with pytest.raises(DownloadError, match="계약"):
        download.install_files(
            tmp_path / "new", [dict(converted_row(), **change)], opener=lambda *a: pytest.fail("네트워크 금지")
        )

    assert not (tmp_path / "new").exists()


def test_lf_preserves_existing_mismatched_file(tmp_path):
    item = converted_row()
    destination = tmp_path / item["path"]
    destination.parent.mkdir()
    destination.write_bytes(b"user-edited")
    with pytest.raises(DownloadError, match="보존"):
        download.install_files(tmp_path, [item], opener=lambda *a: pytest.fail("네트워크 금지"))

    assert destination.read_bytes() == b"user-edited"


def test_empty_upstream_file_is_installed_with_sha_check(tmp_path):
    item = row(b"", path="code/__init__.py")
    result = download.install_files(tmp_path, [item], opener=lambda *a: pytest.fail("빈 파일은 전송이 필요 없음"))
    assert result["downloaded"] == 1 and download.matches(tmp_path / item["path"], item)


def test_empty_file_wrong_hash_is_not_installed(tmp_path):
    item = dict(row(b""), sha256="0" * 64)
    with pytest.raises(DownloadError, match="SHA"):
        download.install_files(tmp_path, [item], opener=lambda *a: pytest.fail("전송 없음"))

    assert not (tmp_path / item["path"]).exists()
