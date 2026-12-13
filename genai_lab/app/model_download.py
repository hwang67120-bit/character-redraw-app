"""명시적으로 시작한 공개 모델 받기. 생성 프로세스의 오프라인 정책은 바꾸지 않는다."""
import hashlib
import json
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, HTTPRedirectHandler, build_opener

from genai_lab.app.model_download_manifest import DownloadError, catalogue, https_url, safe_relative, validate_rows

CHUNK = 1024 * 1024


def target_path(home, relative):
    """목록의 상대 경로를 모델 폴더 안의 실제 경로로 바꾼다.

    입력: home — 모델 폴더(Path), relative — 목록에 적힌 상대 경로.
    반환: Path. 폴더 밖으로 나가는 경로면 DownloadError.
    """
    path = home.joinpath(*safe_relative(relative).parts)
    if not path.resolve().is_relative_to(home.resolve()):
        raise DownloadError("설치 폴더 밖으로 연결되는 경로입니다: " + relative)

    return path


def matches(path, row):
    """파일이 목록의 크기·SHA와 같은지 본다.

    입력: path — 파일(Path), row — 목록의 한 줄(size, sha256).
    반환: bool.
    """
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)

    return digest.hexdigest() == row["sha256"]


def prepare_download(home, rows, progress):
    """주소·기존 파일·공간을 먼저 검사한다. 미게시 파일이 있으면 네트워크 사용 전 중단."""
    validate_rows(rows)
    missing = []
    for index, row in enumerate(rows, 1):
        path = target_path(home, row["path"])
        progress(f"기존 파일 확인 {index}/{len(rows)}")
        if matches(path, row):
            continue
        if path.exists():
            raise DownloadError("기존 파일이 목록과 다릅니다. 원본은 보존했습니다. 새 폴더를 선택하세요: " + row["path"])

        missing.append(row)

    unpublished = [r for r in missing if not r.get("url") and "content" not in r]
    if unpublished:
        names = {"style_lora": "기본 그림체", "flux_nf4": "4비트 생성 모델",
                 "dwpose": "자세 검출 모델", "see_through_code": "머리 분할 도구"}
        components = ", ".join(sorted({names.get(r.get("component"), "모델") for r in unpublished}))
        raise DownloadError("받는 곳이 아직 정해지지 않았다: 주소 미등록 또는 원본 대조 불일치 (" + components +
                            "). 아무 파일도 받지 않았습니다. 기존 모델 폴더는 ‘검사’로 사용할 수 있습니다.")

    ancestor = home
    while not ancestor.exists():
        ancestor = ancestor.parent

    required = sum(r["size"] + r.get("download", {}).get("size", 0) for r in missing) + 256 * CHUNK
    if shutil.disk_usage(ancestor).free < required:
        raise DownloadError(f"저장 공간이 부족합니다. 여유 공간 {required / (1024**3):.1f}GiB 이상이 필요합니다.")

    return missing


@contextmanager
def exclusive_download(home):
    """종료·강제 취소 시 운영체제가 잠금을 해제한다. 잠금 파일은 재사용한다."""
    state = target_path(home, ".download-state")
    state.mkdir(parents=True, exist_ok=True)
    lock = target_path(home, ".download-state/install.lock")
    with lock.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()

        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise DownloadError("이 폴더에 다른 모델 받기가 진행 중입니다.") from error

        try:
            yield state
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """다른 주소로 넘겨질 때 HTTPS이고 주소에 계정 정보가 없는 경우만 따라간다.

        입력: urllib이 넘기는 값들(newurl — 넘겨질 주소).
        반환: 새 요청. 안전하지 않으면 DownloadError.
        """
        # 저장소의 서명된 CDN 주소는 query가 필요하지만 HTTPS/자격 정보 제한은 유지한다.
        from urllib.parse import urlsplit
        parts = urlsplit(newurl)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise DownloadError("안전하지 않은 다운로드 리디렉션입니다.")

        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_public(url, offset):
    """공개 다운로드 주소를 연다(로그인 정보 없이).

    입력: url — 고정 HTTPS 주소, offset — 이어받기를 시작할 바이트 위치(0이면 처음부터).
    반환: 응답 객체.
    """
    https_url(url)
    headers = {"Accept-Encoding": "identity", "User-Agent": "GenAILab-model-setup/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"

    return build_opener(SecureRedirect()).open(Request(url, headers=headers), timeout=30)


def receive_file(row, partial, progress, opener):
    """부분 파일 뒤부터 받되 Range 응답이 정확할 때만 이어 쓴다."""
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > row["size"]:
        raise DownloadError("부분 파일 크기가 예상보다 큽니다.")

    if offset == row["size"]:
        if not partial.exists():
            partial.touch(exist_ok=False)  # 정상적인 빈 파일도 뒤의 SHA 검증을 거친다.

        return

    with opener(row["url"], offset) as response:
        status = response.status
        if status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset or int(match[3]) != row["size"] or int(match[2]) != row["size"] - 1:
                raise DownloadError("서버의 이어받기 범위가 파일 목록과 다릅니다.")
        elif status == 200:
            offset = 0  # Range 미지원 서버: 부분 파일을 처음부터 다시 받는다.
        else:
            raise DownloadError(f"다운로드 응답 오류: {status}")

        with partial.open("ab" if offset else "wb") as stream:
            last_report = 0.0
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                if offset + len(block) > row["size"]:
                    raise DownloadError("서버 파일이 예상 크기보다 큽니다.")

                stream.write(block)
                offset += len(block)
                if time.monotonic() - last_report >= 0.5:
                    progress(f"{row['component']} · {offset / CHUNK:.1f}/{row['size'] / CHUNK:.1f}MiB")
                    last_report = time.monotonic()

            stream.flush()
            os.fsync(stream.fileno())

    if offset != row["size"]:
        raise DownloadError("다운로드가 중간에 끊겼습니다. 다시 누르면 이어받습니다.")



def prepare_install_bytes(row, partial):
    """검증된 원본만 줄바꿈 변환하고 기존 설치 SHA가 맞는 별도 임시 파일을 반환한다."""
    if "transform" not in row:
        return partial

    # validate_rows가 변환 종류와 코드 파일 크기를 제한한 뒤에만 이 경로로 들어온다.
    data = partial.read_bytes()
    if b"\r" in data or b"\0" in data:
        raise DownloadError("줄바꿈 변환 대상이 순수 LF 텍스트가 아닙니다.")

    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise DownloadError("줄바꿈 변환 대상이 UTF-8 텍스트가 아닙니다.") from error

    converted = data.replace(b"\n", b"\r\n")
    if len(converted) != row["size"] or hashlib.sha256(converted).hexdigest() != row["sha256"]:
        raise DownloadError("줄바꿈 변환 후 설치 SHA 검증 실패. 기존 파일과 원본은 보존했습니다.")

    ready = partial.with_suffix(".ready")
    if ready.resolve().parent != partial.parent.resolve():
        raise DownloadError("변환 임시 파일이 설치 상태 폴더 밖을 가리킵니다.")

    with ready.open("wb") as stream:
        stream.write(converted)
        stream.flush()
        os.fsync(stream.fileno())

    if not matches(ready, row):
        ready.unlink(missing_ok=True)
        raise DownloadError("저장 후 설치 SHA 검증 실패.")

    return ready


def install_files(home, rows, *, progress=lambda message: None, opener=open_public):
    """검증된 파일만 최종 위치에 놓는다. 기존 파일을 덮어쓰거나 삭제하지 않는다."""
    home = Path(home).resolve()
    pending = prepare_download(home, rows, progress)
    if not pending:
        return dict(downloaded=0, reused=len(rows))

    home.mkdir(parents=True, exist_ok=True)
    with exclusive_download(home):
        # 다른 준비 화면이 먼저 끝냈을 가능성도 다시 확인한다.
        pending = prepare_download(home, rows, progress)
        for number, row in enumerate(pending, 1):
            destination = target_path(home, row["path"])
            transfer = dict(row, **row["download"]) if "download" in row else row
            partial = target_path(home, ".download-state/" + transfer["sha256"] + ".part")
            progress(f"받기 {number}/{len(pending)} · {row['component']}")
            if "content" in row:
                partial.write_bytes(row["content"].encode("utf-8"))
            else:
                receive_file(transfer, partial, progress, opener)

            if not matches(partial, transfer):
                partial.unlink(missing_ok=True)
                raise DownloadError("SHA 검증 실패. 잘못 받은 임시 파일만 제거했습니다: " + row["path"])

            prepared = prepare_install_bytes(row, partial)
            destination.parent.mkdir(parents=True, exist_ok=True)
            target_path(home, row["path"])  # 폴더 생성 뒤에도 외부 연결을 거부한다.
            if destination.exists():
                raise DownloadError("받는 동안 대상 파일이 생겼습니다. 덮어쓰지 않았습니다.")

            prepared.rename(destination)
            if prepared != partial:
                partial.unlink(missing_ok=True)

    return dict(downloaded=len(pending), reused=len(rows) - len(pending))


def main(argv=None):
    """따로 실행되는 모델 받기 작업의 시작점. 모델을 받고 검사한 결과를 파일에 쓴다.

    입력: argv — [모델 폴더, 결과 파일, 실행 번호](없으면 sys.argv).
    반환: int — 0. 성공·실패는 결과 파일의 ok로 구분한다.
    """
    from genai_lab.app import model_setup
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        raise SystemExit("사용법: python -m genai_lab.app.model_download HOME RESULT RUN_ID")

    home, output, run_id = args
    started = time.monotonic()
    progress = lambda message: print("progress " + message, flush=True)
    try:
        installed = install_files(home, catalogue()["files"], progress=progress)
        result = model_setup.run_check(home, run_id, progress=progress)
        result["download"] = installed
    except Exception as error:
        result = dict(schema=model_setup.SCHEMA, run_id=run_id, home=str(Path(home).resolve()),
                      ok=False, deep=False, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                      fingerprint=model_setup.manifest_fingerprint(), problem_count=None,
                      seconds=round(time.monotonic() - started, 1),
                      message=f"모델 준비를 완료하지 못했습니다: {type(error).__name__}: {error}")

    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0  # UI는 결과의 ok로 준비 실패와 완료를 구분한다.


if __name__ == "__main__":
    raise SystemExit(main())
