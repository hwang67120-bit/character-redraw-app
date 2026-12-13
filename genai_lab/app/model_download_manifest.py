"""기존 모델 검사 목록을 다운로드 목록으로 연결한다. 그림체 파일도 필수다."""
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "configs/model_download_sources.json"
SOURCES_ENV = "GENAI_DOWNLOAD_SOURCES"   # 시험용: 다른 출처 목록 파일(예: 게시 주소가 자리 표시인 사본). 배포판은 쓰지 않는다


def sources_file():
    """다운로드 출처 목록 파일의 자리.

    입력: 없음.
    반환: Path — 환경 변수로 정했으면 그 파일, 아니면 내장 목록.
    """
    import os
    value = os.environ.get(SOURCES_ENV, "").strip()
    return Path(value) if value else SOURCES


class DownloadError(RuntimeError):
    pass


def safe_relative(value):
    """Windows에서도 다른 드라이브/상위 폴더로 나갈 수 없는 상대 파일명."""
    if (
        not isinstance(value, str)
        or not value
        or any(c in value for c in "\\:")
        or any(ord(c) < 32 or c in '?*"<>|' for c in value)
    ):
        raise DownloadError("잘못된 설치 경로")

    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("", ".", "..") or p.endswith((" ", ".")) for p in value.split("/")):
        raise DownloadError("잘못된 설치 경로: " + value)

    reserved = {
        "CON", "PRN", "AUX", "NUL", *("COM" + str(i) for i in range(1, 10)), *("LPT" + str(i) for i in range(1, 10))
    }
    if any(p.split(".")[0].upper() in reserved for p in path.parts):
        raise DownloadError("예약된 설치 경로: " + value)

    return path


def https_url(value):
    """다운로드 주소가 고정 HTTPS 주소인지 확인한다(계정 정보·물음표 뒤 값·# 뒤 값이 없어야 한다).

    입력: value — 주소.
    반환: str — 같은 주소. 어긋나면 DownloadError.
    """
    parts = urlsplit(value or "")
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.fragment
        or parts.query
    ):
        raise DownloadError("고정 HTTPS 다운로드 주소가 필요합니다.")

    return value


def inline_row(path, data, component):
    """내려받지 않고 내용을 직접 써 넣는 작은 파일의 목록 줄을 만든다.

    입력: path — 설치될 상대 경로, data — 파일 내용(bytes), component — 속한 구성 요소.
    반환: dict — path, size, sha256, content, component, url(None).
    """
    return dict(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                content=data.decode("utf-8"), component=component, url=None)


def source_url(sources, source, remote_path):
    """검증된 고정 리비전만 URL로 만든다. 게시 자리 표시는 주소가 아니다."""
    repo, revision = source.get("repo_id", ""), source.get("revision", "")
    if not repo or "<" in repo or "<" in revision:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise DownloadError("저장소 이름과 40자리 고정 리비전이 필요합니다.")

    safe_relative(remote_path)
    try:
        template = sources["url_templates"][source["provider"]]
    except KeyError as error:
        raise DownloadError("다운로드 출처 설정이 없습니다.") from error

    return https_url(template.format(repo_id=repo, revision=revision, path=quote(remote_path, safe="/")))


def public_marker(nf4, sources):
    """앱 검사 계약은 유지하고 변환 PC의 경로·캐시 기록은 공개하지 않는다."""
    source = sources["base_model"]
    if source["repo_id"] != nf4["model"] or not source["revision"].startswith(nf4["revision"]):
        raise DownloadError("변환 바탕 모델 리비전이 다릅니다.")

    return json.dumps(dict(schema=1, files=nf4["files"], format=nf4["format"],
                           source=source["repo_id"], revision=source["revision"],
                           libraries=nf4["libraries"]), ensure_ascii=False, indent=2).encode("utf-8")


def original_row(sources, component, item):
    """원본 파일만 연결한다. 원본 불일치를 사용자 저장소 주소로 대체하지 않는다."""
    key, path = component["key"], item["path"]
    try:
        source = sources["origins"][key]
        evidence = source["files"][path]
    except KeyError as error:
        raise DownloadError("원본 출처 기록이 없습니다: " + path) from error

    if path.endswith("/refs/main"):
        row = inline_row(path, source["revision"].encode("ascii"), key)
        if (row["size"], row["sha256"]) != (item["size"], item["sha256"]):
            raise DownloadError("원본 리비전 기록이 검사 목록과 다릅니다: " + path)

        return row

    url = source_url(sources, source, evidence["remote_path"]) if evidence["verified"] is True else None
    row = dict(item, component=key, url=url, source_status=evidence["evidence"])
    if "transform" in evidence or "download" in evidence:
        row.update(transform=evidence.get("transform"), download=evidence.get("download"))

    return row


def catalogue(sources_path=None):
    """받아야 할 모델 파일의 전체 목록을 만든다(출처 목록 + 모델 파일 목록 + 4비트 저장본 목록).

    입력: sources_path — 출처 목록 파일(없으면 기본).
    반환: dict — schema, files(파일마다 path·size·sha256·url 등), total_bytes 등. 목록 형식이 다르면 DownloadError.
    """
    sources = json.loads(Path(sources_path or sources_file()).read_text(encoding="utf-8"))
    if sources.get("schema") != 2:
        raise DownloadError("다운로드 출처 목록 형식이 다릅니다.")

    models = json.loads((ROOT / "configs/model_home_files.json").read_text(encoding="utf-8"))
    rows = [original_row(sources, component, item)
            for component in models["components"] for item in component["files"]]
    nf4 = json.loads((ROOT / "configs/flux_nf4_model_files.json").read_text(encoding="utf-8"))
    from genai_lab.infra.model_home import LAYOUT
    for name, item in nf4["files"].items():
        path = LAYOUT["flux_model_nf4"] + "/" + name
        rows.append(dict(path=path, component="flux_nf4", url=source_url(sources, sources["publisher"], path), **item))

    spec = nf4["style_lora"]
    path = LAYOUT["flux_style_lora"]
    rows.append(dict(path=path, component="style_lora", size=spec["size"], sha256=spec["sha256"],
                     url=source_url(sources, sources["publisher"], path)))
    rows.append(inline_row(LAYOUT["flux_model_nf4"] + "/prequantized.json", public_marker(nf4, sources), "flux_marker"))
    validate_rows(rows)
    return dict(schema=2, files=rows, total_bytes=sum(r["size"] for r in rows),
                notice=sources["license_notice"],
                unpublished=[r["path"] for r in rows if not r.get("url") and "content" not in r])


def validate_rows(rows):
    """목록의 줄들이 안전하고 빠진 값이 없는지 확인한다.

    입력: rows — 목록 줄들.
    반환: 없음. 비었거나 경로가 겹치거나 크기·SHA가 없으면 DownloadError.
    """
    if not rows:
        raise DownloadError("빈 다운로드 목록")

    seen = set()
    for row in rows:
        safe_relative(row["path"])
        normalized = row["path"].casefold()
        if normalized in seen:
            raise DownloadError("중복 설치 경로: " + row["path"])

        seen.add(normalized)
        if (
            type(row.get("size")) is not int
            or row["size"] < 0
            or not re.fullmatch("[0-9a-f]{64}", row.get("sha256", ""))
        ):
            raise DownloadError("크기 또는 SHA가 없는 파일")

        validate_transfer_contract(row)
        if row.get("url"):
            https_url(row["url"])

        if "content" in row:
            data = row["content"].encode("utf-8")
            if len(data) != row["size"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise DownloadError("내장 기록 SHA 불일치")


def validate_transfer_contract(row):
    """원본 LF와 설치 CRLF의 두 확인값이 명시된 코드 파일에만 변환을 허용한다."""
    if "transform" not in row and "download" not in row:
        return

    source = row.get("download")
    if (row.get("transform") != "lf_to_crlf" or row.get("component") != "see_through_code"
            or "content" in row or not isinstance(source, dict)
            or set(source) != {"size", "sha256"}):
        raise DownloadError("허용되지 않은 파일 변환 계약입니다.")

    size, digest = source["size"], source["sha256"]
    if (type(size) is not int or not 0 < size <= 8 * 1024 * 1024
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or not size < row["size"] <= 2 * size):
        raise DownloadError("원본 파일 크기 또는 SHA 변환 계약이 잘못되었습니다.")
