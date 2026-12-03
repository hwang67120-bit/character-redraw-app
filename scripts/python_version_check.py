"""두 실행 환경의 패키지를 같은 버전 그대로 새 파이썬에 설치할 수 있는지 색인만 읽어 본다(배포 단계 2번).

설치·삭제·환경 생성은 하지 않는다. 설치 파일을 받지 않고 색인(파일 이름 목록)과 메타데이터만 읽는다.
    python scripts/python_version_check.py --main-venv <주 환경> --pose-venv <관절 환경> --out <json>

판정(목표 파이썬마다):
    그대로      같은 버전에 이 파이썬·Windows 64비트용 휠이 있음(파이썬에 묶이지 않는 휠·abi3 포함, requires-python 확인)
    빌드 필요   같은 버전에 맞는 휠은 없고 소스 배포판만 있음(설치 가능으로 치지 않는다)
    버전 변경   같은 버전이 없거나 맞는 파일이 없음 — 가장 가까운 지원 버전을 함께 적는다
    확인 못 함  색인 조회 실패, 색인에 이름이 없음
"""

import argparse
import html
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from importlib import metadata
from pathlib import Path

from packaging import tags
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import (
    InvalidSdistFilename, InvalidWheelFilename, canonicalize_name, parse_sdist_filename, parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version

TARGETS = ("3.12", "3.13", "3.14")
PLATFORM = "win_amd64"
PYPI_SIMPLE = "https://pypi.org/simple/{}/"
TORCH_INDEX = "https://download.pytorch.org/whl/{}/{}/"
PYTHON_FTP = "https://www.python.org/ftp/python/"
AGENT = "python-version-check/1"
STATUSES = ("그대로", "버전 변경", "빌드 필요", "확인 못 함")

# 그림 계산에 관여하는가: 핵심은 '예', 분명히 관여하지 않는 것만 '아니오'(이유와 함께), 나머지는 애매하면 '예'.
PICTURE_CORE = {
    "torch", "torchvision", "diffusers", "transformers", "tokenizers", "bitsandbytes", "accelerate", "safetensors", "numpy",
    "opencv-python", "opencv-contrib-python", "onnxruntime", "pillow", "peft", "scipy", "scikit-learn", "dghs-imgutils",
    "easy-dwpose", "einops", "gguf", "spandrel", "ultralytics", "ultralytics-thop", "imageio", "regex",
}
NOT_PICTURE = {
    **dict.fromkeys(("pip", "setuptools"), "설치 도구"),
    **dict.fromkeys(("pytest", "pluggy", "iniconfig", "pygments", "tomli", "exceptiongroup"), "시험 도구"),
    **dict.fromkeys(("pyside6", "pyside6-addons", "pyside6-essentials", "pyside6-pdf", "pyside6-webengine", "shiboken6"), "화면(Qt)"),
    **dict.fromkeys(("certifi", "charset-normalizer", "idna", "urllib3", "requests", "httpx", "httpcore", "h11", "anyio",
                     "truststore", "random-user-agent", "pyrfc6266", "huggingface-hub", "hfutils"), "통신·내려받기"),
    **dict.fromkeys(("colorama", "coloredlogs", "humanfriendly", "pyreadline3", "loguru", "win32-setctime", "tqdm"), "기록·진행 표시"),
    **dict.fromkeys(("psutil", "nvidia-ml-py"), "작업 감시"),
    **dict.fromkeys(("pyyaml",), "설정 파일 읽기"),
    **dict.fromkeys(("packaging", "importlib-metadata", "zipp", "typing-extensions", "six", "deprecation", "filelock",
                     "bitmath", "bracex", "wcmatch", "natsort", "pytimeparse", "urlobject", "hbutils", "tzdata", "pytz",
                     "python-dateutil", "fsspec"), "파이썬 보조 도구(파일·날짜·버전 처리)"),
}


def picture_role(name):
    key = canonicalize_name(name)
    if key in PICTURE_CORE:
        return "예", "그림 계산 경로의 라이브러리"
    if key in NOT_PICTURE:
        return "아니오", NOT_PICTURE[key]

    return "예", "애매함 — 그림 경로 라이브러리의 의존성일 수 있음"


# ---------------------------------------------------------------- 휠 이름 → 지원 여부

def supported_tags(target):
    major, minor = (int(x) for x in target.split("."))
    interpreter = f"cp{major}{minor}"
    found = list(
        tags.cpython_tags(python_version=(major, minor), abis=[interpreter, "abi3", "none"], platforms=[PLATFORM])
    )
    found += list(tags.compatible_tags(python_version=(major, minor), interpreter=interpreter, platforms=[PLATFORM]))
    return set(found)


SUPPORTED = {t: supported_tags(t) for t in TARGETS}


def requires_ok(spec, target):
    """requires-python이 목표 파이썬을 허용하는가. 비었으면 허용, 읽을 수 없으면 허용(파일 태그로만 본다)."""
    if not spec:
        return True

    try:
        return SpecifierSet(spec).contains(Version(target + ".0"), prereleases=True)
    except (InvalidSpecifier, InvalidVersion):
        return True


def parse_file(filename):
    """파일 이름 → ('wheel'|'sdist', 버전, 태그 집합) 또는 None."""
    filename = urllib.parse.unquote(filename)
    try:
        if filename.endswith(".whl"):
            _, version, _, file_tags = parse_wheel_filename(filename)
            return "wheel", version, file_tags

        if filename.endswith((".tar.gz", ".zip", ".tar.bz2")):
            _, version = parse_sdist_filename(
                filename if not filename.endswith(".tar.bz2") else filename[:-8] + ".tar.gz"
            )
            return "sdist", version, frozenset()
    except (InvalidWheelFilename, InvalidSdistFilename, InvalidVersion):
        return None

    return None


def wheel_supports(filename, target, requires_python=None):
    """이 휠을 목표 파이썬(Windows 64비트)에 설치할 수 있는가."""
    parsed = parse_file(filename)
    if not parsed or parsed[0] != "wheel":
        return False

    return bool(parsed[2] & SUPPORTED[target]) and requires_ok(requires_python, target)


def judge(files, current, target):
    """색인 파일 목록 → {status, nearest, detail}. files: [{filename, requires_python, yanked}]."""
    try:
        now = Version(current)
    except InvalidVersion:
        return {"status": "확인 못 함", "nearest": None, "detail": f"버전을 읽지 못함: {current}"}

    by_version = {}
    for item in files:
        parsed = parse_file(item["filename"])
        if not parsed or item.get("yanked"):
            continue

        kind, version, _ = parsed
        entry = by_version.setdefault(version, {"wheel": False, "sdist": False})
        if kind == "sdist":
            entry["sdist"] = True
        elif wheel_supports(item["filename"], target, item.get("requires_python")):
            entry["wheel"] = True

    if not by_version:
        return {"status": "확인 못 함", "nearest": None, "detail": "색인에 읽을 수 있는 파일이 없음"}

    good = sorted(v for v, e in by_version.items() if e["wheel"] and (not v.is_prerelease or now.is_prerelease))
    above = [v for v in good if v >= now]
    nearest = str(above[0]) if above else (str(good[-1]) if good else None)
    same = by_version.get(now)
    if same and same["wheel"]:
        return {"status": "그대로", "nearest": str(now), "detail": ""}
    if same and same["sdist"]:
        return {"status": "빌드 필요", "nearest": nearest, "detail": "같은 버전에 맞는 휠이 없고 소스 배포판만 있음"}

    detail = "같은 버전이 색인에 없음" if not same else "같은 버전의 휠이 이 파이썬·Windows 64비트용이 아님"
    if nearest is None:
        detail += " — 이 파이썬을 지원하는 휠이 어느 버전에도 없음"

    return {"status": "버전 변경", "nearest": nearest, "detail": detail}


# ---------------------------------------------------------------- 설치된 패키지

def site_packages(env):
    env = Path(env)
    for candidate in (env / "Lib" / "site-packages", env / "lib" / "site-packages"):
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(f"site-packages를 찾지 못함: {env.name}")


def source_of(dist):
    """설치 출처. direct_url.json이 있으면 그 종류(경로는 남기지 않는다), 버전에 +cuXXX가 붙으면 PyTorch 색인."""
    try:
        text = dist.read_text("direct_url.json")
    except (OSError, ValueError):
        text = None

    if text:
        try:
            data = json.loads(text)
        except ValueError:
            return {"kind": "알 수 없음", "index": None}

        url = data.get("url", "")
        if "vcs_info" in data:
            return {"kind": f"git({data['vcs_info'].get('vcs', '')})", "index": None}
        if url.startswith("file:"):
            return {"kind": "로컬 폴더" if "dir_info" in data else "로컬 파일", "index": None}

        return {"kind": "주소 직접(" + urllib.parse.urlparse(url).netloc + ")", "index": None}

    version = dist.metadata.get("Version") or ""
    local = re.search(r"\+(cu\d+|cpu|rocm[\d.]+)$", version)
    if local:
        return {"kind": f"PyTorch 색인({local.group(1)})", "index": local.group(1)}

    return {"kind": "PyPI", "index": None}


def installed(env):
    rows, seen = [], set()
    for dist in metadata.distributions(path=[str(site_packages(env))]):
        name = dist.metadata.get("Name") or ""
        key = canonicalize_name(name)
        if not key or key in seen:
            continue

        seen.add(key)
        rows.append(
            {"name": name, "key": key, "version": dist.metadata.get("Version") or "", "source": source_of(dist)}
        )

    return sorted(rows, key=lambda r: r["key"])


# ---------------------------------------------------------------- 색인 읽기

def get(url, accept=None, method="GET", timeout=60):
    headers = {"User-Agent": AGENT}
    if accept:
        headers["Accept"] = accept

    with urllib.request.urlopen(urllib.request.Request(url, headers=headers, method=method), timeout=timeout) as response:
        if method == "HEAD":
            return response.status

        return response.read(50 * 1024 * 1024 + 1)


def pypi_files(key):
    url = PYPI_SIMPLE.format(key)
    body = get(url, accept="application/vnd.pypi.simple.v1+json")
    if len(body) > 50 * 1024 * 1024:
        raise RuntimeError("색인이 50MB를 넘음 — 멈춤")

    data = json.loads(body)
    return url, [{"filename": f["filename"], "requires_python": f.get("requires-python"), "yanked": bool(f.get("yanked"))}
                 for f in data.get("files", [])]


HREF = re.compile(r'<a[^>]*href="([^"]+)"[^>]*>([^<]+)</a>', re.I)


def html_files(body):
    """PEP 503 HTML 색인 → 파일 목록(data-requires-python 포함)."""
    files = []
    for match in re.finditer(r"<a([^>]*)>([^<]+)</a>", body, re.I):
        attrs, text = match.group(1), html.unescape(match.group(2)).strip()
        need = re.search(r'data-requires-python="([^"]*)"', attrs)
        files.append({"filename": text, "requires_python": html.unescape(need.group(1)) if need else None,
                      "yanked": "data-yanked" in attrs})

    return files


def torch_files(key, index):
    url = TORCH_INDEX.format(index, key)
    body = get(url).decode("utf-8", "replace")
    return url, html_files(body)


def index_files(package):
    if package["source"]["index"]:
        return torch_files(package["key"], package["source"]["index"])

    return pypi_files(package["key"])


def check_package(package):
    out = dict(package, picture=picture_role(package["name"]))
    try:
        url, files = index_files(package)
        out["index_url"] = url
        out["files_seen"] = len(files)
        out["targets"] = {t: judge(files, package["version"], t) for t in TARGETS}
    except urllib.error.HTTPError as error:
        out["index_url"] = error.filename  # HTTPError는 요청 주소를 filename에 둔다
        why = "색인에 이름이 없음(404)" if error.code == 404 else f"색인 조회 실패(HTTP {error.code})"
        out["targets"] = {t: {"status": "확인 못 함", "nearest": None, "detail": why} for t in TARGETS}
    except Exception as error:  # 조회 실패는 '확인 못 함'으로 남긴다
        out["targets"] = {
            t: {"status": "확인 못 함", "nearest": None, "detail": f"조회 실패: {type(error).__name__}"} for t in TARGETS
        }

    return out


def python_builds(target, limit=15):
    """목표 파이썬의 최신 판과, Windows 내장형(embeddable) 배포판이 있는 가장 최근 판."""
    listing = get(PYTHON_FTP).decode("utf-8", "replace")
    versions = sorted(
        {Version(v) for v in re.findall(r'href="(\d+\.\d+\.\d+)/"', listing) if v.startswith(target + ".")},
        reverse=True
    )
    result = {"latest": str(versions[0]) if versions else None, "embed": None, "checked": []}
    for version in versions[:limit]:
        url = f"{PYTHON_FTP}{version}/python-{version}-embed-amd64.zip"
        try:
            ok = get(url, method="HEAD", timeout=30) == 200
        except urllib.error.HTTPError:
            ok = False

        result["checked"].append({"version": str(version), "embed": ok})
        if ok:
            result["embed"] = str(version)
            result["embed_url"] = url
            break

    return result


# ---------------------------------------------------------------- 패키지끼리의 버전 조건

def marker_env(target):
    """목표 파이썬·Windows 64비트에서 의존성 조건(marker)을 평가할 값."""
    return {"python_version": target, "python_full_version": target + ".0", "sys_platform": "win32", "platform_system": "Windows",
            "platform_machine": "AMD64", "os_name": "nt", "implementation_name": "cpython",
            "platform_python_implementation": "CPython", "platform_release": "", "platform_version": "", "extra": ""}


def requirements(env):
    """설치된 패키지마다 Requires-Dist 목록(이름 → [문자열])."""
    out = {}
    for dist in metadata.distributions(path=[str(site_packages(env))]):
        key = canonicalize_name(dist.metadata.get("Name") or "")
        if key and key not in out:
            out[key] = list(dist.metadata.get_all("Requires-Dist") or [])

    return out


def pin_conflicts(reqs, versions, target):
    """versions(이름 → 버전 문자열)로 맞췄을 때 어긋나는 의존성 조건. 선택 기능(extra)에만 붙은 조건은 보지 않는다."""
    from packaging.requirements import InvalidRequirement, Requirement
    env = marker_env(target)
    found = []
    for owner, lines in reqs.items():
        if owner not in versions:
            continue

        for line in lines:
            try:
                req = Requirement(line)
            except InvalidRequirement:
                continue

            if req.marker is not None and not req.marker.evaluate(env):
                continue

            key = canonicalize_name(req.name)
            version = versions.get(key)
            if version is None or not req.specifier:
                continue

            try:
                ok = req.specifier.contains(Version(version), prereleases=True)
            except InvalidVersion:
                continue

            if not ok:
                found.append({"owner": owner, "owner_version": versions[owner], "needs": f"{req.name}{req.specifier}",
                              "package": key, "version": version})

    return found


def planned_versions(rows, target):
    """목표 파이썬에서 쓰게 될 버전: 그대로면 지금 버전, 아니면 가장 가까운 지원 버전(없으면 지금 버전)."""
    out = {}
    for row in rows:
        result = row["targets"][target]
        out[row["key"]] = row["version"] if result["status"] == "그대로" else (result["nearest"] or row["version"])

    return out


# ---------------------------------------------------------------- 정리

def tally(rows):
    out = {}
    for target in TARGETS:
        counts = dict.fromkeys(STATUSES, 0)
        for row in rows:
            counts[row["targets"][target]["status"]] += 1

        out[target] = counts

    return out


def blockers(rows):
    return [row for row in rows if any(row["targets"][t]["status"] != "그대로" for t in TARGETS)]


def use_truststore():
    try:
        import truststore
        truststore.inject_into_ssl()
        return True
    except Exception:
        return False


def build(args, workers=8):
    report = {"checked": date.today().isoformat(), "python_running": sys.version.split()[0], "targets": list(TARGETS),
              "platform": PLATFORM, "truststore": use_truststore(),
              "note": "색인에 맞는 파일이 있다는 것은 설치 가능하다는 뜻이지 같은 그림이 나온다는 뜻이 아니다."}
    envs = {"main": installed(args.main_venv), "pose": installed(args.pose_venv)}
    unique = {}
    for rows in envs.values():
        for row in rows:
            unique.setdefault((row["key"], row["version"], row["source"]["index"]), row)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = dict(zip(unique, pool.map(check_package, unique.values())))

    for name, rows in envs.items():
        report[name] = [checked[(r["key"], r["version"], r["source"]["index"])] for r in rows]
        report[name + "_counts"] = tally(report[name])
        reqs = requirements(args.main_venv if name == "main" else args.pose_venv)
        current = {r["key"]: r["version"] for r in rows}
        report[name + "_pins"] = {
            "current": pin_conflicts(reqs, current, f"{sys.version_info.major}.{sys.version_info.minor}")
        }
        for target in TARGETS:
            report[name + "_pins"][target] = pin_conflicts(reqs, planned_versions(report[name], target), target)

    report["python"] = {}
    for target in TARGETS:
        try:
            report["python"][target] = python_builds(target)
        except Exception as error:
            report["python"][target] = {"error": f"확인 못 함: {type(error).__name__}"}

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main-venv", required=True)
    parser.add_argument("--pose-venv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    report = build(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"main": report["main_counts"], "pose": report["pose_counts"],
                      "python": {t: {k: v for k, v in p.items() if k in ("latest", "embed", "error")} for t, p in report["python"].items()}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
