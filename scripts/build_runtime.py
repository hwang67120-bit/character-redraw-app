"""파이썬 내장형 실행 환경을 고정 목록(확인값 포함)대로 만든다(배포 단계 4번).

패키지 버전은 바꾸지 않는다. 의존성을 다시 풀지 않고(--no-deps) 목록의 파일만 SHA-256을 대조해 설치한다.
내려받는 곳은 공식 저장소(PyPI, PyTorch 색인, python.org)뿐이다.

    # 1) 지금 환경에서 고정 목록 만들기(색인 조회만)
    python scripts/build_runtime.py lock --env <주 환경 폴더> --out packaging/runtime-main-py312.lock \
        --test-out packaging/runtime-test-py312.lock
    # 2) 새 폴더에 실행 환경 만들기(이미 있으면 거절)
    python scripts/build_runtime.py build <대상 폴더>/main --lock packaging/runtime-main-py312.lock \
        --python <python-3.12.10-embed-amd64.zip> --downloads <대상 폴더>/downloads
    # 3) 가져오기 점검
    python scripts/build_runtime.py imports <대상 폴더>/main --repo .

고정 목록 한 줄 = pip 요구 형식 + 주석의 원본 주소:
    torch==2.9.1+cu128 --hash=sha256:<64자>  # https://download.pytorch.org/whl/cu128/torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl
소스 배포판만 있는 것은 주석 끝에 [sdist]를 붙이고, 만들 때 휠로 바꿔(내용은 순수 파이썬) 그 휠의 SHA를 기록한다.
"""

import argparse
import ast
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from importlib import metadata
from pathlib import Path

from packaging import tags
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import Version

TARGET = (3, 12)
PLATFORM = "win_amd64"
PYPI_SIMPLE = "https://pypi.org/simple/{}/"
TORCH_INDEX = "https://download.pytorch.org/whl/{}/{}/"
OFFICIAL_HOSTS = (
    "pypi.org", "files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org", "www.python.org"
)
TEST_TOOLS = {"pytest", "pluggy", "iniconfig", "pygments"}
NOT_SHIPPED = {"pip"}  # 설치 도구: 실행 환경에 넣지 않는다(설치할 때만 휠에서 바로 돌린다)
AGENT = "runtime-build/1"
LINE = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)==(?P<version>\S+)\s+--hash=sha256:(?P<sha>[0-9a-f]{64})\s+#\s+(?P<url>\S+)(?P<sdist>\s+\[sdist\])?\s*$")


class Failure(Exception):
    pass


# ---------------------------------------------------------------- 파일 고르기

def priority_tags(target=TARGET):
    """pip가 고르는 순서 그대로의 태그 목록(앞일수록 우선)."""
    interpreter = f"cp{target[0]}{target[1]}"
    ordered = list(tags.cpython_tags(python_version=target, abis=[interpreter], platforms=[PLATFORM]))
    ordered += list(tags.compatible_tags(python_version=target, interpreter=interpreter, platforms=[PLATFORM]))
    return ordered


PRIORITY = {tag: rank for rank, tag in enumerate(priority_tags())}


def requires_ok(spec, target=TARGET):
    if not spec:
        return True

    try:
        return SpecifierSet(spec).contains(Version(f"{target[0]}.{target[1]}.0"), prereleases=True)
    except InvalidSpecifier:
        return True


def choose_file(files, version):
    """같은 버전의 파일 중 3.12·Windows 64비트에 맞는 휠(우선순위 순), 없으면 소스 배포판. 없으면 None."""
    want = Version(version)
    best, best_rank, sdist = None, None, None
    for item in files:
        name = urllib.parse.unquote(item["filename"])
        if item.get("yanked"):
            continue

        if name.endswith(".whl"):
            try:
                _, file_version, _, file_tags = parse_wheel_filename(name)
            except Exception:
                continue

            if file_version != want or not requires_ok(item.get("requires_python")):
                continue

            ranks = [PRIORITY[t] for t in file_tags if t in PRIORITY]
            if ranks and (best_rank is None or min(ranks) < best_rank):
                best, best_rank = item, min(ranks)
        elif name.endswith((".tar.gz", ".zip")):
            try:
                _, file_version = parse_sdist_filename(name)
            except Exception:
                continue

            if file_version == want:
                sdist = item

    if best:
        return dict(best, kind="wheel")
    if sdist:
        return dict(sdist, kind="sdist")

    return None


# ---------------------------------------------------------------- 색인

def opener():
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass


def get(url, accept=None, timeout=120):
    host = urllib.parse.urlparse(url).hostname or ""
    if host not in OFFICIAL_HOSTS:
        raise Failure(f"공식 저장소가 아닌 주소: {host}")

    headers = {"User-Agent": AGENT}
    if accept:
        headers["Accept"] = accept

    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
        return response.read()


def pypi_files(key):
    data = json.loads(get(PYPI_SIMPLE.format(key), accept="application/vnd.pypi.simple.v1+json"))
    return [{"filename": f["filename"], "url": f["url"], "sha256": f.get("hashes", {}).get("sha256"),
             "requires_python": f.get("requires-python"), "yanked": bool(f.get("yanked"))} for f in data.get("files", [])]


def html_files(body, base):
    out = []
    for match in re.finditer(r"<a([^>]*)>([^<]+)</a>", body, re.I):
        attrs, text = match.group(1), html.unescape(match.group(2)).strip()
        href = re.search(r'href="([^"]+)"', attrs)
        if not href:
            continue

        link = html.unescape(href.group(1))
        url, _, fragment = link.partition("#")
        sha = fragment.split("=", 1)[1] if fragment.startswith("sha256=") else None
        need = re.search(r'data-requires-python="([^"]*)"', attrs)
        out.append({"filename": text, "url": urllib.parse.urljoin(base, url), "sha256": sha,
                    "requires_python": html.unescape(need.group(1)) if need else None, "yanked": "data-yanked" in attrs})

    return out


def torch_files(key, index):
    url = TORCH_INDEX.format(index, key)
    return html_files(get(url).decode("utf-8", "replace"), url)


# ---------------------------------------------------------------- 고정 목록

def installed(env):
    site = Path(env) / "Lib" / "site-packages"
    if not site.is_dir():
        raise Failure(f"site-packages가 없음: {env}")

    rows = {}
    for dist in metadata.distributions(path=[str(site)]):
        name = dist.metadata.get("Name") or ""
        key = canonicalize_name(name)
        if not key or key in rows:
            continue

        direct = None
        try:
            direct = dist.read_text("direct_url.json")
        except Exception:
            pass

        rows[key] = {
            "name": name, "key": key, "version": dist.metadata.get("Version") or "", "direct_url": bool(direct)
        }

    return [rows[k] for k in sorted(rows)]


def lock_entry(package):
    if package["direct_url"]:
        raise Failure(f"{package['name']}: 공식 저장소가 아닌 곳(로컬·git·주소 직접)에서 깔림 — 재현 방법 없음")

    local = re.search(r"\+(cu\d+|cpu)$", package["version"])
    files = torch_files(package["key"], local.group(1)) if local else pypi_files(package["key"])
    chosen = choose_file(files, package["version"])
    if chosen is None:
        raise Failure(f"{package['name']}=={package['version']}: 3.12·Windows 64비트용 파일이 색인에 없음")
    if not chosen.get("sha256"):
        raise Failure(f"{package['name']}=={package['version']}: 색인에 SHA-256이 없음")

    return {"name": package["name"], "version": package["version"], "sha256": chosen["sha256"], "url": chosen["url"],
            "filename": urllib.parse.unquote(chosen["filename"]), "sdist": chosen["kind"] == "sdist"}


def format_lock(entries, header):
    lines = [f"# {line}" if line else "#" for line in header]
    for e in entries:
        lines.append(f"{e['name']}=={e['version']} --hash=sha256:{e['sha256']}  # {e['url']}" + ("  [sdist]" if e["sdist"] else ""))

    return "\n".join(lines) + "\n"


def parse_lock(text):
    entries, header = [], {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("#"):
            meta = re.match(r"#\s*(python|python_md5|python_sha256|python_url):\s*(\S+)", line)
            if meta:
                header[meta.group(1)] = meta.group(2)

            continue

        match = LINE.match(line)
        if not match:
            raise Failure(f"고정 목록 줄을 읽지 못함: {line[:80]}")

        host = urllib.parse.urlparse(match.group("url")).hostname or ""
        if host not in OFFICIAL_HOSTS:
            raise Failure(f"공식 저장소가 아닌 주소: {host}")

        entries.append({"name": match.group("name"), "version": match.group("version"), "sha256": match.group("sha"),
                        "url": match.group("url"), "sdist": bool(match.group("sdist")),
                        "filename": urllib.parse.unquote(match.group("url").rsplit("/", 1)[-1])})

    return header, entries


def make_lock(args):
    opener()
    packages = installed(args.env)
    shipped = [p for p in packages if p["key"] not in TEST_TOOLS | NOT_SHIPPED]
    tests = [p for p in packages if p["key"] in TEST_TOOLS]
    python = [
        f"python: {args.python_version}",
        f"python_url: {args.python_url}",
        f"python_md5: {args.python_md5}",
        f"python_sha256: {args.python_sha256}",
    ]
    common = [
        f"파이썬 {args.python_version} 내장형(Windows 64비트)용 고정 목록. 만든 날 {datetime.now():%Y-%m-%d}. scripts/build_runtime.py lock으로 생성.",
        f"버전 출처: 지금 환경 {Path(args.env).name}(파이썬 3.10)에 깔린 버전 그대로. 패키지 버전은 바꾸지 않았다.",
        "설치: 의존성을 다시 풀지 않고(--no-deps) 이 목록의 파일만 SHA-256을 대조해 설치한다(--require-hashes).",
    ]
    if args.note:
        common += args.note

    entries = [lock_entry(p) for p in shipped]
    Path(args.out).write_text(format_lock(entries, common + python), encoding="utf-8")
    print(f"{args.out}: {len(entries)}개 (소스 {sum(e['sdist'] for e in entries)}개)")
    if args.installer_out:
        pip = [p for p in packages if p["key"] == "pip"]
        Path(args.installer_out).write_text(format_lock([lock_entry(p) for p in pip], common + [
            "설치 도구(pip)만. 실행 환경에 넣지 않고, 새 파이썬으로 휠에서 바로 돌려 설치할 때만 쓴다."] + python), encoding="utf-8")
        print(f"{args.installer_out}: pip {pip[0]['version'] if pip else '없음'}")

    if args.test_out:
        test_entries = [lock_entry(p) for p in tests]
        Path(args.test_out).write_text(format_lock(test_entries, common + ["시험 도구만(배포 목록에 넣지 않음). 별도 폴더에 설치해 시험 때만 붙인다."] + python),
                                       encoding="utf-8")
        print(f"{args.test_out}: {len(test_entries)}개")

    return 0


# ---------------------------------------------------------------- 만들기

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()


def fetch(entry, folder):
    """받아 두거나(이미 있으면 SHA만 확인) SHA가 다르면 실패. → 파일 경로."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / entry["filename"]
    if path.exists() and sha256(path) == entry["sha256"]:
        return path

    partial = path.with_name(path.name + ".part")
    host = urllib.parse.urlparse(entry["url"]).hostname or ""
    if host not in OFFICIAL_HOSTS:
        raise Failure(f"공식 저장소가 아닌 주소: {host}")

    request = urllib.request.Request(entry["url"], headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)

    got = sha256(partial)
    if got != entry["sha256"]:
        partial.unlink()
        raise Failure(f"{entry['filename']}: SHA-256이 목록과 다름")

    partial.replace(path)
    return path


PTH = "python{tag}.zip\n.\nLib\\site-packages\n{extra}"


def write_pth(target, version, extra_paths):
    tag = "".join(version.split(".")[:2])
    extra = "".join(f"{p}\n" for p in extra_paths)
    (target / f"python{tag}._pth").write_text(PTH.format(tag=tag, extra=extra), encoding="utf-8")


def build_sdist(path, out_dir, builder):
    """소스 배포판을 휠로 바꾼다(지금 파이썬의 pip, 격리 빌드). → 휠 경로."""
    out_dir.mkdir(parents=True, exist_ok=True)
    before = set(out_dir.glob("*.whl"))
    subprocess.run([builder, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir", "--disable-pip-version-check",
                    "-w", str(out_dir), str(path)], check=True)
    made = sorted(set(out_dir.glob("*.whl")) - before) or sorted(out_dir.glob(path.name.split("-")[0].replace("-", "_") + "*.whl"))
    if not made:
        raise Failure(f"{path.name}: 휠을 만들지 못함")

    wheel = made[-1]
    _, _, _, file_tags = parse_wheel_filename(wheel.name)
    if not any(t in PRIORITY for t in file_tags):
        raise Failure(f"{wheel.name}: 만든 휠이 3.12용이 아님")

    return wheel


def build(args):
    opener()
    target = Path(args.target)
    if target.exists():
        raise Failure(f"대상 폴더가 이미 있음 — 거절: {target}")

    header, entries = parse_lock(Path(args.lock).read_text(encoding="utf-8"))
    downloads = Path(args.downloads)
    zip_path = Path(args.python)
    if header.get("python_md5") and md5(zip_path) != header["python_md5"]:
        raise Failure("내장형 파이썬 zip의 MD5가 python.org 값과 다름")
    if header.get("python_sha256") and header["python_sha256"] != "-" and sha256(zip_path) != header["python_sha256"]:
        raise Failure("내장형 파이썬 zip의 SHA-256이 목록 값과 다름")

    pip_entry = None
    if args.pip_lock:
        _, pip_entries = parse_lock(Path(args.pip_lock).read_text(encoding="utf-8"))
        pip_entry = next(e for e in pip_entries if canonicalize_name(e["name"]) == "pip")

    files = []
    for entry in entries:
        path = fetch(entry, downloads)
        if entry["sdist"]:
            wheel = build_sdist(path, downloads / "built", args.builder)
            files.append((entry, wheel, sha256(wheel)))
        else:
            files.append((entry, path, entry["sha256"]))

    pip_wheel = fetch(pip_entry, downloads) if pip_entry else None
    target.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target)

    (target / "Lib" / "site-packages").mkdir(parents=True)
    write_pth(target, header.get("python", "3.12"), args.extra_path)
    python = target / "python.exe"
    if pip_wheel is None:
        raise Failure("pip 휠이 필요함(--pip-lock)")

    command = [str(python), f"{pip_wheel}/pip", "install", "--no-deps", "--no-index",
               "--no-cache-dir", "--no-compile", "--disable-pip-version-check", "--no-warn-script-location",
               *[str(path) for _, path, _ in files]]
    subprocess.run(command, check=True, cwd=str(target))
    record = {
        "made": datetime.now().isoformat(timespec="seconds"),
        "python": header.get("python"), "python_zip": zip_path.name, "python_zip_sha256": sha256(zip_path),
        "python_zip_md5": md5(zip_path), "python_md5_published": header.get("python_md5"),
        "lock": Path(args.lock).name, "lock_sha256": sha256(args.lock), "pip_used": pip_entry["version"] if pip_entry else None,
        "extra_paths": args.extra_path,
        "packages": [{"name": e["name"], "version": e["version"], "file": p.name, "sha256": s,
                      "locked_sha256": e["sha256"], "from_sdist": e["sdist"]} for e, p, s in files],
    }
    record["installed_versions"] = check_installed(target, entries)
    record["bytes"] = folder_bytes(target)
    (target / "runtime-record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r for r in record["installed_versions"] if not r["ok"]]
    if bad:
        raise Failure("설치된 버전이 목록과 다름: " + ", ".join(r["name"] for r in bad))

    print(json.dumps({"target": str(target), "packages": len(files), "bytes": record["bytes"]}, ensure_ascii=False))
    return 0


def check_installed(target, entries):
    found = {canonicalize_name(d.metadata["Name"]): d.metadata["Version"]
             for d in metadata.distributions(path=[str(target / "Lib" / "site-packages")])}
    return [{"name": e["name"], "want": e["version"], "got": found.get(canonicalize_name(e["name"])),
             "ok": found.get(canonicalize_name(e["name"])) == e["version"]} for e in entries]


def folder_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def fetch_python(args):
    """python.org에서 내장형 zip을 받고 python.org가 올린 MD5와 대조한다. SHA-256을 출력한다."""
    opener()
    folder = Path(args.downloads)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / args.url.rsplit("/", 1)[-1]
    if not path.exists():
        data = get(args.url)
        path.write_bytes(data)
    if md5(path) != args.md5:
        path.unlink()
        raise Failure("MD5가 python.org 값과 다름 — 받은 파일을 지움")

    print(json.dumps({"file": path.name, "md5": args.md5, "sha256": sha256(path), "bytes": path.stat().st_size}))
    return 0


# ---------------------------------------------------------------- 가져오기 점검

STDLIB = set(sys.stdlib_module_names) | {"__future__"}


def third_party_imports(repo):
    """genai_lab·scripts의 import 문에서 표준 라이브러리·자체 모듈이 아닌 최상위 이름."""
    names = {}
    own = {"genai_lab", "scripts", "tests", "packaging_tools"}
    local = ({p.stem for p in (Path(repo) / "scripts").rglob("*.py")} | {p.stem for p in (Path(repo) / "genai_lab").rglob("*.py")}
             | {p.name for p in (Path(repo) / "scripts").rglob("*") if p.is_dir()})   # 하위 폴더의 보조 스크립트끼리 부르는 것
    for folder in ("genai_lab", "scripts"):
        for path in (Path(repo) / folder).rglob("*.py"):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    tops = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    tops = [node.module.split(".")[0]]
                else:
                    continue

                for top in tops:
                    if top not in STDLIB and top not in own and top not in local:
                        names.setdefault(top, set()).add(str(path.relative_to(repo)).replace("\\", "/"))

    return {k: sorted(v) for k, v in sorted(names.items())}


IMPORT_PROBE = r"""
import importlib, json, sys, traceback
sys.path[:0] = {paths!r}
out = {{}}
for name in {names!r}:
    try:
        importlib.import_module(name)
        out[name] = "ok"
    except BaseException as error:
        out[name] = type(error).__name__ + ": " + str(error)[:200]
print(json.dumps({{"python": sys.version.split()[0], "results": out}}))
"""


def probe_imports(python, names, paths=(), timeout=900):
    code = IMPORT_PROBE.format(paths=list(paths), names=list(names))
    done = subprocess.run([str(python), "-X", "utf8", "-c", code], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    lines = [l for l in done.stdout.splitlines() if l.startswith("{")]
    if not lines:
        raise Failure("가져오기 점검 결과를 읽지 못함: " + done.stderr[-400:])

    return json.loads(lines[-1])


def imports(args):
    repo = Path(args.repo).resolve()
    targets = third_party_imports(repo)
    modules = sorted({str(p.relative_to(repo).with_suffix("")).replace(os.sep, ".")
                      for p in (repo / "genai_lab").rglob("*.py") if p.name != "__main__.py"})
    python = Path(args.runtime) / "python.exe" if Path(args.runtime).is_dir() else Path(args.runtime)
    third = probe_imports(python, targets, [str(repo)])
    own = probe_imports(python, modules, [str(repo)])
    report = {
        "python": third["python"],
        "third_party": third["results"],
        "third_party_used_in": targets,
        "genai_lab": own["results"]
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    failed = {k: v for k, v in {**third["results"], **own["results"]}.items() if v != "ok"}
    print(json.dumps({"python": report["python"], "third_party": len(targets), "genai_lab": len(modules), "failed": len(failed)},
                     ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 실행

class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"인자 오류: {message}", file=sys.stderr)
        raise SystemExit(1)


def main(argv=None):
    parser = Parser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lock = sub.add_parser("lock")
    lock.add_argument("--env", required=True)
    lock.add_argument("--out", required=True)
    lock.add_argument("--test-out")
    lock.add_argument("--python-version", default="3.12.10")
    lock.add_argument(
        "--python-url", default="https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
    )
    lock.add_argument("--python-md5", default="fe8ef205f2e9c3ba44d0cf9954e1abd3")
    lock.add_argument("--python-sha256", default="-")
    lock.add_argument("--note", action="append", default=[])
    lock.add_argument("--installer-out")
    get_python = sub.add_parser("python", help="내장형 파이썬 zip을 python.org에서 받아 MD5를 대조")
    get_python.add_argument("--url", default="https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip")
    get_python.add_argument("--md5", default="fe8ef205f2e9c3ba44d0cf9954e1abd3")
    get_python.add_argument("--downloads", required=True)
    make = sub.add_parser("build")
    make.add_argument("target")
    make.add_argument("--lock", required=True)
    make.add_argument("--python", required=True)
    make.add_argument("--downloads", required=True)
    make.add_argument("--pip-lock", required=True, help="pip 휠 한 줄이 든 고정 목록(설치할 때만 씀)")
    make.add_argument("--builder", default=sys.executable, help="소스 배포판을 휠로 바꿀 파이썬")
    make.add_argument("--extra-path", action="append", default=[], help="._pth에 더할 경로(예: 앱 폴더)")
    check = sub.add_parser("imports")
    check.add_argument("runtime")
    check.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    check.add_argument("--out")
    args = parser.parse_args(argv)
    try:
        return {"lock": make_lock, "build": build, "imports": imports, "python": fetch_python}[args.command](args)
    except Failure as error:
        print(f"실패: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
