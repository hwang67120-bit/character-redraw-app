"""scripts/build_runtime.py의 파일 고르기·고정 목록·안전 규칙 CPU 시험(네트워크·설치 없음)."""

import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_runtime", ROOT / "scripts" / "build_runtime.py")
br = importlib.util.module_from_spec(spec)
spec.loader.exec_module(br)

SHA = "a" * 64


def item(name, **extra):
    return dict({"filename": name, "url": "https://files.pythonhosted.org/x/" + name, "sha256": SHA,
                 "requires_python": None, "yanked": False}, **extra)


def test_choose_prefers_exact_cpython_wheel_over_abi3_and_pure():
    files = [item("pkg-1.0-py3-none-any.whl"), item("pkg-1.0-cp39-abi3-win_amd64.whl"),
             item("pkg-1.0-cp312-cp312-win_amd64.whl"), item("pkg-1.0.tar.gz")]
    assert br.choose_file(files, "1.0")["filename"] == "pkg-1.0-cp312-cp312-win_amd64.whl"
    assert br.choose_file(files[:2], "1.0")["filename"] == "pkg-1.0-cp39-abi3-win_amd64.whl"
    assert br.choose_file(files[:1], "1.0")["kind"] == "wheel"


def test_choose_rejects_other_versions_platforms_and_yanked():
    files = [item("pkg-1.1-cp312-cp312-win_amd64.whl"), item("pkg-1.0-cp312-cp312-manylinux_2_17_x86_64.whl"),
             item("pkg-1.0-cp313-cp313-win_amd64.whl"), item("pkg-1.0-cp312-cp312t-win_amd64.whl"),
             item("pkg-1.0-cp312-cp312-win_amd64.whl", yanked=True)]
    assert br.choose_file(files, "1.0") is None


def test_choose_falls_back_to_sdist_and_respects_requires_python():
    files = [item("pkg-1.0-py3-none-any.whl", requires_python="<3.12"), item("pkg-1.0.tar.gz")]
    chosen = br.choose_file(files, "1.0")
    assert chosen["kind"] == "sdist" and chosen["filename"] == "pkg-1.0.tar.gz"


def test_choose_local_version_label():
    files = [
        item("torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl"), item("torch-2.9.1%2Bcu128-cp311-cp311-win_amd64.whl")
    ]
    assert br.choose_file(files, "2.9.1+cu128")["filename"] == "torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl"


def test_lock_roundtrip_and_header():
    entries = [{"name": "six", "version": "1.17.0", "sha256": SHA, "url": "https://files.pythonhosted.org/p/six-1.17.0-py2.py3-none-any.whl", "sdist": False},
               {"name": "antlr4-python3-runtime", "version": "4.9.3", "sha256": "b" * 64,
                "url": "https://files.pythonhosted.org/p/antlr4-python3-runtime-4.9.3.tar.gz", "sdist": True}]
    text = br.format_lock(entries, ["설명 한 줄", "python: 3.12.10", "python_md5: " + "c" * 32])
    header, parsed = br.parse_lock(text)
    assert header == {"python": "3.12.10", "python_md5": "c" * 32}
    assert [(e["name"], e["version"], e["sdist"]) for e in parsed] == [
        ("six", "1.17.0", False), ("antlr4-python3-runtime", "4.9.3", True)
    ]
    assert parsed[0]["filename"] == "six-1.17.0-py2.py3-none-any.whl"
    assert "six==1.17.0 --hash=sha256:" in text     # pip 요구 형식 그대로


@pytest.mark.parametrize("line", [
    "evil==1.0 --hash=sha256:" + SHA + "  # https://example.com/evil-1.0-py3-none-any.whl",
    "nohash==1.0  # https://files.pythonhosted.org/nohash-1.0-py3-none-any.whl",
    "short==1.0 --hash=sha256:abc  # https://files.pythonhosted.org/short-1.0-py3-none-any.whl",
])
def test_lock_rejects_unofficial_or_malformed(line):
    with pytest.raises(br.Failure):
        br.parse_lock(line + "\n")


def test_get_refuses_unofficial_host():
    with pytest.raises(br.Failure):
        br.get("https://example.com/simple/x/")


def test_fetch_checks_sha_and_reuses(tmp_path, monkeypatch):
    data = b"wheel bytes"
    entry = {"filename": "x-1.0-py3-none-any.whl", "url": "https://files.pythonhosted.org/x-1.0-py3-none-any.whl",
             "sha256": hashlib.sha256(data).hexdigest()}
    calls = []
    monkeypatch.setattr(br.urllib.request, "urlopen", lambda request, timeout=None: calls.append(1) or io.BytesIO(data))
    path = br.fetch(entry, tmp_path)
    assert path.read_bytes() == data and len(calls) == 1
    br.fetch(entry, tmp_path)
    assert len(calls) == 1                                   # 같은 SHA면 다시 받지 않는다
    bad = dict(entry, filename="y-1.0-py3-none-any.whl", sha256="0" * 64)
    with pytest.raises(br.Failure):
        br.fetch(bad, tmp_path)

    assert not (tmp_path / "y-1.0-py3-none-any.whl").exists() and not list(tmp_path.glob("*.part"))


def test_build_refuses_existing_target(tmp_path):
    target = tmp_path / "main"
    target.mkdir()
    code = br.main(
        ["build", str(target), "--lock", "x", "--python", "y", "--downloads", str(tmp_path), "--pip-lock", "z"]
    )
    assert code == 1


def test_build_rejects_wrong_python_md5(tmp_path):
    lock = tmp_path / "a.lock"
    lock.write_text("# python: 3.12.10\n# python_md5: " + "0" * 32 + "\n", encoding="utf-8")
    fake_zip = tmp_path / "python.zip"
    fake_zip.write_bytes(b"not the real zip")
    code = br.main(["build", str(tmp_path / "new"), "--lock", str(lock), "--python", str(fake_zip),
                    "--downloads", str(tmp_path / "d"), "--pip-lock", str(lock)])
    assert code == 1 and not (tmp_path / "new").exists()


def test_write_pth(tmp_path):
    br.write_pth(tmp_path, "3.12.10", ["X:\\repo", "..\\app"])
    text = (tmp_path / "python312._pth").read_text(encoding="utf-8")
    assert text == "python312.zip\n.\nLib\\site-packages\nX:\\repo\n..\\app\n"
    assert "import site" not in text     # 사용자 폴더의 패키지를 섞지 않는다(D-174)


def test_third_party_imports(tmp_path):
    (tmp_path / "genai_lab").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "genai_lab" / "a.py").write_text("import os, json\nimport numpy as np\nfrom PIL import Image\nfrom . import b\n"
                                                 "from genai_lab import c\nimport b\n", encoding="utf-8")
    (tmp_path / "genai_lab" / "b.py").write_text("from torch.nn import functional\n", encoding="utf-8")
    (tmp_path / "scripts" / "tool.py").write_text("import a_local_helper\nimport yaml\n", encoding="utf-8")
    (tmp_path / "scripts" / "a_local_helper.py").write_text("", encoding="utf-8")
    found = br.third_party_imports(tmp_path)
    assert sorted(found) == ["PIL", "numpy", "torch", "yaml"]
    assert found["numpy"] == ["genai_lab/a.py"]


def test_test_tools_not_shipped():
    assert {"pytest", "pluggy", "iniconfig", "pygments"} == br.TEST_TOOLS
    assert "pip" in br.NOT_SHIPPED
