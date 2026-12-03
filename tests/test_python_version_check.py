"""scripts/python_version_check.py의 휠 이름 → 지원 여부 판정 규칙 CPU 시험(네트워크 없음)."""

import importlib.util
import json
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("python_version_check", ROOT / "scripts" / "python_version_check.py")
pv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pv)


@pytest.mark.parametrize("filename, target, expected", [
    ("numpy-2.2.6-cp312-cp312-win_amd64.whl", "3.12", True),
    ("numpy-2.2.6-cp312-cp312-win_amd64.whl", "3.13", False),
    ("numpy-2.2.6-cp313-cp313-win_amd64.whl", "3.13", True),
    ("numpy-2.2.6-cp313-cp313t-win_amd64.whl", "3.13", False),        # 자유 스레드 판은 쓰지 않는다
    ("numpy-2.2.6-cp312-cp312-win32.whl", "3.12", False),              # 32비트
    ("numpy-2.2.6-cp312-cp312-manylinux_2_17_x86_64.whl", "3.12", False),
    ("numpy-2.2.6-cp312-cp312-macosx_11_0_arm64.whl", "3.12", False),
    ("six-1.17.0-py2.py3-none-any.whl", "3.14", True),
    ("pkg-1.0-py3-none-any.whl", "3.13", True),
    ("pkg-1.0-py312-none-any.whl", "3.12", True),
    ("pyside6-6.12.0-cp39-abi3-win_amd64.whl", "3.14", True),          # abi3는 그 이후 판에도 맞다
    ("pkg-1.0-cp313-abi3-win_amd64.whl", "3.12", False),               # abi3라도 더 새 판 기준이면 안 맞는다
    ("torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl", "3.12", True),   # 색인의 URL 인코딩
    ("torch-2.9.1+cu128-cp314-cp314-win_amd64.whl", "3.14", True),
    ("pkg-1.0.tar.gz", "3.12", False),                                 # 소스 배포판은 휠이 아니다
    ("not-a-wheel.whl", "3.12", False),
])
def test_wheel_supports(filename, target, expected):
    assert pv.wheel_supports(filename, target) is expected


def test_requires_python_is_respected():
    assert pv.wheel_supports("pkg-1.0-py3-none-any.whl", "3.13", "<3.13") is False
    assert pv.wheel_supports("pkg-1.0-py3-none-any.whl", "3.12", ">=3.8,<3.13") is True
    assert pv.wheel_supports("pkg-1.0-py3-none-any.whl", "3.14", ">=3.15") is False
    assert pv.wheel_supports("pkg-1.0-py3-none-any.whl", "3.14", "not a spec") is True


def files(*names, **extra):
    return [dict({"filename": n, "requires_python": None, "yanked": False}, **extra) for n in names]


def test_judge_same_version_wheel():
    result = pv.judge(files("pkg-1.0-cp312-cp312-win_amd64.whl", "pkg-1.0.tar.gz"), "1.0", "3.12")
    assert result == {"status": "그대로", "nearest": "1.0", "detail": ""}


def test_judge_sdist_only_needs_build_and_names_nearest():
    found = files("pkg-1.0.tar.gz", "pkg-1.0-cp312-cp312-win_amd64.whl", "pkg-1.1-cp313-cp313-win_amd64.whl")
    result = pv.judge(found, "1.0", "3.13")
    assert result["status"] == "빌드 필요" and result["nearest"] == "1.1"


def test_judge_wrong_wheels_need_version_change():
    result = pv.judge(files("pkg-1.0-cp312-cp312-win_amd64.whl", "pkg-0.9-py3-none-any.whl"), "1.0", "3.13")
    assert result["status"] == "버전 변경" and result["nearest"] == "0.9"   # 위가 없으면 아래에서 가장 가까운 판


def test_judge_missing_version():
    result = pv.judge(files("pkg-2.0-cp313-cp313-win_amd64.whl"), "1.0", "3.13")
    assert result["status"] == "버전 변경" and result["nearest"] == "2.0" and "없음" in result["detail"]
    none = pv.judge(files("pkg-2.0-cp312-cp312-win_amd64.whl"), "1.0", "3.13")
    assert none["status"] == "버전 변경" and none["nearest"] is None


def test_judge_skips_yanked_and_prereleases():
    found = files("pkg-1.1-cp313-cp313-win_amd64.whl", yanked=True) + files(
        "pkg-1.2rc1-cp313-cp313-win_amd64.whl", "pkg-1.3-cp313-cp313-win_amd64.whl"
    )
    assert pv.judge(found, "1.0", "3.13")["nearest"] == "1.3"


def test_judge_empty_or_unreadable_is_unknown():
    assert pv.judge([], "1.0", "3.12")["status"] == "확인 못 함"
    assert pv.judge(files("pkg-1.0-cp312-cp312-win_amd64.whl"), "not a version", "3.12")["status"] == "확인 못 함"


def test_judge_local_version_label():
    found = files("torch-2.9.1%2Bcu128-cp313-cp313-win_amd64.whl", "torch-2.9.1%2Bcu128-cp314-cp314-win_amd64.whl")
    assert pv.judge(found, "2.9.1+cu128", "3.14")["status"] == "그대로"
    assert pv.judge(found, "2.9.1+cu128", "3.12")["status"] == "버전 변경"


def test_html_index_parse():
    body = ('<a href="/x/torch-2.9.1%2Bcu128-cp312-cp312-win_amd64.whl#sha256=ab" data-requires-python="&gt;=3.10">'
            'torch-2.9.1+cu128-cp312-cp312-win_amd64.whl</a><br/><a href="y" data-yanked="">old-1.0.tar.gz</a>')
    parsed = pv.html_files(body)
    assert parsed[0] == {
        "filename": "torch-2.9.1+cu128-cp312-cp312-win_amd64.whl", "requires_python": ">=3.10", "yanked": False
    }
    assert parsed[1]["yanked"] is True


class FakeDist:
    def __init__(self, version, direct=None):
        self.metadata = Message()
        self.metadata["Version"] = version
        self.direct = direct

    def read_text(self, name):
        return json.dumps(self.direct) if self.direct is not None else None


def test_source_of():
    assert pv.source_of(FakeDist("1.0"))["kind"] == "PyPI"
    torch = pv.source_of(FakeDist("2.9.1+cu128"))
    assert torch == {"kind": "PyTorch 색인(cu128)", "index": "cu128"}
    assert pv.source_of(FakeDist("1.0", {"url": "https://github.com/a/b", "vcs_info": {"vcs": "git"}}))["kind"] == "git(git)"
    local = pv.source_of(FakeDist("1.0", {"url": "file:///X:/home/someone/pkg", "dir_info": {}}))
    assert local["kind"] == "로컬 폴더" and "someone" not in json.dumps(local)
    assert pv.source_of(FakeDist("1.0", {"url": "https://example.org/a.whl", "archive_info": {}}))["kind"] == "주소 직접(example.org)"


def test_picture_role():
    assert pv.picture_role("torch")[0] == "예"
    assert pv.picture_role("Pillow")[0] == "예"
    assert pv.picture_role("pytest") == ("아니오", "시험 도구")
    assert pv.picture_role("PySide6_Essentials")[0] == "아니오"
    unknown = pv.picture_role("some-new-thing")
    assert unknown[0] == "예" and "애매" in unknown[1]


def test_check_package_lookup_failure_is_unknown(monkeypatch):
    def missing(package):
        raise urllib.error.HTTPError("https://pypi.org/simple/x/", 404, "not found", {}, None)

    monkeypatch.setattr(pv, "index_files", missing)
    out = pv.check_package({"name": "x", "key": "x", "version": "1.0", "source": {"kind": "PyPI", "index": None}})
    assert {v["status"] for v in out["targets"].values()} == {"확인 못 함"}
    monkeypatch.setattr(pv, "index_files", lambda package: (_ for _ in ()).throw(TimeoutError()))
    out = pv.check_package({"name": "x", "key": "x", "version": "1.0", "source": {"kind": "PyPI", "index": None}})
    assert all("조회 실패" in v["detail"] for v in out["targets"].values())


def test_pin_conflicts_skip_extras_and_other_platforms():
    reqs = {
        "easy-dwpose": ["numpy (>=1.26.4,<2.0.0)", "onnxruntime (==1.16.2) ; sys_platform == \"darwin\""],
        "omegaconf": ["antlr4-python3-runtime (==4.9.*)"],
        "transformers": ["scipy<1.13.0; extra == \"flax\""],
        "old": ["numpy<2; python_version < \"3.13\""],
    }
    versions = {"easy-dwpose": "1.0.2", "omegaconf": "2.3.0", "transformers": "4.57.6", "old": "1",
                "numpy": "2.1.0", "onnxruntime": "1.23.2", "antlr4-python3-runtime": "4.9.3", "scipy": "1.15.3"}
    found = pv.pin_conflicts(reqs, versions, "3.13")
    assert [(f["owner"], f["package"]) for f in found] == [("easy-dwpose", "numpy")]
    found_312 = pv.pin_conflicts(reqs, versions, "3.12")
    assert sorted(f["owner"] for f in found_312) == ["easy-dwpose", "old"]
    assert pv.pin_conflicts(reqs, dict(versions, numpy="1.26.4"), "3.12") == []


def test_planned_versions():
    rows = [{"key": "a", "version": "1.0", "targets": {"3.13": {"status": "그대로", "nearest": "1.0"}}},
            {"key": "b", "version": "1.0", "targets": {"3.13": {"status": "빌드 필요", "nearest": "2.0"}}},
            {"key": "c", "version": "1.0", "targets": {"3.13": {"status": "확인 못 함", "nearest": None}}}]
    assert pv.planned_versions(rows, "3.13") == {"a": "1.0", "b": "2.0", "c": "1.0"}


def test_tally_and_blockers():
    rows = [{"targets": {t: {"status": "그대로"} for t in pv.TARGETS}},
            {"targets": {"3.12": {"status": "그대로"}, "3.13": {"status": "빌드 필요"}, "3.14": {"status": "확인 못 함"}}}]
    counts = pv.tally(rows)
    assert counts["3.12"]["그대로"] == 2 and counts["3.13"]["빌드 필요"] == 1 and counts["3.14"]["확인 못 함"] == 1
    assert pv.blockers(rows) == [rows[1]]
