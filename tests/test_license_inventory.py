"""scripts/license_inventory.py의 분류 규칙과 읽기 순서 CPU 시험(설치·네트워크 없음)."""

import importlib.util
import json
import subprocess
from email.message import Message
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("license_inventory", ROOT / "scripts" / "license_inventory.py")
li = importlib.util.module_from_spec(spec)
spec.loader.exec_module(li)


@pytest.mark.parametrize("text, grade", [
    ("", "D"), ("UNKNOWN", "D"), ("  unknown ", "D"), (None, "D"),
    ("MIT", "A"), ("BSD-3-Clause", "A"), ("Apache-2.0", "A"), ("Apache License, Version 2.0", "A"),
    ("PSF-2.0", "A"), ("ISC", "A"), ("Zlib", "A"), ("MIT-CMU", "A"), ("Public Domain", "A"),
    ("LGPL-2.1-or-later", "B"), ("GNU Lesser General Public License v3 (LGPLv3)", "B"), ("GNU Library General Public License", "B"),
    ("MPL-2.0", "B"), ("openrail", "B"), ("CreativeML OpenRAIL-M", "B"),
    ("GPL-3.0-only", "C"), ("GNU General Public License v2 (GPLv2)", "C"), ("AGPL-3.0", "C"),
    ("CC-BY-NC-4.0", "C"), ("research only", "C"),
    ("Other/Proprietary License", "D"), ("Dual License", "D"), ("LicenseRef-Custom", "D"), ("Something Odd", "D"),
])
def test_classify_single(text, grade):
    assert li.classify(text)[0] == grade


@pytest.mark.parametrize("text, grade", [
    ("MIT AND GPL-2.0", "C"),            # 함께 지켜야 하면 가장 엄한 쪽
    ("MIT AND MPL-2.0", "B"),
    ("Apache-2.0 AND UNKNOWN", "D"),
    ("MIT; LGPL-3.0", "B"),
    ("BSD AND Other/Proprietary License", "D"),
])
def test_classify_mixed_takes_strictest(text, grade):
    found, reasons = li.classify(text)
    assert found == grade
    assert any("섞여" in r for r in reasons)


def test_classify_or_is_a_choice():
    grade, reasons = li.classify("LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only")
    assert grade == "B"
    assert any("OR" in r for r in reasons)
    assert li.classify("GPL-2.0 OR AGPL-3.0")[0] == "C"


def test_classify_exception_is_not_a_plain_permissive():
    assert li.classify("GPL-2.0 WITH Classpath-exception-2.0")[0] == "B"


def test_classify_full_text_in_license_field():
    assert li.classify("Copyright (c) 2020\n\nPermission is hereby granted, free of charge, to any person")[0] == "A"
    assert li.classify("Copyright\n\nGNU GENERAL PUBLIC LICENSE\nVersion 3")[0] == "C"
    assert li.classify("Copyright\n\nThese are our own words about what you may do.")[0] == "D"


def meta(**fields):
    message = Message()
    for key, value in fields.items():
        for item in value if isinstance(value, list) else [value]:
            message[key.replace("_", "-")] = item

    return message


def test_read_license_order():
    full = meta(
        License_Expression="MIT", License="BSD", Classifier=["License :: OSI Approved :: Apache Software License"]
    )
    assert li.read_license(full) == ("MIT", "License-Expression")
    assert li.read_license(meta(License="BSD", Classifier=["License :: OSI Approved :: Apache Software License"])) == (
        "BSD", "License"
    )
    assert li.read_license(meta(License="UNKNOWN", Classifier=["License :: OSI Approved :: Apache Software License"])) == \
        ("Apache Software License", "Classifier")
    assert li.read_license(meta(Classifier=["Programming Language :: Python"])) == ("", "없음")


def test_read_license_keeps_proprietary_classifier():
    value, field = li.read_license(
        meta(Classifier=["License :: OSI Approved :: MIT License", "License :: Other/Proprietary License"])
    )
    assert field == "Classifier"
    assert li.classify(value)[0] == "D"


class FakeDist:
    def __init__(self, tmp_path, fields, files=None):
        self.metadata = meta(**fields)
        self.root = tmp_path
        self.files = list((files or {}).keys())
        for name, text in (files or {}).items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def locate_file(self, name):
        return self.root / name


def test_package_permissive_without_license_file_is_d(tmp_path):
    record = li.package_record(FakeDist(tmp_path, {"Name": "x", "Version": "1", "License": "MIT"}))
    assert record["grade"] == "D"
    with_file = li.package_record(FakeDist(tmp_path, {"Name": "x", "Version": "1", "License": "MIT"},
                                           {"x-1.dist-info/LICENSE": "Permission is hereby granted, free of charge"}))
    assert with_file["grade"] == "A"


def test_package_file_stricter_than_metadata_is_d(tmp_path):
    record = li.package_record(FakeDist(tmp_path, {"Name": "x", "Version": "1", "License": "MIT"},
                                        {"x-1.dist-info/LICENSE": "MIT\n\nbundled: GNU GENERAL PUBLIC LICENSE Version 3"}))
    assert record["grade"] == "D"
    assert any("파일이 다름" in n for n in record["notes"])


def test_package_custom_license_file_is_d(tmp_path):
    record = li.package_record(FakeDist(tmp_path, {"Name": "q", "Version": "1", "License": "LGPL-3.0-only OR GPL-3.0-only"},
                                        {"q-1.dist-info/licenses/LicenseRef-Qt-Commercial.txt": "commercial terms"}))
    assert record["grade"] == "D"


def test_package_agpl_stays_c(tmp_path):
    record = li.package_record(FakeDist(tmp_path, {"Name": "u", "Version": "1", "License": "AGPL-3.0"},
                                        {"u-1.dist-info/LICENSE": "GNU AFFERO GENERAL PUBLIC LICENSE"}))
    assert record["grade"] == "C"


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_images_come_only_from_tracked_files(tmp_path):
    git(tmp_path, "init", "-q")
    for name in ("kept.png", "docs/icon.svg", "notes.txt", "font.ttf", "loose.jpg", "ignored/big.webp"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    git(tmp_path, "add", "kept.png", "docs/icon.svg", "notes.txt", "font.ttf")
    images = li.tracked_images(li.tracked(tmp_path))
    assert images == ["docs/icon.svg", "font.ttf", "kept.png"]


def test_model_record_card_mismatch_and_doubt(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "README.md").write_text("---\nlicense: other\n---\ncard", encoding="utf-8")
    spec_ = {"name": "m", "path": "m", "repo": "a/m", "card_license": "apache-2.0", "online": "https://example.invalid"}
    record = li.model_record(tmp_path, spec_)
    assert record["grade"] == "D" and record["local_card_license"] == "other"
    (folder / "README.md").write_text("---\nlicense: apache-2.0\n---\ncard", encoding="utf-8")
    (folder / "LICENSE").write_text("Apache License", encoding="utf-8")
    assert li.model_record(tmp_path, spec_)["grade"] == "A"
    doubtful = li.model_record(tmp_path, dict(spec_, doubt="출처 기록 없음"))
    assert doubtful["grade"] == "D" and "출처 기록 없음" in doubtful["notes"]
    missing = li.model_record(tmp_path, dict(spec_, path="none"))
    assert missing["present"] is False and missing["revision"] == "기록 없음"


def test_openrail_model_without_text_is_d():
    hand = next(m for m in li.MODELS if "hand" in m["repo"])
    assert li.classify(hand["card_license"])[0] == "B"
    assert hand.get("doubt")  # 원문이 없어 D로 내려가야 한다


def test_compare_packages():
    now = [{"name": "a", "version": "1", "grade": "A"}, {"name": "b", "version": "2", "grade": "C"}]
    then = [
        {"name": "A", "version": "1", "grade": "A"},
        {"name": "b", "version": "1", "grade": "A"},
        {"name": "c", "version": "1", "grade": "A"}
    ]
    diff = li.compare(now, then)
    assert diff["only_baseline"] == ["c 1"] and diff["only_current"] == []
    assert diff["version_differs"] == ["b 1 → 2"] and diff["grade_differs"] == ["b A → C"]


def test_main_writes_relative_paths_only(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "flux" / "FLUX.2-klein-4B").mkdir(parents=True)
    (home / "flux" / "FLUX.2-klein-4B" / "LICENSE.md").write_text("Apache License", encoding="utf-8")
    venv = tmp_path / "venv" / "Lib" / "site-packages"
    venv.mkdir(parents=True)
    monkeypatch.setattr(li, "tracked", lambda repo: ["a.png", "b.py"])
    monkeypatch.setattr(li, "foreign_code", lambda repo, files: [])
    out = tmp_path / "out.json"
    assert li.main(["--model-home", str(home), "--main-venv", str(tmp_path / "venv"), "--pose-venv", str(tmp_path / "venv"),
                    "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["tracked_images"] == ["a.png"]
    assert data["baseline"]["skipped"]
    assert str(tmp_path).replace("\\", "/") not in text.replace("\\\\", "/") and str(tmp_path) not in text
