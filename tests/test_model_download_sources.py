"""출처 고정·원본 불일치 차단·공개 표시 파일을 CPU에서 확인."""
import json
from pathlib import Path
import pytest
from genai_lab.app.model_download_manifest import SOURCES, ROOT, DownloadError, catalogue, public_marker, source_url
from genai_lab.app.model_download import install_files


def config():
    return json.loads(SOURCES.read_text(encoding="utf-8"))


def test_publisher_changes_only_two_payloads(tmp_path):
    before = catalogue()
    value = config()
    value["publisher"].update(repo_id="example/release", revision="a" * 40)
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    after = catalogue(path)
    changes = [b for a, b in zip(before["files"], after["files"]) if a != b]
    assert len(changes) == 18
    assert {r["component"] for r in changes} == {"flux_nf4", "style_lora"}
    assert all("example/release/resolve/" + "a" * 40 in r["url"] for r in changes)


def test_unverified_original_never_uses_publisher(tmp_path):
    value = config()
    value["publisher"].update(repo_id="example/release", revision="a" * 40)
    entry = next(iter(value["origins"]["see_through_code"]["files"].values()))
    entry.update(verified=False, evidence="mismatch")
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    blocked = [r for r in catalogue(path)["files"] if r.get("source_status") == "mismatch"]
    assert blocked
    assert all(r["component"] == "see_through_code" and r["url"] is None for r in blocked)
    with pytest.raises(DownloadError, match="원본 대조 불일치"):
        install_files(tmp_path / "models", blocked, opener=lambda *args: pytest.fail("네트워크 금지"))


def test_all_originals_are_pinned_in_single_config():
    value = config()
    for component in value["origins"].values():
        assert len(component["revision"]) == 40

    for row in catalogue()["files"]:
        if row["component"] in value["origins"] and row.get("url"):
            assert value["origins"][row["component"]]["revision"] in row["url"]


def test_public_marker_has_no_local_conversion_history():
    value = config()
    spec = json.loads((ROOT / "configs/flux_nf4_model_files.json").read_text(encoding="utf-8"))
    marker = public_marker(spec, value)
    data = json.loads(marker)
    assert data["files"] == spec["files"]
    assert len(data["revision"]) == 40
    assert "source_files" not in data and b":\\" not in marker and b"/home/" not in marker
    assert data["source"] == "black-forest-labs/FLUX.2-klein-4B"


def test_bad_revision_is_not_a_moving_download():
    value = config()
    with pytest.raises(DownloadError):
        source_url(value, dict(provider="huggingface", repo_id="a/b", revision="main"), "file.bin")


def test_upload_copy_rejects_wrong_source_and_preserves_it(tmp_path):
    from scripts.prepare_hf_upload import copy_checked
    home, out = tmp_path / "home", tmp_path / "out"
    home.mkdir()
    (home / "model").write_bytes(b"original")
    with pytest.raises(ValueError, match="설치본 확인값"):
        copy_checked(home, out, "model", dict(size=8, sha256="0" * 64))

    assert (home / "model").read_bytes() == b"original"
    assert not out.exists()


def test_upload_never_overwrites_existing_folder(tmp_path):
    from scripts.prepare_hf_upload import prepare
    (tmp_path / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="이미"):
        prepare(tmp_path / "home", tmp_path)

    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "keep"

def test_public_text_allows_https_but_not_pc_path_or_email():
    from scripts.prepare_hf_upload import validate_public_text
    validate_public_text("https://huggingface.co/example/model")
    for text in ("D:/private/model", "/home/private/model", "somebody" + "@" + "example.test"):
        with pytest.raises(ValueError):
            validate_public_text(text)


def test_verified_code_download_retains_installed_manifest_contract():
    value = catalogue()
    code = [r for r in value["files"] if r["component"] == "see_through_code"]
    assert len(code) == 324 and all(r["url"] for r in code)
    assert sum(r.get("transform") == "lf_to_crlf" for r in code) == 227
    models = json.loads((ROOT / "configs/model_home_files.json").read_text(encoding="utf-8"))
    expected = next(c for c in models["components"] if c["key"] == "see_through_code")["files"]
    assert [(r["path"], r["size"], r["sha256"]) for r in code] == [
        (r["path"], r["size"], r["sha256"]) for r in expected
    ]
