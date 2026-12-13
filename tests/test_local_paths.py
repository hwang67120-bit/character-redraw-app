"""개발용 지역 설정(genai_lab/infra/local_paths.py): 있으면 그 경로, 없으면 지어내지 않음, 설정 파일 자리 표시 펼치기."""
import json
from pathlib import Path

import pytest

from genai_lab.infra import local_paths

ROOT = Path(__file__).resolve().parents[1]


def use(tmp_path, monkeypatch, values):
    path = tmp_path / "local.dev.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.setenv(local_paths.ENV, str(path))
    return path


def test_dev_paths_join_with_slashes_exactly(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, {"genai_cache": "X:/dev-cache"})
    assert local_paths.dev_str("genai_cache", "huggingface") == "X:/dev-cache/huggingface"
    assert local_paths.dev_str("genai_cache", "huggingface", "models--a/b.pt") == "X:/dev-cache/huggingface/models--a/b.pt"
    assert local_paths.dev_str("genai_cache") == "X:/dev-cache"
    assert local_paths.dev_path("genai_cache", "models/x") == Path("X:/dev-cache/models/x")
    assert local_paths.configured("genai_cache") and not local_paths.configured("proportion_sketch_root")


def test_missing_settings_never_invent_a_path(tmp_path, monkeypatch):
    monkeypatch.setenv(local_paths.ENV, str(tmp_path / "none.json"))
    value = local_paths.dev_str("genai_cache", "huggingface")
    assert value == f"{local_paths.UNSET}/genai_cache/huggingface" and not Path(value).exists()
    assert local_paths.dev_path("proportion_sketch_root") == Path(local_paths.UNSET) / "proportion_sketch_root"


@pytest.mark.parametrize("content, message", [
    ("not json", "JSON이 아닙니다"),
    ("[]", "항목 묶음"),
    ('{"unknown": "X:/a"}', "모르는 항목"),
    ('{"genai_cache": "relative/path"}', "절대 경로"),
])
def test_bad_settings_file_gives_clear_error(tmp_path, monkeypatch, content, message):
    path = tmp_path / "local.dev.json"
    path.write_text(content, encoding="utf-8")
    monkeypatch.setenv(local_paths.ENV, str(path))
    with pytest.raises(ValueError, match=message):
        local_paths.settings()


def test_unknown_key_is_a_programming_error():
    with pytest.raises(KeyError):
        local_paths.dev_str("not_a_key")


def test_expand_nested_values(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, {"genai_cache": "X:/dev-cache"})
    value = {"a": "${genai_cache}/huggingface", "b": ["${genai_cache}/models/m", 3], "c": {"d": "plain"}, "e": None}
    assert local_paths.expand(value) == {"a": "X:/dev-cache/huggingface", "b": ["X:/dev-cache/models/m", 3],
                                         "c": {"d": "plain"}, "e": None}


def test_configs_use_placeholders_and_load_yaml_expands_them(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, {"genai_cache": "X:/dev-cache"})
    for name in ("animagine.yaml", "base.yaml", "qwen_edit_settings.json"):
        text = (ROOT / "configs" / name).read_text(encoding="utf-8")
        assert "${genai_cache}" in text and "genai-cache" not in text

    import run
    config = run.load_yaml(ROOT / "configs" / "base.yaml")
    assert config["model"]["cache_dir"] == "X:/dev-cache/huggingface"


def test_example_file_is_tracked_shape_and_real_file_is_ignored():
    example = json.loads((ROOT / "local.dev.example.json").read_text(encoding="utf-8"))
    assert set(example) <= local_paths.KEYS
    manifest = ROOT / "EXPORT_MANIFEST.json"
    if manifest.is_file():
        records = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        assert "local.dev.json" not in {item["path"] for item in records}
        assert not (ROOT / "local.dev.json").exists()
    else:
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        assert "local.dev.json" in ignore
