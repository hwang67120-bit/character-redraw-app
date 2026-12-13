"""FLUX 본체의 두 형식(원본 / 미리 4비트로 줄인 저장본)을 앱이 고르고 검사하는 규칙(메모리 단계 2026-11-11).
저장본 폴더가 있으면 저장본을 쓰고, 깨졌으면 멈춘다 — 원본으로 조용히 넘어가지 않는다."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from genai_lab.infra import flux_model_format as fmt
from genai_lab.core import model_check
from genai_lab.infra import model_home

ROOT = Path(__file__).resolve().parents[1]


def make_folder(root, quantized=(False, False), marker=False, payload=b"weights"):
    for name, flag in zip(fmt.QUANTIZED, quantized):
        (root / name).mkdir(parents=True)
        (root / name / "config.json").write_text(
            json.dumps(dict(quantization_config=dict(load_in_4bit=True)) if flag else {}), encoding="utf-8"
        )
        (root / name / "model.safetensors").write_bytes(payload)

    if marker:
        files = {
            name: dict(size=size, sha256=hashlib.sha256((root / name).read_bytes()).hexdigest())
            for name, size in fmt.file_sizes(root).items()
        }
        (root / fmt.MARKER).write_text(json.dumps(dict(files=files)), encoding="utf-8")

    return root


def test_choice_prefers_a_complete_saved_copy_and_never_falls_back_from_a_broken_one(tmp_path):
    original = make_folder(tmp_path / "original")
    assert fmt.choose_flux_model(original, tmp_path / "absent") == (original, "quantize_at_load")
    assert fmt.choose_flux_model(original, None) == (original, "quantize_at_load")
    saved = make_folder(tmp_path / "saved", (True, True), marker=True)
    assert fmt.choose_flux_model(original, saved) == (saved, "prequantized")
    assert fmt.choose_flux_model(tmp_path / "no-original", saved) == (saved, "prequantized")       # 배포판: 저장본만 있다
    broken = make_folder(tmp_path / "broken", (True, False), marker=True)
    with pytest.raises(fmt.ModelFolderError):
        fmt.choose_flux_model(original, broken)                                                    # 원본이 멀쩡해도 넘어가지 않는다

    (tmp_path / "empty").mkdir()
    with pytest.raises(fmt.ModelFolderError):
        fmt.choose_flux_model(original, tmp_path / "empty")                                        # 빈 저장본 폴더도 마찬가지


def test_detect_mode_and_require_mode(tmp_path):
    original = make_folder(tmp_path / "original")
    saved = make_folder(tmp_path / "saved", (True, True), marker=True)
    assert fmt.detect_mode(original) == "quantize_at_load" and fmt.detect_mode(saved) == "prequantized"
    assert fmt.detect_mode(tmp_path / "missing") == "quantize_at_load"          # 없는 폴더는 모델 검사와 읽기 단계가 알린다
    with pytest.raises(fmt.ModelFolderError):
        fmt.detect_mode(make_folder(tmp_path / "config-only", (True, True)))    # 표시 없이 줄어 있기만 한 폴더

    with pytest.raises(fmt.ModelFolderError):
        fmt.require_mode(saved, "quantize_at_load")

    with pytest.raises(fmt.ModelFolderError):
        fmt.require_mode(original, "prequantized")

    (saved / "transformer" / "model.safetensors").write_bytes(b"weights-changed-size")
    with pytest.raises(fmt.ModelFolderError, match="크기 다름"):
        fmt.require_mode(saved, "prequantized")


def test_request_paths_pick_the_saved_copy_from_the_model_home(tmp_path, monkeypatch):
    from genai_lab.app.style_redraw_pipeline import request_paths
    runtime = SimpleNamespace(
        model_cache=tmp_path / "hf", head_semantic_repo=tmp_path / "repo", head_semantic_checkpoint=tmp_path / "ckpt"
    )
    home = tmp_path / "home"
    make_folder(home / model_home.LAYOUT["flux_model"])
    monkeypatch.setenv(model_home.ENV, str(home))
    paths = request_paths(runtime)
    assert paths["flux_model"] == str(home / model_home.LAYOUT["flux_model"]) and paths["flux_model_format"] == "quantize_at_load"
    assert "flux_model_nf4" not in paths
    saved = make_folder(home / model_home.LAYOUT["flux_model_nf4"], (True, True), marker=True)
    paths = request_paths(runtime)
    assert paths["flux_model"] == str(saved) and paths["flux_model_format"] == "prequantized"
    (saved / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")              # 저장본이 깨짐
    with pytest.raises(fmt.ModelFolderError):
        request_paths(runtime)

    explicit = request_paths(
        runtime, dict(flux_model=home / model_home.LAYOUT["flux_model"])
    )  # 시험이 폴더를 직접 고르면 그 폴더의 형식
    assert explicit["flux_model_format"] == "quantize_at_load"


def write_manifests(tmp_path, saved):
    original_manifest = tmp_path / "flux.json"
    original_manifest.write_text(json.dumps(dict(files={"transformer/config.json": 2, "text_encoder/config.json": 2,
                                                        "transformer/model.safetensors": 7, "text_encoder/model.safetensors": 7})), encoding="utf-8")
    nf4_manifest = tmp_path / "nf4.json"
    nf4_manifest.write_text(
        json.dumps(dict(files=json.loads((saved / fmt.MARKER).read_text(encoding="utf-8"))["files"])), encoding="utf-8"
    )
    return original_manifest, nf4_manifest


def test_model_check_checks_whichever_folder_the_app_will_use(tmp_path):
    original = make_folder(tmp_path / "original")
    saved = make_folder(tmp_path / "saved", (True, True), marker=True)
    original_manifest, nf4_manifest = write_manifests(tmp_path, saved)

    def check(root, saved_copy, deep=False):
        locations = {}
        problems = model_check._check_flux(locations, root, original_manifest, lora=tmp_path / "unused.safetensors", deep=deep,
                                           saved_copy=saved_copy, nf4_manifest_path=nf4_manifest)
        return problems, locations["flux"]

    assert check(original, None) == ([], str(original))
    assert check(original, tmp_path / "absent") == ([], str(original))
    assert check(original, saved, deep=True) == ([], str(saved))                               # 저장본이 있으면 저장본을 검사한다
    assert check(tmp_path / "no-original", saved) == ([], str(saved))                          # 원본이 없어도 된다(배포판)
    (saved / "transformer" / "model.safetensors").write_bytes(b"weightX")                      # 크기는 같고 내용만 다름
    assert check(original, saved)[0] == []
    problems, _ = check(original, saved, deep=True)
    assert [p["problem"] for p in problems] == ["SHA 다름"] and problems[0]["path"].endswith("model.safetensors")
    (saved / "transformer" / "model.safetensors").unlink()                                     # 파일이 빠짐 → 형식 검사에서 멈춘다
    problems, location = check(original, saved)
    assert len(problems) == 1 and problems[0]["problem"].startswith("모델 폴더 형식이 맞지 않음") and location == str(saved)


def test_installed_manifest_describes_the_verified_saved_copy():
    manifest = json.loads((ROOT / "configs" / "flux_nf4_model_files.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert manifest["format"] == "bitsandbytes_4bit_nf4_double_quant_bfloat16" and manifest["quantized"] == list(fmt.QUANTIZED)
    assert fmt.MARKER not in files and all(len(row["sha256"]) == 64 and row["size"] >= 0 for row in files.values())
    assert {"transformer/config.json", "text_encoder/config.json", "vae/config.json", "model_index.json"} <= set(files)
    assert sum(row["size"] for row in files.values()) == manifest["total_bytes"] and 4.0 < manifest["total_bytes"] / 2**30 < 5.0
    original = json.loads((ROOT / "configs" / "flux_model_files.json").read_text(encoding="utf-8"))
    assert manifest["style_lora"] == original["style_lora"] and manifest["revision"] == original["revision"]
    from genai_lab.app import model_setup
    assert set(model_setup.manifest_fingerprint()) == {"model_home_files", "flux_model_files", "flux_nf4_model_files"}


def test_worker_reads_each_format_its_own_way_and_refuses_a_mismatch():
    """작업 프로세스의 읽기 분기(코드 확인 — 실제 읽기는 GPU 확인에서): 저장본은 양자화 설정 없이, 원본은 지금처럼."""
    source = (ROOT / "genai_lab" / "app" / "workers" / "style_redraw_worker.py").read_text(encoding="utf-8")
    body = source[source.index("def load_flux_pipeline("):]  # 모델 읽기는 load_flux_pipeline(리팩터링 1단계), 그 뒤에 generate_flux
    check = body.index('require_mode(req["flux_model"], model_format)')
    saved_branch = body.index('if model_format == "prequantized":')
    first_load = body.index("Flux2KleinPipeline.from_pretrained(", saved_branch)
    second_load = body.index("Flux2KleinPipeline.from_pretrained(", first_load + 1)
    assert check < saved_branch < first_load < second_load < body.index("pipe.load_lora_weights(")
    assert "quantization_config" not in body[first_load:body.index("else:", first_load)]          # 저장본은 그대로 읽는다
    assert "quantization_config=quant" in body[second_load:body.index("pipe.load_lora_weights(")]
    assert 'req.get("flux_model_format", "quantize_at_load")' in body and "format=model_format" in body
