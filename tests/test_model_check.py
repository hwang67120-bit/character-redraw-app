"""필수 모델 공통 검사(D-172): 준비 화면과 실제 실행이 같은 검사, 누락은 성공이 아니다, 안내는 모델·위치·할 일."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from genai_lab.core import model_check

ROOT = Path(__file__).resolve().parents[1]


def tiny_home(tmp_path):
    """작은 가짜 모델 폴더 + 그에 맞는 목록(실제 배치와 같은 상대 위치)."""
    files = {"wd_tagger": "hf/models--SmilingWolf--wd-vit-tagger-v3/snapshots/x/model.onnx",
             "anime_seg": "hf/models--skytnt--anime-seg/snapshots/x/isnetis.onnx",
             "dwpose": "dwpose/checkpoints/yolox_l.onnx",
             "head_detection": "head-detection/hub/models--deepghs--anime_head_detection/snapshots/x/model.onnx",
             "head_segmentation": "hf/models--24yearsold--l2d_sam_iter2/snapshots/x/checkpoint-18000.pt",
             "see_through_code": "tools/see-through/modules/semanticsam.py"}
    folders = {"wd_tagger": "hf/models--SmilingWolf--wd-vit-tagger-v3", "anime_seg": "hf/models--skytnt--anime-seg",
               "dwpose": "dwpose/checkpoints", "head_detection": "head-detection/hub/models--deepghs--anime_head_detection",
               "head_segmentation": "hf/models--24yearsold--l2d_sam_iter2", "see_through_code": "tools/see-through"}
    home = tmp_path / "home"
    components = []
    for key, rel in files.items():
        path = home / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(key.encode() * 10)
        components.append(dict(key=key, folder=folders[key], missing_message="x",
                               files=[dict(path=rel, size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())]))

    manifest = tmp_path / "model_home_files.json"
    manifest.write_text(json.dumps(dict(components=components)), encoding="utf-8")
    runtime = SimpleNamespace(model_cache=home / "hf", pose_models=home / "dwpose/checkpoints", head_cache=home / "head-detection/hub",
                              head_semantic_repo=home / "tools/see-through", head_semantic_checkpoint=home / files["head_segmentation"])
    qwen_root = home / "qwen/Qwen-Image-Edit-2511"
    (qwen_root / "vae").mkdir(parents=True)
    (qwen_root / "vae/config.json").write_text("{}", encoding="utf-8")
    qwen_manifest = tmp_path / "qwen_model_files.json"
    qwen_manifest.write_text(json.dumps(dict(files={"vae/config.json": "0" * 64})), encoding="utf-8")
    gguf = home / "qwen/model.gguf"
    gguf.write_bytes(b"g")
    settings = SimpleNamespace(model_root=str(qwen_root), gguf_file=str(gguf), artifact_manifest=str(qwen_manifest))
    return home, manifest, runtime, settings, files


def test_complete_folder_passes_for_both_flows(tmp_path):
    home, manifest, runtime, settings, _ = tiny_home(tmp_path)
    for flow in ("outfit", "staging"):
        result = model_check.check_models(runtime, settings, flow, manifest_path=manifest)
        assert result["ok"] and not result["problems"]


def test_missing_wd_tagger_stops_with_model_location_and_action(tmp_path):
    home, manifest, runtime, settings, files = tiny_home(tmp_path)
    (home / files["wd_tagger"]).unlink()
    result = model_check.check_models(runtime, settings, "staging", manifest_path=manifest)
    assert not result["ok"] and result["problems"][0]["component"] == "wd_tagger" and result["problems"][0]["problem"] == "없음"
    text = model_check.message(result)
    assert "WD 태거" in text and str(home / files["wd_tagger"]) in text and "확인한 위치" in text and "할 일" in text


def test_size_and_hash_differences_are_reported_and_deep_only_hashes(tmp_path, monkeypatch):
    import genai_lab.core.qwen_pose_settings as qps
    monkeypatch.setattr(qps, "validate_model_files", lambda settings: None)          # Qwen SHA 대조는 기존 함수 몫(여기선 분석 모델만)
    home, manifest, runtime, settings, files = tiny_home(tmp_path)
    (home / files["dwpose"]).write_bytes(b"short")
    assert model_check.check_models(runtime, settings, "staging", manifest_path=manifest)["problems"][0]["problem"] == "크기 다름"
    home2, manifest2, runtime2, settings2, files2 = tiny_home(tmp_path / "b")
    data = (home2 / files2["see_through_code"]).read_bytes()
    (home2 / files2["see_through_code"]).write_bytes(bytes(reversed(data)))         # 크기는 같고 내용만 다름
    assert model_check.check_models(runtime2, settings2, "staging", manifest_path=manifest2)["ok"]       # 빠른 검사는 크기까지
    deep = model_check.check_models(runtime2, settings2, "staging", deep=True, manifest_path=manifest2)
    assert any(p["problem"] == "SHA 다름" and p["component"] == "see_through_code" for p in deep["problems"])


def test_missing_qwen_files_and_gguf_are_reported(tmp_path):
    home, manifest, runtime, settings, _ = tiny_home(tmp_path)
    Path(settings.gguf_file).unlink()
    (Path(settings.model_root) / "vae/config.json").unlink()
    result = model_check.check_models(runtime, settings, "outfit", manifest_path=manifest)
    assert {p["path"] for p in result["problems"]} == {
        settings.gguf_file, str(Path(settings.model_root) / "vae/config.json")
    }
    with pytest.raises(model_check.MissingModelFiles, match="이미지 생성 모델"):
        if not result["ok"]:
            raise model_check.MissingModelFiles(result)


def test_outfit_flow_needs_more_models_than_staging():
    assert set(model_check.FLOWS["staging"]) < set(model_check.FLOWS["outfit"])
    assert {"anime_seg", "head_detection"} <= set(model_check.FLOWS["outfit"]) - set(model_check.FLOWS["staging"])


@pytest.mark.skipif(not __import__("genai_lab.infra.local_paths", fromlist=["x"]).dev_path("genai_cache", "huggingface").is_dir(),
                    reason="개발용 지역 설정(local.dev.json)의 모델 캐시가 있을 때만 — 없으면 건너뜀(통과로 치지 않음)")
def test_this_development_pc_passes_the_quick_check_with_its_existing_paths():
    from genai_lab.core.qwen_pose_settings import QwenPoseSettings
    from genai_lab.app.studio_generation import StudioRuntime
    runtime = StudioRuntime()
    settings = QwenPoseSettings.load(runtime.qwen_settings)
    for flow in ("outfit", "staging"):
        result = model_check.check_models(runtime, settings, flow)
        assert result["ok"], model_check.message(result)


def test_tagger_failure_is_not_turned_into_empty_tags(tmp_path, monkeypatch):
    from PIL import Image
    from genai_lab.ui import studio_free_generation as free_ui
    picture = tmp_path / "c.png"
    Image.new("RGB", (8, 8), "white").save(picture)
    runtime = SimpleNamespace(model_cache=tmp_path / "hf")
    monkeypatch.setattr(free_ui, "measure_result_scores", lambda image, rt: None)          # 태거를 불러오지 못함
    with pytest.raises(RuntimeError, match="WD 태거"):
        free_ui.analyze_base(picture, runtime)

    monkeypatch.setattr(free_ui, "measure_result_scores", lambda image, rt: {})            # 태거는 돌았고 태그가 없음 = 정상
    assert free_ui.analyze_base(picture, runtime)["character_scores"] == {}


def test_generate_stops_before_any_analysis_when_models_are_missing(monkeypatch, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("GENAI_STUDIO_DEVELOPER", raising=False)
    from PySide6.QtWidgets import QApplication
    from genai_lab.app import qwen_outfit_edit, studio_generation
    from genai_lab.ui import studio_free_generation as free_ui
    QApplication.instance() or QApplication([])
    from gui_main import GenAILabWindow
    window = GenAILabWindow()
    window.studio.output_root = tmp_path / "runs"
    picture = tmp_path / "c.png"
    from PIL import Image
    Image.new("RGB", (8, 8), "white").save(picture)
    window.style_path = str(picture)
    window.studio.product.adult_check.setChecked(True)                  # 성인 확인(D-227)
    monkeypatch.setattr(qwen_outfit_edit, "load_qwen_settings", lambda path: object())
    missing = dict(
        ok=False,
        problems=[dict(component="wd_tagger", label="x", path="P", problem="없음")],
        locations={"wd_tagger": "L"}
    )
    monkeypatch.setattr(
        model_check,
        "require_flux_models",
        lambda *a, **k: (_ for _ in ()).throw(model_check.MissingModelFiles(missing))
    )  # D-222
    monkeypatch.setattr(free_ui, "analyze_base", lambda *a, **k: pytest.fail("모델이 없으면 분석을 시작하지 않는다"))
    monkeypatch.setattr(studio_generation, "analyze_inputs", lambda *a, **k: pytest.fail("모델이 없으면 분석을 시작하지 않는다"))
    failures = []
    monkeypatch.setattr(window.studio, "fail", lambda error, details="": failures.append(error))
    window.studio.product.start()
    assert len(failures) == 1 and isinstance(failures[0], model_check.MissingModelFiles) and "할 일" in str(failures[0])
    assert window.studio.task is None
    window.close()


def test_flux_check_needs_the_style_lora(tmp_path):
    # D-236: 그림체 LoRA 한 파일도 FLUX 검사에 — 없음·크기 다름, 깊은 검사는 SHA까지
    root = tmp_path / "flux"
    (root / "a").mkdir(parents=True)
    (root / "a" / "x.bin").write_bytes(b"12345")
    lora = tmp_path / "lora.safetensors"
    manifest = tmp_path / "flux.json"
    manifest.write_text(json.dumps(dict(files={"a/x.bin": 5}, style_lora=dict(size=3, sha256=hashlib.sha256(b"abc").hexdigest()))),
                        encoding="utf-8")
    check = lambda deep=False: model_check._check_flux({}, root, manifest, lora=lora, deep=deep)
    assert [p["problem"] for p in check()] == ["없음"]
    lora.write_bytes(b"abcd")
    assert [p["problem"] for p in check()] == ["크기 다름"]
    lora.write_bytes(b"abd")
    assert check() == [] and [p["problem"] for p in check(deep=True)] == ["SHA 다름"]
    lora.write_bytes(b"abc")
    assert check(deep=True) == []


def test_flux_manifest_lists_the_installed_style_lora():
    spec = json.loads((ROOT / "configs" / "flux_model_files.json").read_text(encoding="utf-8"))["style_lora"]
    assert spec["size"] == 66866416 and len(spec["sha256"]) == 64 and spec["weight"] == 1.0


def test_optional_hand_detection_is_reported_but_never_blocks(tmp_path, monkeypatch):
    """손 검출(배포 단계 6번 라): 목록에 있고 확인하지만, 없어도 시작을 막지 않는다(FLUX 흐름은 손 검출 없이도 생성)."""
    home, manifest, runtime, settings, files = tiny_home(tmp_path)
    rel = "head-detection/hub/models--deepghs--anime_hand_detection/snapshots/x/hand_detect_v1.0_s/model.onnx"
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"hand" * 10)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["components"].append(dict(key="hand_detection", folder="head-detection/hub/models--deepghs--anime_hand_detection",
                                   optional=True, missing_message="x",
                                   files=[dict(path=rel, size=40, sha256=hashlib.sha256(b"hand" * 10).hexdigest())]))
    manifest.write_text(json.dumps(data), encoding="utf-8")
    runtime.hand_cache = home / "head-detection/hub"
    monkeypatch.setattr(model_check, "FLOWS", dict(model_check.FLOWS, flux=("wd_tagger",)))   # FLUX 본체 검사는 이 시험 범위 밖
    ok = model_check.check_models(runtime, settings, "flux", deep=True, manifest_path=manifest)
    assert ok["ok"] and ok["optional_problems"] == [] and ok["locations"]["hand_detection"].endswith("models--deepghs--anime_hand_detection")
    path.write_bytes(b"other" * 8)                     # 같은 크기, 다른 내용
    changed = model_check.check_models(runtime, settings, "flux", deep=True, manifest_path=manifest)
    assert changed["ok"] and [p["problem"] for p in changed["optional_problems"]] == ["SHA 다름"]
    path.unlink()
    missing = model_check.check_models(runtime, settings, "flux", manifest_path=manifest)
    assert missing["ok"] and missing["problems"] == [] and missing["optional_problems"][0]["problem"] == "없음"


def test_real_manifest_lists_both_detectors_with_source_and_revision():
    data = json.loads((ROOT / "configs" / "model_home_files.json").read_text(encoding="utf-8"))
    by_key = {c["key"]: c for c in data["components"]}
    assert by_key["head_detection"]["revision"] == "06604feee81983792a57c21081e539c0ae229833"
    hand = by_key["hand_detection"]
    assert hand["source"] == "deepghs/anime_hand_detection" and hand["revision"] == "dba2c5bec15fcee9ac4909b244a84e8783cf46a2"
    assert hand["optional"] is True and "hand_detection" in model_check.OPTIONAL["flux"] and "hand_detection" not in model_check.FLOWS["flux"]
    onnx = next(f for f in hand["files"] if f["path"].endswith("model.onnx"))
    assert onnx["size"] == 44583229 and onnx["sha256"] == "408750ad39645fcdc0c5e774aa45a73941b2e785fc5611fb7d3d9790a41899c0"
