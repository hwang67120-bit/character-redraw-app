"""FLUX 미리 줄여 저장하기 도구(scripts/flux_prequantize.py)의 GPU 없이 볼 수 있는 부분:
폴더 방식 판별(어중간한 폴더는 어느 방식으로도 읽지 않음), 파일 목록, 그림 비교(빠짐·겹침·읽기 실패는 '같음'이 아님)."""
import json
import runpy
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
tool = runpy.run_path(str(ROOT / "scripts" / "flux_prequantize.py"))


def make_model(root, quantized=(False, False), marker=False, record_files=True):
    """quantized: (transformer, text_encoder) config에 양자화 설정을 넣을지. marker: 표시 파일(파일 목록 포함)을 쓸지."""
    for name, flag in zip(("transformer", "text_encoder"), quantized):
        (root / name).mkdir(parents=True)
        (root / name / "config.json").write_text(
            json.dumps(dict(quantization_config=dict(load_in_4bit=True)) if flag else {}), encoding="utf-8"
        )

    if marker:
        files = tool["list_files"](root, with_sha=False) if record_files else {}
        (root / tool["MARKER"]).write_text(json.dumps(dict(files=files)), encoding="utf-8")

    return root


def test_only_complete_folders_count_as_saved_or_original(tmp_path):
    is_prequantized, is_original = tool["is_prequantized"], tool["is_original"]
    saved = make_model(tmp_path / "saved", (True, True), marker=True)
    original = make_model(tmp_path / "original")
    marker_only = make_model(tmp_path / "marker-only", (False, False), marker=True)          # 표시만 있고 config는 원본
    half = make_model(tmp_path / "half", (True, False), marker=True)                          # 한 부품만 줄어 있음
    no_marker = make_model(tmp_path / "no-marker", (True, True))
    assert is_prequantized(saved) and not is_original(saved)
    assert is_original(original) and not is_prequantized(original)
    for folder in (marker_only, half, no_marker, tmp_path / "missing"):                      # 어중간한 폴더는 둘 다 아니다
        assert not is_prequantized(folder) and not is_original(folder), folder.name


def test_require_mode_never_lets_a_broken_saved_copy_pass_as_original(tmp_path):
    require_mode, error = tool["require_mode"], tool["ModelFolderError"]
    saved = make_model(tmp_path / "saved", (True, True), marker=True)
    original = make_model(tmp_path / "original")
    assert require_mode(saved, "prequantized")["marker"] is True and require_mode(original, "quantize_at_load")["marker"] is False
    for folder in (make_model(tmp_path / "marker-only", (False, False), marker=True), make_model(tmp_path / "half", (True, False), marker=True),
                   make_model(tmp_path / "no-marker", (True, True))):
        for mode in tool["MODES"]:
            with pytest.raises(error):
                require_mode(folder, mode)

    with pytest.raises(error):
        require_mode(saved, "quantize_at_load")           # 저장본을 원본 방식으로 읽지 않는다

    with pytest.raises(error):
        require_mode(original, "prequantized")

    with pytest.raises(error):
        require_mode(original, "something_else")


def test_saved_copy_must_match_its_recorded_files(tmp_path):
    require_mode, error = tool["require_mode"], tool["ModelFolderError"]
    saved = make_model(tmp_path / "saved", (True, True), marker=True)
    (saved / "transformer" / "weights.bin").write_bytes(b"added later")
    with pytest.raises(error, match="기록에 없는 파일"):
        require_mode(saved, "prequantized")

    (saved / "transformer" / "weights.bin").unlink()
    (saved / "text_encoder" / "config.json").write_text(
        json.dumps(dict(quantization_config=dict(load_in_4bit=True), extra=1)), encoding="utf-8"
    )
    with pytest.raises(error, match="크기 다름"):
        require_mode(saved, "prequantized")

    with pytest.raises(error, match="파일 목록이 없습니다"):
        require_mode(make_model(tmp_path / "no-list", (True, True), marker=True, record_files=False), "prequantized")


def test_loading_a_broken_saved_copy_stops_before_any_model_is_read(tmp_path, monkeypatch):
    """B 단계에서 저장본이 어중간하면 원본 읽기(다시 줄이기)로 넘어가지 않고 멈춘다 — 모델 읽기 함수가 불리지 않는다."""
    called = []

    class Pipeline:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            called.append((args, kwargs))
            raise AssertionError("모델을 읽으면 안 된다")

    fake_torch = types.SimpleNamespace(bfloat16="bf16", cuda=types.SimpleNamespace(
        set_per_process_memory_fraction=lambda *a: called.append("cap"), reset_peak_memory_stats=lambda: None,
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=8 * 2**30)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(Flux2KleinPipeline=Pipeline))
    monkeypatch.setitem(
        sys.modules, "diffusers.quantizers", types.SimpleNamespace(PipelineQuantizationConfig=lambda **kw: kw)
    )
    broken = make_model(tmp_path / "broken", (True, False), marker=True)
    for mode in tool["MODES"]:
        with pytest.raises(tool["ModelFolderError"]):
            tool["load_pipeline"](broken, tmp_path / "lora.safetensors", mode)

    assert called == []                                    # GPU 상한 설정조차 하기 전에 멈췄다


def test_settings_match_the_app():
    """앱과 값이 다르면 비교가 무의미하다 — 앱 상수와 맞는지 본다."""
    from genai_lab.core import style_redraw_flux as flux
    from genai_lab.app.workers import style_redraw_worker as worker
    assert tool["MEMORY_CAP_GIB"] == worker.MEMORY_CAP_GIB and tuple(tool["OUTPUT_SIZE"]) == tuple(flux.OUTPUT_SIZE)
    assert tool["STEPS"] == flux.STEPS and tool["GUIDANCE"] == flux.GUIDANCE and tool["MAX_SEQUENCE_LENGTH"] == flux.MAX_SEQUENCE_LENGTH
    source = (ROOT / "genai_lab" / "app" / "workers" / "style_redraw_worker.py").read_text(encoding="utf-8")
    for text in ('"load_in_4bit": True', '"bnb_4bit_quant_type": "nf4"', '"bnb_4bit_use_double_quant": True',
                 '"bnb_4bit_compute_dtype": torch.bfloat16', 'components_to_quantize=["transformer", "text_encoder"]'):
        assert text in source, text

    assert tool["QUANT_KWARGS"] == dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    assert tool["QUANTIZED"] == ("transformer", "text_encoder")


def test_convert_applies_the_gpu_cap_before_loading_anything():
    """변환도 그리기와 같은 GPU 예약 상한 안에서 한다(코드 순서 확인 — 실제 변환은 GPU 실행에서)."""
    source = (ROOT / "scripts" / "flux_prequantize.py").read_text(encoding="utf-8")
    body = source[source.index("def convert(source, target):"):source.index("def apply_memory_cap():")]
    assert body.index("apply_memory_cap()") < body.index("Flux2Transformer2DModel.from_pretrained") < body.index(
        "Qwen3ForCausalLM.from_pretrained"
    )
    assert body.index('require_mode(source, "quantize_at_load")') < body.index("apply_memory_cap()")
    assert body.index('record["peak_reserved_gib"] > MEMORY_CAP_GIB') < body.index("(target / MARKER).write_text") < body.index('require_mode(target, "prequantized")')


def test_file_list_has_sizes_and_sha_and_skips_the_marker(tmp_path):
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "config.json").write_bytes(b"abc")
    (tmp_path / tool["MARKER"]).write_text("{}", encoding="utf-8")
    rows = tool["list_files"](tmp_path)
    assert rows == {
        "vae/config.json": dict(size=3, sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    }
    assert tool["list_files"](tmp_path, with_sha=False) == {"vae/config.json": dict(size=3)}


def write_draw(folder, mode, colours, prompt="p", error=None):
    """colours: [(seed, 색), …] — 같은 seed를 두 번 넣어 겹침도 만들 수 있다."""
    folder.mkdir()
    rows = []
    for index, (seed, colour) in enumerate(colours):
        image = Image.new("RGB", (8, 8), colour)
        name = f"seed{seed}-{index}.png"
        image.save(folder / name)
        rows.append(dict(seed=seed, file=name, pixel_sha256=tool["pixel_sha256"](image), seconds=1.0))

    record = dict(mode=mode, prompt=prompt, reference_sha256="r", lora_sha256="l", size=[8, 8], steps=4, guidance=1.0,
                  load_seconds=10.0 if mode == "prequantized" else 20.0, peak_reserved_gib=5.2, images=rows)
    if error:
        record["error"] = error

    (folder / "draw.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


BOTH = [(42, (10, 20, 30)), (43, (1, 2, 3))]


def test_compare_reports_identical_and_measures_a_difference(tmp_path):
    compare = tool["compare"]
    a = write_draw(tmp_path / "a", "quantize_at_load", BOTH)
    b = write_draw(tmp_path / "b", "prequantized", BOTH)
    same = compare(a, b, expected_modes=("quantize_at_load", "prequantized"))
    assert same["all_identical"] and same["complete"] and same["problems"] == [] and [row["identical"] for row in same["seeds"]] == [True, True]
    assert same["first"]["mode"] == "quantize_at_load" and same["second"]["load_seconds"] == 10.0
    assert json.loads((b / "compare.json").read_text(encoding="utf-8")) == same
    c = write_draw(tmp_path / "c", "prequantized", [(42, (10, 20, 30)), (43, (1, 2, 7))])
    different = compare(a, c)
    row = next(r for r in different["seeds"] if r["seed"] == 43)
    assert different["complete"] and not different["all_identical"] and row["max_abs_difference"] == 4 and row["changed_pixel_share"] == 1.0
    assert round(row["mean_abs_difference"], 3) == 1.333
    main = tool["main"]
    assert main(["compare", str(a), str(b), "--modes", "quantize_at_load", "prequantized"]) == 0 and main(["compare", str(a), str(c)]) == 2


def test_compare_never_calls_an_incomplete_comparison_identical(tmp_path):
    """코덱스 사전검토(11/11): 한쪽에 seed가 빠져도 '모두 같음'이 되던 문제. 빠짐·겹침·조건·방식·읽기 실패는 모두 불완전(종료 코드 3)."""
    compare, main = tool["compare"], tool["main"]
    a = write_draw(tmp_path / "a", "quantize_at_load", BOTH)
    cases = dict(
        missing=write_draw(tmp_path / "missing", "prequantized", [(42, (10, 20, 30))]),
        duplicate=write_draw(tmp_path / "duplicate", "prequantized", [(42, (10, 20, 30)), (42, (10, 20, 30))]),
        extra=write_draw(tmp_path / "extra", "prequantized", [*BOTH, (44, (9, 9, 9))]),
        other_prompt=write_draw(tmp_path / "other-prompt", "prequantized", BOTH, prompt="other"),
        errored=write_draw(tmp_path / "errored", "prequantized", BOTH, error="peak_reserved_over_cap"))
    for name, folder in cases.items():
        result = compare(a, folder)
        assert not result["all_identical"] and not result["complete"] and result["problems"], name
        assert main(["compare", str(a), str(folder)]) == 3, name

    assert "second_seeds_are_[42]" in compare(a, cases["missing"])["problems"]
    assert "second_duplicate_seeds" in compare(a, cases["duplicate"])["problems"]
    wrong_mode = write_draw(tmp_path / "wrong-mode", "quantize_at_load", BOTH)          # B가 저장본 방식으로 그려지지 않았다
    result = compare(a, wrong_mode, expected_modes=("quantize_at_load", "prequantized"))
    assert not result["all_identical"] and result["problems"] == ["modes_are_quantize_at_load_and_quantize_at_load"]
    assert compare(a, wrong_mode)["all_identical"]                                      # 방식을 묻지 않으면(A↔A2) 같은 그림이다
    unreadable = write_draw(tmp_path / "unreadable", "prequantized", BOTH)
    (unreadable / "seed43-1.png").write_bytes(b"not a png")
    assert any(p.startswith("seed_43_unreadable") for p in compare(a, unreadable)["problems"])
    swapped = write_draw(tmp_path / "swapped", "prequantized", BOTH)                     # 기록 뒤에 그림 파일이 바뀜
    Image.new("RGB", (8, 8), (200, 0, 0)).save(swapped / "seed42-0.png")
    assert "seed_42_file_differs_from_record" in compare(a, swapped)["problems"]


def test_pixel_sha_ignores_file_encoding_but_not_pixels(tmp_path):
    image = Image.new("RGB", (4, 4), (5, 6, 7))
    image.save(tmp_path / "x.png", compress_level=1)
    image.save(tmp_path / "y.png", compress_level=9)
    sha = tool["pixel_sha256"]
    assert sha(Image.open(tmp_path / "x.png")) == sha(Image.open(tmp_path / "y.png")) == sha(image)
    assert sha(Image.new("RGB", (4, 4), (5, 6, 8))) != sha(image)


def test_draw_needs_an_explicit_mode():
    with pytest.raises(SystemExit):
        tool["main"](["draw", "model", "lora", "reference", "out"])


def write_run(folder, model_format, finals, raws=None, record_seeds=None, record=True):
    """앱 실행 폴더 흉내. finals: {seed: 색} — result-seed<seed>.png를 만든다. raws: {seed: 색} — 중간 그림 result-raw-seed<seed>.png.
    record_seeds: generation.json에 적을 후보 seed 목록(기본 = finals의 seed). 파일 없이 기록만 남기거나 겹치게 할 때 쓴다."""
    folder.mkdir(parents=True)
    for seed, colour in finals.items():
        Image.new("RGB", (8, 8), colour).save(folder / f"result-seed{seed}.png")

    for seed, colour in (raws or {}).items():
        Image.new("RGB", (8, 8), colour).save(folder / f"result-raw-seed{seed}.png")

    if record:
        seeds = list(finals) if record_seeds is None else record_seeds
        (folder / "generation.json").write_text(json.dumps(dict(
            model=dict(format=model_format), load_seconds=5.0, peak_reserved_gib=5.2,
            candidates=[dict(seed=seed, file=f"result-seed{seed}.png") for seed in seeds])), encoding="utf-8")

    return folder


THREE = {42: (1, 2, 3), 43: (4, 5, 6), 44: (7, 8, 9)}
RAWS = {42: (9, 9, 9), 43: (8, 8, 8), 44: (7, 7, 7)}


def test_compare_runs_passes_only_three_complete_identical_final_candidates(tmp_path):
    compare_runs, main = tool["compare_runs"], tool["main"]
    a = write_run(tmp_path / "a" / "flux", "quantize_at_load", THREE, RAWS)
    b = write_run(tmp_path / "b" / "flux", "prequantized", THREE, RAWS)
    same = compare_runs(a, b, tmp_path / "same.json", expected_formats=("quantize_at_load", "prequantized"))
    assert same["all_identical"] and same["complete"] and [row["seed"] for row in same["candidates"]] == [42, 43, 44]
    assert same["first"]["format"] == "quantize_at_load" and same["second"]["format"] == "prequantized"
    assert len(same["intermediate"]["compared"]) == 3 and same["intermediate"]["all_identical"]          # 중간 그림은 따로, 참고로
    assert json.loads((tmp_path / "same.json").read_text(encoding="utf-8"))["all_identical"] is True
    assert main(["compare-runs", str(a), str(b), "--formats", "quantize_at_load", "prequantized"]) == 0
    c = write_run(tmp_path / "c" / "flux", "prequantized", {**THREE, 44: (7, 8, 10)}, RAWS)        # 세 장 다 있고 한 장이 다름
    different = compare_runs(a, c)
    assert different["complete"] and not different["all_identical"] and main(["compare-runs", str(a), str(c)]) == 2
    assert [row["seed"] for row in different["candidates"] if not row["identical"]] == [44]
    d = write_run(tmp_path / "d" / "flux", "prequantized", THREE, {**RAWS, 42: (0, 0, 0)})          # 최종은 같고 중간 그림만 다름
    mixed = compare_runs(a, d)
    assert mixed["all_identical"] and not mixed["intermediate"]["all_identical"]                         # 판정은 최종 후보로, 차이는 기록에 남는다


def test_compare_runs_never_passes_an_incomplete_pair(tmp_path):
    """코덱스 사전검토(11/11): 양쪽에서 같은 최종 그림이 빠지거나 중간 그림만 남아도 '완전·동일'로 통과하던 문제. 모두 종료 코드 3."""
    compare_runs, main = tool["compare_runs"], tool["main"]
    a = write_run(tmp_path / "a" / "flux", "quantize_at_load", THREE, RAWS)

    def pair(name, **kwargs):
        return (write_run(tmp_path / f"{name}-1" / "flux", "quantize_at_load", **kwargs),
                write_run(tmp_path / f"{name}-2" / "flux", "prequantized", **kwargs))

    two = {42: THREE[42], 43: THREE[43]}
    cases = dict(
        no_candidates_only_raw=pair("only-raw", finals={}, raws={42: (9, 9, 9)}),                       # 후보 0개, 같은 중간 그림만 있음
        both_miss_the_same_final_file=pair("both-missing-file", finals=two, raws=RAWS, record_seeds=[42, 43, 44]),
        both_record_only_two_seeds=pair("both-two", finals=two, raws=RAWS),
        duplicate_seed=pair("duplicate", finals=THREE, record_seeds=[42, 43, 43]),
        extra_seed=pair("extra", finals={**THREE, 45: (1, 1, 1)}),
        no_record=pair("no-record", finals=THREE, record=False))
    for name, (x, y) in cases.items():
        result = compare_runs(x, y)
        assert not result["complete"] and not result["all_identical"] and result["problems"], name
        assert main(["compare-runs", str(x), str(y)]) == 3, name

    assert "seed_44_final_file_missing_in_first_and_second" in compare_runs(*cases["both_miss_the_same_final_file"])[
        "problems"
    ]
    assert any("candidate_seeds_are_[]" in p for p in compare_runs(*cases["no_candidates_only_raw"])["problems"])
    one_side = write_run(
        tmp_path / "one-side" / "flux", "prequantized", two, RAWS, record_seeds=[42, 43, 44]
    )  # 한쪽만 빠짐
    assert "seed_44_final_file_missing_in_second" in compare_runs(a, one_side)["problems"] and main(["compare-runs", str(a), str(one_side)]) == 3
    broken = write_run(tmp_path / "broken" / "flux", "prequantized", THREE, RAWS)
    (broken / "result-seed43.png").write_bytes(b"not a png")                                                # 깨진 PNG
    assert any(p.startswith("seed_43_final_file_unreadable") for p in compare_runs(a, broken)["problems"])
    assert main(["compare-runs", str(a), str(broken)]) == 3
    same_format = write_run(
        tmp_path / "same-format" / "flux", "quantize_at_load", THREE, RAWS
    )  # B가 저장본 형식으로 그려지지 않음
    result = compare_runs(a, same_format, expected_formats=("quantize_at_load", "prequantized"))
    assert not result["all_identical"] and result["problems"] == ["formats_are_quantize_at_load_and_quantize_at_load"]
    assert main(["compare-runs", str(a), str(same_format), "--formats", "quantize_at_load", "prequantized"]) == 3
    assert main(["compare-runs", str(a), str(tmp_path / "does-not-exist")]) == 3


def test_app_seeds_match_the_app():
    from genai_lab.core import style_redraw_flux as flux
    assert tuple(tool["APP_SEEDS"]) == tuple(flux.SEEDS) == (42, 43, 44)
