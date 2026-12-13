"""그리는 동안 RAM 구성 측정 도구(scripts/ram_breakdown.py)의 계산·비교·인자 부분(GPU·모델 없이)."""
import runpy
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
tool = runpy.run_path(str(ROOT / "scripts" / "ram_breakdown.py"))
fp = runpy.run_path(str(ROOT / "scripts" / "flux_prequantize.py"))
G = tool["main"].__globals__          # runpy가 돌려주는 dict는 복사본이다. 바꿔치기는 함수가 실제로 보는 전역에 한다


def row(step, rss, private, reserved=None, **extra):
    data = dict(step=step, name=tool["STAGES"][step - 1], rss_gib=rss, private_gib=private, **extra)
    if reserved is not None:
        data["cuda_reserved_gib"] = reserved

    return data


def test_deltas_follow_the_stage_order_and_leave_missing_gpu_values_empty():
    rows = [row(1, 0.1, 0.1), row(2, 0.6, 0.8), row(4, 1.0, 3.0, 0.0), row(5, 4.0, 9.0, 0.1)]
    assert tool["deltas"](rows) == [
        dict(step=2, name="import torch", rss_gib=0.5, private_gib=0.7, cuda_reserved_gib=None),
        dict(step=4, name="gpu cap + cuda start", rss_gib=0.4, private_gib=2.2, cuda_reserved_gib=None),
        dict(step=5, name="read pipeline", rss_gib=3.0, private_gib=6.0, cuda_reserved_gib=0.1)]


def test_release_effect_compares_stage_9_with_8_and_draw_peaks_of_b_with_a():
    rows = [row(8, 5.2, 12.0, 0.6, peak_rss_gib=6.0, peak_private_gib=14.0, stage_peak_reserved_gib=5.3),
            row(9, 2.8, 9.5, 0.6, peak_rss_gib=5.2, peak_private_gib=12.0, stage_peak_reserved_gib=0.6),
            row(10, 2.9, 9.6, 0.6, peak_rss_gib=3.5, peak_private_gib=11.0, stage_peak_reserved_gib=5.3)]
    # 해제 직전·직후 값이 없는 옛 기록(1차 결과)은 8단계 끝과 9단계 끝을 뺀다
    assert tool["release_effect"](rows) == dict(
        after_release_minus_before=dict(rss_gib=-2.4, private_gib=-2.5, cuda_reserved_gib=0.0),
        release_basis="stage_8_end_to_stage_9_end",
        draw_peak_b_minus_a=dict(peak_rss_gib=-2.5, peak_private_gib=-3.0, stage_peak_reserved_gib=0.0), trim_control=None)
    assert tool["release_effect"]([row(8, 5.2, 12.0)]) == dict(after_release_minus_before=None, release_basis=None,
                                                              draw_peak_b_minus_a=None, trim_control=None)


def save(folder, label, seed, colour):
    image = Image.new("RGB", (8, 8), colour)
    image.save(folder / f"{label}-seed{seed}.png")
    return dict(seed=seed, file=f"{label}-seed{seed}.png", pixel_sha256=fp["pixel_sha256"](image))


def test_comparison_is_identical_only_when_every_seed_is_there_once_and_files_match(tmp_path):
    a = [save(tmp_path, "a", 42, (1, 2, 3)), save(tmp_path, "a", 43, (4, 5, 6))]
    b = [save(tmp_path, "b", 42, (1, 2, 3)), save(tmp_path, "b", 43, (4, 5, 6))]
    result = tool["compare_ab"](tmp_path, [42, 43], a, b)
    assert result["complete"] and result["all_identical"] and result["problems"] == []
    assert tool["exit_code"](dict(comparison=result)) == 0


def test_a_different_seed_is_complete_but_not_identical(tmp_path):
    a = [save(tmp_path, "a", 42, (1, 2, 3)), save(tmp_path, "a", 43, (4, 5, 6))]
    b = [save(tmp_path, "b", 42, (1, 2, 3)), save(tmp_path, "b", 43, (9, 9, 9))]
    result = tool["compare_ab"](tmp_path, [42, 43], a, b)
    assert result["complete"] and not result["all_identical"]
    assert [entry["identical"] for entry in result["seeds"]] == [True, False]
    assert tool["exit_code"](dict(comparison=result)) == 2


@pytest.mark.parametrize("case", ["missing_b_record", "missing_b_file", "duplicate_a", "extra_seed", "unreadable", "file_changed",
                                  "duplicate_expected"])
def test_missing_duplicate_or_unreadable_images_are_a_failure_never_identical(tmp_path, case):
    a = [save(tmp_path, "a", 42, (1, 2, 3)), save(tmp_path, "a", 43, (4, 5, 6))]
    b = [save(tmp_path, "b", 42, (1, 2, 3)), save(tmp_path, "b", 43, (4, 5, 6))]
    seeds = [42, 43]
    if case == "missing_b_record":
        b = b[:1]
    elif case == "missing_b_file":
        (tmp_path / "b-seed43.png").unlink()
    elif case == "duplicate_a":
        a = a + [dict(a[0])]
    elif case == "extra_seed":
        b = b + [save(tmp_path, "b", 44, (7, 7, 7))]
    elif case == "unreadable":
        (tmp_path / "a-seed42.png").write_bytes(b"not a png")
    elif case == "file_changed":
        Image.new("RGB", (8, 8), (0, 0, 0)).save(tmp_path / "b-seed42.png")
    elif case == "duplicate_expected":
        seeds = [42, 42, 43]

    result = tool["compare_ab"](tmp_path, seeds, a, b)
    assert not result["complete"] and not result["all_identical"] and result["problems"]
    assert tool["exit_code"](dict(comparison=result)) == 1


def test_a_run_error_is_a_failure_even_if_images_match(tmp_path):
    a = [save(tmp_path, "a", 42, (1, 2, 3))]
    b = [save(tmp_path, "b", 42, (1, 2, 3))]
    result = tool["compare_ab"](tmp_path, [42], a, b)
    assert tool["exit_code"](dict(comparison=result, error="GPU 예약 최고 7.0GiB가 상한 6.5GiB를 넘었습니다.")) == 1


def test_settings_come_from_the_prequantize_tool_and_match_the_app():
    """설정값을 따로 적지 않는다 — flux_prequantize의 상수를 쓰고, 그 상수는 앱과 같다."""
    from genai_lab.core import style_redraw_flux as flux
    from genai_lab.app.workers import style_redraw_worker as worker
    source = (ROOT / "scripts" / "ram_breakdown.py").read_text(encoding="utf-8")
    for name in ("OUTPUT_SIZE", "STEPS", "GUIDANCE", "MAX_SEQUENCE_LENGTH", "MEMORY_CAP_GIB"):
        assert f"fp.{name}" in source, name
        assert f"\n{name} = " not in source, name

    assert fp["MEMORY_CAP_GIB"] == worker.MEMORY_CAP_GIB == 6.5
    assert tuple(fp["OUTPUT_SIZE"]) == tuple(flux.OUTPUT_SIZE) == (1024, 1360)
    assert fp["STEPS"] == flux.STEPS == 4 and fp["GUIDANCE"] == flux.GUIDANCE == 1.0
    assert fp["MAX_SEQUENCE_LENGTH"] == flux.MAX_SEQUENCE_LENGTH == 256


def test_loading_uses_the_same_steps_as_the_prequantize_tool():
    """읽기 → LoRA → CPU 내려 두기 → VAE 타일 순서를 flux_prequantize와 같은 함수로 밟는다."""
    source = (ROOT / "scripts" / "ram_breakdown.py").read_text(encoding="utf-8")
    body = source[source.index("def run(args, record, recorder):"):source.index("def main(argv=None):")]
    assert body.index("fp.apply_memory_cap()") < body.index("fp.read_pipeline(args.model, args.mode)") \
        < body.index("fp.attach_style(pipe, args.lora)") < body.index("fp.offload_pipeline(pipe)") < body.index("pipe.encode_prompt(")
    loader = (ROOT / "scripts" / "flux_prequantize.py").read_text(encoding="utf-8")
    load = loader[loader.index("def load_pipeline("):loader.index("def pixel_sha256(")]
    assert load.index("read_pipeline(model_dir, mode)") < load.index("attach_style(pipe, lora, weight)") < load.index(
        "offload_pipeline(pipe)"
    )


def test_encoder_release_unhooks_before_dropping_and_rehooks_after():
    """내려 두기 사슬이 인코더를 붙잡고 있지 않게: 훅 제거 → None → 정리 → 다시 걸기. A·B는 같은 임베딩으로 그린다."""
    source = (ROOT / "scripts" / "ram_breakdown.py").read_text(encoding="utf-8")
    body = source[source.index("with recorder.stage(9, trim=False) as extra:"):source.index("rows = record[\"images\"][label]")]
    assert body.index("pipe.remove_all_hooks()") < body.index("pipe.text_encoder = None") < body.index("torch.cuda.empty_cache()") \
        < body.index("fp.offload_pipeline(pipe)") < body.index('extra["encoder_released"]')
    assert source.count("draw_one(pipe, torch, image, embeddings, length, seed)") == 1          # A·B가 같은 호출을 쓴다
    assert "prompt=" not in source[source.index("def draw_one("):source.index("def run(")]        # 문장이 아니라 임베딩만 넘긴다


@pytest.mark.parametrize("argv", [["model", "lora", "reference", "out"],
                                  ["model", "lora", "reference", "out", "--mode", "both"],
                                  ["model", "lora", "reference", "out", "--mode", "prequantized", "--seeds", "42", "42"]])
def test_bad_arguments_stop_with_failure_code_1_before_anything_runs(tmp_path, argv):
    argv = argv[:3] + [str(tmp_path / "out")] + argv[4:]
    with pytest.raises(SystemExit) as stopped:
        tool["main"](argv)

    assert stopped.value.code == 1
    assert not (tmp_path / "out").exists()


def test_stage_names_cover_the_eleven_steps_of_the_brief():
    assert len(tool["STAGES"]) == 11
    assert tool["STAGES"][8] == "release text encoder" and tool["STAGES"][7].startswith("draw A") and tool["STAGES"][9].startswith("draw B")


def test_whole_run_with_a_fake_pipe_records_eleven_stages_and_draws_b_without_the_encoder(tmp_path, monkeypatch):
    """모델·GPU 없이 가짜 파이프라인으로 전체 흐름을 밟는다: 11단계 기록, A·B 같은 임베딩, B 때 인코더 없음, 인코더가 풀림."""
    record = eleven_stage_run(tmp_path, monkeypatch)
    assert record["trim_working_set"] is False
    assert all("rss_regrowth_gib" not in row and "trim_skipped" not in row for row in record["stages"])
    assert "control_trim_encoder_kept" not in record["stages"][8] and record["release_effect"]["trim_control"] is None
    assert record["release_effect"]["release_basis"] == "release_stage_before_after_no_trim_between"


class FakeMemory:
    """가짜 RSS: 비우면 0.5GiB로 내려가고, 그리기 한 장마다 1GiB 오른다. 해제는 아무것도 하지 않는다(no-op)."""
    def __init__(self):
        self.rss = 6 * 2**30

    def now(self):
        return self.rss, 12 * 2**30

    def trim(self):
        self.rss = 2**29
        return dict(ok=True, error=None)


def test_trim_flag_reaches_the_eleven_stage_run_and_keeps_release_apart_from_trimming(tmp_path, monkeypatch):
    """--trim-working-set: 9단계 직전에는 비우지 않는다. 해제가 아무것도 하지 않으면(no-op) 해제 효과는 0이어야 한다 —
    비우기로 떨어진 RSS를 해제 효과로 보고하지 않는다. 대조(인코더를 둔 채 비움)와 해제 뒤 비움이 따로 남는다."""
    memory = FakeMemory()
    trims = []
    monkeypatch.setitem(G, "memory_now", memory.now)
    monkeypatch.setitem(G, "trim_working_set", lambda: trims.append(1) or memory.trim())
    bump = lambda size: setattr(memory, "rss", memory.rss + size)          # noqa: E731
    record = eleven_stage_run(
        tmp_path, monkeypatch, ["--trim-working-set"], on_draw=lambda: bump(2**30), on_encode=lambda: bump(2**30)
    )
    stages = {row["step"]: row for row in record["stages"]}
    assert len(trims) == 11 and record["trim_working_set"] is True          # 단계 직전 10번(9단계 제외) + 대조 1번
    assert "rss_before_trim_gib" not in stages[9] and stages[9]["trim_skipped"]
    assert all(stages[n]["trim_ok"] is True and "rss_before_trim_gib" in stages[n] for n in stages if n != 9)
    effect = record["release_effect"]
    assert effect["release_basis"] == "release_stage_before_after_no_trim_between"
    assert effect["after_release_minus_before"]["rss_gib"] == 0.0          # no-op 해제 → 0. 비우기로 떨어진 RSS(-2GiB)가 섞이지 않는다
    control = effect["trim_control"]
    assert control["encoder_kept_rss_before_trim_gib"] == 2.5 and control["encoder_kept_rss_after_trim_gib"] == 0.5   # A 2장 뒤, 인코더를 둔 채
    assert control["regrowth_draw_a_gib"] == 2.0 and stages[8]["regrowth_status"] == "observed"

    # 해제가 아무것도 건드리지 않아 B 직전 비우기에서 RSS가 줄지 않았다 → B 증가량과 대조 차이는 평가 불가(값을 채우지 않는다)
    assert stages[10]["regrowth_status"] == "not_evaluable" and stages[10]["rss_regrowth_gib"] is None
    assert control["valid"] is False and control["after_trim_released_minus_kept_gib"] is None and control["regrowth_draw_b_gib"] is None

    # 1단계: 6GiB에서 0.5GiB로 줄었다 → 평가 가능. 그 뒤 아무것도 안 했으니 증가량 0
    assert stages[1]["trim_reduced_rss"] is True and stages[1]["rss_regrowth_gib"] == 0.0
    assert record["timing"]["image_count"] == 4 and record["timing"]["per_image_seconds"] == [row["seconds"] for row in
                                                                                              record["images"]["a"] + record["images"]["b"]]


def test_trim_control_compares_kept_and_released_only_when_both_trims_really_reduced_rss():
    def trimmed(before, after, ok=True):
        return dict(trim_ok=ok, trim_reduced_rss=after < before, rss_before_trim_gib=before, rss_after_trim_gib=after)

    rows = [dict(step=8, name="draw A", rss_gib=6.8, private_gib=13.0, rss_regrowth_gib=1.6),
            dict(step=9, name="release text encoder", rss_gib=6.8, private_gib=12.9, control_trim_encoder_kept=trimmed(6.8, 0.9),
                 release_rss_before_gib=0.9, release_rss_after_gib=0.88, release_private_before_gib=13.0, release_private_after_gib=10.5),
            dict(step=10, name="draw B", rss_gib=4.0, private_gib=10.6, rss_regrowth_gib=1.2, **trimmed(0.95, 0.7))]
    effect = tool["release_effect"](rows)
    assert effect["after_release_minus_before"] == dict(rss_gib=-0.02, private_gib=-2.5)          # 해제 직전·직후만, 비우기 없이
    control = effect["trim_control"]
    assert control["valid"] is True and control["after_trim_released_minus_kept_gib"] == -0.2
    assert (control["regrowth_draw_a_gib"], control["regrowth_draw_b_gib"]) == (1.6, 1.2)
    rows[2].update(trimmed(0.95, 0.7, ok=False))
    assert tool["release_effect"](rows)["trim_control"]["after_trim_released_minus_kept_gib"] is None


def test_timing_splits_fixed_time_from_time_per_image():
    rows = [dict(step=1, name="start", seconds=0.1), dict(step=5, name="read pipeline", seconds=10.0),
            dict(step=8, name="draw A (encoder kept)", seconds=40.0), dict(step=9, name="release text encoder", seconds=1.0, trim_seconds=0.5),
            dict(step=10, name="draw B (encoder released)", seconds=42.0), dict(step=11, name="end", seconds=0.0)]
    images = [dict(seconds=20.0), dict(seconds=20.0), dict(seconds=21.0), dict(seconds=21.0)]
    result = tool["timing"](rows, images)
    assert result["fixed_before_first_image_seconds"] == 10.1 and result["other_non_drawing_seconds"] == 1.0
    assert result["drawing_stage_seconds"] == 82.0 and result["image_count"] == 4 and result["mean_per_image_seconds"] == 20.5
    assert result["trim_seconds"] == 0.5 and "속도 개선으로 비교하지 않는다" in result["note"]
    encode_only = tool["timing"](
        [dict(step=1, name="start", seconds=1.0), dict(step=6, name="encode prompt", seconds=3.0)], []
    )
    assert encode_only["fixed_before_first_image_seconds"] == 4.0 and encode_only["image_count"] == 0
    assert encode_only["mean_per_image_seconds"] is None


def eleven_stage_run(tmp_path, monkeypatch, extra=(), on_draw=lambda: None, on_encode=lambda: None):
    import sys
    import types
    from contextlib import nullcontext
    from genai_lab.core import flux_prompt_delivery as delivery
    calls = []
    cuda = types.SimpleNamespace(is_initialized=lambda: True, reset_peak_memory_stats=lambda: None, memory_reserved=lambda: 0,
                                 memory_allocated=lambda: 0, max_memory_reserved=lambda: 2**30, synchronize=lambda: None,
                                 empty_cache=lambda: calls.append("empty_cache"))

    class Generator:
        def __init__(self, device):
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    fake_torch = types.SimpleNamespace(
        cuda=cuda, zeros=lambda *a, **k: None, Generator=Generator, inference_mode=nullcontext
    )
    for name, module in (
        ("torch", fake_torch),
        ("diffusers", types.ModuleType("diffusers")),
        ("transformers", types.ModuleType("transformers"))
    ):
        monkeypatch.setitem(sys.modules, name, module)

    class Encoder:
        pass

    EMB = types.SimpleNamespace(shape=(1, 256, 8), dtype="bfloat16", device="cuda:0")

    class Pipe:
        def __init__(self):
            self.tokenizer, self.text_encoder, self._execution_device = object(), Encoder(), "cuda:0"
            self.transformer = types.SimpleNamespace(config=types.SimpleNamespace(joint_attention_dim=8))

        def encode_prompt(self, **kw):
            calls.append(("encode", kw["max_sequence_length"]))
            on_encode()
            return EMB, "IDS"

        def remove_all_hooks(self):
            calls.append("unhook")

        def __call__(self, **kw):
            assert "prompt" not in kw and kw["prompt_embeds"] is EMB
            calls.append(("draw", kw["generator"].seed, self.text_encoder is None))
            on_draw()
            return types.SimpleNamespace(images=[Image.new("RGB", (8, 8), (kw["generator"].seed % 256, 0, 0))])

    fp_module = tool["fp"]
    monkeypatch.setattr(fp_module, "apply_memory_cap", lambda: calls.append("cap"))
    monkeypatch.setattr(fp_module, "read_pipeline", lambda model, mode: calls.append(("read", mode)) or Pipe())
    monkeypatch.setattr(
        fp_module, "attach_style", lambda pipe, lora: calls.append("lora") or dict(transformer=1, text_encoder=1)
    )
    monkeypatch.setattr(fp_module, "offload_pipeline", lambda pipe: calls.append("offload"))
    monkeypatch.setattr(fp_module, "library_versions", lambda: {})
    monkeypatch.setattr(delivery, "plan_flux_prompt", lambda tokenizer, prompt, base: dict(truncated=False, token_count=40, limit=512,
                                                                                           encoding_length=base))
    monkeypatch.setattr(delivery, "validate_text_condition", lambda *a: None)
    lora, reference = tmp_path / "lora.safetensors", tmp_path / "reference.png"
    lora.write_bytes(b"lora")
    Image.new("RGB", (8, 8), (5, 5, 5)).save(reference)
    out = tmp_path / "out"
    code = tool["main"]([str(tmp_path / "model"), str(lora), str(reference), str(out), "--mode", "prequantized", "--seeds", "42", "43", *extra])
    import json
    record = json.loads((out / "breakdown.json").read_text(encoding="utf-8"))
    assert code == 0 and record["exit_code"] == 0 and record["comparison"]["all_identical"], record.get("traceback")
    assert [row["step"] for row in record["stages"]] == list(range(1, 12))
    assert [c for c in calls if isinstance(c, tuple) and c[0] == "draw"] == [("draw", 42, False), ("draw", 43, False),
                                                                             ("draw", 42, True), ("draw", 43, True)]
    assert calls.index("unhook") < calls.index("empty_cache") < len(calls) - 1 - calls[::-1].index("offload")
    assert record["stages"][8]["encoder_released"] is True
    assert record["stages"][6]["encoding_length"] == 256 and ("encode", 256) in calls
    for row in record["stages"]:
        assert row["ended_monotonic"] >= row["started_monotonic"] and "peak_rss_gib" in row
        assert ("cuda_reserved_gib" in row) == (row["step"] >= 3)          # torch를 가져오기 전(1·2단계)에는 GPU 값이 없다

    assert sorted(p.name for p in out.glob("*.png")) == ["a-seed42.png", "a-seed43.png", "b-seed42.png", "b-seed43.png"]
    return record


# ---- 2차: 작업 집합 비우기, encode, draw-only ----

def point(ok=True, before=6, after=1, error=None):
    return dict(trim_ok=ok, trim_error=error, trim_seconds=0.1, rss_before_trim=before * 2**30, rss_after_trim=after * 2**30,
                private_before_trim=12 * 2**30, private_after_trim=12 * 2**30)


def test_regrowth_is_the_observed_rss_rise_after_a_trim_that_really_reduced_rss():
    assert tool["rss_regrowth"](3 * 2**30, point()) == (2.0, "observed", None)
    assert tool["rss_regrowth"](int(0.5 * 2**30), point()) == (0.0, "observed", None)          # 비운 뒤 더 내려가도 음수로 적지 않는다
    assert "touched_gib" not in G and "실제 필요 RAM" in G["rss_regrowth"].__doc__          # 옛 이름은 없다, 설명은 '필요 RAM이 아님'


def test_regrowth_is_not_evaluable_when_the_trim_failed_or_rss_did_not_drop():
    value, status, reason = tool["rss_regrowth"](3 * 2**30, point(ok=False, error="EmptyWorkingSet 실패(오류 5)"))
    assert (value, status) == (None, "not_evaluable") and "오류 5" in reason
    value, status, reason = tool["rss_regrowth"](3 * 2**30, point(before=1, after=1))
    assert (value, status, reason) == (None, "not_evaluable", "비운 직후 RSS가 줄지 않음")
    fields = tool["trim_fields"](point(before=1, after=2))
    assert fields["trim_ok"] is True and fields["trim_reduced_rss"] is False          # API 성공과 RSS 감소를 구별한다
    assert fields["private_before_trim_gib"] == fields["private_after_trim_gib"] == 12.0


def test_trim_failure_or_non_windows_is_recorded_and_the_stage_continues(monkeypatch):
    import sys as real_sys
    monkeypatch.setattr(real_sys, "platform", "linux")
    assert tool["trim_working_set"]() == dict(ok=False, error="Windows가 아님(linux)")
    monkeypatch.undo()
    recorder = tool["Recorder"](
        process_start=0.0, trim=True, trimmer=lambda: dict(ok=False, error="EmptyWorkingSet 실패(오류 5)")
    )
    with recorder.stage(1):
        pass

    row = recorder.rows[0]
    assert row["trim_ok"] is False and row["trim_error"] == "EmptyWorkingSet 실패(오류 5)"
    assert row["rss_before_trim_gib"] > 0 and row["rss_after_trim_gib"] > 0 and "error" not in row
    assert row["rss_regrowth_gib"] is None and row["regrowth_status"] == "not_evaluable"          # 실패한 비우기 뒤 값은 채우지 않는다


def test_without_the_flag_nothing_is_trimmed():
    called = []
    recorder = tool["Recorder"](process_start=0.0, trimmer=lambda: called.append(1) or dict(ok=True, error=None))
    with recorder.stage(1):
        pass

    assert called == [] and "rss_regrowth_gib" not in recorder.rows[0]


def test_real_trim_call_returns_a_result_without_raising():
    result = tool["trim_working_set"]()
    assert set(result) == {"ok", "error"}


def test_embeddings_keep_their_values_and_bfloat16_precision(tmp_path):
    import torch
    values = torch.randn(1, 4, 6).to(torch.bfloat16)
    sha = tool["save_embeddings"](
        tmp_path / "e.safetensors", values, dict(prompt_sha256="abc", dtype=str(values.dtype))
    )
    loaded, meta = tool["load_embeddings"](tmp_path / "e.safetensors")
    assert loaded.dtype == torch.bfloat16 and torch.equal(loaded, values)
    assert meta == dict(prompt_sha256="abc", dtype="torch.bfloat16") and len(sha) == 64


def test_an_embedding_file_with_other_tensors_is_refused(tmp_path):
    import torch
    from safetensors.torch import save_file
    save_file({"prompt_embeds": torch.zeros(1, 2, 3), "other": torch.zeros(1)}, str(tmp_path / "e.safetensors"))
    with pytest.raises(tool["Failure"]):
        tool["load_embeddings"](tmp_path / "e.safetensors")


def fake_environment(monkeypatch, calls, pipe_factory):
    """가짜 torch·diffusers와 가짜 읽기 함수. 실제 GPU·모델을 쓰지 않는다."""
    import sys
    import types
    from contextlib import nullcontext
    cuda = types.SimpleNamespace(is_initialized=lambda: True, reset_peak_memory_stats=lambda: None, memory_reserved=lambda: 0,
                                 memory_allocated=lambda: 0, max_memory_reserved=lambda: 2**30, synchronize=lambda: None,
                                 empty_cache=lambda: None)

    class Generator:
        def __init__(self, device):
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    fake_torch = types.SimpleNamespace(
        cuda=cuda, zeros=lambda *a, **k: None, Generator=Generator, inference_mode=nullcontext
    )
    for name, module in (
        ("torch", fake_torch),
        ("diffusers", types.ModuleType("diffusers")),
        ("transformers", types.ModuleType("transformers"))
    ):
        monkeypatch.setitem(sys.modules, name, module)

    fp_module = tool["fp"]
    monkeypatch.setattr(fp_module, "apply_memory_cap", lambda: None)
    monkeypatch.setattr(
        fp_module,
        "read_pipeline",
        lambda model, mode, **parts: calls.append(("read", mode, parts)) or pipe_factory(parts)
    )
    monkeypatch.setattr(
        fp_module,
        "attach_style",
        lambda pipe, lora, required=None: calls.append(("lora", required)) or dict(transformer=1)
    )
    monkeypatch.setattr(fp_module, "offload_pipeline", lambda pipe: calls.append("offload"))
    monkeypatch.setattr(fp_module, "four_bit_layers", lambda module: 7)
    monkeypatch.setattr(fp_module, "library_versions", lambda: {})


class FakeEmbedding:
    shape, dtype, device = (1, 256, 8), "torch.bfloat16", "cuda:0"

    def to(self, device):
        return self


def drawing_pipe(calls):
    import types

    class Pipe:
        text_encoder = tokenizer = None
        _execution_device = "cuda:0"

        def __call__(self, **kw):
            assert "prompt" not in kw and isinstance(kw["prompt_embeds"], FakeEmbedding)
            calls.append(("draw", kw["generator"].seed))
            return types.SimpleNamespace(images=[Image.new("RGB", (8, 8), (kw["generator"].seed % 256, 0, 0))])

    return lambda parts: Pipe()


def first_run_folder(tmp_path, lora_sha, reference_sha, colours, **changes):
    """1차 출력 폴더 흉내: breakdown.json과 a-seed<seed>.png."""
    import json
    folder = tmp_path / "first"
    folder.mkdir()
    rows = [save(folder, "a", seed, colour) for seed, colour in colours.items()]
    record = dict(prompt_sha256="p" * 64, lora_sha256=lora_sha, reference_sha256=reference_sha, mode="prequantized",
                  size=[1024, 1360], steps=4, guidance=1.0, images=dict(a=rows, b=[]))
    record.update(changes)
    (folder / "breakdown.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def draw_only_inputs(tmp_path, monkeypatch):
    lora, reference, embeddings = tmp_path / "lora.safetensors", tmp_path / "reference.png", tmp_path / "e.safetensors"
    lora.write_bytes(b"lora")
    Image.new("RGB", (8, 8), (5, 5, 5)).save(reference)
    embeddings.write_bytes(b"emb")
    monkeypatch.setitem(
        G, "load_embeddings", lambda path: (FakeEmbedding(), dict(prompt_sha256="p" * 64, dtype="torch.bfloat16"))
    )
    return lora, reference, embeddings, tool["fp"].file_sha256(lora), tool["fp"].file_sha256(reference)


@pytest.mark.parametrize("case, expected", [("same", 0), ("different", 2), ("condition", 1), ("missing", 1), ("no_record", 1)])
def test_draw_only_reads_without_the_encoder_and_compares_with_the_first_run(tmp_path, monkeypatch, case, expected):
    import json
    calls = []
    fake_environment(monkeypatch, calls, drawing_pipe(calls))
    lora, reference, embeddings, lora_sha, reference_sha = draw_only_inputs(tmp_path, monkeypatch)
    colours = {42: (42, 0, 0), 43: (43, 0, 0)}
    if case == "different":
        colours[43] = (1, 1, 1)

    folder = first_run_folder(
        tmp_path, lora_sha, reference_sha, colours, **({"steps": 8} if case == "condition" else {})
    )
    if case == "missing":
        (folder / "a-seed43.png").unlink()
    if case == "no_record":
        (folder / "breakdown.json").unlink()

    out = tmp_path / "out"
    code = tool["main"](["draw-only", str(tmp_path / "model"), str(lora), str(reference), str(embeddings), str(out),
                         "--mode", "prequantized", "--compare-with", str(folder), "--seeds", "42", "43", "--trim-working-set"])
    record = json.loads((out / "draw-only.json").read_text(encoding="utf-8"))
    assert code == expected == record["exit_code"], (record.get("traceback"), record["comparison"]["problems"])
    assert ("read", "prequantized", dict(text_encoder=None, tokenizer=None)) in calls
    assert ("lora", ("transformer",)) in calls
    assert [row["step"] for row in record["stages"]] == list(range(1, 10))
    assert record["stages"][4]["text_encoder_loaded"] is False and record["stages"][4]["tokenizer_loaded"] is False
    assert all("rss_regrowth_gib" in row and "regrowth_status" in row and "trim_ok" in row for row in record["stages"])
    assert record["timing"]["image_count"] == len(record["images"]["d"])
    assert sorted(p.name for p in out.glob("*.png")) == ["d-seed42.png", "d-seed43.png"]


def test_draw_only_stops_if_the_encoder_was_loaded_anyway(tmp_path, monkeypatch):
    import json
    import types
    calls = []
    fake_environment(monkeypatch, calls, lambda parts: types.SimpleNamespace(text_encoder=object(), tokenizer=None))
    lora, reference, embeddings, lora_sha, reference_sha = draw_only_inputs(tmp_path, monkeypatch)
    folder = first_run_folder(tmp_path, lora_sha, reference_sha, {42: (42, 0, 0)})
    out = tmp_path / "out"
    code = tool["main"](["draw-only", str(tmp_path / "model"), str(lora), str(reference), str(embeddings), str(out),
                         "--mode", "prequantized", "--compare-with", str(folder), "--seeds", "42"])
    record = json.loads((out / "draw-only.json").read_text(encoding="utf-8"))
    assert code == 1 and "Failure" in record["error"] and not list(out.glob("*.png"))


@pytest.mark.parametrize("argv", [["draw-only", "m", "l", "r", "e", "OUT", "--mode", "prequantized"],
                                  ["draw-only", "m", "l", "r", "e", "OUT", "--compare-with", "f"],
                                  ["draw-only", "m", "l", "r", "e", "OUT", "--mode", "prequantized", "--compare-with", "f", "--seeds", "1", "1"],
                                  ["encode", "m", "OUT"]])
def test_subcommand_argument_errors_stop_with_code_1(tmp_path, argv):
    argv = [str(tmp_path / "out") if part == "OUT" else part for part in argv]
    with pytest.raises(SystemExit) as stopped:
        tool["main"](argv)

    assert stopped.value.code == 1 and not (tmp_path / "out").exists()


def test_encode_reads_only_the_text_encoder_and_saves_the_embeddings(tmp_path, monkeypatch):
    import json
    import types
    from genai_lab.core import flux_prompt_delivery as delivery
    calls, saved = [], []

    class Encoder:
        def parameters(self):
            return iter([types.SimpleNamespace(device="cuda:0")])

    class Pipe:
        transformer = vae = None
        text_encoder, tokenizer, _execution_device = Encoder(), object(), "cuda:0"

        def encode_prompt(self, **kw):
            calls.append(("encode", kw["max_sequence_length"]))
            return FakeEmbedding(), "IDS"

    fake_environment(monkeypatch, calls, lambda parts: Pipe())
    monkeypatch.setattr(delivery, "plan_flux_prompt", lambda tokenizer, prompt, base: dict(truncated=False, token_count=40, limit=512,
                                                                                           encoding_length=base))
    monkeypatch.setattr(
        delivery, "validate_text_condition", lambda emb, ids, length, width: calls.append(("width", width))
    )
    monkeypatch.setitem(G, "save_embeddings", lambda path, emb, meta: saved.append((path.name, meta)) or "s" * 64)
    model = tmp_path / "model"
    (model / "transformer").mkdir(parents=True)
    (model / "transformer" / "config.json").write_text(json.dumps(dict(joint_attention_dim=7680)), encoding="utf-8")
    out = tmp_path / "out"
    code = tool["main"](["encode", str(model), str(out), "--mode", "prequantized"])
    record = json.loads((out / "encode.json").read_text(encoding="utf-8"))
    assert code == 0 == record["exit_code"], record.get("traceback")
    assert ("read", "prequantized", dict(transformer=None, vae=None)) in calls and ("width", 7680) in calls and ("encode", 256) in calls
    assert [row["step"] for row in record["stages"]] == list(range(1, 9))
    assert saved[0][0] == "embeddings.safetensors" and saved[0][1]["prompt_sha256"] == record["prompt_sha256"]
    assert record["embeddings"]["sha256"] == "s" * 64 and record["stages"][4]["transformer_loaded"] is False


def test_encode_failure_is_code_1_with_the_stages_so_far(tmp_path, monkeypatch):
    import json

    def broken(parts):
        raise RuntimeError("읽기 실패")

    fake_environment(monkeypatch, [], broken)
    out = tmp_path / "out"
    code = tool["main"](["encode", str(tmp_path / "model"), str(out), "--mode", "prequantized"])
    record = json.loads((out / "encode.json").read_text(encoding="utf-8"))
    assert code == 1 and "읽기 실패" in record["error"] and [row["step"] for row in record["stages"]] == [1, 2, 3, 4, 5]


def test_attach_style_checks_only_the_required_parts():
    """인코더를 뺀 읽기에서는 transformer만 4비트여야 한다. 기본값은 두 부품 모두(1차·앱 비교 도구와 같음)."""
    import inspect
    signature = inspect.signature(fp["attach_style"])
    assert signature.parameters["required"].default == ("transformer", "text_encoder")
    reader = inspect.signature(fp["read_pipeline"])
    assert any(p.kind == p.VAR_KEYWORD for p in reader.parameters.values())
