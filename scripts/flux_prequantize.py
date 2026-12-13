"""FLUX.2-klein-4B를 미리 4비트(NF4)로 줄여 저장하고, 그 저장본이 지금 방식과 같은 그림을 내는지 비교한다(메모리 단계 시험 도구).

지금 앱은 실행할 때마다 원래 크기 가중치(transformer 7.3GB + 문장 인코더 7.5GB)를 읽어 4비트로 줄인다
(genai_lab/app/workers/style_redraw_worker.py generate). 이 도구는 앱 코드를 고치지 않고 그 바깥에서 두 방식을 견준다.

사용(GPU 필요 — bitsandbytes 4비트는 CUDA에서만 된다):
  python scripts/flux_prequantize.py convert <원본 FLUX 폴더> <저장 폴더>
      transformer와 text_encoder를 앱과 같은 설정(NF4, 이중 양자화, bfloat16 계산)으로 줄여 저장하고,
      나머지(vae·tokenizer·scheduler·model_index.json·LICENSE.md)는 복사한다. prequantized.json에 출처·설정·파일 크기·SHA를 적는다.
  python scripts/flux_prequantize.py draw <FLUX 폴더> <그림체 LoRA 파일> <참조 그림> <출력 폴더> --mode quantize_at_load|prequantized [--seeds 42 43] [--prompt "..."]
      --mode quantize_at_load = 지금 앱 방식(원본을 읽으면서 줄이기), prequantized = 저장본을 그대로 읽기. 폴더가 그 방식에 맞지 않으면
      멈춘다 — 어중간한 저장본을 원본처럼 다시 줄여 읽지 않는다. 앱과 같은 순서(LoRA → CPU 내려 두기 → VAE 타일)로
      준비하고 seed마다 한 장을 그려 PNG와 픽셀 SHA, 모델 올리기 시간, GPU 예약 최고를 draw.json에 적는다.
  python scripts/flux_prequantize.py compare <draw 출력 폴더 A> <draw 출력 폴더 B> [--seeds 42 43] [--modes <A 방식> <B 방식>]
      seed별 픽셀 SHA가 같은지, 다르면 픽셀 차이의 크기를 적는다(GPU 불필요). 두 쪽 모두 정해진 seed가 빠짐·겹침 없이 있어야 하고
      그림 파일을 직접 읽어 확인한다. 종료 코드: 0 = 모두 같음, 2 = 비교는 됐고 다른 seed가 있음, 3 = 비교 불완전(빠짐·겹침·조건 다름·읽기 실패).

  python scripts/flux_prequantize.py compare-runs <앱 실행 폴더 A의 flux> <앱 실행 폴더 B의 flux> [--out 결과.json] [--seeds 42 43 44] [--formats <A 형식> <B 형식>]
      앱 전체 경로로 만든 두 실행을 견준다(GPU 불필요). 두 generation.json의 최종 후보 seed가 정해진 seed와 빠짐·겹침 없이 같고,
      후보마다 최종 그림 파일이 양쪽에 있고 읽히며 픽셀이 같아야 '같음'이다. 중간 그림은 참고로만 견준다. 종료 코드는 compare와 같다(불완전 = 3).

RAM은 이 도구가 재지 않는다. scripts/memory_probe.py로 감싸서 잰다.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

# 폴더 형식 판별은 앱과 같은 모듈을 쓴다(규칙이 둘로 갈라지지 않게).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from genai_lab.infra.flux_model_format import (MARKER, MODES, QUANTIZED, ModelFolderError, folder_state, is_original,  # noqa: E402,F401
                                         is_prequantized, looks_prequantized, require_mode)

COPIED = ("vae", "tokenizer", "scheduler", "model_index.json", "LICENSE.md")
# 앱과 같은 값(genai_lab/app/workers/style_redraw_worker.py, genai_lab/core/style_redraw_flux.py). 바꾸면 비교가 무의미해진다.
QUANT_KWARGS = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
MEMORY_CAP_GIB = 6.5
OUTPUT_SIZE = (1024, 1360)
STEPS = 4
GUIDANCE = 1.0
MAX_SEQUENCE_LENGTH = 256
DEFAULT_PROMPT = ("gnlbq4 style illustration. The character from image 1 is standing with the weight on one leg, one hand on the hip, "
                  "with a gentle smile, in a garden with stone paths in soft morning light. Head to feet.")


def file_sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)

    return digest.hexdigest()


def list_files(root, with_sha=True):
    """폴더 안 파일의 상대 경로 → {size, sha256}. 표시 파일 자신은 뺀다."""
    root = Path(root)
    rows = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != MARKER):
        row = dict(size=path.stat().st_size)
        if with_sha:
            row["sha256"] = file_sha256(path)

        rows[path.relative_to(root).as_posix()] = row

    return rows


def library_versions():
    import bitsandbytes
    import diffusers
    import torch
    import transformers
    return dict(
        torch=torch.__version__,
        diffusers=diffusers.__version__,
        transformers=transformers.__version__,
        bitsandbytes=bitsandbytes.__version__
    )


def convert(source, target):
    """원본 폴더 → 4비트 저장본. 이미 있는 폴더에는 쓰지 않는다."""
    import torch
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers import Flux2Transformer2DModel
    from transformers import BitsAndBytesConfig as TransformersBnb
    from transformers import Qwen3ForCausalLM
    source, target = Path(source), Path(target)
    if target.exists():
        raise SystemExit(f"저장 폴더가 이미 있습니다: {target}")

    require_mode(source, "quantize_at_load")          # 원본이 아니면 변환하지 않는다
    if not is_original(source):                        # 변환은 더 엄격하게: 두 부품의 config가 읽혀야 한다
        raise SystemExit(f"온전한 원본 폴더가 아닙니다: {folder_state(source)}")

    apply_memory_cap()                                 # 변환도 그리기와 같은 GPU 예약 상한 안에서 한다
    target.mkdir(parents=True)
    seconds = {}
    started = time.time()
    transformer = Flux2Transformer2DModel.from_pretrained(str(source / "transformer"), torch_dtype=torch.bfloat16, local_files_only=True,
                                                          quantization_config=DiffusersBnb(**QUANT_KWARGS, bnb_4bit_compute_dtype=torch.bfloat16))
    transformer.save_pretrained(str(target / "transformer"))
    seconds["transformer"] = round(time.time() - started, 1)
    del transformer
    torch.cuda.empty_cache()
    started = time.time()
    encoder = Qwen3ForCausalLM.from_pretrained(str(source / "text_encoder"), dtype=torch.bfloat16, local_files_only=True,
                                               quantization_config=TransformersBnb(**QUANT_KWARGS, bnb_4bit_compute_dtype=torch.bfloat16))
    encoder.save_pretrained(str(target / "text_encoder"))
    seconds["text_encoder"] = round(time.time() - started, 1)
    del encoder
    torch.cuda.empty_cache()
    for name in COPIED:
        item = source / name
        if item.is_dir():
            shutil.copytree(item, target / name)
        elif item.is_file():
            shutil.copy2(item, target / name)

    record = dict(schema=1, method="bitsandbytes_4bit_nf4_double_quant_bfloat16", quant_kwargs=dict(QUANT_KWARGS, bnb_4bit_compute_dtype="bfloat16"),
                  quantized=list(QUANTIZED), copied=[n for n in COPIED if (target / n).exists()], source=str(source),
                  source_files=list_files(source, with_sha=False), files=list_files(target), seconds=seconds, libraries=library_versions(),
                  peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    record["total_bytes"] = sum(row["size"] for row in record["files"].values())
    if record["peak_reserved_gib"] > MEMORY_CAP_GIB:
        raise SystemExit(
            f"변환 중 GPU 예약 최고 {record['peak_reserved_gib']}GiB가 상한 {MEMORY_CAP_GIB}GiB를 넘었습니다. 저장본 표시를 남기지 않습니다."
        )

    (target / MARKER).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    require_mode(target, "prequantized")               # 표시·두 config·파일 크기가 맞아야 변환 성공이다(실패하면 만든 파일은 그대로 둔다)
    print(json.dumps(dict(target=str(target), total_gib=round(record["total_bytes"] / 2**30, 2), seconds=seconds), ensure_ascii=False))
    return record


def apply_memory_cap():
    """앱과 같은 GPU 예약 상한. CUDA에 무엇을 올리기 전에 부른다."""
    import torch
    torch.cuda.set_per_process_memory_fraction(
        MEMORY_CAP_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.cuda.reset_peak_memory_stats()


def four_bit_layers(module):
    """4비트로 올라간 층의 수(bitsandbytes Linear4bit). 0이면 줄어 있지 않은 것이다."""
    import bitsandbytes
    return sum(1 for layer in module.modules() if isinstance(layer, bitsandbytes.nn.Linear4bit))


def read_pipeline(model_dir, mode, **components):
    """mode에 맞는 폴더만, 그 방식으로만 읽는다(다른 방식으로 넘어가지 않는다). GPU 상한은 모델을 읽기 전에 건다.
    components: 부품을 직접 넘기거나 None으로 빼고 읽을 때(예: text_encoder=None). diffusers는 None으로 넘긴 부품을 읽지 않는다."""
    import torch
    from diffusers import Flux2KleinPipeline
    from diffusers.quantizers import PipelineQuantizationConfig
    require_mode(model_dir, mode)
    apply_memory_cap()
    if mode == "prequantized":
        return Flux2KleinPipeline.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True,
                                                  **components)

    quant = PipelineQuantizationConfig(quant_backend="bitsandbytes_4bit",
                                       quant_kwargs=dict(QUANT_KWARGS, bnb_4bit_compute_dtype=torch.bfloat16),
                                       components_to_quantize=[name for name in QUANTIZED if name not in components])
    return Flux2KleinPipeline.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, quantization_config=quant,
                                              low_cpu_mem_usage=True, local_files_only=True, **components)


def attach_style(pipe, lora, weight=1.0, required=QUANTIZED):
    """그림체 LoRA를 붙이고 4비트 층 수를 센다. required: 반드시 4비트여야 하는 부품(문장 인코더를 뺀 읽기는 transformer만).
    반환: 부품별 4비트 층 수."""
    lora = Path(lora)
    pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="style")
    pipe.set_adapters(["style"], adapter_weights=[weight])
    layers = {
        name: four_bit_layers(getattr(pipe, name)) if getattr(pipe, name, None) is not None else 0 for name in required
    }
    if not all(layers.values()):          # 읽기는 됐지만 4비트가 아니면 비교할 대상이 아니다
        raise ModelFolderError(f"4비트로 올라가지 않은 부품이 있습니다: {layers}")

    return layers


def offload_pipeline(pipe):
    """앱과 같은 마무리: CPU 내려 두기 → VAE 타일."""
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()


def load_pipeline(model_dir, lora, mode, weight=1.0):
    """앱과 같은 순서로 준비한다(읽기 → LoRA → CPU 내려 두기 → VAE 타일). scripts/ram_breakdown.py는 세 단계를 따로 부른다.
    반환: (pipe, 올리기 초, 부품별 4비트 층 수)."""
    started = time.time()
    pipe = read_pipeline(model_dir, mode)
    layers = attach_style(pipe, lora, weight)
    seconds = round(time.time() - started, 1)
    offload_pipeline(pipe)
    return pipe, seconds, layers


def pixel_sha256(image):
    rgb = image.convert("RGB")
    return hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()


def draw(model_dir, lora, reference, out, seeds, prompt, mode):
    import torch
    from PIL import Image
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"seed가 겹칩니다: {seeds}")

    pipe, load_seconds, layers = load_pipeline(model_dir, lora, mode)
    image = Image.open(reference).convert("RGB")
    rows = []
    for seed in seeds:
        started = time.time()
        result = pipe(prompt=prompt, image=[image], width=OUTPUT_SIZE[0], height=OUTPUT_SIZE[1], num_inference_steps=STEPS,
                      guidance_scale=GUIDANCE, max_sequence_length=MAX_SEQUENCE_LENGTH,
                      generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
        path = out / f"seed{seed}.png"
        result.save(path)
        rows.append(
            dict(seed=seed, file=path.name, pixel_sha256=pixel_sha256(result), seconds=round(time.time() - started, 1))
        )

    record = dict(mode=mode, model=str(model_dir), lora=str(lora), lora_sha256=file_sha256(lora), reference=str(reference),
                  reference_sha256=file_sha256(reference), prompt=prompt, size=list(OUTPUT_SIZE), steps=STEPS, guidance=GUIDANCE,
                  load_seconds=load_seconds, peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
                  memory_cap_gib=MEMORY_CAP_GIB, four_bit_layers=layers, seeds=list(seeds), images=rows, libraries=library_versions())
    if record["peak_reserved_gib"] > MEMORY_CAP_GIB:
        record["error"] = "peak_reserved_over_cap"

    (out / "draw.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(mode=mode, load_seconds=load_seconds, peak_reserved_gib=record["peak_reserved_gib"],
                          images=[(r["seed"], r["pixel_sha256"][:12]) for r in rows]), ensure_ascii=False))
    if record.get("error"):
        raise SystemExit(f"GPU 예약 최고 {record['peak_reserved_gib']}GiB가 상한을 넘었습니다.")

    return record


def compare(first, second, expected_seeds=(42, 43), expected_modes=None):
    """두 draw 결과를 seed별로 견준다. 조건이 다르거나, seed가 빠지거나 겹치거나, 그림을 읽지 못하면 '같음'이라고 하지 않는다.
    expected_modes: (첫째 방식, 둘째 방식)을 주면 그 방식으로 그린 결과인지도 확인한다."""
    import numpy as np
    from PIL import Image
    first, second = Path(first), Path(second)
    a = json.loads((first / "draw.json").read_text(encoding="utf-8"))
    b = json.loads((second / "draw.json").read_text(encoding="utf-8"))
    problems = []
    if not all(
        a.get(key) == b.get(key) for key in ("prompt", "reference_sha256", "lora_sha256", "size", "steps", "guidance")
    ):
        problems.append("conditions_differ")

    if expected_modes is not None and (a.get("mode"), b.get("mode")) != tuple(expected_modes):
        problems.append(f"modes_are_{a.get('mode')}_and_{b.get('mode')}")

    for label, record in (("first", a), ("second", b)):
        seeds = [row.get("seed") for row in record.get("images", [])]
        if record.get("error"):
            problems.append(f"{label}_has_error")
        if len(set(seeds)) != len(seeds):
            problems.append(f"{label}_duplicate_seeds")
        if sorted(seeds) != sorted(expected_seeds):
            problems.append(f"{label}_seeds_are_{sorted(seeds)}")

    rows = []
    if not problems:
        other = {row["seed"]: row for row in b["images"]}
        for row in sorted(a["images"], key=lambda r: r["seed"]):
            match = other[row["seed"]]
            try:          # 기록된 SHA를 믿지 않고 그림 파일을 직접 읽어 다시 계산한다
                x_image = Image.open(first / row["file"])
                y_image = Image.open(second / match["file"])
                x_sha, y_sha = pixel_sha256(x_image), pixel_sha256(y_image)
            except (OSError, ValueError) as error:
                problems.append(f"seed_{row['seed']}_unreadable_{type(error).__name__}")
                continue

            if x_sha != row.get("pixel_sha256") or y_sha != match.get("pixel_sha256"):
                problems.append(f"seed_{row['seed']}_file_differs_from_record")
                continue

            entry = dict(seed=row["seed"], identical=x_sha == y_sha)
            if not entry["identical"]:
                x = np.asarray(x_image.convert("RGB"), dtype=np.int16)
                y = np.asarray(y_image.convert("RGB"), dtype=np.int16)
                if x.shape != y.shape:
                    problems.append(f"seed_{row['seed']}_sizes_differ")
                    continue

                difference = np.abs(x - y)
                entry.update(mean_abs_difference=round(float(difference.mean()), 4), max_abs_difference=int(difference.max()),
                             changed_pixel_share=round(float((difference.max(axis=2) > 0).mean()), 4))

            rows.append(entry)

    complete = not problems and len(rows) == len(expected_seeds)
    result = dict(first=dict(mode=a.get("mode"), load_seconds=a.get("load_seconds"), peak_reserved_gib=a.get("peak_reserved_gib")),
                  second=dict(mode=b.get("mode"), load_seconds=b.get("load_seconds"), peak_reserved_gib=b.get("peak_reserved_gib")),
                  expected_seeds=list(expected_seeds), complete=complete, problems=problems, seeds=rows,
                  all_identical=complete and all(row["identical"] for row in rows))
    (second / "compare.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return result


APP_SEEDS = (42, 43, 44)          # 앱이 한 요청에 만드는 후보(genai_lab/style_redraw_flux.SEEDS)


def run_candidates(folder, expected_seeds, label, problems):
    """앱 실행 폴더의 generation.json에서 최종 후보를 읽는다. 반환: (요약, {seed: 최종 후보 파일 이름}).
    후보 seed가 기대와 다르거나(빠짐·남음) 겹치면, 또는 후보에 파일 이름이 없으면 problems에 적는다."""
    try:
        record = json.loads((folder / "generation.json").read_text(encoding="utf-8"))
        candidates = record["candidates"]
        if not isinstance(candidates, list):
            raise ValueError("candidates가 목록이 아닙니다")
    except (OSError, ValueError, KeyError, TypeError) as error:
        problems.append(f"{label}_no_generation_record_{type(error).__name__}")
        return dict(folder=str(folder), error=f"{type(error).__name__}: {error}"), {}

    seeds = [row.get("seed") if isinstance(row, dict) else None for row in candidates]
    summary = dict(folder=str(folder), format=(record.get("model") or {}).get("format"), load_seconds=record.get("load_seconds"),
                   peak_reserved_gib=record.get("peak_reserved_gib"), candidate_seeds=seeds)
    if len(set(seeds)) != len(seeds):
        problems.append(f"{label}_duplicate_seeds_{seeds}")

    if (
        sorted(seed for seed in seeds if isinstance(seed, int)) != sorted(expected_seeds)
        or len(seeds) != len(expected_seeds)
    ):
        problems.append(f"{label}_candidate_seeds_are_{seeds}")

    files = {}
    for row in candidates:
        if not isinstance(row, dict):
            continue

        name = row.get("file")
        if not isinstance(name, str) or not name or Path(name).name != name:
            problems.append(f"{label}_seed_{row.get('seed')}_has_no_file_name")
            continue

        files.setdefault(row.get("seed"), name)

    return summary, files


def compare_runs(first, second, out=None, expected_seeds=APP_SEEDS, expected_formats=None):
    """앱 실행 폴더(…/runs/<id>/flux) 두 개를 견준다. '같음'은 다음이 모두 맞을 때만이다:
    두 generation.json의 최종 후보 seed가 expected_seeds와 빠짐·겹침 없이 같고, 각 후보의 최종 그림 파일이 양쪽에 실제로 있고 읽히며,
    seed마다 픽셀이 같다. 중간 그림(result-raw-* 등)은 최종 후보를 대신하지 못한다 — 양쪽에 다 있는 것만 추가 증거로 따로 견준다.
    expected_formats: (첫째 형식, 둘째 형식)을 주면 generation.json의 model.format도 확인한다.
    하나라도 어긋나면 불완전(complete=False)이고 all_identical은 False다."""
    from PIL import Image
    first, second = Path(first), Path(second)
    expected_seeds = tuple(expected_seeds)
    problems, rows, extra_rows = [], [], []
    side_a, files_a = run_candidates(first, expected_seeds, "first", problems)
    side_b, files_b = run_candidates(second, expected_seeds, "second", problems)
    if expected_formats is not None and (side_a.get("format"), side_b.get("format")) != tuple(expected_formats):
        problems.append(f"formats_are_{side_a.get('format')}_and_{side_b.get('format')}")

    final_names = set()
    for seed in expected_seeds:          # 최종 후보: seed마다 양쪽 파일이 있어야 하고 읽혀야 한다
        name_a, name_b = files_a.get(seed), files_b.get(seed)
        if name_a is None or name_b is None:
            problems.append(f"seed_{seed}_missing_in_{'first' if name_a is None else 'second'}_record")
            continue

        final_names.update((name_a, name_b))
        path_a, path_b = first / name_a, second / name_b
        missing = [label for label, path in (("first", path_a), ("second", path_b)) if not path.is_file()]
        if missing:
            problems.append(f"seed_{seed}_final_file_missing_in_{'_and_'.join(missing)}")
            continue

        try:
            x, y = pixel_sha256(Image.open(path_a)), pixel_sha256(Image.open(path_b))
        except (OSError, ValueError) as error:
            problems.append(f"seed_{seed}_final_file_unreadable_{type(error).__name__}")
            continue

        rows.append(dict(seed=seed, files=[name_a, name_b], identical=x == y, pixel_sha256=[x, y]))

    names_a = {path.name for path in first.glob("result*.png")} - final_names          # 중간 그림: 참고 증거
    names_b = {path.name for path in second.glob("result*.png")} - final_names
    for name in sorted(names_a & names_b):
        try:
            x, y = pixel_sha256(Image.open(first / name)), pixel_sha256(Image.open(second / name))
            extra_rows.append(dict(file=name, identical=x == y))
        except (OSError, ValueError) as error:
            extra_rows.append(dict(file=name, identical=None, error=type(error).__name__))

    complete = not problems and len(rows) == len(expected_seeds)
    result = dict(first=side_a, second=side_b, expected_seeds=list(expected_seeds), complete=complete, problems=problems, candidates=rows,
                  all_identical=complete and all(row["identical"] for row in rows),
                  intermediate=dict(compared=extra_rows, only_in_first=sorted(names_a - names_b), only_in_second=sorted(names_b - names_a),
                                    all_identical=all(row["identical"] is True for row in extra_rows),
                                    note="중간 그림은 참고 증거다. 최종 후보의 같음 판정에는 쓰지 않는다."))
    if out:
        Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(dict(all_identical=result["all_identical"], complete=complete, problems=problems,
                          different_seeds=[row["seed"] for row in rows if not row["identical"]],
                          intermediate_compared=len(extra_rows), intermediate_identical=result["intermediate"]["all_identical"],
                          first=side_a, second=side_b), ensure_ascii=False))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("convert")
    step.add_argument("source")
    step.add_argument("target")
    step = commands.add_parser("draw")
    step.add_argument("model")
    step.add_argument("lora")
    step.add_argument("reference")
    step.add_argument("out")
    step.add_argument("--mode", required=True, choices=MODES, help="폴더를 읽는 방식. 폴더가 이 방식에 맞지 않으면 멈춘다(다른 방식으로 넘어가지 않음)")
    step.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    step.add_argument("--prompt", default=DEFAULT_PROMPT)
    step = commands.add_parser("compare")
    step.add_argument("first")
    step.add_argument("second")
    step.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    step.add_argument("--modes", nargs=2, choices=MODES, default=None, metavar=("FIRST", "SECOND"))
    step = commands.add_parser("compare-runs")
    step.add_argument("first")
    step.add_argument("second")
    step.add_argument("--out", default=None)
    step.add_argument("--seeds", type=int, nargs="+", default=list(APP_SEEDS))
    step.add_argument("--formats", nargs=2, choices=MODES, default=None, metavar=("FIRST", "SECOND"))
    args = parser.parse_args(argv)
    if args.command == "convert":
        convert(args.source, args.target)
    elif args.command == "draw":
        draw(args.model, args.lora, args.reference, args.out, args.seeds, args.prompt, args.mode)
    elif args.command == "compare-runs":
        result = compare_runs(
            args.first, args.second, args.out, expected_seeds=args.seeds, expected_formats=args.formats
        )
        return 0 if result["all_identical"] else 2 if result["complete"] else 3
    else:
        result = compare(args.first, args.second, expected_seeds=args.seeds, expected_modes=args.modes)
        return 0 if result["all_identical"] else 2 if result["complete"] else 3

    return 0


if __name__ == "__main__":
    sys.exit(main())
