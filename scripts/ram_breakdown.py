"""그리는 동안의 RAM이 무엇으로 이루어져 있는지 단계별로 나눠 재고, 문장 인코더를 내려놓아도 같은 그림이 나오는지 본다(메모리 단계 5번 도구).

앱 코드를 고치지 않는다. 모델 읽기는 scripts/flux_prequantize.py와 같은 함수를 쓰고(앱과 같은 순서), 설정값도 그 상수를 가져다 쓴다.

사용(GPU 필요):
  python scripts/ram_breakdown.py <FLUX 폴더> <그림체 LoRA 파일> <참조 그림> <출력 폴더> --mode quantize_at_load|prequantized
                                  [--seeds 42 43] [--prompt "..."] [--trim-working-set]
  python scripts/ram_breakdown.py encode <FLUX 폴더> <출력 폴더> --mode … [--prompt "..."]
      문장 인코더와 토크나이저만 읽어(transformer·VAE는 읽지 않음) 임베딩을 embeddings.safetensors로 저장한다(bfloat16 그대로).
      단계 기록은 encode.json. 단계: 시작 / torch / diffusers·transformers / GPU 상한 + CUDA / 인코더 읽기 / 인코딩 / 저장 / 끝.
  python scripts/ram_breakdown.py draw-only <FLUX 폴더> <LoRA> <참조 그림> <임베딩 파일> <출력 폴더> --mode … --compare-with <1차 출력 폴더>
                                  [--seeds 42 43] [--trim-working-set]
      문장 인코더·토크나이저 없이 파이프라인을 읽고(text_encoder=None, tokenizer=None) 저장된 임베딩으로 그린다(d-seed<seed>.png).
      1차 출력 폴더의 A 그림(a-seed<seed>.png와 그 폴더 breakdown.json의 기록)과 seed별 픽셀을 견준다. 기록은 draw-only.json.
      단계: 시작 / torch / diffusers·transformers / GPU 상한 + CUDA / 파이프라인 읽기(인코더 없음) / LoRA + 내려 두기 + VAE 타일 /
      임베딩 읽기 / 그리기 / 끝.

--trim-working-set: 각 단계를 시작하기 직전에 이 프로세스의 작업 집합을 비운다(Windows EmptyWorkingSet — 할당을 풀지 않고 페이지를
  작업 집합에서 뺄 뿐이다. 다시 건드린 페이지만 돌아온다). 단계마다 비우기 직전·직후 RSS와 전용 바이트, API 성공(trim_ok)과
  RSS가 실제로 줄었는지(trim_reduced_rss)를 적고, rss_regrowth_gib = 단계 표본 최고 RSS − 비운 직후 RSS(비운 뒤 관찰된 RSS 증가량)를 적는다.
  이 값은 단계가 접근한 전체 양도, 실제 필요 RAM도 아니다. 비우기가 실패했거나 RSS가 줄지 않았으면 regrowth_status=not_evaluable, 값은 null.
  Windows가 아니거나 호출이 실패해도 실행은 계속한다.
  인코더 해제 단계(9단계) 직전에는 비우지 않는다. 대신 9단계 안에서 순서대로: 인코더를 둔 채 비우기(대조, control_trim_encoder_kept) →
  해제 직전 RSS → 해제 → 해제 직후 RSS(비우기 없음). 그 뒤 10단계 직전의 비우기와 B 그리기의 증가량이 따로 남는다.
시간: timing = 첫 그림 전 고정 시간, 그 밖의 비그리기 시간, 장당 시간. 장수가 다른 실행끼리 전체 시간을 속도 개선으로 견주지 않는다.

단계(각 단계가 끝날 때 이 프로세스의 RSS·전용 바이트와 GPU 예약을 적는다):
   1 시작 / 2 torch 가져오기 / 3 diffusers·transformers 가져오기 / 4 GPU 상한 + CUDA 시작 / 5 파이프라인 읽기 /
   6 LoRA + CPU 내려 두기 + VAE 타일 / 7 문장을 숫자로 바꾸기(encode_prompt, 임베딩 보관) /
   8 A 그림(인코더가 있는 상태, 임베딩을 넘겨 seed마다 한 장) / 9 문장 인코더 내려놓기 /
  10 B 그림(인코더가 없는 상태, 같은 임베딩·같은 seed) / 11 끝
단계마다 시작·끝 시각(벽시계, 단조 시계, 프로세스 시작 뒤 초)과 그 단계 동안의 RSS·전용 바이트 최고(0.25초 표본, 이 프로세스만)를 적는다.
바깥의 scripts/memory_probe.py 표본(t = 감시 시작 뒤 초)은 '프로세스 시작 뒤 초'와 거의 같은 축이다.

출력: breakdown.json(단계 기록, 단계 사이 증가량, 인코더 내려놓기 효과, A·B 픽셀 SHA와 같음 여부, 올리기 시간, GPU 예약 최고),
      a-seed<seed>.png, b-seed<seed>.png
종료 코드: 0 = 끝까지 돌았고 비교한 두 쪽이 모든 seed에서 같음(encode는 저장 성공), 2 = 끝까지 돌았고 다른 seed가 있음,
           1 = 실패(인자 오류, seed 빠짐·겹침, 그림 읽기 실패, 비교 조건 다름, GPU 예약 상한 초과, 실행 중 오류).
"""
import argparse
import gc
import hashlib
import json
import sys
import threading
import time
import traceback
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import flux_prequantize as fp  # noqa: E402  설정값·읽기 함수를 한 곳에서 가져온다(값이 둘로 갈라지지 않게)

GIB = 2 ** 30
STAGES = ("start", "import torch", "import diffusers+transformers", "gpu cap + cuda start", "read pipeline",
         "lora + cpu offload + vae tiling", "encode prompt", "draw A (encoder kept)", "release text encoder",
         "draw B (encoder released)", "end")
ENCODE_STAGES = ("start", "import torch", "import diffusers+transformers", "gpu cap + cuda start", "read text encoder",
                 "encode prompt", "save embeddings", "end")
DRAW_ONLY_STAGES = ("start", "import torch", "import diffusers+transformers", "gpu cap + cuda start", "read pipeline (no text encoder)",
                    "lora + cpu offload + vae tiling", "load embeddings", "draw", "end")
SUBCOMMANDS = ("encode", "draw-only")
EMBEDDING_KEY = "prompt_embeds"


class Failure(Exception):
    """종료 코드 1로 끝내는 실패(기록은 남긴다)."""


class Parser(argparse.ArgumentParser):
    """인자 오류도 종료 코드 1(실패)로 끝낸다 — argparse 기본값 2는 'A·B가 다름'과 겹친다."""
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: 오류: {message}\n")


def memory_now():
    import psutil
    info = psutil.Process().memory_info()
    return info.rss, getattr(info, "private", info.vms)


def trim_working_set():
    """이 프로세스의 작업 집합을 비운다(Windows psapi.EmptyWorkingSet). 반환: dict(ok, error). 실패해도 예외를 내지 않는다."""
    if sys.platform != "win32":
        return dict(ok=False, error=f"Windows가 아님({sys.platform})")

    try:
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        psapi.EmptyWorkingSet.restype = ctypes.c_int
        if psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
            return dict(ok=True, error=None)

        return dict(ok=False, error=f"EmptyWorkingSet 실패(오류 {ctypes.get_last_error()})")
    except Exception as error:          # 비우기 실패는 측정을 멈출 이유가 아니다 — 적고 계속한다
        return dict(ok=False, error=f"{type(error).__name__}: {error}")


def trim_point(trimmer):
    """작업 집합을 비우고 직전·직후 RSS·전용 바이트를 잰다(바이트). API 성공(trim_ok)과 RSS가 실제로 줄었는지는 따로 본다."""
    rss_before, private_before = memory_now()
    started = time.monotonic()
    result = trimmer()
    seconds = time.monotonic() - started
    rss_after, private_after = memory_now()
    return dict(trim_ok=bool(result.get("ok")), trim_error=result.get("error"), trim_seconds=round(seconds, 2),
                rss_before_trim=rss_before, rss_after_trim=rss_after, private_before_trim=private_before, private_after_trim=private_after)


def trim_fields(point):
    """기록용(GiB) 비우기 값. trim_reduced_rss = 비운 직후 RSS가 직전보다 실제로 작은가."""
    return dict(trim_ok=point["trim_ok"], trim_error=point["trim_error"], trim_seconds=point["trim_seconds"],
                rss_before_trim_gib=round(point["rss_before_trim"] / GIB, 3), rss_after_trim_gib=round(point["rss_after_trim"] / GIB, 3),
                private_before_trim_gib=round(point["private_before_trim"] / GIB, 3),
                private_after_trim_gib=round(point["private_after_trim"] / GIB, 3),
                trim_reduced_rss=point["rss_after_trim"] < point["rss_before_trim"])


def rss_regrowth(peak_rss, point):
    """비운 뒤 관찰된 RSS 증가량(GiB) = 단계 표본 최고 RSS − 비운 직후 RSS.
    0.25초 표본으로 본 상주 메모리의 증가일 뿐, 단계가 접근한 전체 양이나 '실제 필요 RAM'이 아니다.
    비우기 호출이 실패했거나 비운 직후 RSS가 줄지 않았으면 평가 불가다(0이나 다른 값으로 채우지 않는다).
    반환: (값 또는 None, 상태 'observed' | 'not_evaluable', 이유 또는 None)."""
    if not point["trim_ok"]:
        return None, "not_evaluable", f"비우기 호출 실패: {point['trim_error']}"
    if point["rss_after_trim"] >= point["rss_before_trim"]:
        return None, "not_evaluable", "비운 직후 RSS가 줄지 않음"

    return round(max(0, peak_rss - point["rss_after_trim"]) / GIB, 3), "observed", None


class PeakSampler:
    """한 단계 동안 이 프로세스의 RSS·전용 바이트 최고를 0.25초마다 잰다."""
    def __init__(self, interval=0.25):
        self.interval, self.peak_rss, self.peak_private = interval, 0, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _take(self):
        rss, private = memory_now()
        self.peak_rss, self.peak_private = max(self.peak_rss, rss), max(self.peak_private, private)

    def _run(self):
        while not self._stop.is_set():
            self._take()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._take()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._take()
        return False


class Recorder:
    """단계 기록. 각 단계는 끝날 때의 메모리와 그 단계 동안의 최고를 갖는다."""
    def __init__(self, process_start=None, names=STAGES, trim=False, trimmer=None):
        if process_start is None:
            import psutil
            process_start = psutil.Process().create_time()

        self.process_start, self.rows, self.torch = process_start, [], None
        self.names, self.trim, self.trimmer = names, trim, trimmer or trim_working_set

    def stage(self, number, extra=None, trim=True):
        """trim=False: 비우기를 켠 실행에서도 이 단계 직전에는 비우지 않는다(인코더 해제 단계 — 해제 효과와 비우기 효과를 섞지 않게)."""
        return _Stage(self, number, extra, trim)


class _Stage:
    def __init__(self, recorder, number, extra, trim=True):
        self.recorder, self.number, self.extra, self.allow_trim = recorder, number, dict(extra or {}), trim

    def __enter__(self):
        self.trimmed = None
        if self.recorder.trim and self.allow_trim:          # 단계를 시작하기 직전에 비운다. 비우는 시간은 단계 시간에 넣지 않는다
            self.trimmed = trim_point(self.recorder.trimmer)
        elif self.recorder.trim:
            self.extra["trim_skipped"] = "이 단계 직전에는 비우지 않음"

        self.wall, self.mono = time.time(), time.monotonic()
        torch = self.recorder.torch
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()

        self.sampler = PeakSampler().__enter__()
        return self.extra

    def __exit__(self, kind, error, tb):
        self.sampler.__exit__(kind, error, tb)
        rss, private = memory_now()
        end_wall, end_mono = time.time(), time.monotonic()
        row = dict(step=self.number, name=self.recorder.names[self.number - 1],
                   started_wall=round(self.wall, 3), ended_wall=round(end_wall, 3),
                   started_monotonic=round(self.mono, 3), ended_monotonic=round(end_mono, 3),
                   started_since_process_start=round(self.wall - self.recorder.process_start, 2),
                   ended_since_process_start=round(end_wall - self.recorder.process_start, 2),
                   seconds=round(end_mono - self.mono, 2),
                   rss_gib=round(rss / GIB, 3), private_gib=round(private / GIB, 3),
                   peak_rss_gib=round(self.sampler.peak_rss / GIB, 3), peak_private_gib=round(self.sampler.peak_private / GIB, 3))
        torch = self.recorder.torch
        if torch is not None and torch.cuda.is_initialized():
            row.update(cuda_reserved_gib=round(torch.cuda.memory_reserved() / GIB, 3),
                       cuda_allocated_gib=round(torch.cuda.memory_allocated() / GIB, 3),
                       stage_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 3))

        if self.trimmed is not None:
            value, status, reason = rss_regrowth(self.sampler.peak_rss, self.trimmed)
            row.update(
                trim_fields(self.trimmed), rss_regrowth_gib=value, regrowth_status=status, regrowth_reason=reason
            )

        if kind is not None:
            row["error"] = f"{kind.__name__}: {error}"

        row.update(self.extra)
        self.recorder.rows.append(row)
        return False


def deltas(rows):
    """단계 기록 → 바로 앞 단계와의 차이(RSS·전용 바이트·GPU 예약, GiB). 값이 없는 칸은 None."""
    result = []
    for before, after in zip(rows, rows[1:]):
        row = dict(step=after["step"], name=after["name"])
        for key in ("rss_gib", "private_gib", "cuda_reserved_gib"):
            row[key] = round(after[key] - before[key], 3) if key in after and key in before else None

        result.append(row)

    return result


def release_effect(rows):
    """인코더 내려놓기(9단계) 효과와 A·B 그리는 구간 최고의 차이. 해당 단계가 없으면 None.
    9단계에 해제 직전·직후 값(release_*_before/after_gib)이 있으면 그것으로 뺀다(비우기가 사이에 끼지 않는 구간).
    없으면(옛 기록) 8단계 끝과 9단계 끝을 뺀다.
    비우기를 켠 실행이면 trim_control: 같은 시점(A 그리기 뒤)에 인코더를 둔 채 비운 값과, 해제 뒤 B 직전에 비운 값을 견준다."""
    by = {row["step"]: row for row in rows}
    effect = dict(after_release_minus_before=None, release_basis=None, draw_peak_b_minus_a=None, trim_control=None)
    if 9 in by and "release_rss_before_gib" in by[9]:
        nine = by[9]
        effect["after_release_minus_before"] = dict(
            rss_gib=round(nine["release_rss_after_gib"] - nine["release_rss_before_gib"], 3),
            private_gib=round(nine["release_private_after_gib"] - nine["release_private_before_gib"], 3))
        if "release_cuda_reserved_before_gib" in nine:
            effect["after_release_minus_before"]["cuda_reserved_gib"] = round(
                nine["release_cuda_reserved_after_gib"] - nine["release_cuda_reserved_before_gib"], 3)

        effect["release_basis"] = "release_stage_before_after_no_trim_between"
    elif 8 in by and 9 in by:
        effect["after_release_minus_before"] = {k: round(by[9][k] - by[8][k], 3) for k in ("rss_gib", "private_gib", "cuda_reserved_gib")
                                                if k in by[8] and k in by[9]}
        effect["release_basis"] = "stage_8_end_to_stage_9_end"

    if 8 in by and 10 in by:
        effect["draw_peak_b_minus_a"] = {k: round(by[10][k] - by[8][k], 3) for k in ("peak_rss_gib", "peak_private_gib", "stage_peak_reserved_gib")
                                         if k in by[8] and k in by[10]}

    control = by.get(9, {}).get("control_trim_encoder_kept")
    if control is not None and 10 in by and "rss_after_trim_gib" in by[10]:
        after_release = by[10]
        valid = all(point.get("trim_ok") and point.get("trim_reduced_rss") for point in (control, after_release))
        effect["trim_control"] = dict(
            valid=valid,
            encoder_kept_rss_before_trim_gib=control["rss_before_trim_gib"], encoder_kept_rss_after_trim_gib=control["rss_after_trim_gib"],
            encoder_released_rss_before_trim_gib=after_release["rss_before_trim_gib"],
            encoder_released_rss_after_trim_gib=after_release["rss_after_trim_gib"],
            after_trim_released_minus_kept_gib=(round(after_release["rss_after_trim_gib"] - control["rss_after_trim_gib"], 3)
                                                if valid else None),
            regrowth_draw_a_gib=by.get(8, {}).get("rss_regrowth_gib"), regrowth_draw_b_gib=after_release.get("rss_regrowth_gib"),
            note="A 그리기 뒤 같은 시점: 인코더를 둔 채 비움(대조) → 해제(비우기 없음) → B 직전 비움. 비운 값의 차이는 인코더 객체 크기로 단정하지 않는다")

    return effect


def timing(rows, images):
    """시간을 고정 시간(첫 그림 전)·그 밖의 비그리기 시간·장당 시간으로 나눈다.
    장수가 다른 실행끼리 전체 시간을 속도 개선으로 견주지 않는다 — 고정 시간과 장당 시간을 따로 견준다."""
    drawing = [row for row in rows if row["name"].startswith("draw")]
    first_draw = min((row["step"] for row in drawing), default=None)
    before = [row for row in rows if first_draw is None or row["step"] < first_draw]
    after = [
        row
        for row in rows
        if first_draw is not None and row["step"] > first_draw and not row["name"].startswith("draw")
    ]
    per_image = [row["seconds"] for row in images]
    return dict(fixed_before_first_image_seconds=round(sum(row["seconds"] for row in before), 2),
                other_non_drawing_seconds=round(sum(row["seconds"] for row in after), 2),
                drawing_stage_seconds=round(sum(row["seconds"] for row in drawing), 2),
                image_count=len(per_image), per_image_seconds=per_image,
                mean_per_image_seconds=round(sum(per_image) / len(per_image), 2) if per_image else None,
                trim_seconds=round(sum(row.get("trim_seconds") or 0 for row in rows), 2),
                note="장수가 다른 실행끼리 전체 시간을 속도 개선으로 비교하지 않는다. 고정 시간과 장당 시간을 따로 본다. 단계 시간에는 비우기 시간이 들어 있지 않다")


def file_pixel_sha(path):
    from PIL import Image
    with Image.open(path) as image:
        return fp.pixel_sha256(image)


def compare_ab(out, seeds, a_rows, b_rows):
    """1차 실행의 A·B 비교(같은 폴더의 a-seed*.png, b-seed*.png)."""
    return compare_sets(seeds, ("a", out, a_rows, "a"), ("b", out, b_rows, "b"))


def compare_sets(seeds, first, second, problems=None):
    """두 그림 묶음 비교. first/second = (이름, 폴더, 기록, 파일 머리), 그림 파일은 <폴더>/<머리>-seed<seed>.png.
    정해진 seed가 양쪽에 빠짐·겹침 없이 하나씩 있고, 그림 파일을 직접 읽어 기록과 같을 때만 '완전'이다.
    problems: 비교 전에 이미 찾은 문제(조건 다름 등) — 있으면 완전이 아니다.
    반환: dict(complete, all_identical, problems, seeds=[{seed, <이름1>, <이름2>, identical}])."""
    problems, table = list(problems or []), []
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds):
        problems.append(f"정해진 seed가 겹칩니다: {seeds}")
    if not seeds:
        problems.append("정해진 seed가 없습니다.")

    for label, _, rows, _ in (first, second):
        got = [row.get("seed") for row in rows]
        if len(set(got)) != len(got):
            problems.append(f"{label.upper()} 기록의 seed가 겹칩니다: {got}")

        extra = sorted(set(got) - set(seeds), key=str)
        if extra:
            problems.append(f"{label.upper()} 기록에 정해지지 않은 seed가 있습니다: {extra}")

    for seed in dict.fromkeys(seeds):
        entry = dict(seed=seed, identical=False)
        for label, folder, rows, prefix in (first, second):
            matched = [row for row in rows if row.get("seed") == seed]
            path = Path(folder) / f"{prefix}-seed{seed}.png"
            if len(matched) != 1:
                problems.append(f"{label.upper()} seed {seed} 기록이 {len(matched)}개입니다.")
                continue

            try:
                sha = file_pixel_sha(path)
            except Exception as error:          # 없음·손상 모두 읽기 실패
                problems.append(f"{label.upper()} seed {seed} 그림을 읽지 못했습니다: {type(error).__name__}")
                continue

            if sha != matched[0].get("pixel_sha256"):
                problems.append(f"{label.upper()} seed {seed} 파일의 픽셀이 기록과 다릅니다.")
                continue

            entry[label] = sha

        left, right = entry.get(first[0]), entry.get(second[0])
        entry["identical"] = bool(left) and left == right
        table.append(entry)

    complete = not problems
    return dict(
        complete=complete,
        all_identical=complete and all(row["identical"] for row in table),
        problems=problems,
        seeds=table
    )


def save_embeddings(path, embeddings, meta):
    """임베딩을 정밀도 그대로(bfloat16) safetensors로 저장한다. meta는 문자열로 함께 적는다. 반환: 파일 SHA-256."""
    from safetensors.torch import save_file
    save_file(
        {EMBEDDING_KEY: embeddings.detach().contiguous().cpu()},
        str(path),
        metadata={k: str(v) for k, v in meta.items()}
    )
    return fp.file_sha256(path)


def load_embeddings(path):
    """반환: (임베딩 텐서(CPU, 저장한 정밀도 그대로), meta dict). 파일에 임베딩 하나만 있어야 한다."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as stream:
        meta = dict(stream.metadata() or {})
        if set(stream.keys()) != {EMBEDDING_KEY}:
            raise Failure(f"임베딩 파일의 내용이 예상과 다릅니다: {sorted(stream.keys())}")

        return stream.get_tensor(EMBEDDING_KEY), meta


def first_run_conditions(compare_with, expected):
    """draw-only가 견줄 1차 출력 폴더의 기록을 읽고 조건이 같은지 본다. expected: {키: 값}(문장·LoRA·참조 그림·읽기 방식 등).
    반환: (1차 A 그림 기록, 문제 목록)."""
    try:
        first = json.loads((Path(compare_with) / "breakdown.json").read_text(encoding="utf-8"))
    except Exception as error:
        return [], [f"견줄 1차 기록(breakdown.json)을 읽지 못했습니다: {type(error).__name__}"]

    problems = [f"1차 기록과 조건이 다릅니다: {key} = {first.get(key)!r}, 지금 = {value!r}"
                for key, value in expected.items() if first.get(key) != value]
    if first.get("error"):
        problems.append(f"1차 실행이 실패로 끝났습니다: {first['error']}")

    return list(first.get("images", {}).get("a", [])), problems


def exit_code(record):
    """0 = 완전·모두 같음, 2 = 완전·다른 seed 있음, 1 = 그 밖(실패)."""
    if record.get("error") or not record.get("comparison", {}).get("complete"):
        return 1

    return 0 if record["comparison"]["all_identical"] else 2


def draw_one(pipe, torch, image, embeddings, sequence_length, seed):
    return pipe(image=[image], width=fp.OUTPUT_SIZE[0], height=fp.OUTPUT_SIZE[1], num_inference_steps=fp.STEPS,
                guidance_scale=fp.GUIDANCE, prompt_embeds=embeddings, max_sequence_length=sequence_length,
                generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]


def run(args, record, recorder):
    out = Path(args.out)
    with recorder.stage(1):
        pass

    with recorder.stage(2):
        import torch

    recorder.torch = torch
    with recorder.stage(3):
        import diffusers  # noqa: F401
        import transformers  # noqa: F401
        from PIL import Image

    record["libraries"] = fp.library_versions()
    with recorder.stage(4):
        fp.apply_memory_cap()
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

    started = time.time()
    with recorder.stage(5):
        pipe = fp.read_pipeline(args.model, args.mode)

    with recorder.stage(6) as extra:
        layers = fp.attach_style(pipe, args.lora)
        record["load_seconds"] = round(time.time() - started, 1)          # flux_prequantize draw와 같은 범위(읽기 + LoRA)
        fp.offload_pipeline(pipe)
        extra["four_bit_layers"] = layers

    image = Image.open(args.reference).convert("RGB")
    from genai_lab.core.flux_prompt_delivery import plan_flux_prompt, validate_text_condition
    with recorder.stage(7) as extra:
        plan = plan_flux_prompt(pipe.tokenizer, args.prompt, fp.MAX_SEQUENCE_LENGTH)
        if plan["truncated"]:
            raise Failure(f"문장이 입력 한도를 넘었습니다({plan['token_count']}/{plan['limit']}).")

        length = plan["encoding_length"]
        with torch.inference_mode():
            embeddings, text_ids = pipe.encode_prompt(prompt=args.prompt, device=pipe._execution_device,
                                                      num_images_per_prompt=1, max_sequence_length=length)

        validate_text_condition(embeddings, text_ids, length, pipe.transformer.config.joint_attention_dim)
        extra.update(token_count=plan["token_count"], encoding_length=length, embedding_shape=list(embeddings.shape),
                     embedding_dtype=str(embeddings.dtype), embedding_device=str(embeddings.device))

    for label, number in (("a", 8), ("b", 10)):
        if label == "b":
            with recorder.stage(9, trim=False) as extra:          # 해제 단계 직전에는 비우지 않는다
                if recorder.trim:          # 대조: 같은 시점(A 그리기 뒤)에 인코더를 둔 채 비우기만 한 값
                    extra["control_trim_encoder_kept"] = trim_fields(trim_point(recorder.trimmer))

                rss, private = memory_now()
                extra.update(release_rss_before_gib=round(rss / GIB, 3), release_private_before_gib=round(private / GIB, 3),
                             release_cuda_reserved_before_gib=round(torch.cuda.memory_reserved() / GIB, 3))
                encoder = weakref.ref(pipe.text_encoder)
                pipe.remove_all_hooks()          # 내려 두기 사슬(transformer 훅 → 인코더 훅)이 인코더를 붙잡지 않게 먼저 푼다
                pipe.text_encoder = None
                gc.collect()
                torch.cuda.empty_cache()
                fp.offload_pipeline(pipe)        # 인코더 없이 사슬을 다시 건다(None 부품은 diffusers가 건너뛴다)
                gc.collect()
                rss, private = memory_now()          # 해제 직후(비우기 없음). B 직전 비우기는 10단계 기록에 따로 남는다
                extra.update(release_rss_after_gib=round(rss / GIB, 3), release_private_after_gib=round(private / GIB, 3),
                             release_cuda_reserved_after_gib=round(torch.cuda.memory_reserved() / GIB, 3))
                extra["encoder_released"] = encoder() is None
                if encoder() is not None:        # 다른 곳이 아직 붙잡고 있다 — 누가 잡고 있는지만 적고 계속 잰다
                    extra["encoder_referrers"] = sorted({type(ref).__name__ for ref in gc.get_referrers(encoder())})[
                        :12
                    ]

        rows = record["images"][label]
        with recorder.stage(number):
            for seed in args.seeds:
                t0 = time.time()
                result = draw_one(pipe, torch, image, embeddings, length, seed)
                path = out / f"{label}-seed{seed}.png"
                result.save(path)
                rows.append(dict(seed=seed, file=path.name, pixel_sha256=fp.pixel_sha256(result), seconds=round(time.time() - t0, 1)))

    record["peak_reserved_gib"] = max((row.get("stage_peak_reserved_gib", 0) for row in recorder.rows), default=0)
    with recorder.stage(11):
        pass


def start_stages(recorder, record):
    """encode·draw-only 공통 1~4단계(시작, torch, diffusers·transformers, GPU 상한 + CUDA). 반환: torch."""
    with recorder.stage(1):
        pass

    with recorder.stage(2):
        import torch

    recorder.torch = torch
    with recorder.stage(3):
        import diffusers  # noqa: F401
        import transformers  # noqa: F401

    record["libraries"] = fp.library_versions()
    with recorder.stage(4):
        fp.apply_memory_cap()
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

    return torch


def joint_attention_dim(model_dir):
    """transformer를 읽지 않고 설정 파일에서 임베딩 폭을 읽는다."""
    return json.loads((Path(model_dir) / "transformer" / "config.json").read_text(encoding="utf-8"))[
        "joint_attention_dim"
    ]


def run_encode(args, record, recorder):
    """문장 인코더·토크나이저만 읽어 임베딩을 저장한다(transformer·VAE는 None으로 빼고 읽는다)."""
    out = Path(args.out)
    torch = start_stages(recorder, record)
    with recorder.stage(5) as extra:
        pipe = fp.read_pipeline(args.model, args.mode, transformer=None, vae=None)
        layers = fp.four_bit_layers(pipe.text_encoder)
        if not layers:
            raise Failure("문장 인코더가 4비트로 올라가지 않았습니다.")

        extra.update(four_bit_layers=dict(text_encoder=layers), transformer_loaded=pipe.transformer is not None,
                     vae_loaded=pipe.vae is not None, text_encoder_device=str(next(pipe.text_encoder.parameters()).device))

    from genai_lab.core.flux_prompt_delivery import plan_flux_prompt, validate_text_condition
    with recorder.stage(6) as extra:
        plan = plan_flux_prompt(pipe.tokenizer, args.prompt, fp.MAX_SEQUENCE_LENGTH)
        if plan["truncated"]:
            raise Failure(f"문장이 입력 한도를 넘었습니다({plan['token_count']}/{plan['limit']}).")

        length = plan["encoding_length"]
        with torch.inference_mode():
            embeddings, text_ids = pipe.encode_prompt(prompt=args.prompt, device=pipe._execution_device,
                                                      num_images_per_prompt=1, max_sequence_length=length)

        validate_text_condition(embeddings, text_ids, length, joint_attention_dim(args.model))
        extra.update(token_count=plan["token_count"], encoding_length=length, embedding_shape=list(embeddings.shape),
                     embedding_dtype=str(embeddings.dtype), embedding_device=str(embeddings.device))

    with recorder.stage(7):
        path = out / "embeddings.safetensors"
        meta = dict(prompt_sha256=record["prompt_sha256"], mode=args.mode, model=str(args.model), encoding_length=length,
                    token_count=plan["token_count"], dtype=str(embeddings.dtype))
        record["embeddings"] = dict(file=path.name, sha256=save_embeddings(path, embeddings, meta), shape=list(embeddings.shape),
                                    dtype=str(embeddings.dtype), device_at_encoding=str(embeddings.device), meta=meta)

    record["peak_reserved_gib"] = max((row.get("stage_peak_reserved_gib", 0) for row in recorder.rows), default=0)
    with recorder.stage(8):
        pass


def run_draw_only(args, record, recorder):
    """문장 인코더·토크나이저 없이 파이프라인을 읽고 저장된 임베딩으로 그린다."""
    out = Path(args.out)
    torch = start_stages(recorder, record)
    from PIL import Image
    started = time.time()
    with recorder.stage(5) as extra:
        pipe = fp.read_pipeline(args.model, args.mode, text_encoder=None, tokenizer=None)
        extra.update(text_encoder_loaded=pipe.text_encoder is not None, tokenizer_loaded=pipe.tokenizer is not None)
        if pipe.text_encoder is not None or pipe.tokenizer is not None:
            raise Failure("문장 인코더나 토크나이저가 읽혔습니다. 인코더 없는 그리기를 잴 수 없습니다.")

    with recorder.stage(6) as extra:
        layers = fp.attach_style(pipe, args.lora, required=("transformer",))
        record["load_seconds"] = round(time.time() - started, 1)          # 1차와 같은 범위(읽기 + LoRA)
        fp.offload_pipeline(pipe)
        extra["four_bit_layers"] = layers

    image = Image.open(args.reference).convert("RGB")
    with recorder.stage(7) as extra:
        stored, meta = load_embeddings(args.embeddings)
        if str(stored.dtype) != meta.get("dtype"):
            raise Failure(f"임베딩 정밀도가 저장 기록과 다릅니다: {stored.dtype} / {meta.get('dtype')}")

        stored = stored.to(pipe._execution_device)          # 1차는 GPU에 있는 임베딩을 넘겼다. 정밀도는 바꾸지 않는다
        sequence = int(stored.shape[1])
        extra.update(embedding_shape=list(stored.shape), embedding_dtype=str(stored.dtype), embedding_device=str(stored.device),
                     embedding_meta=meta)

    rows = record["images"]["d"]
    with recorder.stage(8):
        for seed in args.seeds:
            t0 = time.time()
            result = draw_one(pipe, torch, image, stored, sequence, seed)
            path = out / f"d-seed{seed}.png"
            result.save(path)
            rows.append(dict(seed=seed, file=path.name, pixel_sha256=fp.pixel_sha256(result), seconds=round(time.time() - t0, 1)))

    record["peak_reserved_gib"] = max((row.get("stage_peak_reserved_gib", 0) for row in recorder.rows), default=0)
    with recorder.stage(9):
        pass


def finish(record, recorder, out, name):
    """기록 마무리: GPU 상한 확인, 단계 차이, 종료 코드, 파일 쓰기, 요약 출력."""
    record["stages"] = recorder.rows
    record["deltas"] = deltas(recorder.rows)
    record["timing"] = timing(recorder.rows, [row for rows in record.get("images", {}).values() for row in rows])
    record["exit_code"] = exit_code(record)
    (Path(out) / name).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = dict(exit_code=record["exit_code"], error=record.get("error"))
    if "comparison" in record:
        summary["comparison"] = dict(
            complete=record["comparison"]["complete"], all_identical=record["comparison"]["all_identical"]
        )

    print(json.dumps(summary, ensure_ascii=False))
    return record["exit_code"]


def guarded(record, work):
    """work()를 실행하고 오류·GPU 상한 초과를 record["error"]에 적는다. 중단(Ctrl+C)은 기록 뒤 다시 올린다."""
    try:
        work()
        if record.get("peak_reserved_gib", 0) > fp.MEMORY_CAP_GIB:
            record["error"] = f"GPU 예약 최고 {record['peak_reserved_gib']}GiB가 상한 {fp.MEMORY_CAP_GIB}GiB를 넘었습니다."

        return None
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
        return None if isinstance(error, Exception) else error


def main_encode(argv):
    parser = Parser(prog="ram_breakdown.py encode", description="문장 인코더만 읽어 임베딩을 저장한다")
    parser.add_argument("model")
    parser.add_argument("out")
    parser.add_argument("--mode", required=True, choices=fp.MODES)
    parser.add_argument("--prompt", default=fp.DEFAULT_PROMPT)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(names=ENCODE_STAGES)
    record = dict(command="encode", mode=args.mode, model=str(args.model), prompt=args.prompt,
                  prompt_sha256=hashlib.sha256(args.prompt.encode("utf-8")).hexdigest(), max_sequence_length=fp.MAX_SEQUENCE_LENGTH,
                  memory_cap_gib=fp.MEMORY_CAP_GIB)
    interrupted = guarded(record, lambda: run_encode(args, record, recorder))

    # encode는 그림이 없다 — 임베딩 파일을 저장했으면 '완전'이다(비교 칸은 종료 코드 계산용)
    record["comparison"] = dict(
        complete="embeddings" in record, all_identical="embeddings" in record, problems=[], seeds=[]
    )
    code = finish(record, recorder, out, "encode.json")
    if interrupted:
        raise interrupted

    return code


def main_draw_only(argv):
    parser = Parser(prog="ram_breakdown.py draw-only", description="문장 인코더 없이 저장된 임베딩으로 그린다")
    parser.add_argument("model")
    parser.add_argument("lora")
    parser.add_argument("reference")
    parser.add_argument("embeddings")
    parser.add_argument("out")
    parser.add_argument("--mode", required=True, choices=fp.MODES)
    parser.add_argument("--compare-with", required=True, help="견줄 1차 출력 폴더(breakdown.json, a-seed<seed>.png)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--trim-working-set", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"seed가 겹칩니다: {args.seeds}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(names=DRAW_ONLY_STAGES, trim=args.trim_working_set)
    record = dict(command="draw-only", mode=args.mode, model=str(args.model), lora=str(args.lora), reference=str(args.reference),
                  embeddings=str(args.embeddings), compare_with=str(args.compare_with), trim_working_set=args.trim_working_set,
                  size=list(fp.OUTPUT_SIZE), steps=fp.STEPS, guidance=fp.GUIDANCE, memory_cap_gib=fp.MEMORY_CAP_GIB,
                  seeds=list(args.seeds), images=dict(d=[]))

    def work():
        record.update(lora_sha256=fp.file_sha256(args.lora), reference_sha256=fp.file_sha256(args.reference),
                      embeddings_sha256=fp.file_sha256(args.embeddings))
        run_draw_only(args, record, recorder)

    interrupted = guarded(record, work)
    meta = next((row.get("embedding_meta") for row in recorder.rows if row.get("embedding_meta")), {})
    expected = dict(prompt_sha256=meta.get("prompt_sha256"), lora_sha256=record.get("lora_sha256"),
                    reference_sha256=record.get("reference_sha256"), mode=args.mode, size=list(fp.OUTPUT_SIZE), steps=fp.STEPS,
                    guidance=fp.GUIDANCE)
    first_rows, problems = first_run_conditions(args.compare_with, expected)
    record["comparison"] = compare_sets(args.seeds, ("first_a", args.compare_with, first_rows, "a"),
                                        ("draw_only", out, record["images"]["d"], "d"), problems=problems)
    code = finish(record, recorder, out, "draw-only.json")
    if interrupted:
        raise interrupted

    return code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "encode":
        return main_encode(argv[1:])
    if argv and argv[0] == "draw-only":
        return main_draw_only(argv[1:])

    parser = Parser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("lora")
    parser.add_argument("reference")
    parser.add_argument("out")
    parser.add_argument("--mode", required=True, choices=fp.MODES, help="폴더를 읽는 방식. 폴더가 이 방식에 맞지 않으면 멈춘다")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--prompt", default=fp.DEFAULT_PROMPT)
    parser.add_argument("--trim-working-set", action="store_true", help="각 단계 시작 직전에 작업 집합을 비운다(Windows)")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"seed가 겹칩니다: {args.seeds}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(trim=args.trim_working_set)
    record = dict(mode=args.mode, model=str(args.model), lora=str(args.lora), reference=str(args.reference),
                  prompt=args.prompt, prompt_sha256=hashlib.sha256(args.prompt.encode("utf-8")).hexdigest(),
                  size=list(fp.OUTPUT_SIZE), steps=fp.STEPS, guidance=fp.GUIDANCE, max_sequence_length=fp.MAX_SEQUENCE_LENGTH,
                  memory_cap_gib=fp.MEMORY_CAP_GIB, seeds=list(args.seeds), images=dict(a=[], b=[]),
                  trim_working_set=args.trim_working_set)
    try:
        record.update(lora_sha256=fp.file_sha256(args.lora), reference_sha256=fp.file_sha256(args.reference))
        run(args, record, recorder)
        if record["peak_reserved_gib"] > fp.MEMORY_CAP_GIB:
            record["error"] = f"GPU 예약 최고 {record['peak_reserved_gib']}GiB가 상한 {fp.MEMORY_CAP_GIB}GiB를 넘었습니다."
    except BaseException as error:          # 중단에도 그때까지의 기록을 남긴다
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
        if not isinstance(error, Exception):
            raise
    finally:
        record["stages"] = recorder.rows
        record["deltas"] = deltas(recorder.rows)
        record["release_effect"] = release_effect(recorder.rows)
        record["timing"] = timing(recorder.rows, record["images"]["a"] + record["images"]["b"])
        record["comparison"] = compare_ab(out, args.seeds, record["images"]["a"], record["images"]["b"])
        record["exit_code"] = exit_code(record)
        (out / "breakdown.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(dict(exit_code=record["exit_code"], error=record.get("error"), release_effect=record["release_effect"],
                          comparison=dict(complete=record["comparison"]["complete"], all_identical=record["comparison"]["all_identical"])),
                     ensure_ascii=False))
    return record["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
