"""GPU 메모리를 잡으면 이 프로세스의 '전용 바이트'(운영체제에 예약한 양)가 같이 느는지 확인한다(메모리 단계 조사 도구).

배경: 생성 작업의 전용 바이트 최고가 13~15GiB인데 실제 RAM(RSS)은 5~8GiB다. 기존 표본을 다시 보면 (전용 바이트 − RSS)가
GPU 사용량 + 약 2GiB를 따라 움직였다(docs/MEMORY_OPTIMIZATION_PLAN.md 15절). 이 도구는 그 관계를 직접 본다:
모델 없이 GPU에 정해진 크기를 단계별로 잡았다 풀면서 RSS·전용 바이트·GPU 예약을 적는다. 그림을 그리지 않는다. 수 초면 끝난다.

사용(GPU 필요): python scripts/gpu_commit_check.py <출력 json> [--steps-gib 1 2 4] [--cap-gib 6.5]
출력: 단계마다 rss_gib, private_gib, cuda_reserved_gib. 마지막에 GPU 1GiB당 전용 바이트 증가량(private_per_gpu_gib)과
CUDA를 처음 쓸 때의 고정 증가량(cuda_start_private_gib).
"""
import argparse
import json
import sys
from pathlib import Path


def snapshot(label, torch=None):
    import psutil
    info = psutil.Process().memory_info()
    row = dict(
        step=label, rss_gib=round(info.rss / 2**30, 3), private_gib=round(getattr(info, "private", info.vms) / 2**30, 3)
    )
    if torch is not None:
        row["cuda_reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 3)

    return row


def summarize(rows):
    """단계 기록 → GPU 1GiB당 전용 바이트·RSS 증가량. 'allocated <n>GiB' 단계와 'cuda started' 단계를 쓴다."""
    by_step = {row["step"]: row for row in rows}
    start, base = by_step.get("cuda started"), by_step.get("before cuda")
    held = [row for row in rows if row["step"].startswith("allocated ")]
    result = dict(cuda_start_private_gib=None, private_per_gpu_gib=None, rss_per_gpu_gib=None)
    if start and base:
        result["cuda_start_private_gib"] = round(start["private_gib"] - base["private_gib"], 3)

    if start and held:
        top = max(held, key=lambda row: row.get("cuda_reserved_gib", 0))
        gpu = top.get("cuda_reserved_gib", 0) - start.get("cuda_reserved_gib", 0)
        if gpu > 0:
            result["private_per_gpu_gib"] = round((top["private_gib"] - start["private_gib"]) / gpu, 3)
            result["rss_per_gpu_gib"] = round((top["rss_gib"] - start["rss_gib"]) / gpu, 3)

    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--steps-gib", type=float, nargs="+", default=[1, 2, 4])
    parser.add_argument("--cap-gib", type=float, default=6.5)
    args = parser.parse_args(argv)
    if max(args.steps_gib) >= args.cap_gib:
        parser.error("잡을 크기는 상한보다 작아야 합니다.")

    rows = [snapshot("start")]
    import torch
    rows.append(snapshot("before cuda"))
    torch.cuda.set_per_process_memory_fraction(args.cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.zeros(1, device="cuda")                       # CUDA를 처음 쓰는 순간의 고정 비용
    torch.cuda.synchronize()
    rows.append(snapshot("cuda started", torch))
    for size in args.steps_gib:
        block = torch.zeros(int(size * 2**30), dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        rows.append(snapshot(f"allocated {size:g}GiB", torch))
        del block
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        rows.append(snapshot(f"freed {size:g}GiB", torch))

    record = dict(steps=rows, summary=summarize(rows), cap_gib=args.cap_gib, torch=torch.__version__,
                  device=torch.cuda.get_device_name(0), peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
