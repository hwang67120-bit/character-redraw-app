"""명령 하나를 띄우고, 그 프로세스와 자손 전체의 RAM과 GPU 메모리를 일정 간격으로 적는다(메모리 단계 측정 도구).

앱 코드를 고치지 않고 바깥에서 본다. 앱이 띄우는 작업 프로세스(준비·생성·자세)도 자손이라 함께 잡힌다.

사용: python scripts/memory_probe.py <출력 폴더> [--interval 0.5] [--max-seconds N] [--min-available-gib N] [--status-file 경로] -- <명령> [인자 …]
  예:  python scripts/memory_probe.py out/probe -- python scripts/product_flow_run.py cases.json out/run

출력:
  baseline.json   명령을 띄우기 전의 시스템 RAM 총량·남은 양, GPU 사용량, 상한 설정
  samples.jsonl   간격마다 한 줄 — 시각, 프로세스별 RSS·전용(private) 바이트, 시스템 남은 RAM, GPU 사용량
  summary.json    기준값, 줄이 끝난 순간의 값(case_events), 중단 이유(stopped), 끝내려 한 프로세스(killed_pids)와 그래도 남은 것(alive_after_stop), 프로세스별 최고값, 역할별 최고값, 전체 합 최고, 시스템 남은 RAM 최저, GPU 최고, 걸린 시간, 종료 코드

RSS = 실제로 쓰는 물리 메모리(공유분 포함). 전용 = 그 프로세스만 쓰는 커밋(Windows private bytes). 합은 프로세스별 값을 더한 것이라
공유 페이지가 겹쳐 실제보다 클 수 있다 — '시스템 남은 RAM 최저'를 함께 본다.
GPU 값은 nvidia-smi의 장치 전체 사용량(다른 프로그램 포함)이다. 앱의 예약 메모리 기록(generation.json)과 다른 값이다.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROLES = (("style_redraw_worker", "generate", "worker-generate"), ("style_redraw_worker", "prepare", "worker-prepare"),
         ("style_redraw_worker", "", "worker-other"), ("studio_analysis", " pose ", "pose"), ("studio_analysis", "", "analysis"),
         ("product_flow_run", "", "app"), ("gui_main", "", "app"))


def role_of(command):
    """명령줄로 역할을 붙인다. 모르면 other."""
    text = " ".join(command or ()).replace("\\", "/")
    for needle, second, role in ROLES:
        if needle in text and second in text:
            return role

    return "other"


def gpu_used_mib():
    """nvidia-smi가 없거나 실패하면 None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def sample(root):
    """root와 살아 있는 자손의 메모리 한 번."""
    rows = []
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        processes = []

    for process in processes:
        try:
            info = process.memory_info()
            rows.append(dict(pid=process.pid, rss=info.rss, private=getattr(info, "private", info.vms), command=process.cmdline()[:8]))
        except psutil.Error:      # 그 사이에 끝난 프로세스
            continue

    return rows


def summarize(samples, seconds, exit_code, interval):
    by_pid, by_role = {}, {}
    peak_rss = peak_private = 0
    min_available = gpu_peak = None
    for row in samples:
        total_rss = sum(p["rss"] for p in row["processes"])
        total_private = sum(p["private"] for p in row["processes"])
        peak_rss, peak_private = max(peak_rss, total_rss), max(peak_private, total_private)
        min_available = row["available"] if min_available is None else min(min_available, row["available"])
        if row["gpu_used_mib"] is not None:
            gpu_peak = row["gpu_used_mib"] if gpu_peak is None else max(gpu_peak, row["gpu_used_mib"])

        role_now = {}
        for p in row["processes"]:
            role = role_of(p["command"])
            entry = by_pid.setdefault(p["pid"], dict(pid=p["pid"], role=role, command=p["command"], peak_rss=0, peak_private=0,
                                                     first=row["t"], last=row["t"]))
            entry.update(
                peak_rss=max(entry["peak_rss"], p["rss"]),
                peak_private=max(entry["peak_private"], p["private"]),
                last=row["t"]
            )
            now = role_now.setdefault(role, dict(rss=0, private=0))
            now["rss"] += p["rss"]
            now["private"] += p["private"]

        for role, now in role_now.items():
            entry = by_role.setdefault(role, dict(peak_rss=0, peak_private=0))
            entry.update(
                peak_rss=max(entry["peak_rss"], now["rss"]), peak_private=max(entry["peak_private"], now["private"])
            )

    gib = lambda value: None if value is None else round(value / 2**30, 3)  # noqa: E731
    return dict(seconds=round(seconds, 1), exit_code=exit_code, interval=interval, samples=len(samples),
                tree_peak_rss_gib=gib(peak_rss), tree_peak_private_gib=gib(peak_private),
                system_min_available_gib=gib(min_available), system_total_gib=gib(psutil.virtual_memory().total),
                gpu_peak_used_mib=gpu_peak,
                roles={role: dict(peak_rss_gib=gib(v["peak_rss"]), peak_private_gib=gib(v["peak_private"])) for role, v in sorted(by_role.items())},
                processes=[dict(v, peak_rss_gib=gib(v["peak_rss"]), peak_private_gib=gib(v["peak_private"]))
                           for v in sorted(by_pid.values(), key=lambda v: v["first"])],
                note="tree totals add per-process values and can count shared pages twice; GPU is device-wide usage from nvidia-smi")


def final_states(path):
    """상태 파일(product_flow_run의 batch-status.json)에서 끝난 줄만: {줄 이름: 상태}.
    읽지 못하면(파일 없음, 쓰는 도중이라 JSON이 덜 됨, Windows에서 바꿔 끼우는 순간 잠김) None — 빈 dict와 구별한다."""
    try:
        cases = json.loads(Path(path).read_text(encoding="utf-8")).get("cases", {})
    except (OSError, ValueError, AttributeError):
        return None

    if not isinstance(cases, dict):
        return None

    return {
        name: row.get("state")
        for name, row in cases.items()
        if isinstance(row, dict) and row.get("state") not in (None, "running")
    }


def case_changes(known, now):
    """이번 표본에서 새로 끝났거나 상태가 바뀐 줄 이름들과 다음 known.
    읽기에 실패한 표본(now is None)은 아무것도 바꾸지 않는다 — 전에는 그때 known을 비워, 다음 표본에서 이미 센 줄을 다시 셌다."""
    if now is None:
        return [], known

    changed = [name for name, state in now.items() if known.get(name) != state]
    return changed, {**known, **now}


def stop_tree(seen):
    """본 프로세스 중 아직 살아 있는 것을 끝낸다(시간 상한·RAM 하한·부모만 끝난 경우).
    반환: (끝내려 한 pid 목록, 끝낸 뒤에도 남은 pid 목록). 뒤 목록이 비어야 정리가 확인된 것이다."""
    alive = [process for process in seen.values() if process.is_running()]
    for process in alive:
        try:
            process.terminate()
        except psutil.Error:
            pass

    _gone, still = psutil.wait_procs(alive, timeout=10)
    for process in still:
        try:
            process.kill()
        except psutil.Error:
            pass

    _gone, still = psutil.wait_procs(still, timeout=10)
    return sorted(process.pid for process in alive), sorted(process.pid for process in still)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--gpu-every", type=int, default=4, help="GPU는 이 표본 수마다 한 번 읽는다(nvidia-smi 호출이 느림)")
    parser.add_argument("--max-seconds", type=float, default=None, help="전체 시간 상한. 넘으면 프로세스 전체를 끝낸다(종료 코드 124)")
    parser.add_argument(
        "--min-available-gib", type=float, default=None, help="시스템 남은 RAM 하한. 밑돌면 프로세스 전체를 끝낸다(종료 코드 125)"
    )
    parser.add_argument(
        "--status-file", default=None, help="줄별 상태 json(product_flow_run의 batch-status.json). 줄이 끝날 때의 RAM을 따로 적는다"
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        parser.error("'--' 뒤에 측정할 명령을 적어 주세요.")

    split = argv.index("--")
    args, command = parser.parse_args(argv[:split]), argv[split + 1:]
    if not command:
        parser.error("측정할 명령이 없습니다.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    memory = psutil.virtual_memory()          # 명령을 띄우기 전의 기준값
    baseline = dict(system_total_gib=round(memory.total / 2**30, 3), system_available_gib=round(memory.available / 2**30, 3),
                    gpu_used_mib=gpu_used_mib(), time=time.strftime("%Y-%m-%d %H:%M:%S"), command=command,
                    limits=dict(max_seconds=args.max_seconds, min_available_gib=args.min_available_gib))
    (out / "baseline.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
    start = time.monotonic()          # 상한은 단조 시계로 잰다(시계가 바뀌어도 영향 없음)
    child = subprocess.Popen(command)
    root = psutil.Process(child.pid)
    samples, events, seen, known, gpu, count, stopped = [], [], {child.pid: root}, {}, None, 0, None
    try:
        stopped = watch(args, out, start, child, root, samples, events, seen)
    except BaseException as error:          # 중단(Ctrl+C)·예외에도 정리와 요약을 남긴다
        stopped = f"interrupted: {type(error).__name__}"
        raise
    finally:
        killed, alive = stop_tree(seen)            # 정상 종료면 보통 빈 목록. 남은 작업 프로세스가 있으면 여기서 끝낸다
        exit_code = {"max_seconds": 124, "min_available": 125}.get(stopped, child.poll())
        summary = summarize(samples, time.monotonic() - start, exit_code, args.interval)
        summary.update(
            baseline=baseline, stopped=stopped, killed_pids=killed, alive_after_stop=alive, case_events=events
        )
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ("seconds", "exit_code", "stopped", "tree_peak_rss_gib", "tree_peak_private_gib",
                                               "system_min_available_gib", "gpu_peak_used_mib", "alive_after_stop")}, ensure_ascii=False))
    return exit_code


def watch(args, out, start, child, root, samples, events, seen):
    """표본을 적으며 기다린다. 반환: 중단 이유(None = 명령이 스스로 끝남)."""
    known, gpu, count = {}, None, 0
    with (out / "samples.jsonl").open("w", encoding="utf-8") as stream:
        while True:
            if count % max(1, args.gpu_every) == 0:
                gpu = gpu_used_mib()

            try:
                for process in root.children(recursive=True):
                    seen.setdefault(process.pid, process)
            except psutil.Error:
                pass

            row = dict(
                t=round(time.monotonic() - start, 2),
                processes=sample(root),
                available=psutil.virtual_memory().available,
                gpu_used_mib=gpu
            )
            samples.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            count += 1
            if args.status_file:          # 줄이 끝난 순간의 값(작업 프로세스가 사라진 뒤의 부모 RAM을 보려는 것)
                changed, known = case_changes(known, final_states(args.status_file))
                for name in changed:
                    events.append(dict(case=name, state=known[name], t=row["t"], available_gib=round(row["available"] / 2**30, 3), gpu_used_mib=gpu,
                                       processes=[dict(pid=p["pid"], role=role_of(p["command"]), rss_gib=round(p["rss"] / 2**30, 3),
                                                       private_gib=round(p["private"] / 2**30, 3)) for p in row["processes"]]))

            if child.poll() is not None:
                return None
            if args.max_seconds is not None and row["t"] > args.max_seconds:
                return "max_seconds"
            if args.min_available_gib is not None and row["available"] < args.min_available_gib * 2**30:
                return "min_available"

            time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
