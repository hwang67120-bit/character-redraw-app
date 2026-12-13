"""메모리 측정 도구(scripts/memory_probe.py): 명령과 자손의 RAM을 적고 요약한다. GPU가 없어도 돈다."""
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
probe = runpy.run_path(str(ROOT / "scripts" / "memory_probe.py"))


def test_roles_follow_the_app_worker_commands():
    role_of = probe["role_of"]
    assert role_of(["py", "-X", "utf8", "D:/app/genai_lab/app/workers/style_redraw_worker.py", "generate", "run"]) == "worker-generate"
    assert role_of(["py", "-X", "utf8", "genai_lab/app/workers/style_redraw_worker.py", "prepare", "run"]) == "worker-prepare"
    assert role_of(["py", "genai_lab/app/workers/studio_analysis.py", "pose", "run"]) == "pose"
    assert role_of(["py", "scripts/product_flow_run.py", "cases.json", "out"]) == "app"
    assert role_of(["nvidia-smi"]) == "other" and role_of(None) == "other"


def test_summary_takes_peaks_per_process_role_and_tree():
    gib = 2**30
    samples = [
        dict(t=0.0, available=10 * gib, gpu_used_mib=None, processes=[dict(pid=1, rss=1 * gib, private=1 * gib, command=["py", "scripts/product_flow_run.py"])]),
        dict(t=0.5, available=6 * gib, gpu_used_mib=5000, processes=[
            dict(pid=1, rss=1 * gib, private=1 * gib, command=["py", "scripts/product_flow_run.py"]),
            dict(pid=2, rss=4 * gib, private=5 * gib, command=["py", "genai_lab/app/workers/style_redraw_worker.py", "generate", "d"])]),
        dict(t=1.0, available=9 * gib, gpu_used_mib=1200, processes=[dict(pid=1, rss=2 * gib, private=1 * gib, command=["py", "scripts/product_flow_run.py"])]),
    ]
    summary = probe["summarize"](samples, 1.0, 0, 0.5)
    assert summary["tree_peak_rss_gib"] == 5.0 and summary["tree_peak_private_gib"] == 6.0
    assert summary["system_min_available_gib"] == 6.0 and summary["gpu_peak_used_mib"] == 5000 and summary["exit_code"] == 0
    assert summary["roles"]["worker-generate"] == dict(peak_rss_gib=4.0, peak_private_gib=5.0)
    assert summary["roles"]["app"] == dict(peak_rss_gib=2.0, peak_private_gib=1.0)
    assert [p["pid"] for p in summary["processes"]] == [1, 2] and summary["processes"][1]["last"] == 0.5


def test_probe_runs_a_command_and_keeps_its_exit_code(tmp_path, monkeypatch):
    monkeypatch.setitem(probe["main"].__globals__, "gpu_used_mib", lambda: None)
    code = probe["main"]([str(tmp_path), "--interval", "0.1", "--", sys.executable, "-c",
                          "import time; block = bytearray(64 * 2**20); time.sleep(0.6); raise SystemExit(3)"])
    assert code == 3
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["exit_code"] == 3 and summary["samples"] >= 3 and summary["tree_peak_rss_gib"] >= 0.05
    lines = (tmp_path / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    assert summary["gpu_peak_used_mib"] is None and len(lines) == summary["samples"]


def quiet_gpu(monkeypatch):
    monkeypatch.setitem(probe["main"].__globals__, "gpu_used_mib", lambda: None)


def test_baseline_is_written_before_the_command_starts(tmp_path, monkeypatch):
    quiet_gpu(monkeypatch)
    probe["main"]([str(tmp_path), "--interval", "0.1", "--max-seconds", "30", "--", sys.executable, "-c", "pass"])
    baseline = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["system_total_gib"] > baseline["system_available_gib"] > 0 and baseline["limits"]["max_seconds"] == 30
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["baseline"] == baseline and summary["stopped"] is None
    assert summary["killed_pids"] == [] and summary["alive_after_stop"] == []


def test_total_time_limit_stops_the_whole_tree(tmp_path, monkeypatch):
    import psutil
    quiet_gpu(monkeypatch)
    child = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    code = probe["main"]([str(tmp_path), "--interval", "0.1", "--max-seconds", "1", "--", sys.executable, "-c", child])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert code == 124 and summary["exit_code"] == 124 and summary["stopped"] == "max_seconds" and summary["seconds"] < 30
    assert len(summary["killed_pids"]) >= 2 and summary["alive_after_stop"] == []          # 자식과 손자까지(실행기 프로세스가 더 있을 수 있다)
    assert not any(psutil.pid_exists(pid) for pid in summary["killed_pids"])


def test_low_free_ram_stops_the_run(tmp_path, monkeypatch):
    quiet_gpu(monkeypatch)
    code = probe["main"]([str(tmp_path), "--interval", "0.1", "--min-available-gib", "100000", "--",
                          sys.executable, "-c", "import time; time.sleep(60)"])
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    import psutil
    assert code == 125 and summary["stopped"] == "min_available"

    # Windows의 venv python.exe는 실제 파이썬을 자식으로 띄워 프로세스가 둘일 수 있다 → 개수가 아니라 '모두 끝났는가'를 본다
    assert len(summary["killed_pids"]) >= 1 and summary["alive_after_stop"] == []
    assert not any(psutil.pid_exists(pid) for pid in summary["killed_pids"])


def test_case_events_record_the_moment_each_case_ends(tmp_path, monkeypatch):
    quiet_gpu(monkeypatch)
    status = tmp_path / "batch-status.json"
    writer = """
import json, time, sys
p = sys.argv[1]
cases = {}
for name in ('A', 'B'):
    cases[name] = dict(state='running'); open(p, 'w').write(json.dumps(dict(cases=cases))); time.sleep(0.4)
    cases[name] = dict(state='ok' if name == 'A' else 'failed'); open(p, 'w').write(json.dumps(dict(cases=cases))); time.sleep(0.4)
"""
    probe["main"]([str(tmp_path / "probe"), "--interval", "0.1", "--status-file", str(status), "--", sys.executable, "-c", writer, str(status)])
    events = json.loads((tmp_path / "probe" / "summary.json").read_text(encoding="utf-8"))["case_events"]
    assert [(e["case"], e["state"]) for e in events] == [("A", "ok"), ("B", "failed")] and events[0]["t"] < events[1]["t"]
    assert events[0]["processes"] and events[0]["available_gib"] > 0
    assert probe["final_states"](tmp_path / "missing.json") is None      # 읽지 못함은 빈 상태와 구별한다


def test_a_failed_read_between_samples_does_not_count_a_case_twice(tmp_path):
    """흔들리던 원인(배포 단계 6번 마): 쓰는 도중의 상태 파일을 읽어 실패하면 known이 비워져 'A 끝남'을 두 번 셌다."""
    status = tmp_path / "batch-status.json"
    status.write_text('{"cases": {"A": {"state": "ok"}}}', encoding="utf-8")
    first = probe["final_states"](status)
    status.write_text('{"cases": {"A": {"sta', encoding="utf-8")          # 쓰는 도중(덜 쓴 JSON)
    middle = probe["final_states"](status)
    status.write_text('{"cases": {"A": {"state": "ok"}, "B": {"state": "failed"}}}', encoding="utf-8")
    last = probe["final_states"](status)
    assert middle is None
    known, seen = {}, []
    for now in (first, middle, last):
        changed, known = probe["case_changes"](known, now)
        seen += [(name, known[name]) for name in changed]

    assert seen == [("A", "ok"), ("B", "failed")]


def test_case_changes_keeps_states_it_already_saw():
    changed, known = probe["case_changes"]({}, {"A": "ok"})
    assert changed == ["A"] and known == {"A": "ok"}
    assert probe["case_changes"](known, None) == ([], {"A": "ok"})
    assert probe["case_changes"](known, {}) == ([], {"A": "ok"})              # 비어 보여도 이미 본 줄은 잊지 않는다
    assert probe["case_changes"](known, {"A": "failed"}) == (["A"], {"A": "failed"})


def test_interruption_still_cleans_up_and_writes_a_summary(tmp_path, monkeypatch):
    import psutil
    import pytest
    quiet_gpu(monkeypatch)

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setitem(probe["main"].__globals__, "watch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        probe["main"]([str(tmp_path), "--", sys.executable, "-c", "import time; time.sleep(60)"])

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["stopped"] == "interrupted: KeyboardInterrupt" and summary["alive_after_stop"] == []
    assert summary["killed_pids"] and not any(psutil.pid_exists(pid) for pid in summary["killed_pids"])
