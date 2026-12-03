"""GPU 예약과 전용 바이트의 관계를 보는 도구(scripts/gpu_commit_check.py)의 계산 부분(GPU 없이)."""
import runpy
from pathlib import Path

import pytest

tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "gpu_commit_check.py"))


def test_summary_gives_private_and_rss_growth_per_gib_of_gpu_memory():
    rows = [dict(step="start", rss_gib=0.1, private_gib=0.1),
            dict(step="before cuda", rss_gib=0.5, private_gib=0.6),
            dict(step="cuda started", rss_gib=1.0, private_gib=2.6, cuda_reserved_gib=0.0),
            dict(step="allocated 1GiB", rss_gib=1.0, private_gib=3.6, cuda_reserved_gib=1.0),
            dict(step="freed 1GiB", rss_gib=1.0, private_gib=2.6, cuda_reserved_gib=0.0),
            dict(step="allocated 4GiB", rss_gib=1.2, private_gib=6.6, cuda_reserved_gib=4.0),
            dict(step="freed 4GiB", rss_gib=1.0, private_gib=2.6, cuda_reserved_gib=0.0)]
    summary = tool["summarize"](rows)
    assert summary == dict(cuda_start_private_gib=2.0, private_per_gpu_gib=1.0, rss_per_gpu_gib=0.05)


def test_summary_is_empty_when_steps_are_missing():
    assert tool["summarize"]([dict(step="start", rss_gib=0.1, private_gib=0.1)]) == dict(
        cuda_start_private_gib=None, private_per_gpu_gib=None, rss_per_gpu_gib=None)


def test_steps_must_stay_under_the_cap():
    with pytest.raises(SystemExit):
        tool["main"](["out.json", "--steps-gib", "7", "--cap-gib", "6.5"])
