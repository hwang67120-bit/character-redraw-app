"""시작 전 메모리 안내(genai_lab/infra/memory_check.py): 예약 가능량·남은 RAM으로 판단하고, 막지 않는다."""
import sys

from genai_lab.infra import memory_check as m

ROOMY = dict(physical_total=32.0, physical_available=20.0, commit_limit=40.0, commit_available=30.0)


def test_levels_follow_commit_first_then_physical():
    assert m.assess(ROOMY) == dict(
        level="ok", message="", status=ROOMY, need=dict(commit=m.NEED_COMMIT_GIB, physical=m.NEED_PHYSICAL_GIB)
    )
    short = m.assess(dict(ROOMY, commit_available=12.3))
    assert short["level"] == "short" and "12.3GiB" in short["message"] and "실패할 수 있습니다" in short["message"] and "페이지 파일" in short["message"]
    slow = m.assess(dict(ROOMY, physical_available=6.0))
    assert slow["level"] == "slow" and "6.0GiB" in slow["message"] and "느려질 수 있습니다" in slow["message"]
    both = m.assess(dict(ROOMY, commit_available=5.0, physical_available=3.0))
    assert both["level"] == "short"                                          # 실패할 수 있는 쪽을 먼저 알린다
    edge = m.assess(dict(ROOMY, commit_available=m.NEED_COMMIT_GIB, physical_available=m.NEED_PHYSICAL_GIB))
    assert edge["level"] == "ok"


def test_unknown_status_gives_no_message():
    for missing in (None, {}):
        result = m.assess(missing)
        assert result["level"] == "unknown" and result["message"] == "" and result["status"] is None


def test_needs_come_from_the_measurements():
    """docs/MEMORY_OPTIMIZATION_PLAN.md 13~15절: 전체 예약 최고 16.7GiB − 앱 자신 약 1.4GiB ≈ 15.3, 실제 RAM 최고 8.9GiB."""
    assert 15.3 <= m.NEED_COMMIT_GIB <= 17.0 and 8.9 <= m.NEED_PHYSICAL_GIB <= 10.0


def test_reads_this_machine_on_windows():
    status = m.memory_status()
    if sys.platform != "win32":
        assert status is None
        return

    assert set(status) == {"physical_total", "physical_available", "commit_limit", "commit_available"}
    assert 0 < status["physical_available"] <= status["physical_total"] and 0 < status["commit_available"] <= status["commit_limit"]
    assert status["commit_limit"] >= status["physical_total"] * 0.9          # 한도 = RAM + 페이지 파일
    assert m.check()["level"] in ("ok", "slow", "short")
