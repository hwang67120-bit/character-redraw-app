"""이미지 생성을 시작하기 전에 메모리가 넉넉한지 본다(메모리 단계, 2026-11-11). 막지 않고 알리기만 한다.

측정 근거(docs/MEMORY_OPTIMIZATION_PLAN.md 13~15절, RTX 4060 8GB):
- 생성 중 프로세스 전체의 예약량(전용 바이트) 최고 16.7GiB, 그중 앱 자신이 약 1.4GiB → 새로 예약할 양은 약 15.3GiB.
  이 예약량은 RAM만이 아니다: Windows는 GPU에 올린 메모리(5~6GiB)도 프로세스의 예약량에 센다(GPU 1GiB당 예약 1.04GiB, RAM은 늘지 않음 — 직접 확인).
- 실제 RAM(RSS) 최고는 프로세스 전체 8.9GiB.

그래서 두 가지를 본다.
- 예약 가능량(RAM + 페이지 파일의 남은 합): 모자라면 생성이 메모리 부족으로 실패할 수 있다.
- 남은 실제 RAM: 모자라면 디스크를 메모리처럼 쓰게 되어 느려질 수 있다.

Windows는 페이지 파일이 '시스템이 관리'면 예약 한도를 자동으로 늘린다. 지금 값이 모자라도 실제로는 될 수 있으므로 시작을 막지 않는다.
"""
import ctypes
import sys

NEED_COMMIT_GIB = 16.0          # 새로 예약할 양 약 15.3GiB(측정) + 여유
NEED_PHYSICAL_GIB = 9.0         # 실제 RAM 최고 8.9GiB(측정)
GIB = 2**30


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory_status():
    """지금 시스템 메모리(GiB). Windows가 아니거나 읽지 못하면 None.
    commit_limit = RAM + 페이지 파일 합계 한도, commit_available = 그중 이 프로세스가 더 예약할 수 있는 양."""
    if sys.platform != "win32":
        return None

    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
    except (AttributeError, OSError):
        return None

    return dict(physical_total=round(status.ullTotalPhys / GIB, 2), physical_available=round(status.ullAvailPhys / GIB, 2),
                commit_limit=round(status.ullTotalPageFile / GIB, 2), commit_available=round(status.ullAvailPageFile / GIB, 2))


def assess(status, need_commit=NEED_COMMIT_GIB, need_physical=NEED_PHYSICAL_GIB):
    """상태 → dict(level, message, status, need). level: 'ok' | 'slow'(실제 RAM 부족) | 'short'(예약 가능량 부족) | 'unknown'(읽지 못함).
    message는 사용자에게 보일 한국어 안내(ok·unknown이면 빈 문자열)."""
    need = dict(commit=need_commit, physical=need_physical)
    if not status:
        return dict(level="unknown", message="", status=None, need=need)

    if status["commit_available"] < need_commit:
        message = (f"메모리 안내: 지금 더 쓸 수 있는 메모리(RAM + 페이지 파일)가 약 {status['commit_available']:.1f}GiB입니다. "
                   f"이미지 생성에는 약 {need_commit:.0f}GiB가 필요합니다. 그대로 시작할 수 있지만 메모리 부족으로 실패할 수 있습니다. "
                   "다른 프로그램을 닫거나, Windows의 페이지 파일(가상 메모리)을 '시스템이 관리'로 두면 도움이 됩니다.")
        return dict(level="short", message=message, status=status, need=need)

    if status["physical_available"] < need_physical:
        message = (f"메모리 안내: 지금 남은 RAM이 약 {status['physical_available']:.1f}GiB입니다(생성 중 약 {need_physical:.0f}GiB 사용). "
                   "그대로 시작할 수 있지만 평소보다 느려질 수 있습니다. 다른 프로그램을 닫으면 도움이 됩니다.")
        return dict(level="slow", message=message, status=status, need=need)

    return dict(level="ok", message="", status=status, need=need)


def check():
    """지금 상태를 읽어 판단한다."""
    return assess(memory_status())
