import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_impression_check as ec  # noqa: E402
from genai_lab.core import lash_correction as lc  # noqa: E402


def synthetic_eye(open_h):
    """피부 바탕에 눈 하나: 위 검은 속눈썹 띠(6px) + 흰자 + 보라 홍채, 뜬 높이 open_h."""
    H, W = 200, 300
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:] = (235, 200, 180)
    member = np.zeros((H, W), bool)
    top = 100 - open_h // 2
    member[top - 6:top + open_h, 60:240] = True
    rgb[top - 6:top, 60:240] = (20, 15, 20)                    # 윗 속눈썹 선
    rgb[top:top + open_h, 60:240] = (240, 240, 245)            # 흰자
    yy, xx = np.mgrid[0:H, 0:W]
    iris = ((yy - (top + open_h // 2)) ** 2 + (xx - 150) ** 2 < 45 ** 2) & member & (yy >= top)
    rgb[iris] = (150, 90, 200)
    return lc.to_lab(rgb), member


def test_measure_eye_skips_lash_line_and_reads_open_height():
    lab, member = synthetic_eye(60)
    e = ec.measure_eye(lab, member, (130, 90, 170, 110))
    assert e["state"] == "측정"
    assert abs(e["높이"] - 59) <= 2                             # 속눈썹 띠 6px은 뜬 높이에 안 들어감
    assert abs(e["너비"] - 180) <= 2
    assert e["홍채"] is not None and e["윗선_두께"] > 0


def test_smaller_opening_is_detected():
    lab1, m1 = synthetic_eye(60)
    lab2, m2 = synthetic_eye(48)
    a = ec.measure_eye(lab1, m1, (130, 90, 170, 110))
    b = ec.measure_eye(lab2, m2, (130, 90, 170, 110))
    assert b["높이"] / a["높이"] - 1 < -ec.LIMITS["height"]       # 20% 작아짐 → 기준(8%) 밖


def test_limits_follow_user_adjustment():
    # 12/01 사용자 '더 엄격하게' + 날개·새 흠·윗선 휨 판정 포함
    assert ec.LIMITS["width"] == 0.03 and ec.LIMITS["height"] == 0.05 and ec.LIMITS["lr_ratio"] == 0.03
    assert ec.LIMITS["wing_keep"] == 0.5 and ec.LIMITS["bend"] == 0.30 and ec.LIMITS["blemish_px"] == 150
