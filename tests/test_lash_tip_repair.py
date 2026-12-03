import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_tip_repair as tr  # noqa: E402


def band_with_spikes():
    """가로 띠(y 50~60) + 띠 위로 솟은 가닥 두 개(x 30~32는 y 30까지, x 70~71은 y 40까지) + 띠와 떨어진 얼룩(눈썹 자리)."""
    H, W = 100, 100
    nonskin = np.zeros((H, W), bool)
    nonskin[50:61, 10:91] = True
    nonskin[30:50, 30:33] = True
    nonskin[40:50, 70:72] = True
    nonskin[5:12, 40:60] = True                     # 눈썹 — 띠에 안 붙음
    return nonskin, np.zeros((H, W), bool), np.array([0.0, 0.0, 60.0])


def test_tip_mask_takes_only_spikes_above_body():
    nonskin, hair, coef = band_with_spikes()
    t = tr.tip_mask(nonskin, hair, coef, 10, 90, 100.0, window=0.10, allow=0.01, reach=0.30, grow=2)
    assert np.allclose(t["limit"], 49.0)            # 띠 윗면 50 - 짧은 끝 1px
    tips = t["tips"]
    assert tips[30:49, 30:33].all() and tips[40:49, 70:72].all()
    assert not tips[49:].any()                      # 띠 본체는 안 건드림
    assert not tips[:20].any()                      # 떨어진 얼룩(눈썹)은 안 넣음
    mask = t["mask"]
    assert not mask[49:].any() and mask[28, 31] and mask[38, 71]
    assert not mask[:, :10].any() and not mask[:, 91:].any()   # 범위 밖(눈머리·눈꼬리)


def test_hair_stops_band_scan_and_is_never_masked():
    nonskin, hair, coef = band_with_spikes()
    hair[30:45, 29:34] = True                       # 앞머리가 첫 가닥 윗부분을 가림
    t = tr.tip_mask(nonskin, hair, coef, 10, 90, 100.0, grow=2)
    assert not (t["mask"] & hair).any()
    assert t["tips"][45:49, 30:33].all()


def test_dark_triangle_on_body_is_kept_and_violet_tip_above_stays():
    nonskin, hair, coef = band_with_spikes()
    dark = np.zeros_like(nonskin)
    dark[42:50, 30:33] = True                       # 첫 가닥 밑동 = 본체에 붙은 짙은 남색(삼각형 자리)
    dark[5:12, 40:60] = True                        # 떨어진 짙은 얼룩(눈썹)은 상관없음
    t = tr.tip_mask(nonskin, hair, coef, 10, 90, 100.0, dark=dark, grow=2)
    assert t["dark_kept"][42:49, 30:33].all() and not t["dark_kept"][:20].any()
    assert not (t["mask"] & t["dark_kept"]).any()
    assert t["tips"][30:40, 30:33].all() and t["mask"][32, 31]    # 그 위 보라 끝은 그대로 마스크
    assert t["mask"][38, 71]                        # 다른 가닥은 영향 없음


def test_protected_zone_excludes_allowed_and_covers_eye():
    nonskin, hair, coef = band_with_spikes()
    t = tr.tip_mask(nonskin, hair, coef, 10, 90, 100.0, grow=2)
    prot = tr.protected_zone(nonskin.shape, [10, 45, 90, 80], 100.0, t["allowed"])
    assert not (prot & t["mask"]).any()
    assert prot[55, 50] and prot[75, 50]            # 띠 본체·눈
    assert prot[50:61, 5:10].any()                  # 눈머리 쪽 바깥


def test_outside_changed_counts_and_map_box():
    a = np.zeros((4, 4, 3), np.uint8)
    b = a.copy()
    b[0, 0, 1] = 5
    b[3, 3] = 9
    m = np.zeros((4, 4), bool)
    m[0, 0] = True
    assert tr.outside_changed(a, b, m) == dict(outside=1, inside=1)

    # 눈 상자가 두 배 큰 그림: 같은 상대 위치로
    assert tr.map_box((10, 20, 30, 40), (0, 20, 40, 60), (100, 200, 180, 280)) == (120, 200, 160, 240)
    assert tr.map_box((10, 30, 30, 50), (0, 20, 40, 60), (100, 200, 180, 300)) == (120, 230, 160, 270)   # 가운데 맞춤


def test_fit_line_drops_outlier():
    xs = np.arange(0, 100, 10.0)
    ys = 0.01 * (xs - 50) ** 2 + 30
    ys[3] -= 25
    coef, keep = tr.fit_line(np.c_[xs, ys])
    assert not keep[3] and keep.sum() == 9
    assert np.allclose(np.polyval(coef, xs[keep]), ys[keep], atol=1e-6)
