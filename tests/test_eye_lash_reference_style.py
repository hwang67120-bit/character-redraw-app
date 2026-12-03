import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_lash_reference_style as rs  # noqa: E402


def flux_like_eye():
    """FLUX처럼: 피부 + 눈 뜬 영역(흰자) + 그 위 검은 속눈썹 띠와 뾰족한 돌기 + 멀리 떨어진 검은 머리카락 선.
    입력 그림(img)은 같은 자리에 하늘색 뭉치가 있는 그림(색만 읽힘)."""
    H, W = 200, 320
    base = np.zeros((H, W, 3), np.uint8)
    base[:] = (235, 200, 180)
    opening = np.zeros((H, W), bool)
    opening[110:150, 80:240] = True
    base[opening] = (240, 240, 245)
    base[96:110, 70:250] = (15, 12, 18)            # 속눈썹 띠
    for x in range(100, 230, 30):
        base[70:96, x:x + 4] = (15, 12, 18)        # 긴 돌기(26px)

    base[20:26, 20:300] = (15, 12, 18)             # 머리카락 선(속눈썹 아님)
    band = np.zeros((H, W), bool)
    band[60:110, 60:260] = True
    img = base.copy()
    img[96:110, 70:250] = (110, 150, 220)          # 지금의 하늘색 뭉치
    return base, img, band, opening


def test_apply_style_paints_flux_lash_shape_flat_blue_and_keeps_everything_else():
    base, img, band, opening = flux_like_eye()
    res, touch, notes = rs.apply_style(base, img, band, opening, {"왼쪽": opening})
    px = res[103, 160].astype(int)
    assert px[2] > px[0] + 60 and abs(px[2] - 220) < 25                         # 띠 자리는 읽은 하늘색 한 가지
    assert np.ptp(res[100:108, 90:230].reshape(-1, 3).astype(int), axis=0).max() <= 6      # 안쪽 결 없음(평평)
    assert (res[opening] == base[opening]).all()                                # 눈 뜬 영역은 한 픽셀도 안 바뀜
    assert (res[20:26] == base[20:26]).all()                                    # 머리카락 선은 그대로
    assert (res[~touch] == base[~touch]).all()                                  # 속눈썹 자리 밖은 FLUX 그대로
    assert notes["왼쪽"]["색_RGB"][2] > notes["왼쪽"]["색_RGB"][0]


def test_cap_spikes_shortens_long_spikes_to_reference_level():
    base, img, band, opening = flux_like_eye()
    shape, blob = rs.lash_shape(rs.darkness(base), band & ~opening, opening)
    before = rs.band_stats(blob)
    after = rs.band_stats(rs.cap_spikes(shape, blob) > 0.5)
    assert before["돌기_높이_길이비"] > rs.SPIKE + 0.03                          # 시작은 한도보다 김
    assert after["돌기_높이_길이비"] <= rs.SPIKE + 0.03                          # 줄인 뒤는 한도 근처
    assert after["길이"] == before["길이"]                                       # 띠 길이는 그대로


def test_band_stats_counts_spikes():
    m = np.zeros((60, 200), bool)
    m[40:50, 10:190] = True
    for x in (40, 80, 120, 160):
        m[28:40, x:x + 3] = True

    s = rs.band_stats(m)
    assert s["길이"] == 180 and s["돌기_수"] == 4 and 0.04 < s["돌기_높이_길이비"] < 0.08


def test_lower_lash_painted_only_when_asked_and_upper_stays_the_same():
    base, img, band, opening = flux_like_eye()
    base = base.copy()
    base[150:153, 100:220] = (70, 45, 40)          # 아래눈꺼풀 선(윗선보다 옅은 갈색)
    for x in (120, 160, 200):
        base[153:161, x:x + 3] = (70, 45, 40)      # 짧은 아랫속눈썹 가닥

    base[185:190, 100:220] = (70, 45, 40)          # 눈에서 먼 어두운 선(아랫속눈썹 아님)
    upper, _, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening})
    both, touch, notes = rs.apply_style(base, img, band, opening, {"왼쪽": opening}, lower=True)
    assert (upper[150:161] == base[150:161]).all()                              # 요청 없으면 아랫속눈썹은 그대로
    line, tick = both[151, 160].astype(int), both[156, 161].astype(int)
    assert line[2] > line[0] + 30 and tick[2] > tick[0] + 30                    # 선과 가닥이 파랑 계열로
    assert (both[185:190] == base[185:190]).all()                               # 눈에서 먼 선은 그대로
    assert (both[:140] == upper[:140]).all()                                    # 윗속눈썹 쪽 결과는 같음
    assert (both[opening] == base[opening]).all() and (both[~touch] == base[~touch]).all()
    assert notes["왼쪽"]["아랫속눈썹_px"] > 0


def test_drop_thin_detaches_a_crease_line_that_touches_the_lash():
    # 속눈썹 안쪽 끝에서 이어져 나온 가는 쌍꺼풀 선: 규칙 2에서는 뿌리 쪽 조금만 남고 길게 뻗은 부분은 속눈썹 덩어리에서 빠짐
    base, img, band, opening = flux_like_eye()
    base = base.copy()
    for i, x in enumerate(range(72, 232)):
        y = 94 - min(18, i // 3)                                    # 띠 왼쪽 끝에서 시작해 위로 벌어지는 3px 선
        base[y - 3:y, x] = (15, 12, 18)

    dark = rs.darkness(base)
    area = np.ones(band.shape, bool) & ~opening
    area[:60] = False
    _, loose = rs.lash_shape(dark, area, opening)
    _, tight = rs.lash_shape(dark, area, opening, drop_thin=True)
    assert loose[75:78, 200:225].any()                              # 옛 규칙: 쌍꺼풀 선이 함께 잡힘
    assert not tight[73:79, 200:225].any()                          # 규칙 2: 멀리 뻗은 선은 빠짐
    assert tight[100:108, 90:230].all()                             # 띠 본체는 그대로


def test_protect_inside_widens_only_the_kept_area():
    # 흰자 조각과 홍채 사이의 틈을 지킬 자리에 넣고, 원래 지킬 자리는 그대로 포함
    yy, xx = np.mgrid[0:200, 0:300]
    reg = (((xx - 170) / 60.0) ** 2 + ((yy - 110) / 50.0) ** 2 <= 1.0) | (
        ((xx - 80) / 20.0) ** 2 + ((yy - 125) / 30.0) ** 2 <= 1.0
    )
    kept = rs.protect_inside(reg.copy(), {"왼쪽": reg})
    assert kept[110, 104] and not reg[110, 104]
    assert (kept & reg == reg).all() and not kept[:58].any()


def test_rules3_reads_a_non_blue_lash_colour_from_the_redrawn_band():
    # 규칙 3: 파랑 가정 없이 — 다시 그린 띠가 자주색이면 자주색으로 칠해짐(규칙 1·2는 파란 뭉치가 없어 그 눈을 건너뜀)
    import eye_band_redraw_trial as br
    base, img, band, opening = flux_like_eye()
    img = base.copy()
    img[96:110, 70:250] = (150, 40, 110)                            # Animagine이 칠한 자주색 속눈썹
    keep = br.RULES
    try:
        br.RULES = 1
        _, _, skipped = rs.apply_style(base, img, band, opening, {"왼쪽": opening})
        br.RULES = 3
        res, touch, notes = rs.apply_style(base, img, band, opening, {"왼쪽": opening})
    finally:
        br.RULES = keep

    assert skipped == {}                                            # 옛 규칙은 파란 속눈썹만 찾음
    r, g, b = notes["왼쪽"]["색_RGB"]
    assert r > g + 60 and b > g + 30                                # 자주색으로 읽힘
    px = res[103, 160].astype(int)
    assert px[0] > px[1] + 60                                       # 칠한 색도 자주색
    assert (res[opening] == base[opening]).all() and (res[~touch] == base[~touch]).all()


def test_colour_override_and_shade_lift_keep_flux_shading():
    # 진단용 옵션: 칠할 색을 밖에서 주고(colours_rgb), shade_lift=0이면 FLUX 밝기 음영을 남긴 채 색상·채도만 바뀜
    base, img, band, opening = flux_like_eye()
    target = {"왼쪽": [81, 74, 122]}                                 # 원본에서 잰 색(예: #514a7a)
    flat, touch, notes = rs.apply_style(base, img, band, opening, {"왼쪽": opening}, colours_rgb=target)
    only, _, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening}, colours_rgb=target, shade_lift=0.0)
    assert notes["왼쪽"]["색_RGB"] == [81, 74, 122]
    assert np.abs(flat[103, 160].astype(int) - np.array([81, 74, 122])).max() <= 3      # 평평하게 그 색
    lab_base, lab_only = rs.to_lab(base)[103, 160], rs.to_lab(only)[103, 160]
    assert abs(lab_only[0] - lab_base[0]) < 4                                            # 밝기는 FLUX 그대로(검은 선이면 어두움)
    assert np.hypot(lab_only[1], lab_only[2]) > np.hypot(lab_base[1], lab_base[2]) + 8   # 색(채도)만 들어감
    assert (only[opening] == base[opening]).all() and (only[~touch] == base[~touch]).all()


def test_shading_adds_lightness_variation_but_keeps_hue_and_eye():
    # 명암: 뿌리(눈에 붙은 쪽)는 어둡고 끝은 밝게 — 색상은 그대로, 눈 뜬 영역·속눈썹 자리 밖은 그대로
    base, img, band, opening = flux_like_eye()
    flat, touch, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening})
    shaded, touch2, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening}, shading=dict(root=14.0, tip=8.0))
    root, tip = rs.to_lab(shaded)[108, 160], rs.to_lab(shaded)[78, 101]        # 눈 바로 위 띠 / 돌기 끝 쪽
    flat_l = rs.to_lab(flat)[108, 160][0]
    assert root[0] < flat_l - 6                                                 # 뿌리는 평평한 색보다 어두움
    assert tip[0] > root[0] + 8                                                 # 끝이 뿌리보다 밝음
    assert root[2] < -15                                                        # 여전히 파란 색조
    assert (touch == touch2).all()
    assert (shaded[opening] == base[opening]).all() and (shaded[~touch] == base[~touch]).all()


def test_across_shading_keeps_the_median_lightness_of_the_colour():
    # 띠 두께 전체에 걸친 그러데이션: 세게 해도 속눈썹 밝기 중앙값은 칠한 색 그대로, 뿌리는 어둡고 끝은 밝음
    base, img, band, opening = flux_like_eye()
    flat, touch, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening})
    strong, _, _ = rs.apply_style(
        base, img, band, opening, {"왼쪽": opening}, shading=dict(root=32.0, tip=24.0, across=True)
    )
    body = np.zeros(band.shape, bool)
    body[96:110, 80:240] = True                                     # 띠 본체(가장자리 제외)
    lf, ls = rs.to_lab(flat)[..., 0][body], rs.to_lab(strong)[..., 0][body]
    assert abs(float(np.median(ls)) - float(np.median(lf))) < 6     # 전체 밝기는 유지
    assert float(np.percentile(ls, 90) - np.percentile(ls, 10)) > float(np.percentile(lf, 90) - np.percentile(lf, 10)) + 10
    assert rs.to_lab(strong)[108, 160][0] < rs.to_lab(strong)[98, 160][0] - 8      # 눈 쪽이 위쪽보다 어두움
    assert (strong[opening] == base[opening]).all() and (strong[~touch] == base[~touch]).all()


def test_tint_keeps_flux_line_dark_and_adds_only_colour():
    # 짙게 + 색 기운: FLUX 선의 밝기는 그대로(검은 선은 여전히 어둡게), 긴 돌기도 줄이지 않고 색만 입힘
    base, img, band, opening = flux_like_eye()
    target = {"왼쪽": [97, 89, 136]}
    tint, touch, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening}, colours_rgb=target, tint=0.0)
    lifted, _, _ = rs.apply_style(base, img, band, opening, {"왼쪽": opening}, colours_rgb=target, tint=0.4)
    lab_b, lab_t, lab_l = rs.to_lab(base), rs.to_lab(tint), rs.to_lab(lifted)
    assert abs(lab_t[103, 160][0] - lab_b[103, 160][0]) < 4                     # 띠 밝기는 FLUX 그대로
    assert np.hypot(*lab_t[103, 160][1:]) > np.hypot(*lab_b[103, 160][1:]) + 8  # 색 기운이 들어감
    assert lab_t[103, 160][2] < -8                                              # 원본 색의 색상(푸른 보라) 쪽
    spike = lab_t[74, 101]                                                      # 긴 돌기 윗부분(평평하게 칠할 때는 잘려 나가는 자리)
    assert spike[0] < 25 and np.hypot(*spike[1:]) > 8                           # 돌기는 그대로 짙고 색 기운도 입음
    assert lab_b[98, 160][0] + 5 < lab_l[98, 160][0] < 30                       # 밝기 올림 0.4: 눈에서 먼 쪽은 조금 밝아지지만 여전히 짙음
    assert abs(lab_l[109, 160][0] - lab_b[109, 160][0]) < 3                     # 눈에 붙은 쪽은 올리지 않음(눈 안쪽 검정과의 경계에 줄이 생기지 않게)
    for im in (tint, lifted):
        assert (im[opening] == base[opening]).all() and (im[~touch] == base[~touch]).all()


def test_darkness_over_dark_finds_a_black_wing_on_dark_hair():
    # 짙은 머리카락 위에 겹친 눈꼬리 날개 끝: 둘레에 밝은 바탕이 없어 기본 계산은 0, over_dark에서만 잡힘. 머리카락 자체와 밝은 바탕 쪽은 그대로
    base = np.zeros((120, 200, 3), np.uint8)
    base[:] = (235, 200, 180)
    base[:, 100:] = (75, 38, 45)                    # 짙은 붉은 머리카락
    base[55:67, 60:150] = (8, 8, 10)                # 피부에서 머리카락 위까지 이어진 검은 날개
    plain, over = rs.darkness(base), rs.darkness(base, over_dark=True)
    assert plain[60, 80] > 0.9 and over[60, 80] > 0.9          # 피부 위는 두 계산 모두 검은 선
    assert plain[60, 140] < 0.1 and over[60, 140] > 0.9        # 머리카락 위는 over_dark에서만
    assert over[30, 160] < 0.1                                 # 머리카락은 속눈썹이 아님
    assert np.allclose(plain[:, :70], over[:, :70])            # 밝은 바탕 쪽은 달라지지 않음
