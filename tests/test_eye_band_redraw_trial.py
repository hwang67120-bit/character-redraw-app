import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_band_redraw_trial as br  # noqa: E402
import eye_impression_check as ec  # noqa: E402
from genai_lab.core import lash_correction as lc  # noqa: E402


def eye_with_dark_iris_rim():
    """피부 + 검은 속눈썹 선(8px) + 흰자 + 보라 홍채, 홍채 위쪽 테두리는 짙은 보라(측정에서 빠지는 색)."""
    H, W = 200, 300
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:] = (235, 200, 180)
    member = np.zeros((H, W), bool)
    top = 70
    member[top - 8:top + 60, 60:240] = True
    rgb[top - 8:top, 60:240] = (10, 10, 16)                       # 검은 속눈썹 선
    rgb[top:top + 60, 60:240] = (240, 240, 245)                    # 흰자
    yy, xx = np.mgrid[0:H, 0:W]
    iris = ((yy - (top + 30)) ** 2 + (xx - 150) ** 2 < 40 ** 2) & member & (yy >= top)
    rgb[iris] = (150, 90, 200)
    rim = iris & (yy < top + 6)
    rgb[rim] = (51, 31, 71)                                        # 코덱스가 짚은 홍채 테두리 색
    return rgb, member, rim


def test_open_region_keeps_dark_iris_rim_and_leaves_lash_line():
    rgb, member, rim = eye_with_dark_iris_rim()
    lab = lc.to_lab(rgb)
    e = ec.measure_eye(lab, member, (130, 90, 170, 110))
    reg = br.open_region(lab, e)
    assert reg[rim].all()                                          # 짙은 홍채 테두리는 경계 안
    assert not reg[62:66, 70:230].any()                            # 속눈썹 선 윗부분은 경계 밖(다시 그림)


def test_default_case_is_panda_seed43_and_configure_switches_and_back(tmp_path_factory):
    # 인자 없이는 레서판다 43 묶음 그대로, 다른 결과 폴더를 주면 그 그림 전용 설정(확인 좌표·사용자 지정 정리)을 쓰지 않음
    keep = (br.OUT, br.RUN_DIR, br.FULL_BASE, br.SEEDS)
    try:
        assert br.is_default_case() and br.FULL_BASE.name == "result-seed43.png"
        other = br.ROOT / "outputs" / "_test-case"
        br.configure(out=other, result=br.ROOT / "outputs" / "some-run" / "result-seed7.png", seeds=[5, 6])
        assert not br.is_default_case()
        assert br.RUN_DIR == (br.ROOT / "outputs" / "some-run").resolve()      # 실행 폴더를 안 주면 완성본이 있는 폴더
        assert br.SEEDS == (5, 6)
        assert br.case_names(dict(seeds=[5, 6])) == ()                          # 그림이 아직 없으면 빈 목록
        assert br.case_names(dict(seeds=[5]), names=["b-9"]) == ("b-9",)        # 직접 준 이름이 먼저
    finally:
        br.OUT, br.RUN_DIR, br.FULL_BASE, br.SEEDS = keep

    assert br.case_names({}) == ("b-104", "b-103")                              # 레서판다 43은 사용자가 고른 두 장


def test_configure_refuses_output_outside_project():
    keep = br.OUT
    try:
        import pytest
        with pytest.raises(ValueError):
            br.configure(out="C:/somewhere-else/out")
    finally:
        br.OUT = keep


def test_auto_crop_frames_both_eyes_like_the_panda_crop():
    # 두 눈이 자른 정사각형 가로의 0.60, 세로 0.58 자리에 오게 — 그림 밖으로 나가지 않게
    eyes = np.zeros((1360, 1024), bool)
    eyes[240:262, 430:470] = True       # 화면 왼쪽 눈
    eyes[236:258, 530:570] = True       # 화면 오른쪽 눈
    left, top, side = br.auto_crop(dict(eyes=eyes), (1024, 1360))
    assert abs(side - round(140 / br.CROP_EYE_SPAN)) <= 2
    assert abs((left + side / 2) - 500) <= 2
    assert abs((top + br.CROP_EYE_Y * side) - 249) <= 3
    assert left >= 0 and top >= 0 and left + side <= 1024 and top + side <= 1360


def test_view_helpers_stay_inside_the_image():
    reg = np.zeros((1024, 1024), bool)
    reg[540:670, 240:410] = True
    boxes = br.eye_boxes({"왼쪽": reg}, reg.shape, 1.85, 0.5)
    x0, y0, x1, y1 = boxes["화면 왼쪽 눈"]
    assert 0 <= x0 < 240 and x1 > 410 and y0 < 540 and y1 > 600 and x1 <= 1024 and y1 <= 1024
    assert br.face_box([389, 110, 231], (1024, 1360)) == (319, 54, 689, 465)    # 레서판다 43에서 쓰던 상자와 1px 안
    vx0, vy0, vx1, vy1 = br.view_box(reg)
    assert vx0 <= 240 and vx1 >= 410 and 0 <= vy0 and vy1 <= 1024


def test_trim_spikes_cuts_a_wide_column_and_leaves_a_smooth_eye_alone():
    yy, xx = np.mgrid[0:200, 0:300]
    smooth = ((xx - 150) / 85.0) ** 2 + ((yy - 120) / 40.0) ** 2 <= 1.0        # 매끈한 눈 모양
    assert (br.trim_spikes(smooth) == smooth).all()                            # 매끈하면 그대로
    spiky = smooth.copy()
    spiky[20:110, 120:150] = True                                               # 폭 30열·위로 60px 넘게 솟은 기둥
    out = br.trim_spikes(spiky)
    assert not out[20:70, 120:150].any()                                        # 기둥은 잘림
    assert (out & ~spiky).sum() == 0 and (smooth & ~out)[90:].sum() == 0        # 새로 생긴 곳 없음, 눈 본체는 그대로


def test_trim_spikes_cuts_to_the_line_between_neighbours_not_a_flat_level():
    # 눈꼬리 쪽으로 내려가는 윗변 위의 기둥: 평평한 중앙값 높이가 아니라 양옆 윗변을 이은 선까지 깎여야 함(그 위 검은 속눈썹이 보호되지 않게)
    reg = np.zeros((220, 300), bool)
    for x in range(40, 260):
        reg[int(80 + 0.25 * abs(x - 200)):180, x] = True          # 윗변: x=200에서 80, 왼쪽으로 갈수록 낮아짐(x=40에서 120)

    spiky = reg.copy()
    spiky[30:120, 70:100] = True                                    # 낮은 쪽(왼쪽)에 선 기둥
    out = br.trim_spikes(spiky)
    tops = [int(np.nonzero(out[:, x])[0].min()) for x in (75, 85, 95)]
    want = [int(80 + 0.25 * abs(x - 200)) for x in (75, 85, 95)]
    assert all(abs(t - w) <= 3 for t, w in zip(tops, want))        # 진짜 윗변(111·108·106 언저리)까지 깎임


def test_peel_lash_removes_black_lash_from_region_top_but_keeps_purple_iris_rim():
    from genai_lab.core import lash_correction as lc
    rgb = np.zeros((120, 200, 3), np.uint8)
    rgb[:] = (240, 240, 245)
    rgb[40:52, 20:180] = (15, 12, 18)                               # 검은 속눈썹(보호 구역 윗부분에 잘못 들어온 12px)
    rgb[52:58, 20:180] = (51, 31, 71)                               # 홍채 테두리(짙은 보라)
    reg = np.zeros((120, 200), bool)
    reg[40:100, 20:180] = True
    out = br.peel_lash(reg, lc.to_lab(rgb))
    assert not out[40:52, 20:180].any()                             # 검은 속눈썹은 구역에서 빠짐
    assert out[52:100, 20:180].all()                                # 홍채 테두리부터는 그대로 보호


def test_rules_default_is_the_approved_panda_version():
    assert br.RULES == 1                                            # 레서판다 43 통과 결과를 만든 규칙이 기본


def test_fill_inside_protects_the_dark_gap_between_sclera_and_iris():
    # 흰자 조각과 홍채 사이의 검은 틈(눈 안쪽)은 보호 구역에 들어가고, 눈 위쪽(속눈썹 자리)은 들어가지 않음
    reg = np.zeros((200, 300), bool)
    yy, xx = np.mgrid[0:200, 0:300]
    reg |= ((xx - 170) / 60.0) ** 2 + ((yy - 110) / 50.0) ** 2 <= 1.0          # 홍채
    reg |= ((xx - 80) / 20.0) ** 2 + ((yy - 125) / 30.0) ** 2 <= 1.0           # 흰자 조각(왼쪽, 조금 아래)
    out = br.fill_inside(reg)
    assert out[110, 104] and not reg[110, 104]                                  # 둘 사이의 틈은 보호됨
    assert (out & reg == reg).all()                                             # 원래 구역은 그대로
    assert not out[:58].any()                                                   # 홍채 맨 위(y=60)보다 위는 들어오지 않음


def test_peel_lash_deep_removes_a_lash_swallowed_by_the_region_but_not_the_pupil():
    # 간호사 사례: 보호 구역이 그늘진 눈꺼풀(위)·검은 속눈썹(가운데)·어두운 홍채(아래)를 통째로 덮음 → 속눈썹 아랫변 위는 모두 빠져야 함
    from genai_lab.core import lash_correction as lc
    rgb = np.zeros((220, 300, 3), np.uint8)
    rgb[:] = (200, 195, 215)                                        # 그늘진 눈꺼풀·흰자(회보라)
    rgb[60:80, 40:260] = (12, 10, 14)                               # 눈 너비를 가로지르는 검은 속눈썹
    rgb[80:190, 90:210] = (40, 45, 110)                             # 짙은 남색 홍채
    rgb[120:150, 135:165] = (8, 8, 10)                              # 검은 눈동자(좁음)
    reg = np.zeros((220, 300), bool)
    reg[30:190, 40:260] = True
    out = br.peel_lash_deep(reg, lc.to_lab(rgb))
    assert not out[30:80, 40:260].any()                             # 눈꺼풀과 속눈썹은 구역에서 빠짐
    assert out[81:190, 40:260].all()                                # 홍채·눈동자·그 아래는 그대로
    plain = rgb.copy()
    plain[60:80, 40:260] = (200, 195, 215)                          # 속눈썹이 구역 안에 없으면
    assert (br.peel_lash_deep(reg, lc.to_lab(plain)) == reg).all()  # 눈동자만으로는 아무것도 벗기지 않음


def test_new_cases_use_the_latest_rules_and_original_colour_by_default():
    assert br.NEW_RULES == 3 and br.RULES == 1                      # 새 그림은 규칙 3, 기본(레서판다 43)은 규칙 1
