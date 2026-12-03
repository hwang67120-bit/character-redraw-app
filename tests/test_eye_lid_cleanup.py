import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import eye_lid_cleanup as lc_  # noqa: E402


def test_lid_pixels_pick_brown_line_above_blue_lash_only():
    rgb = np.zeros((80, 100, 3), np.uint8)
    rgb[:] = (235, 200, 180)                       # 피부
    band = np.zeros((80, 100), bool)
    band[20:60, 10:90] = True
    rgb[28:31, 10:90] = (120, 70, 50)              # 띠 안 갈색 눈꺼풀 선(두 겹째)
    rgb[40:50, 10:90] = (90, 160, 230)             # 하늘색 속눈썹
    rgb[52:56, 10:90] = (20, 20, 25)               # 속눈썹 아래(지우면 안 됨)
    lid = lc_.lid_pixels(rgb, band)
    assert lid[28:31, 10:90].all()                 # 갈색 선은 지움
    assert not lid[40:60].any()                    # 속눈썹과 그 아래는 그대로
    assert not lid[:20].any() and not lid[:, :10].any()   # 띠 밖은 그대로


def test_inner_line_redraws_base_line_in_lash_colour_only_on_inner_side():
    # 화면 왼쪽 눈(눈머리 = 오른쪽): 시작 그림에는 검은 윗선이 눈머리까지, 결과에는 하늘색 속눈썹이 중간(x<60)까지만 있고 그 뒤는 피부로 메워짐
    skin, black, blue = (235, 200, 180), (15, 12, 18), (90, 160, 230)
    base = np.zeros((80, 300, 3), np.uint8)
    base[:] = skin
    base[36:40, 20:90] = black                     # FLUX 윗선(뜬 영역 바로 위 4px)
    reg = np.zeros((80, 300), bool)
    reg[40:60, 20:90] = True                       # 눈 뜬 영역
    base[reg] = (240, 240, 245)
    band = np.zeros((80, 300), bool)
    band[28:40, 20:90] = True
    img = base.copy()
    img[band] = skin                               # 띠 = 피부로 메운 상태
    lash = np.zeros((80, 300), bool)
    lash[30:40, 20:60] = True
    img[lash] = blue
    out, drawn = lc_.inner_line(base, img, band, lash, {"왼쪽": reg})
    assert drawn[38:40, 62:88].all()               # 눈머리 쪽 윗선 자리가 다시 그려짐(눈머리로 갈수록 가늘어져 뜬 영역에 붙은 줄만 확인)
    assert (out[37, 75].astype(int)[2] > out[37, 75].astype(int)[0])            # 속눈썹 색(파랑 계열)
    assert (out[reg] == img[reg]).all() and (out[lash] == img[lash]).all()      # 뜬 영역·기존 속눈썹은 그대로
    assert (out[~band] == img[~band]).all()                                     # 띠 밖은 그대로
    assert not drawn[28:33, 62:88].any()                                        # 윗선 위쪽 피부는 그대로


def test_remove_pink_recolours_outer_corner_pink_to_lash_blue_only():
    # 화면 왼쪽 눈(눈꼬리 = 왼쪽): 눈꼬리 띠 안의 분홍 조각만 하늘색 계열로, 속눈썹·뜬 영역·띠 밖·눈머리 쪽 분홍은 그대로
    skin, blue, pink = (235, 200, 180), (90, 160, 230), (240, 120, 200)
    img = np.zeros((80, 300, 3), np.uint8)
    img[:] = skin
    reg = np.zeros((80, 300), bool)
    reg[40:60, 40:120] = True
    img[reg] = (240, 240, 245)
    band = np.zeros((80, 300), bool)
    band[24:40, 20:120] = True
    lash = np.zeros((80, 300), bool)
    lash[30:40, 20:120] = True
    img[lash] = blue
    img[25:30, 30:45] = pink                       # 눈꼬리 쪽 분홍 조각(띠 안, 속눈썹 아님)
    img[25:30, 100:110] = pink                     # 눈머리 쪽 분홍(이번 대상 아님)
    out, sel = lc_.remove_pink(img, band, lash, reg)
    px = out[27, 37].astype(int)
    assert px[2] > px[0] and px[2] > px[1]                                      # 분홍 → 파랑 계열
    assert sel[26:29, 32:43].all()
    assert (out[25:30, 100:110] == img[25:30, 100:110]).all()                   # 눈머리 쪽은 그대로
    assert (out[reg] == img[reg]).all() and (out[lash] == img[lash]).all()      # 뜬 영역·속눈썹 그대로
    assert (out[~band] == img[~band]).all()                                     # 띠 밖 그대로


def test_remove_stain_fills_brown_under_outer_lash_from_outside_band_only():
    # 화면 왼쪽 눈(눈꼬리 = 왼쪽): 눈꼬리 속눈썹 아래 갈색 얼룩만 띠 밖 색으로, 뜬 영역 위쪽 열·속눈썹·띠 밖은 그대로
    outside, blue, brown = (170, 160, 200), (90, 160, 230), (190, 120, 60)
    img = np.zeros((80, 300, 3), np.uint8)
    img[:] = outside
    reg = np.zeros((80, 300), bool)
    reg[44:60, 60:120] = True
    img[reg] = (240, 240, 245)
    band = np.zeros((80, 300), bool)
    band[24:44, 20:120] = True
    lash = np.zeros((80, 300), bool)
    lash[26:36, 20:120] = True
    img[lash] = blue
    img[36:44, 22:50] = brown                      # 눈꼬리 쪽 속눈썹 아래 갈색 얼룩(띠 안, 뜬 영역보다 바깥쪽 열)
    img[36:44, 70:110] = brown                     # 뜬 영역 위쪽 열(이번 대상 아님)
    out, sel = lc_.remove_stain(img, band, lash, reg)
    assert sel[37:43, 24:48].all()
    assert np.abs(out[40, 35].astype(int) - np.array(outside)).max() <= 12      # 띠 밖 색으로 메워짐
    assert (out[36:44, 70:110] == img[36:44, 70:110]).all()                     # 뜬 영역 위쪽 열은 그대로
    assert (out[reg] == img[reg]).all() and (out[lash] == img[lash]).all()      # 뜬 영역·속눈썹 그대로
    assert (out[~band] == img[~band]).all()                                     # 띠 밖 그대로


def test_remove_stain_hue_mode_turns_brown_to_lash_blue_and_keeps_shape():
    # 색조 방식(104): 속눈썹 아래 갈색이 파랑 계열이 되고, 속눈썹·뜬 영역·띠 밖은 그대로
    outside, blue, brown = (170, 160, 200), (90, 160, 230), (120, 70, 50)
    img = np.zeros((80, 300, 3), np.uint8)
    img[:] = outside
    reg = np.zeros((80, 300), bool)
    reg[44:60, 60:120] = True
    img[reg] = (240, 240, 245)
    band = np.zeros((80, 300), bool)
    band[24:44, 20:120] = True
    lash = np.zeros((80, 300), bool)
    lash[26:36, 20:120] = True
    img[lash] = blue
    img[36:44, 22:50] = brown
    out, sel = lc_.remove_stain(img, band, lash, reg, "hue")
    px = out[40, 35].astype(int)
    assert sel[37:43, 24:48].all() and px[2] > px[0] and px[2] > px[1]         # 갈색 → 파랑 계열
    assert (out[reg] == img[reg]).all() and (out[~band] == img[~band]).all()

    # 속눈썹은 색이 거의 그대로(경계 1px 흐림과 색 변환 반올림만) — 색조 방식은 뭉치 안 붉은 점도 바꾸므로 '한 픽셀도 안 바뀜'은 아님
    assert np.abs(out[lash].astype(int) - img[lash].astype(int)).max() <= 3


def test_stain_targets_follow_user_choice():
    # 12/01 사용자 지정: 103 왼쪽(메우기), '104도 같은 방식' → 104 왼쪽(색조). 104 오른쪽은 얼룩이 아니어서 뺌
    assert lc_.STAIN == {"b-103": {"왼쪽": "fill"}, "b-104": {"왼쪽": "hue"}}


def test_hue_mode_recolours_red_violet_dots_inside_lash_clump_only():
    # 색조 방식: 속눈썹 뭉치 안(열마다 속눈썹 맨 위~맨 아래 사이)의 붉은 보라 점은 파랑으로, 뭉치 위 연보라 피부는 그대로
    outside, blue, violet = (170, 160, 200), (90, 160, 230), (120, 60, 140)
    img = np.zeros((80, 300, 3), np.uint8)
    img[:] = outside
    reg = np.zeros((80, 300), bool)
    reg[44:60, 60:120] = True
    img[reg] = (240, 240, 245)
    band = np.zeros((80, 300), bool)
    band[20:44, 20:120] = True
    lash = np.zeros((80, 300), bool)
    lash[28:40, 20:120] = True
    img[lash] = blue
    img[32:35, 30:40] = violet                     # 뭉치 안 붉은 보라 점(속눈썹으로 분류된 자리)
    img[21:25, 30:40] = violet                     # 뭉치 위(띠 안이지만 뭉치 밖)
    out, _ = lc_.remove_stain(img, band, lash, reg, "hue")
    px = out[33, 35].astype(int)
    assert px[2] > px[0] + 40 and px[1] > px[0]                                 # 붉은 보라 → 파랑 계열
    assert (out[21:25, 30:40] == img[21:25, 30:40]).all()                       # 뭉치 위는 그대로
    assert (out[reg] == img[reg]).all() and (out[~band] == img[~band]).all()
