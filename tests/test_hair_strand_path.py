import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import hair_strand_path as hsp  # noqa: E402


def test_transition_direction_start_and_width():
    # 정수리(L 20) → 0.3s부터 0.1s 동안 밝아짐 → L 80, 색상각 그대로
    d = [round(0.05 * i, 2) for i in range(13)]
    L = [20.0 if x < 0.3 else 80.0 if x > 0.4 else 20.0 + 600.0 * (x - 0.3) for x in d]
    pts = np.array([[v, 0.0, -20.0] for v in L])
    t = hsp.transition(pts, d, 0, len(d) - 1, 50.0)
    assert t["state"] == "ok"
    assert t["밝기_방향"] == "밝아짐" and t["밝기"] == 60.0
    assert 0.3 <= t["시작"] <= 0.35
    assert t["번짐폭"] <= 0.1 and t["경계"] == "급함"


def test_transition_flat_and_empty():
    pts = np.array([[50.0, 0.0, -20.0]] * 5)
    assert hsp.transition(pts, [0, 0.05, 0.1, 0.15, 0.2], 0, 4, 50.0)["state"] == "flat"
    assert hsp.transition(pts, [0, 0.05, 0.1, 0.15, 0.2], 2, 2, 50.0)["state"] == "none"


def test_side_path_follows_hair_beside_face_down_to_tip():
    # 얼굴(가운데 100, 폭 ±40) 왼쪽에 붙은 옆머리가 y 200까지 내려옴 → 끝 = y 200 근처, 경로는 얼굴 밖
    h, w, s = 260, 200, 100.0
    hair = np.zeros((h, w), bool)
    face = np.zeros((h, w), bool)
    hair[20:60, 40:160] = True          # 정수리
    face[60:170, 60:140] = True
    hair[40:201, 40:58] = True          # 왼쪽 옆머리(얼굴 가장자리 60 바로 바깥)
    got = hsp.path_points(hair, face, cx=100.0, top_y=20, eye_top=100, nose_y=130, s=s, which="왼쪽")
    assert got is not None
    pts, tip = got
    assert abs(tip[1] - 200) <= 2
    below = [p for p in pts if p[1] > 100]
    assert below and all(p[0] < 60 for p in below)


def test_sample_drops_skin_and_glare():
    lab = np.zeros((50, 50, 3), np.float32)
    lab[...] = (60.0, 0.0, -30.0)          # 머리 파랑
    lab[20:30, 20:30] = (90.0, 8.0, 12.0)  # 피부
    hair = np.ones((50, 50), bool)
    blocked = np.zeros((50, 50), bool)
    got = hsp.sample(lab, hair, blocked, 25, 25, 12, skin_lab=np.array([90.0, 8.0, 12.0]))
    assert got["state"] == "ok" and abs(got["lab"][0] - 60.0) < 1 and got["skin"] > 0.2


def _path(crown, bright, bright_d, tip_hue, light=None):
    return {"state": "ok", "정수리": {"L_rel": crown}, "가장밝은점": {"L_rel": bright, "d": bright_d, "위치": "중간"},
            "끝": {"색": "x", "L_rel": -30}, "light_warning": light,
            "전환1_정수리_가장밝은점": {"state": "ok", "밝기": bright - crown, "밝기_방향": "밝아짐"},
            "전환2_가장밝은점_끝": {"state": "ok", "밝기": -24.0, "색상각": tip_hue, "번짐폭": 0.27,
                                     "start_lch": [80.0, 20.0, 250.0], "end_lch": [60.0, 22.0, 300.0]},
            "끝색구간": {"state": "lower_bound", "시작": 1.0, "길이": 0.47}}


def test_compare_keeps_items_separate():
    o = _path(-71, -10, 0.71, 44.0)
    r = _path(-20, 12, 0.65, 5.0)
    got = {item: v for item, v, _ in hsp.compare_path(o, r, "왼쪽")}
    assert got["정수리 짙기"] == "불일치"
    assert got["정수리→중간 밝기 순서"] == "유지"
    assert got["가장 밝은 점 위치"] == "유지"
    assert got["끝색 색조 이동"] == "불일치"
    assert got["끝색 시작 위치"] == "해당 없음"


def test_compare_flags_overshoot_and_lighting():
    o = _path(-71, -10, 0.35, 18.0)
    r = _path(-60, -8, 0.35, 60.0, light="그늘")
    got = {item: v for item, v, _ in hsp.compare_path(o, r, "오른쪽")}
    assert got["끝색 색조 이동"] == "일부 유지"
    assert got["가장 밝은 점 위치"] == "확인 불가"
    assert got["중간→끝 밝기"] == "확인 불가"


def test_compare_skips_hue_for_achromatic_tips():
    o = _path(-71, -10, 0.71, 60.0)
    o["전환2_가장밝은점_끝"].update(start_lch=[73.7, 8.1, 300], end_lch=[20.0, 0.0, 0])   # K2: 회색 라벤더 → 검정
    r = _path(-71, -10, 0.71, 0.0)
    got = {item: v for item, v, _ in hsp.compare_path(o, r, "오른쪽")}
    assert got["끝색 색조 이동"] == "해당 없음"
