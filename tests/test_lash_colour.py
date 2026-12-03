import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import lash_colour as lc  # noqa: E402


def _eye(lash_lab, w=60, h=36):
    lab = np.zeros((100, 100, 3), np.float32)
    lab[...] = (90.0, 5.0, 10.0)                       # 피부
    member = np.zeros((100, 100), bool)
    member[30:30 + h, 20:20 + w] = True
    lab[30:30 + h, 20:20 + w] = (95.0, 0.0, 0.0)       # 흰자
    lab[30:36, 20:20 + w] = lash_lab                   # 윗 속눈썹 선
    return lab, member, [20, 30, 20 + w, 30 + h]


def test_measures_upper_lash_and_flags_tiny_eyes():
    lab, member, box = _eye((35.0, 17.0, -25.0))
    got = lc.measure_eye(lab, member, box, np.zeros_like(member), np.array([90.0, 5.0, 10.0]))
    assert abs(got["lash_lab"][0] - 35.0) < 1 and got["lash_lab"][1] > 15
    lab, member, box = _eye((35.0, 17.0, -25.0), w=22, h=21)
    got = lc.measure_eye(lab, member, box, np.zeros_like(member), None)
    assert got["state"] == "too_small"


def test_compare_near_black_is_kept_and_purple_vs_black_differs():
    o = dict(skin=[90.0, 5.0, 10.0], eyes={"왼쪽": dict(lash=[12.0, 9.0, 24.0], lash_lab=[12.0, 8.0, 4.0])})
    r = dict(skin=[70.0, 5.0, 10.0], eyes={"왼쪽": dict(lash=[5.0, 2.0, 0.0], lash_lab=[5.0, 2.0, 0.0])})
    rows = {(s, i): v for s, i, v, _ in lc.compare(o, r)}
    assert rows[("왼쪽", "윗 속눈썹")] == "유지"
    o["eyes"]["왼쪽"]["lash_lab"] = [35.0, 17.0, -25.0]
    rows = {(s, i): v for s, i, v, _ in lc.compare(o, r)}
    assert rows[("왼쪽", "윗 속눈썹")] == "불일치"


def test_redraw_eye_square_stays_inside_image():
    import lash_redraw_trial as lr
    sides = {"왼쪽": dict(box=[10, 40, 50, 70]), "오른쪽": dict(box=[80, 38, 120, 68])}
    left, top, side = lr.eye_square(sides, 100.0, 140, 200)
    assert side <= 140 and 0 <= left <= 140 - side and 0 <= top <= 200 - side
    assert left <= 10 and left + side >= 120


def test_rule_targets_middle_brightest_outer_darker_inner_iris_tint():
    a = dict(body_lab=[40.0, 15.0, -25.0], iris_lab=[45.0, 20.0, -50.0])
    t = lc.rule_targets(a, [90.0, 5.0, 10.0])
    assert t["가운데"][0] > t["눈머리"][0] and t["가운데"][0] > t["눈꼬리"][0]
    assert t["눈꼬리"][0] < 40.0
    assert abs(t["눈머리"][2] - (-50.0 * lc.RULE_INNER_IRIS)) < 1e-6


def test_profile_diagnosis_separates_three_causes():
    import lash_profile as lp
    o = dict(brightest_s=0.75, outer_thick=0.14, edge=0.07, side_tint=16.0)
    assert lp.diagnose(o, dict(o)) == []
    got = lp.diagnose(o, dict(brightest_s=0.45, outer_thick=0.30, edge=0.02, side_tint=34.0))
    assert any(g.startswith("①") for g in got) and any(g.startswith("②") for g in got) and any(g.startswith("③") for g in got)


def test_smoothing_does_not_cross_hidden_gap_and_curve_error_pairs_visible_points():
    import lash_profile as lp
    rows = [dict(s=round(i * lp.STEP_S, 2), state="ok", lab=[10.0 * i, 0.0, 0.0]) for i in range(5)]
    rows[2] = dict(s=rows[2]["s"], state="hair")
    s, lab = lp.smooth_rows(rows)
    assert len(s) == 4 and lab[1][0] == (0.0 + 10.0) / 2          # 1번 점은 가린 2번을 건너 3번과 섞이지 않음
    err = lp.curve_error(rows, [90.0, 0, 0], rows, [90.0, 0, 0])
    assert err["points"] == 4 and err["L_err"] == 0.0 and err["shape_corr"] == 1.0
