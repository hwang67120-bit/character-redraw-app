import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))

import hair_local_colour_trial as hl  # noqa: E402


def test_geodesic_follows_mask_not_straight_line():
    # ㄷ자 머리: 정수리(위 가운데)에서 오른쪽 아래 끝까지는 마스크를 따라 돌아가야 함
    m = np.zeros((60, 60), bool)
    m[0:10, 0:60] = True
    m[0:60, 50:60] = True
    g = hl.geodesic(m, (5, 5))
    assert np.isinf(g[30, 30])                     # 마스크 밖
    assert g[55, 55] > 45 + 40                     # 가로 약 50 + 세로 약 50 근처(직선 거리 70보다 큼)


def _o_path(t1_light=62.0, hue=44.0, start_c=20.0, end_c=22.0):
    return {"length": 1.5, "전환1_정수리_가장밝은점": {"state": "ok", "밝기": t1_light, "시작": 0.2, "번짐폭": 0.3},
            "전환2_가장밝은점_끝": {"state": "ok", "색상각": hue, "start_lch": [80, start_c, 250], "end_lch": [60, end_c, 300]},
            "끝색구간": {"state": "lower_bound", "시작": 1.0}}


def test_segment_weights_gates_on_gradient_and_chroma():
    t = np.linspace(0, 1, 21)
    wc, wt, fixed = hl.segment_weights(t, "왼쪽", _o_path(), {"정수리 짙기": "불일치", "끝색 색조 이동": "불일치"})
    assert fixed == ["정수리 짙기", "끝색 색조 이동"]
    assert wc[0] == 1 and wc[-1] == 0 and wt[0] == 0 and wt[-1] == 1

    # 원본 정수리 대비가 약하면(그라데이션 아님) 정수리는 안 고침, 무채색 끝(검정·흰색)은 색조 이동을 안 고침
    _, _, fixed = hl.segment_weights(t, "왼쪽", _o_path(t1_light=10.0, start_c=2.0), {"정수리 짙기": "불일치", "끝색 색조 이동": "불일치"})
    assert fixed == []

    # 앞머리 끝은 사람 확인 전이라 안 고침
    _, _, fixed = hl.segment_weights(t, "앞머리", _o_path(), {"끝색 색조 이동": "불일치"})
    assert fixed == []


def _head(dark_left, dark_right):
    # 머리 맨 위 0 ~ 눈 위 100, 가운데 100. 윗부분(0~30)은 짙게(L 30) 또는 밝게(L 80), 중간(60~100)은 L 80
    lab = np.zeros((120, 200, 3), np.float32)
    lab[..., 0] = 80.0
    lab[..., 2] = -20.0
    if dark_left:
        lab[0:30, :100, 0] = 30.0
    if dark_right:
        lab[0:30, 100:, 0] = 30.0

    eligible = np.zeros((120, 200), bool)
    eligible[0:100, 20:180] = True
    return lab, eligible, dict(top_y=0, eye_top=100, s=200.0, cx=100.0)


def test_crown_gradient_needs_both_halves_dark():
    lab, el, info = _head(True, True)
    assert all(v >= hl.CROWN_CONTRAST for v in hl.top_halves_contrast(lab, el, info))
    lab, el, info = _head(False, True)          # 9번처럼 한쪽 덩어리
    left, right = hl.top_halves_contrast(lab, el, info)
    assert left < hl.CROWN_CONTRAST <= right
