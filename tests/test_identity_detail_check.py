"""캐릭터 세부 동일성 검증 도구(11/27) — 모델 없이 계산·판정 규칙만."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import identity_detail_check as d  # noqa: E402


def test_levels_and_sides_are_viewer_based():
    assert d.level_name(100, chin_y=120, shoulder_y=200) == "귀 옆"
    assert d.level_name(150, chin_y=120, shoulder_y=200) == "턱~어깨"
    assert d.level_name(260, chin_y=120, shoulder_y=200) == "어깨 아래"
    assert d.side_name(90, 100, 5) == "왼쪽" and d.side_name(110, 100, 5) == "오른쪽" and d.side_name(103, 100, 5) == "가운데"


def test_eye_sides_come_from_the_eye_mask():
    mask = np.zeros((100, 200), bool)
    mask[40:50, 30:50] = True
    mask[42:48, 140:150] = True
    comps = d.eye_components(mask, s=100)
    sides = d.assign_eye_sides(comps, centre_x=100)
    assert sides["왼쪽"]["box"][0] == 30 and sides["오른쪽"]["box"][0] == 140
    assert list(d.assign_eye_sides(comps[:1], centre_x=100)) == ["왼쪽"]


def test_red_lines_find_a_thin_scar_but_not_a_wide_blush():
    lab = np.zeros((200, 200, 3), np.float32)
    lab[..., 0], lab[..., 1] = 70, 15
    lab[40:45, 30:70, 1] = 40                       # 가는 붉은 선(흉터)
    yy, xx = np.mgrid[0:200, 0:200]
    lab[..., 1] += 12 * np.exp(-(((xx - 140) ** 2 + (yy - 140) ** 2) / (2 * 30 ** 2)))   # 넓게 번진 홍조
    found = d.red_lines(lab, np.ones((200, 200), bool), s=100)   # 굵기 5px = 0.05s
    assert len(found) == 1 and found[0][0] <= 30 and found[0][2] >= 69


def test_braid_verdict_separates_side_and_end_point():
    original = dict(braid=dict(state="ok", present=True, side="오른쪽", end_level="귀 옆"))
    longer = dict(braid=dict(state="ok", present=True, side="오른쪽", end_level="어깨 아래"))
    assert d.verdict("braid", original, longer) == ("일부 유지", "좌우 오른쪽→오른쪽, 끝점 귀 옆→어깨 아래")
    assert d.verdict("braid", original, dict(braid=dict(state="ok", present=False, max_score=0.1)))[0] == "불일치"
    unsure = dict(braid=dict(state="uncertain", present=True, side="가운데", end_level="귀 옆", reason="가운데"))
    assert d.verdict("braid", original, unsure)[0] == "확인 불가"


def test_marks_verdict_flags_extra_marks_outside_the_face():
    def mark(region, side):
        return dict(region=region, side=side, sure=True)

    original = dict(marks=dict(state="ok", items=[mark("얼굴", "오른쪽")]), centre_from="eyes")
    same = dict(marks=dict(state="ok", items=[mark("얼굴", "오른쪽")]), centre_from="eyes")
    extra = dict(marks=dict(state="ok", items=[mark("얼굴", "오른쪽"), mark("가슴", "가운데")]), centre_from="eyes")
    assert d.verdict("marks", original, same)[0] == "유지"
    verdict, text = d.verdict("marks", original, extra)
    assert verdict == "불일치" and "얼굴 밖 추가 1개(가슴)" in text

    # 두 눈이 안 보여 얼굴 가운데를 코 점으로 잡은 그림은 좌우를 단정하지 않는다
    assert d.verdict("marks", dict(original, centre_from="nose"), same)[0] == "확인 불가"

    # 원본에 표시가 없고 결과에 약한 후보만 있으면 '해당 없음'(약한 후보는 목록에 남김)
    weak = dict(marks=dict(state="ok", items=[dict(region="목", side="왼쪽", sure=False)]), centre_from="eyes")
    verdict, text = d.verdict("marks", dict(marks=dict(state="ok", items=[])), weak)
    assert verdict == "해당 없음" and "약한 후보 1개" in text


def test_braid_needs_neighbouring_windows():
    rows = [(100, 100, 0.8), (130, 100, 0.7), (400, 400, 0.9)]
    assert sorted(d.largest_cluster(rows, 50)) == [(100, 100, 0.8), (130, 100, 0.7)]


def test_eye_verdict_marks_lost_cover_as_mismatch_and_hidden_eye_as_unknown():
    def eye(hair, covered=False, partly=False):
        return dict(visible=True, hair_share=hair, covered=covered, partly=partly, area_vs_bigger=1.0, opening=0.4)

    original = dict(eyes={"왼쪽": eye(0.0), "오른쪽": eye(0.3, partly=True)})
    assert d.verdict("eyes", original, dict(eyes={"왼쪽": eye(0.0), "오른쪽": eye(0.05)}))[0] == "불일치"
    assert d.verdict("eyes", original, dict(eyes={"왼쪽": eye(0.0), "오른쪽": eye(0.35, partly=True)}))[0] == "유지"
    weak_original = dict(eyes={"왼쪽": eye(0.16), "오른쪽": eye(0.01)})     # S: 가는 앞머리가 약하게만 잡힘
    assert d.verdict("eyes", weak_original, dict(eyes={"왼쪽": eye(0.05), "오른쪽": eye(0.1)}))[0] == "확인 불가"
    hidden = dict(visible=False, reason="안 보임")
    assert d.verdict("eyes", original, dict(eyes={"왼쪽": eye(0.0), "오른쪽": hidden}))[0] == "확인 불가"


def test_red_lines_skip_a_thick_shadow_band():
    lab = np.zeros((200, 200, 3), np.float32)
    lab[..., 0], lab[..., 1] = 70, 15
    lab[100:116, 20:180, 1] = 40                    # 굵은 띠(턱 그림자처럼 16px = 0.16s)
    assert d.red_lines(lab, np.ones((200, 200), bool), s=100) == []


def test_sure_marks_are_red_and_darker_and_not_right_under_the_chin():
    assert d.mark_sure(15.8, -6.1, "얼굴", 200, 266, 136) == (True, "")            # P4 42 오른쪽 볼 흉터
    assert d.mark_sure(10.2, 22.8, "얼굴", 140, 266, 136)[0] is False             # 머리 끝 밝은 가장자리
    assert d.mark_sure(11.9, -18.3, "목", 300, 280, 130)[0] is False              # 레서판다 턱 밑 목 그림자
    assert d.mark_sure(15.9, -17.2, "가슴", 332, 266, 136) == (True, "")          # P4 42 윗가슴 흉터


def test_colour_names_follow_measured_lightness_chroma_and_hue():
    assert d.colour_name([67, 2, 56]) == "light grey"                  # S 원본 홍채
    assert d.colour_name([6, 3, 315]) == "black"                       # 결과 속눈썹
    assert d.colour_name([47, 8.5, 45]) == "greyish brown"             # S 원본 속눈썹
    assert d.colour_name([33, 30, 304]) == "purple"                    # 레서판다 원본 속눈썹
    assert d.colour_name([57, 25, 270]) == "blue"


def test_colour_verdict_flags_black_lashes_and_compares_skin_tone_without_lightness():
    assert d.colour_verdict([33, 30, 304], [6, 3, 315])[0] == "불일치"
    assert d.colour_verdict([67, 2, 56], [52, 8, 300])[0] == "일부 유지"   # 얼굴 다듬기로 채도가 줄어든 S 홍채

    # 밝기만 다른 피부(원본 평면 조명)는 색조로만 보면 같음, 그을린 피부는 다름
    assert d.colour_verdict([94, 5, 11], [72, 4, 0], d.SKIN_TONE_KEEP, d.SKIN_TONE_PART, tone_only=True)[0] == "유지"
    assert d.colour_verdict([94, 5, 11], [71, 15, 53], d.SKIN_TONE_KEEP, d.SKIN_TONE_PART, tone_only=True)[0] == "불일치"
    assert d.colour_verdict(None, [1, 1, 1])[0] == "확인 불가"


def test_line_angle_is_viewer_based_and_short_thick_marks_have_no_angle():
    xs = np.arange(20)
    assert d.line_shape(xs, 40 - xs)[1] > 40          # 오른쪽 위로 올라가는 '/'
    assert d.line_shape(xs, 10 + xs)[1] < -40         # '\'
    length, _ = d.line_shape(xs, np.full(20, 5))
    assert 18 <= length <= 22


def test_eye_tilt_is_positive_when_the_outer_corner_rises():
    mask = np.zeros((60, 120), bool)
    for x in range(10, 50):                            # 보는 사람 기준 왼쪽 눈: 바깥(왼쪽) 끝이 높음
        y = 30 - int((50 - x) * 0.4)
        mask[y - 3:y + 3, x] = True

    assert d.eye_shape(mask, "왼쪽", 0.0)["tilt"] > 10
    assert d.eye_shape(mask, "오른쪽", 0.0)["tilt"] < -10


def test_hair_two_tone_holds_back_a_lighter_second_colour_as_possible_gloss():
    lab = np.zeros((100, 100, 3), np.float32)
    lab[..., 0], lab[..., 1], lab[..., 2] = 5, 2, -2
    lab[:30, :, 0], lab[:30, :, 1], lab[:30, :, 2] = 20, 8, -18     # 위쪽 남보라 윤기
    row = d.hair_two_tone(lab, np.ones((100, 100), bool), 0, 99)
    assert row["state"] == "uncertain" and row["two_tone"] is None
    lab[:30, :, 0] = 5                                               # 같은 밝기의 다른 색 = 투톤
    row = d.hair_two_tone(lab, np.ones((100, 100), bool), 0, 99)
    assert row["two_tone"] is True and row["second_place"] == "위쪽(뿌리·정수리)"


def test_condition_entry_accepts_first_drafts_and_some_seeds():
    folder, pattern, seeds = d.condition_entry(dict(dir="x", pattern="result-raw-seed{seed}.png", seeds=(43,)))
    assert pattern.format(seed=43) == "result-raw-seed43.png" and seeds == (43,)
    assert d.condition_entry("y")[2] == d.SEEDS


def test_hair_bands_split_top_to_bottom_and_compare_against_skin():
    import numpy as np
    lab = np.zeros((90, 20, 3), np.float32)
    lab[:30] = (40, 5, -25)      # 짙은 남색 뿌리
    lab[30:60] = (70, 0, -20)    # 하늘색
    lab[60:] = (75, 12, -12)     # 라벤더 끝
    mask = np.ones((90, 20), bool)
    original = d.hair_bands(lab, mask, skin_l=90.0)
    assert [b["name"] for b in original["bands"]] == ["뿌리·정수리", "가운데", "끝"]
    assert original["bands"][0]["rel_l"] == -50 and original["gradient_rel_l"] == 35

    # 결과: 조명으로 피부·머리가 함께 20 어두워지고 색은 같음 → 유지
    darker = lab.copy()
    darker[..., 0] -= 20
    same = d.hair_bands(darker, mask, skin_l=70.0)
    assert d.hair_bands_verdict(original, same)[0] == "유지"

    # 결과: 한 가지 파랑으로 고르게(그라데이션 사라짐) → 불일치
    flat = np.zeros_like(lab)
    flat[:] = (50, 0, -25)
    verdict, text = d.hair_bands_verdict(original, d.hair_bands(flat, mask, skin_l=70.0))
    assert verdict == "불일치" and "그라데이션이 결과에서 약해짐" in text
    assert d.hair_bands_verdict(original, dict(state="not_measurable"))[0] == "확인 불가"


def test_head_hair_drops_pieces_away_from_the_head_box():
    import numpy as np
    mask = np.zeros((100, 100), bool)
    mask[10:40, 30:70] = True      # 머리
    mask[60:95, 80:90] = True      # 꼬리(떨어진 덩어리)
    kept = d.head_hair(mask, [25, 5, 75, 50])
    assert kept[20, 50] and not kept[80, 85]


def test_near_black_bands_skip_the_skin_relative_lightness():
    import numpy as np
    lab = np.zeros((90, 20, 3), np.float32)
    lab[..., 0] = 5
    mask = np.ones((90, 20), bool)
    original = d.hair_bands(lab, mask, skin_l=90.0)
    lit = lab.copy()
    lit[..., 0] = 15                     # 어두운 장면: 피부 90 → 60, 검은 머리 5 → 15
    verdict, text = d.hair_bands_verdict(original, d.hair_bands(lit, mask, skin_l=60.0))
    assert verdict == "유지" and "거의 검정" in text


def _bands(rows, skin_l=80.0):
    """[(L, C, h), ...] 세 띠 → hair_bands 기록 모양."""
    bands = [dict(name=n, state="ok", base=list(v), colour_name="x", rel_l=round(v[0] - skin_l, 1))
             for n, v in zip(d.BAND_NAMES, rows)]
    return dict(
        state="ok", bands=bands, skin_l=skin_l, gradient_rel_l=bands[2]["rel_l"] - bands[0]["rel_l"], gradient_tone=0.0
    )


def test_band_rule_matches_the_four_user_judgements_on_seed_43():
    # 사용자 11/28: S 같음 · K2 같음 · 레서판다 다름 · P4 조금 다름(outputs/hair-bands-20261128 3.2 seed 43 측정값, 반올림)
    s_o, s_r = _bands([(91, 4, 63), (87, 6, 59), (80, 6, 59)], 88), _bands([(82, 1, 90), (72, 0, 0), (60, 1, 270)], 79)
    assert d.hair_bands_verdict(s_o, s_r)[0] == "유지"
    k2_o, k2_r = _bands([(45, 8, 310), (42, 6, 309), (22, 4, 326)], 93), _bands(
        [(25, 8, 293), (21, 7, 315), (22, 8, 310)], 76
    )
    assert d.hair_bands_verdict(k2_o, k2_r)[0] == "유지"
    panda_o, panda_r = _bands([(72, 26, 272), (82, 17, 260), (70, 30, 293)], 94), _bands(
        [(57, 24, 270), (52, 24, 275), (35, 22, 280)], 71
    )
    assert d.hair_bands_verdict(panda_o, panda_r)[0] == "불일치"
    p4_o, p4_r = _bands([(15, 15, 278), (5, 6, 288), (2, 3, 315)], 88), _bands(
        [(18, 5, 281), (21, 4, 284), (16, 3, 288)], 80
    )
    assert d.hair_bands_verdict(p4_o, p4_r)[0] == "일부 유지"


def test_head_hair_removes_thin_outline_and_crown_band_skips_the_sides():
    import numpy as np
    mask = np.zeros((120, 120), bool)
    mask[20:60, 30:90] = True          # 머리
    mask[10:110, 20:22] = True         # 머리에 붙은 가는 테두리(폭 2)
    kept = d.head_hair(mask, [25, 15, 95, 65], s=100.0)
    assert kept[40, 60] and not kept[100, 21]
    lab = np.zeros((120, 120, 3), np.float32)
    lab[..., 0] = 60
    lab[20:30, 30:45] = (90, 0, 0)     # 정수리 왼쪽 끝(동물 귀 자리)은 밝게
    bands = d.hair_bands(lab, kept, skin_l=80.0, centre_x=60, s=40.0)
    assert bands["bands"][0]["base"][0] == 60            # 가운데 ±14 폭만 → 귀 자리 빠짐
    assert bands["sides"]["tone_gap"] == 0 and bands["accent"] is not None


def test_band_rule_second_round_p1_one_darker_side_band_is_partial():
    # 사용자 11/28 2차: P1 조금 다름(3.2 seed 43, 테두리 뺀 측정값 반올림) — 끝 띠 밝기 -31 하나만 '다름'
    p1_o = _bands([(68, 24, 28), (68, 23, 29), (67, 22, 28)], 85)
    p1_r = _bands([(60, 28, 18), (54, 27, 17), (34, 16, 0)], 82)
    assert d.hair_bands_verdict(p1_o, p1_r)[0] == "일부 유지"


def test_hair_texture_follows_strong_original_texture_tags():
    original = dict(state="ok", scores=dict(curly_hair=0.87, afro=0.16, wavy_hair=0.07))
    assert d.hair_texture_verdict(original, dict(state="ok", scores=dict(curly_hair=0.08)))[0] == "불일치"
    assert d.hair_texture_verdict(original, dict(state="ok", scores=dict(curly_hair=0.3)))[0] == "일부 유지"
    assert d.hair_texture_verdict(original, dict(state="ok", scores=dict(curly_hair=0.6)))[0] == "유지"
    assert d.hair_texture_verdict(dict(state="ok", scores=dict(messy_hair=0.4)), dict(state="ok", scores={}))[0] == "해당 없음"


def test_hair_regions_verdict_matches_side_kind_and_height():
    block = dict(side="오른쪽", kind="덩어리", top="정수리", bottom="귀~턱", width=0.25)
    strand = dict(side="왼쪽", kind="가닥", top="귀~턱", bottom="턱 아래", width=0.08)
    original = dict(state="ok", regions=[block, strand], main_name="pale lavender", second_name="dark purple")
    same = dict(state="ok", regions=[dict(block), dict(strand)], main_name="pale lavender", second_name="dark purple")
    assert d.hair_regions_verdict(original, same)[0] == "유지"
    lost_strand = dict(state="ok", regions=[dict(block)], main_name="x", second_name="y")
    verdict, text = d.hair_regions_verdict(original, lost_strand)
    assert verdict == "불일치" and "왼쪽 가닥" in text and "없음" in text
    widened = dict(state="ok", regions=[dict(block), dict(strand, kind="덩어리")], main_name="x", second_name="y")
    assert d.hair_regions_verdict(original, widened)[0] == "일부 유지"
    assert d.hair_regions_verdict(dict(state="ok", regions=[]), same)[0] == "해당 없음"
    assert d.hair_regions_verdict(original, dict(state="uncertain", reason="광택"))[0] == "확인 불가"


def test_hair_regions_referenced_uses_original_colours_and_lighting():
    # 원본: 흰 머리 + 오른쪽 짙은 덩어리. 결과: 장면이 20 어둡고 흰 부분이 작아져도(결과끼리는 흰색이 '작은 무리') 원본 색 기준으로 덩어리를 찾음
    h, w, s = 200, 200, 100.0
    mask = np.zeros((h, w), bool)
    mask[20:160, 40:160] = True
    lab = np.zeros((h, w, 3), np.float32)
    lab[mask] = (55.0, 8.0, -14.0)               # 결과 기본(어두워진 연보라) — 넓음
    lab[20:160, 40:70] = (75.0, 2.0, -4.0)       # 결과 흰 부분 — 좁음
    lab[20:160, 120:160] = (12.0, 6.0, -10.0)    # 결과 짙은 덩어리(오른쪽)
    o = dict(state="ok", main=d.lch(np.array([95.0, 2.0, -4.0])), second=d.lch(np.array([20.0, 6.0, -10.0])),
             regions=[dict(side="오른쪽", kind="덩어리", top="정수리", bottom="귀~턱", width=0.4)])
    ref = d.hair_regions_referenced(o, 90.0, lab, mask, centre_x=100.0, s=s, eye_top=90, chin_y=150, r_skin_l=70.0)
    assert ref["state"] == "ok" and ref["shift"] == -20.0
    sides = {p["side"] for p in ref["regions"] if p["share"] > 0.1}
    assert sides == {"오른쪽"}
