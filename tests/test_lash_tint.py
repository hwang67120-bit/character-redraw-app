from types import SimpleNamespace

import numpy as np
import pytest

from genai_lab.core import lash_tint as lt
from genai_lab.app.workers import style_redraw_worker as worker

SKIN, WHITE, IRIS, HAIR, BLACK = (232, 200, 182), (242, 242, 244), (120, 80, 200), (120, 150, 215), (14, 13, 16)
VIOLET = [97, 89, 136]                    # 원본 속눈썹 색(예: #615988)
EYES = ((150, 300), (370, 300))           # 왼쪽 위 모서리 (x, y), 눈 80×32 — 위 8줄이 속눈썹


def face(lash_rgb=BLACK, eyes=EYES):
    """결과 그림처럼: 피부 얼굴 + 머리(위 120줄) + 눈 둘(흰자·홍채, 윗 8줄은 속눈썹). 부위 분할의 눈에는 속눈썹이 들어 있음."""
    rgb = np.zeros((600, 600, 3), np.uint8)
    rgb[:] = SKIN
    rgb[:120] = HAIR
    mask = np.zeros(rgb.shape[:2], bool)
    for x, y in eyes:
        rgb[y:y + 32, x:x + 80] = WHITE
        rgb[y + 10:y + 32, x + 26:x + 54] = IRIS
        rgb[y:y + 8, x - 4:x + 84] = lash_rgb
        mask[y:y + 32, x:x + 80] = True

    hair = np.zeros_like(mask)
    hair[:120] = True
    return rgb, dict(face=~hair, eyes=mask, hair=hair)


def crop_parts_of(parts, size=(600, 600)):
    """확대 그림의 부위 분할 대역: 원래 크기 분할을 같은 자리로 잘라 키움(실제 앱은 확대 그림을 다시 분할)."""
    from PIL import Image
    left, top, side = lt.eye_crop(parts, size)

    def grow(mask):
        cut = Image.fromarray(mask.astype(np.uint8) * 255).crop((left, top, left + side, top + side))
        return np.asarray(cut.resize((lt.SIZE, lt.SIZE), Image.NEAREST)) > 127

    return lambda rgb: {k: grow(v) for k, v in parts.items()}


def test_tints_the_lash_and_keeps_the_eye_and_everything_else():
    result, parts = face()
    original, oparts = face(tuple(VIOLET))
    fixed, rec = lt.tint_lashes(result, parts, original, oparts, crop_parts_of(parts))
    assert rec["state"] == "applied" and rec["method"] == lt.METHOD and sorted(rec["eyes"]) == ["오른쪽", "왼쪽"]
    for x, y in EYES:
        before, after = lt.float_lab(result)[y + 3, x + 40], lt.float_lab(fixed)[y + 3, x + 40]      # 속눈썹 띠 가운데
        assert np.hypot(*after[1:]) > np.hypot(*before[1:]) + 8                  # 색 기운이 들어감
        assert after[2] < -8                                                     # 원본 색의 색상(푸른 보라) 쪽
        assert after[0] < 25                                                     # 여전히 짙음(눈 윤곽 선이 남음)
        assert (fixed[y + 12:y + 30, x + 4:x + 76] == result[y + 12:y + 30, x + 4:x + 76]).all()     # 흰자·홍채는 한 픽셀도 안 바뀜

    assert (fixed[:120] == result[:120]).all()                                   # 머리카락 그대로
    assert (fixed[400:] == result[400:]).all() and (fixed[:, :100] == result[:, :100]).all()         # 눈에서 먼 자리 그대로
    assert rec["contrast_after"] > rec["contrast_before"] - 8                    # 주변과의 밝기 차가 거의 유지됨
    assert rec["colour"].startswith("#") and rec["touched_px"] >= lt.MIN_PX


def test_given_colour_is_used_without_reading_the_original():
    result, parts = face()
    fixed, rec = lt.tint_lashes(result, parts, None, {}, crop_parts_of(parts), colour_rgb=[150, 40, 60])
    assert rec["state"] == "applied" and rec["colour"] == "#96283c"
    x, y = EYES[0]
    assert lt.float_lab(fixed)[y + 3, x + 40][1] > 8                             # 붉은 색 기운


def test_skips_and_returns_no_picture_when_it_cannot_measure():
    result, parts = face()
    original, oparts = face(tuple(VIOLET))
    never = lambda rgb: (_ for _ in ()).throw(AssertionError("확대 그림을 분할하면 안 됨"))       # noqa: E731
    assert lt.tint_lashes(result, {}, original, oparts, never)[1]["reason"] == "parts_missing"
    one = dict(parts, eyes=parts["eyes"].copy())
    one["eyes"][:, 300:] = False
    fixed, rec = lt.tint_lashes(result, one, original, oparts, never)
    assert fixed is None and rec["state"] == "skipped" and rec["reason"] == "two_eyes_not_found"
    blind = dict(oparts, eyes=np.zeros_like(oparts["eyes"]))
    fixed, rec = lt.tint_lashes(result, parts, original, blind, never)
    assert fixed is None and rec["reason"] == "original_colour_unmeasured"
    small, small_parts = face(eyes=((270, 300), (306, 300)))                     # 두 눈이 겹칠 만큼 가까움 = 아주 작은 얼굴이 아니라 한 덩어리
    small_parts["eyes"][:] = False
    small_parts["eyes"][300:312, 262:286] = True
    small_parts["eyes"][300:312, 298:322] = True                                 # 두 눈 폭 60px → 자를 정사각형 100px
    fixed, rec = lt.tint_lashes(small, small_parts, original, oparts, never)
    assert fixed is None and rec["reason"] == "face_too_small"


def test_original_colour_is_one_colour_from_both_eyes():
    original, oparts = face(tuple(VIOLET))
    colour, states = lt.original_colour(original, oparts)
    assert states == {"왼쪽": "measured", "오른쪽": "measured"}
    assert np.abs(np.asarray(colour) - np.asarray(VIOLET)).max() <= 6


def test_worker_returns_picture_and_record_and_never_raises(monkeypatch):
    result, parts = face()
    original, oparts = face(tuple(VIOLET))
    monkeypatch.setattr(worker, "figure_parts_of", lambda rgb, req: crop_parts_of(parts)(rgb))
    run = SimpleNamespace(req={})
    fixed, rec = worker.lash_tint(run, result, parts, SimpleNamespace(rgb=original, load_parts=lambda: oparts))
    assert rec["state"] == "applied" and fixed.shape == result.shape and (fixed != result).any()
    broken = SimpleNamespace(rgb=original, load_parts=lambda: (_ for _ in ()).throw(KeyError("hair")))
    fixed, rec = worker.lash_tint(run, result, parts, broken)
    assert fixed is None and rec["state"] == "error" and "KeyError" in rec["error"]


def test_hair_beside_the_eye_is_not_tinted():
    # 눈꼬리 옆의 검은 머리카락 다발이 속눈썹과 이어져 있어도 머리카락 부위면 칠하지 않음(12/02 일반화 확인: 머리색과 속눈썹 색이 다르면 얼룩으로 보임)
    result, parts = face()
    x, y = EYES[1]
    lock = (slice(y - 14, y + 22), slice(x + 84, x + 112))
    result[lock] = (10, 10, 14)
    original, oparts = face(tuple(VIOLET))
    as_hair = dict(parts, hair=parts["hair"].copy(), face=parts["face"].copy())
    as_hair["hair"][lock] = True
    as_hair["face"][lock] = False
    fixed, rec = lt.tint_lashes(result, as_hair, original, oparts, crop_parts_of(as_hair))
    assert rec["state"] == "applied"
    changed = np.any(fixed[lock] != result[lock], axis=2)
    assert changed.mean() < 0.03                                                 # 머리카락 다발은 그대로(눈에 붙은 가장자리 몇 px만 예외)
    assert lt.float_lab(fixed)[y + 3, x + 40][2] < -8                            # 속눈썹은 여전히 물듦
    unmarked, _ = lt.tint_lashes(result, parts, original, oparts, crop_parts_of(parts))
    assert np.any(unmarked[lock] != result[lock], axis=2).mean() > 5 * max(
        changed.mean(), 0.01
    )  # 머리카락으로 표시되지 않았다면 물들었을 자리


def test_candidates_that_skipped_other_corrections_are_still_tinted(monkeypatch):
    # 손·팔 검사에 걸려 색 맞춤을 건너뛴 후보(부위 분할 없음)에도 입힘 — 그 자리에서 결과 그림을 분할. 사용자에게 보이지 않는 후보는 하지 않음
    result, parts = face()
    original, oparts = face(tuple(VIOLET))
    calls = []

    def fake_parts(rgb, req):
        calls.append(rgb.shape[:2])
        return parts if rgb.shape[:2] == result.shape[:2] else crop_parts_of(parts)(rgb)

    monkeypatch.setattr(worker, "figure_parts_of", fake_parts)
    run, colour = SimpleNamespace(req={}), SimpleNamespace(rgb=original, load_parts=lambda: oparts)
    review = dict(state="anatomy_review_required", eligible_for_review=True, automatic_correction_eligible=False)
    fixed, rec = worker.candidate_lash_tint(run, SimpleNamespace(correctable=False), result, {}, colour, review)
    assert rec["state"] == "applied" and rec["anatomy_state"] == "anatomy_review_required" and (fixed != result).any()
    assert calls == [(600, 600), (lt.SIZE, lt.SIZE)]                             # 결과 그림 한 번 + 눈 확대 한 번
    calls.clear()
    fixed, rec = worker.candidate_lash_tint(
        run,
        SimpleNamespace(correctable=True),
        result,
        parts,
        colour,
        dict(state="limited_evidence_consistent", eligible_for_review=True)
    )
    assert rec["state"] == "applied" and calls == [(lt.SIZE, lt.SIZE)]           # 이미 분할이 있는 후보는 다시 분할하지 않음
    hidden = dict(state="excess_hands_suspected", eligible_for_review=False)
    assert worker.candidate_lash_tint(run, SimpleNamespace(correctable=False), result, {}, colour, hidden) == (
        None, dict(state="not_attempted", reason="excess_hands_suspected")
    )
