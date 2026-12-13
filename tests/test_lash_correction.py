from types import SimpleNamespace

import numpy as np

from genai_lab.core import lash_correction as lc
from genai_lab.app.workers import style_redraw_worker as worker

SKIN, WHITE, IRIS, HAIR = (230, 200, 180), (240, 240, 240), (60, 90, 200), (110, 70, 40)
EYES = ((60, 100), (200, 100))           # 왼쪽 위 모서리 (x, y), 눈 40×16


def face(lash_rgb):
    """피부 얼굴 + 머리(위 40줄) + 눈 둘(흰자·홍채, 윗 4줄은 속눈썹 색)."""
    rgb = np.zeros((200, 300, 3), np.uint8)
    rgb[:] = SKIN
    rgb[:40] = HAIR
    eyes = np.zeros(rgb.shape[:2], bool)
    for x, y in EYES:
        rgb[y:y + 16, x:x + 40] = WHITE
        rgb[y + 5:y + 16, x + 14:x + 26] = IRIS
        rgb[y:y + 4, x:x + 40] = lash_rgb
        eyes[y:y + 16, x:x + 40] = True

    hair = np.zeros_like(eyes)
    hair[:40] = True
    return rgb, dict(face=~hair, eyes=eyes, hair=hair)


def chroma(rgb, x, y):
    lab = lc.to_lab(rgb[y:y + 4, x:x + 40])
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean())


def test_eye_pieces_needs_two_eyes_sorted_left_right():
    _, parts = face((20, 20, 20))
    pieces = lc.eye_pieces(parts["eyes"])
    assert [p["box"][0] for p in (pieces["왼쪽"], pieces["오른쪽"])] == [60, 200]
    one = parts["eyes"].copy()
    one[:, 150:] = False
    assert lc.eye_pieces(one) == {}


def test_black_lashes_get_original_purple_and_nothing_else_moves():
    result, r_parts = face((15, 15, 18))
    original, o_parts = face((150, 100, 200))
    fixed, record = lc.correct_lashes(result, r_parts, original, o_parts)
    assert record["state"] == "candidate" and fixed is not None
    assert {e["state"] for e in record["eyes"].values()} == {"corrected"}
    for x, y in EYES:
        assert chroma(fixed, x, y) > chroma(result, x, y) + 15

        # 밝기는 절반만 올림: 원본보다 어둡고 결과보다 밝다
        assert lc.to_lab(result[y:y + 4, x:x + 40])[..., 0].mean() < lc.to_lab(fixed[y:y + 4, x:x + 40])[..., 0].mean() \
            < lc.to_lab(original[y:y + 4, x:x + 40])[..., 0].mean()

    moved = np.any(fixed != result, axis=-1)
    allowed = np.zeros_like(moved)
    for x, y in EYES:
        allowed[y - 5:y + 16, x - 2:x + 42] = True

    assert not (moved & ~allowed).any()
    assert record["settings"] == dict(strength=1.0, chroma_gain=1.3, light_gain=0.5)


def test_on_line_drops_bright_points_only():
    colours = np.array([[60, 10, 10], [40, 9, 6], [8, 3, -5], [6, 3, -7], [5, 2, -6]], float)
    assert lc.on_line(colours, np.array([80.0, 8, 12])).tolist() == [False, True, True, True, True]
    assert lc.on_line(colours, None).all()


def test_inner_corner_off_line_points_are_not_the_reference():
    """눈머리에서 선이 아래로 꺾여 곡선이 피부빛을 잴 때(11/29 파란 줄) — 그 점은 '현재 색'에서 빠진다."""
    result, r_parts = face((15, 15, 18))
    for side, (x, y) in zip(("왼쪽", "오른쪽"), EYES):
        inner = slice(x + 32, x + 40) if side == "왼쪽" else slice(x, x + 8)
        result[y:y + 4, inner] = (185, 140, 135)

    original, o_parts = face((150, 100, 200))
    fixed, record = lc.correct_lashes(result, r_parts, original, o_parts)
    assert record["method"] == "lash_curve_v2" and fixed is not None
    for side in lc.SIDES:
        dropped = record["eyes"][side]["off_line_points"]["result"]
        assert dropped and max(dropped) <= 0.25
        assert record["eyes"][side]["off_line_points"]["original"] == []


def test_originally_black_lashes_are_left_alone():
    result, r_parts = face((15, 15, 18))
    original, o_parts = face((25, 22, 20))
    fixed, record = lc.correct_lashes(result, r_parts, original, o_parts)
    assert fixed is None and record["state"] == "unchanged"
    assert {e["state"] for e in record["eyes"].values()} == {"original_dark"}


def test_small_eye_is_not_corrected():
    result, r_parts = face((15, 15, 18))
    original, o_parts = face((150, 100, 200))
    small = np.zeros_like(r_parts["eyes"])
    for x, y in EYES:
        small[y:y + 16, x:x + 20] = True           # 20px 폭 < 24

    r_parts = dict(r_parts, eyes=small)
    fixed, record = lc.correct_lashes(result, r_parts, original, o_parts)
    assert fixed is None
    assert {e["result"] for e in record["eyes"].values()} == {"eye_too_small"}


def test_worker_saves_candidate_beside_result(tmp_path):
    result, r_parts = face((15, 15, 18))
    original, o_parts = face((150, 100, 200))
    colour = SimpleNamespace(rgb=original, load_parts=lambda: o_parts)
    run = SimpleNamespace(directory=tmp_path)
    record = worker.lash_candidate(run, 43, result, r_parts, colour)
    assert record["state"] == "candidate" and record["file"] == "lash-candidate-seed43.png"
    assert (tmp_path / "lash-candidate-seed43.png").is_file() and len(record["sha256"]) == 64


def test_worker_skips_without_parts_and_records_errors(tmp_path):
    run = SimpleNamespace(directory=tmp_path)
    never = SimpleNamespace(rgb=None, load_parts=lambda: (_ for _ in ()).throw(AssertionError("분할하면 안 됨")))
    assert worker.lash_candidate(run, 42, np.zeros((8, 8, 3), np.uint8), {}, never) == dict(
        state="not_attempted", reason="parts_missing"
    )
    result, r_parts = face((15, 15, 18))
    broken = SimpleNamespace(rgb=result, load_parts=lambda: {})
    record = worker.lash_candidate(run, 42, result, r_parts, broken)
    assert record["state"] == "error" and "KeyError" in record["error"]
    assert not any(tmp_path.iterdir())
