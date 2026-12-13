"""얼굴 다듬기(D-243): 자를 정사각형·붙이기(위상상관 맞춤, 크게 어긋나면 안 붙임). 모델 불필요."""
import numpy as np

from genai_lab.core.face_detail import MAX_SHIFT, paste, square


def test_square_is_inside_the_picture():
    left, top, side = square([300, 0, 500, 180], 1024, 1360)
    assert side == int(1.9 * 200) and top == 0 and 0 <= left and left + side <= 1024     # 위쪽 끝에 붙은 머리는 위로 넘치지 않음
    left, top, side = square([900, 1200, 1024, 1360], 1024, 1360)
    assert left + side <= 1024 and top + side <= 1360


def _picture(seed=0):
    rng = np.random.default_rng(seed)
    base = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(base, (3, 3, 0)).astype(np.uint8)


def test_paste_keeps_position_and_refuses_large_shifts():
    base = _picture()
    left, top, side = 64, 64, 128
    region = base[top:top + side, left:left + side].copy()
    sharper = np.clip(region.astype(int) + 5, 0, 255).astype(np.uint8)
    out, info = paste(base, sharper, left, top, side)
    assert info["pasted"] and max(abs(v) for v in info["shift"]) < 1
    assert out[top + side // 2, left + side // 2].tolist() == sharper[side // 2, side // 2].tolist()   # 가운데는 다듬은 것
    assert (out[:top] == base[:top]).all()                                                       # 상자 밖은 그대로
    moved = np.roll(sharper, int(MAX_SHIFT) + 20, axis=1)
    out2, info2 = paste(base, moved, left, top, side)
    assert not info2["pasted"] and (out2 == base).all()


def test_paste_moves_by_whole_pixels_only():
    """12/03: 어긋남은 픽셀 단위로만 맞춘다 — 소수점만큼 옮기면 그림이 보간되어 다듬은 선명도를 잃었다(0.5px 옮긴 두 장은 다듬기 전보다 흐려짐)."""
    import cv2
    base = _picture(1)
    left, top, side = 64, 64, 128
    region = base[top:top + side, left:left + side].copy()
    half = cv2.warpAffine(
        region, np.float32([[1, 0, 0.4], [0, 1, 0.3]]), (side, side), borderMode=cv2.BORDER_REPLICATE
    )  # 소수점만큼 어긋난 다듬기
    out, info = paste(base, half, left, top, side)
    assert info["pasted"] and info["moved"] == [0, 0]
    centre = slice(side // 2 - 8, side // 2 + 8)
    assert (out[top:top + side, left:left + side][centre, centre] == half[centre, centre]).all()      # 다듬은 픽셀이 다시 보간되지 않고 그대로
    shifted = np.roll(
        region, 3, axis=1
    )  # 3px 어긋난 다듬기는 3px 되돌려 붙인다
    out, info = paste(base, shifted, left, top, side)
    assert info["pasted"] and info["moved"] == [-3, 0]
    assert (out[top:top + side, left:left + side][centre, centre] == region[centre, centre]).all()


def _pose_record(face_box, score=0.9):
    """얼굴 68점이 face_box 테두리에 놓인 관절 검사 기록(134점 형식)."""
    x0, y0, x1, y1 = face_box
    points, scores = [[0.0, 0.0] for _ in range(134)], [0.0] * 134
    for i in range(68):
        t = i / 67
        points[24 + i] = [x0 + (x1 - x0) * t, y0 if i % 2 else y1]
        scores[24 + i] = score

    points[24], points[91] = [x0, y0], [x1, y1]
    return dict(state="observed", points=[points], scores=[scores])


def test_face_points_box_reads_the_face_landmarks_of_a_pose_record():
    """인체 검사가 이미 재 둔 자세 추정 기록에서 얼굴 68점의 상자를 읽는다. 관찰 실패·점수 낮은 점은 믿지 않는다."""
    from genai_lab.core.face_detail import face_points_box
    assert face_points_box(_pose_record([300, 400, 600, 700])) == [300.0, 400.0, 600.0, 700.0]
    assert face_points_box(_pose_record([300, 400, 600, 700], score=0.1)) is None        # 점수 낮음
    assert face_points_box(dict(state="unassessed", error="관절 검사 환경 경로가 없습니다.")) is None
    assert face_points_box(None) is None


def test_face_square_uses_face_points_and_falls_back_to_the_head_box():
    """얼굴만 좁게(12/03): 얼굴 점 상자 긴 변의 1.7배 정사각형(중심은 0.15배 위), 점을 못 쓰면 머리 상자 긴 변의 0.9배(중심은 0.14배 아래). 짝수 변, 그림 안."""
    from genai_lab.core.face_detail import FACE_DROP, FACE_INNER, FACE_POINTS_LIFT, FACE_POINTS_SCALE, face_square
    box = [200, 100, 800, 700]
    left, top, side, source = face_square(box, 1024, 1360, [380, 380, 640, 620])
    assert source == "points" and side == int(FACE_POINTS_SCALE * 260) and side % 2 == 0
    assert left + side / 2 == 510 and top + side / 2 == 500 - FACE_POINTS_LIFT * 260
    left, top, side, source = face_square(box, 1024, 1360)
    assert source == "head_box" and side == int(FACE_INNER * 600) and side % 2 == 0
    assert left + side / 2 == 500 and top + side / 2 == 400 + FACE_DROP * 600
    for wrong in (
        [900, 900, 1000, 1000], [480, 380, 520, 420], [0, 0, 1024, 1360], [380, 380, 640]
    ):  # 머리 밖·너무 작음·너무 큼·모양 틀림
        assert face_square(box, 1024, 1360, wrong)[3] == "head_box"

    left, top, side, source = face_square([0, 700, 1024, 1360], 1024, 1360)        # 아래 끝에 붙은 큰 머리
    assert 0 <= left and left + side <= 1024 and top + side <= 1360


def test_review_block_keeps_hands_and_unenlarged_faces_untouched():
    """검토 필요 후보(12/03): 붙이는 타원에 손이 걸치거나 확대가 없으면 다듬지 않는다."""
    from genai_lab.core.face_detail import FACE_SIZE, review_block, touches
    crop = [300, 100, 400]                                   # 타원 가운데 (500, 300), 반지름 200
    assert review_block(crop, []) is None
    assert review_block(crop, [[100, 900, 200, 1000]]) is None           # 멀리 떨어진 손
    assert review_block(crop, [[450, 420, 560, 520]]) == "hands_in_region"   # 얼굴 아래에 올린 손
    assert not touches(crop, [300, 100, 340, 140])           # 정사각형 모서리 안이지만 타원 밖(가중치 0)
    assert touches(crop, [300, 280, 320, 320])               # 타원 왼쪽 끝에 걸침
    assert review_block([0, 0, FACE_SIZE], []) == "not_enlarged"
    assert review_block([0, 0, FACE_SIZE - 1], []) is None


def test_detail_region_matches_the_crop_detail_face_uses(monkeypatch):
    """미리 잰 자리 = detail_face가 자르는 자리(같은 검출·같은 규칙). 머리가 없거나 너무 작으면 None."""
    import genai_lab.core.face_detail as fd
    rgb = np.zeros((1360, 1024, 3), np.uint8)
    monkeypatch.setattr(fd, "head_box", lambda image, cache: ([400, 200, 600, 420], 0.9))
    region = fd.detail_region(rgb, "cache")
    assert region["crop"] == list(square([400, 200, 600, 420], 1024, 1360)) and region["box"] == [400, 200, 600, 420]
    assert region["mode"] == "head"
    monkeypatch.setattr(
        fd, "head_box", lambda image, cache: ([200, 100, 800, 700], 0.9)
    )  # 머리 둘레로는 확대가 없는 큰 머리 → 얼굴만 좁게
    region = fd.detail_region(rgb, "cache")
    assert region["mode"] == "face" and region["face_from"] == "head_box" and region["crop"][2] < 1024
    assert region["crop"] == list(fd.face_square([200, 100, 800, 700], 1024, 1360)[:3])
    region = fd.detail_region(rgb, "cache", [380, 380, 640, 620])                              # 얼굴 점이 있으면 그 자리
    assert region["face_from"] == "points" and region["crop"] == list(fd.face_square([200, 100, 800, 700], 1024, 1360, [380, 380, 640, 620])[:3])
    monkeypatch.setattr(fd, "head_box", lambda image, cache: None)
    assert fd.detail_region(rgb, "cache") is None
    monkeypatch.setattr(fd, "head_box", lambda image, cache: ([0, 0, 20, 20], 0.9))
    assert fd.detail_region(rgb, "cache") is None


def test_detail_face_narrows_to_the_face_when_the_head_would_not_be_enlarged(monkeypatch):
    """머리 둘레로는 확대가 없으면 얼굴만 좁게 잘라 다듬고(12/03 사용자 '네, 연결'), 그 자리마저 1024 이상이면 다시 그리지 않는다
    ('네, 건너뜀') — 작은 얼굴은 전과 같이 머리 둘레를 다시 그린다."""
    import genai_lab.core.face_detail as fd
    import genai_lab.core.flux_img2img as img2img
    rgb = np.random.default_rng(0).integers(0, 255, (1360, 1024, 3)).astype(np.uint8)      # 무늬가 있어야 붙일 때 자리 맞춤이 됨
    calls = []

    def redraw(pipe, crop, *a, **kw):
        calls.append(crop.size)
        return crop

    monkeypatch.setattr(img2img, "redraw", redraw)
    monkeypatch.setattr(fd, "head_box", lambda image, cache: ([0, 100, 1024, 1300], 0.9))      # 얼굴 자리마저 화면 폭을 채우는 머리
    out, info = fd.detail_face(None, rgb, None, "cache")
    assert out is rgb and not calls
    assert info["pasted"] is False and info["blocked"] == "not_enlarged" and info["crop"][2] == 1024 and info["reason"] == fd.NOT_ENLARGED
    assert info["mode"] == "face" and info["face_from"] == "head_box"
    monkeypatch.setattr(
        fd, "head_box", lambda image, cache: ([200, 100, 800, 700], 0.9)
    )  # 1.9배가 화면 폭을 넘는 큰 머리 → 얼굴만 좁게
    out, info = fd.detail_face(None, rgb, None, "cache")
    assert calls == [(1024, 1024)] and info["pasted"] and info["mode"] == "face" and "blocked" not in info
    assert info["crop"] == list(fd.face_square([200, 100, 800, 700], 1024, 1360)[:3]) and info["moved"] == [0, 0]
    left, top, side = info["crop"]
    assert (out[:top] == rgb[:top]).all() and (out[:, :left] == rgb[:, :left]).all()            # 얼굴 자리 밖은 그대로
    out, info = fd.detail_face(None, rgb, None, "cache", face_points=[380, 380, 640, 620])     # 얼굴 점이 있으면 더 좁게
    assert info["pasted"] and info["face_from"] == "points" and info["crop"][2] < side
    calls.pop()
    monkeypatch.setattr(fd, "head_box", lambda image, cache: ([400, 200, 600, 420], 0.9))      # 전신 구도의 작은 머리
    out, info = fd.detail_face(None, rgb, None, "cache")
    assert len(calls) == 2 and info["pasted"] and info["mode"] == "head" and info["crop"][2] < 1024 and "blocked" not in info
