"""앱이 추가한 여백만 제외해 실패한 얼굴 검출을 복구한다. 몸 관절과 생성 캔버스는 바꾸지 않는다."""
from dataclasses import asdict
import hashlib

import numpy as np

from genai_lab.core.style_redraw_inputs import POINT_SCORE, StyleRedrawInputError, face_box


def canvas_layout(source_size, canvas_image):
    """outfit_edit.canvas의 정수 리사이즈·중앙 배치와 일치하는 내용 영역을 기록한다."""
    w, h = source_size
    tw, th = canvas_image.size
    if w / h < tw / th:
        nh, nw = th, w * th // h
    else:
        nw, nh = tw, h * tw // w

    left, top = (tw - nw) // 2, (th - nh) // 2
    return dict(version=1, source_size=list(source_size), canvas_size=list(canvas_image.size),
                content_box=[left, top, left + nw, top + nh],
                rgb_sha256=hashlib.sha256(canvas_image.convert("RGB").tobytes()).hexdigest())


def checked_content_box(image, layout):
    """기록과 픽셀을 대조한다. 원본의 여백은 추측해 자르지 않으며 다른 이미지의 기록도 거부한다."""
    if layout.get("version") != 1 or layout.get("canvas_size") != list(image.size):
        raise ValueError("얼굴 검출용 캔버스 기록의 버전 또는 크기가 다릅니다.")

    source_size = layout.get("source_size", [])
    if len(source_size) != 2 or any(type(v) is not int or v <= 0 for v in source_size):
        raise ValueError("얼굴 검출용 원본 크기 기록이 올바르지 않습니다.")

    expected = canvas_layout(source_size, image)
    if any(layout.get(k) != expected[k] for k in ("content_box", "rgb_sha256")):
        raise ValueError("얼굴 검출용 내용 영역 또는 이미지 해시가 다릅니다.")

    x1, y1, x2, y2 = expected["content_box"]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("얼굴 검출용 내용 영역이 비어 있습니다.")

    rgb = np.asarray(image.convert("RGB"))
    if any(np.any(a != 255) for a in (rgb[:y1], rgb[y2:], rgb[y1:y2, :x1], rgb[y1:y2, x2:])):
        raise ValueError("앱 여백으로 기록된 곳에 이미지 내용이 있습니다.")

    return x1, y1, x2, y2


def _observe(image, backend):
    """그림에서 사람 수·관절·얼굴 점을 재서 기록으로 바꾼다.

    입력: image — 그림, backend — 자세 추정 함수.
    반환: dict — person_count, joints, face_points, face_scores.
    """
    observation = backend(image)
    try:
        return dict(person_count=observation.person_count, joints=[asdict(j) for j in observation.joints],
                    face_points=[list(p) for p in observation.face_points], face_scores=list(observation.face_scores))
    finally:
        observation.close()


def _face_available(record, size):
    """기록의 얼굴 점들로 얼굴 상자를 만들 수 있는지 본다.

    입력: record — _observe 결과, size — (너비, 높이).
    반환: bool.
    """
    points = np.asarray(record["face_points"], dtype=float)
    scores = np.asarray(record["face_scores"], dtype=float)
    if not np.isfinite(points).all() or not np.isfinite(scores).all():
        return False

    try:
        box = face_box(points, scores, size)
        return box[2] > box[0] and box[3] > box[1]
    except StyleRedrawInputError:
        return False


def recover_face_from_content(image, backend, record, layout):
    """얼굴만 재검출하고 평행 이동한다. 복구 실패는 기존 실패를 유지하며 몸·인원수는 덮어쓰지 않는다."""
    if record["person_count"] != 1 or _face_available(record, image.size):
        return record
    if layout is None:
        return dict(record, face_recovery=dict(state="skipped", reason="no_layout_record"))

    box = checked_content_box(image, layout)
    if box == (0, 0, *image.size):
        return dict(record, face_recovery=dict(state="skipped", reason="no_added_padding"))

    with image.crop(box) as content:
        retry = _observe(content, backend)
        usable = retry["person_count"] == 1 and _face_available(retry, content.size)

        # 검출기가 내용 영역 밖 점을 반환했으면 잘라 맞추지 않고 복구를 거절한다.
        reliable = [p for p, s in zip(retry["face_points"], retry["face_scores"]) if s >= POINT_SCORE]
        usable = usable and all(0 <= x < content.width and 0 <= y < content.height for x, y in reliable)

    evidence = dict(state="recovered" if usable else "unresolved", content_box=list(box),
                    coordinate_transform=dict(scale=[1, 1], offset=list(box[:2])),
                    original_face_points=record["face_points"], original_face_scores=record["face_scores"],
                    content_person_count=retry["person_count"], content_face_points=retry["face_points"],
                    content_face_scores=retry["face_scores"], body_joints_preserved=True)
    result = dict(record, face_recovery=evidence)
    if usable:
        result.update(face_points=[[x + box[0], y + box[1]] for x, y in retry["face_points"]],
                      face_scores=retry["face_scores"])

    return result


def analyze_pose_with_face_recovery(image, backend, layout=None):
    """기존 캔버스 분석 후 필요한 경우에만 얼굴 재검출 1회를 수행한다."""
    record = _observe(image, backend)
    return recover_face_from_content(image, backend, record, layout)
