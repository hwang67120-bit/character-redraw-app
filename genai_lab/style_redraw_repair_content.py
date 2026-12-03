"""손 보정 영역에 새 얼굴이 생기면 보류한다. 얼굴 미검출은 손 품질 합격이 아니다."""
import numpy as np

def find_faces_in_edit_region(boxes, mask):
    """고친 영역 안에 얼굴이 생겼는지 찾는다.

    입력: boxes — 얼굴 검출 결과들("box"와 "confidence"), mask — 고친 영역 마스크.
    반환: list — 상자의 20% 이상이 고친 영역에 든 얼굴마다 box, confidence, edited_fraction.
    """
    support = np.asarray(mask) > 0
    h, w = support.shape
    findings = []
    for row in boxes:
        x0, y0, x1, y1 = row["box"]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            continue

        overlap = float(support[y0:y1, x0:x1].mean())
        if overlap >= .2:
            findings.append(dict(box=[x0, y0, x1, y1], confidence=row.get("confidence"),
                                 edited_fraction=overlap))

    return findings

def review_hand_repair_content(before, after, edit_mask, detector):
    """검출 실패와 얼굴 검출, 미검출을 구분하고 어느 경우도 자동 품질 합격으로 반환하지 않는다."""
    if before.size != after.size or edit_mask.size != before.size:
        raise ValueError("후보와 수정 마스크 크기가 다릅니다.")

    try:
        old = find_faces_in_edit_region(detector(before), edit_mask)
        new = find_faces_in_edit_region(detector(after), edit_mask)
    except Exception as exc:
        return dict(state="review_required", reason="face_observer_failed",
                    error=type(exc).__name__ + ": " + str(exc), automatic_adoption=False)

    if old:
        state, reason = "review_required", "face_overlaps_input_hand_region"
    elif new:
        state, reason = "reject", "new_face_inside_hand_repair"
    else:
        state, reason = "review_pending", "no_face_detected_in_repair"

    return dict(state=state, reason=reason, before_faces=old, after_faces=new,
                automatic_adoption=False, finger_quality="unassessed",
                accessory_changes="unassessed")
