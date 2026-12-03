"""CPU 자세 모델의 고정 손 관절을 위치 참고 근거로만 변환한다."""
import math
import re


def summarize_hand_landmarks(pose, width, height, image_sha256):
    """관절 좌표는 보존하지만 고정 다섯 갈래를 실제 손가락 수로 세지 않는다."""
    result = dict(schema_version=1, source="dwpose_fixed_landmarks",
                  topology_is_fixed=True, image_sha256=image_sha256,
                  state="unassessed", hands=[], observed_finger_count=None,
                  hidden_finger_count=None, automatic_repair_trigger=False,
                  user_quality_approved=False, count_evidence=None)
    if (not isinstance(pose, dict) or pose.get("state") != "observed"):
        return dict(
            result, reasons=["pose_unavailable"], error=(pose or {}).get("error") if isinstance(pose, dict) else None
        )

    try:
        _validate_input(pose, width, height, image_sha256)
        result["hands"] = [
            _hand_slot(person, slot, points[start:start + 21], scores[start:start + 21], width, height)
            for person, (points, scores) in enumerate(zip(pose["points"], pose["scores"]))
            for slot, start in (("slot_0", 92), ("slot_1", 113))
        ]
    except (ValueError, TypeError, KeyError, IndexError):
        return dict(result, reasons=["invalid_pose_landmarks"])

    return dict(result, state="landmarks_observed_count_unassessed",
                person_count=len(pose["points"]),
                reasons=["fixed_topology_cannot_count_fingers",
                         "landmark_confidence_is_not_visibility",
                         "hand_ownership_not_independently_verified"])


def _validate_input(pose, width, height, image_sha256):
    """배열 형식과 유한 좌표를 확인한다. 잘못된 배열을 빈 정상 결과로 바꾸지 않는다."""
    if not isinstance(image_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", image_sha256):
        raise ValueError("이미지 SHA가 필요합니다")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (width, height)):
        raise ValueError("양수인 이미지 크기가 필요합니다")

    people, scores = pose["points"], pose["scores"]
    if not isinstance(people, list) or not isinstance(scores, list) or not people or len(people) != len(scores):
        raise ValueError("people과 scores가 필요합니다")

    for points, confidence in zip(people, scores):
        if len(points) != 134 or len(confidence) != 134:
            raise ValueError("설치된 easy_dwpose의 134점 배치여야 합니다")

        for xy, score in zip(points, confidence):
            if len(xy) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (*xy, score)):
                raise ValueError("유한한 자세 값이 필요합니다")


def _hand_slot(person, slot, points, scores, width, height):
    """가려진 점을 제거하거나 새 좌표로 대체하지 않고 모델 원출력을 기록한다."""
    landmarks = [
        dict(index=i, xy_pixels=list(xy), xy_normalized=[xy[0] / width, xy[1] / height],
             score=score, in_frame=0 <= xy[0] < width and 0 <= xy[1] < height,
             visibility="unknown")
        for i, (xy, score) in enumerate(zip(points, scores))
    ]
    return dict(person_index=person, model_hand_slot=slot, landmarks=landmarks,
                fixed_landmark_slots=21, fixed_digit_slots=5,
                observed_finger_count=None, visibility="unknown")
