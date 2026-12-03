"""손 전체의 관절 가설과 픽셀 관찰을 섞지 않고 연결 지도로 보존한다."""
from copy import deepcopy
import math
import re

DIGITS = ("thumb", "index", "middle", "ring", "little")
ROLES = ("CMC", "MCP", "IP", "tip")
OTHER_ROLES = ("MCP", "PIP", "DIP", "tip")


def _xy(value):
    """유한한 원본 좌표만 허용한다. 누락 좌표를 추정해서 채우지 않는다."""
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in value)):
        raise ValueError("유한한 원본 픽셀 좌표가 필요합니다")

    return list(value)


def _pose_graph(hand):
    """고정 관절 슬롯은 해부학적 위치 가설로만 변환한다."""
    nodes, seen = [], set()
    for point in hand.get("landmarks", []):
        index = point["index"]
        if type(index) is not int or not 0 <= index <= 20 or index in seen:
            raise ValueError("겹치지 않는 관절점 번호 0..20이 필요합니다")

        seen.add(index)
        digit = None if index == 0 else DIGITS[(index - 1) // 4]
        role = "wrist" if index == 0 else (
            ROLES if digit == "thumb" else OTHER_ROLES)[(index - 1) % 4]
        score = point["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError("유한한 신뢰도가 필요합니다")

        nodes.append(dict(index=index, xy_pixels=_xy(point["xy_pixels"]),
                          digit_hypothesis=digit, role_hypothesis=role,
                          model_score=score, in_frame=bool(point["in_frame"]),
                          evidence="fixed_pose_model_estimate", visibility="unknown",
                          observed_anatomical_point=False))

    edges = []
    for digit, start in zip(DIGITS, (1, 5, 9, 13, 17)):
        chain = [0, *range(start, start + 4)]
        for a, b in zip(chain, chain[1:]):
            if a in seen and b in seen:
                edges.append(dict(start=a, end=b, digit_hypothesis=digit,
                                  evidence="anatomical_template_only",
                                  visible_connection_verified=False))

    return dict(person_index=hand["person_index"], model_hand_slot=hand["model_hand_slot"],
                nodes=nodes, edges=edges, missing_indices=sorted(set(range(21)) - seen),
                anatomical_hand_ownership_verified=False)


def build_whole_hand_map(pose, boundaries, image_sha256, annotations=()):
    """같은 이미지의 관절 가설·경계 후보·사용자 판정을 분리해 반환한다."""
    if not isinstance(image_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", image_sha256):
        raise ValueError("이미지 SHA가 필요합니다")

    for evidence in (pose, boundaries):
        if evidence.get("image_sha256") != image_sha256:
            raise ValueError("원본 이미지 SHA가 맞지 않습니다")

    hands = [_pose_graph(hand) for hand in pose.get("hands", [])]
    keys = [(h["person_index"], h["model_hand_slot"]) for h in hands]
    if len(keys) != len(set(keys)):
        raise ValueError("사람과 손 자리가 중복됩니다")

    candidates, ids = [], set()
    for region in boundaries.get("regions", []):
        for candidate in region.get("candidates", []):
            key = (region["id"], candidate["id"])
            if key in ids:
                raise ValueError("경계 후보가 중복됩니다")

            ids.add(key)
            candidates.append(dict(region_id=region["id"], candidate_id=candidate["id"],
                                   xy_pixels=_xy(candidate["tip_xy"]),
                                   evidence="pixel_boundary_turn", digit=None, hand_id=None,
                                   anatomical_role="unknown", visible_connection_verified=False))

    labelled = []
    for annotation in annotations:
        if annotation.get("image_sha256") != image_sha256:
            raise ValueError("주석 이미지 SHA가 맞지 않습니다")
        if annotation.get("review_status") != "user_confirmed":
            raise ValueError("명시적으로 확인된 사용자 주석만 받습니다")

        row = deepcopy(annotation)
        row["target_xy"] = _xy(row["target_xy"])
        row.update(evidence="user_annotation", linked_model_node=None)
        labelled.append(row)

    return dict(schema_version=1, image_sha256=image_sha256,
                state="whole_hand_hypotheses_ready" if hands else "pose_unavailable",
                model_hands=hands, boundary_candidates=candidates, user_annotations=labelled,
                candidate_count_limit=None, observed_finger_count=None,
                hidden_landmarks_observed=False, automatic_repair_trigger=False,
                anatomy_validated=False, app_integration=False)
