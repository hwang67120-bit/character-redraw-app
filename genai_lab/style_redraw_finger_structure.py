"""CPU 손가락 연결 검사. 이미지 검출기가 아니라 가변 개수 관찰 그래프의 검증기다."""
import math
import re


def _result(state, reasons=(), hands=()):
    """손가락 구조 판정 결과의 기본 틀을 만든다.

    입력: state — 판정 상태, reasons — 이유들, hands — 손별 기록.
    반환: dict — 자동 보정을 부르지 않고(automatic_repair_trigger False) 품질 승인도 아닌 관찰 기록.
    """
    return dict(schema_version=1, state=state, reasons=list(reasons), hands=list(hands),
                finger_shape="unassessed", hidden_fingers="unassessed",
                automatic_repair_trigger=False, user_quality_approved=False,
                confirmed_defects=[], evidence_scope="observed_graph_only")


def assess_finger_structure(evidence, image_sha256=None, expected_hands=None):
    """같은 이미지의 손목→손바닥→손가락 관찰을 검사한다. 고정 21점은 개수 근거가 아니다."""
    if evidence is None:
        return _result("unassessed", ["finger_observer_unavailable"])

    if (
        not isinstance(evidence, dict)
        or type(evidence.get("schema_version")) is not int
        or evidence.get("schema_version") != 1
    ):
        return _result("unassessed", ["invalid_finger_evidence"])

    if (not isinstance(image_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", image_sha256)
            or evidence.get("image_sha256") != image_sha256):
        return _result("unassessed", ["finger_evidence_image_mismatch"])
    if (not isinstance(evidence.get("source"), str) or evidence.get("source") not in {"manual_annotation", "variable_topology_observation"}
            or evidence.get("topology_is_fixed") is not False):
        return _result("unassessed", ["fixed_or_unknown_topology_cannot_count_fingers"])

    try:
        hands, nodes, edges = _validate_graph(evidence)
    except (ValueError, TypeError, KeyError):
        return _result("unassessed", ["invalid_finger_evidence"])

    results = [_assess_hand(hand, nodes, edges) for hand in hands]
    reasons = sorted({reason for hand in results for reason in hand["reasons"]})
    if any(hand["state"] == "structure_error_suspected" for hand in results):
        state = "structure_error_suspected"
    elif (results and all(hand["state"] == "observed_structure_consistent" for hand in results)
          and type(expected_hands) is int and expected_hands == len(results)):
        state = "observed_structure_consistent"
    else:
        state = "unassessed"
        if type(expected_hands) is not int or expected_hands != len(results):
            reasons.append("hand_coverage_unconfirmed")

    return dict(_result(state, reasons, results), source=evidence["source"])


def _validate_graph(evidence):
    """자료 형식만 검증한다. 가려진 관절이나 손가락을 새로 만들지 않는다."""
    hands, rows, edges = evidence["hands"], evidence["nodes"], evidence["edges"]
    if not all(isinstance(x, list) for x in (hands, rows, edges)) or not hands:
        raise ValueError("그래프 목록이 필요합니다")

    hand_ids = [h["id"] for h in hands]
    if any(not isinstance(i, str) or not i for i in hand_ids) or len(set(hand_ids)) != len(hand_ids):
        raise ValueError("겹치지 않는 손이 필요합니다")

    for hand in hands:
        if hand["visibility"] not in {"full", "partial", "unknown"}:
            raise ValueError("보임 여부가 필요합니다")

    nodes = {}
    for node in rows:
        key, point, confidence = node["id"], node["xy"], node["confidence"]
        if not isinstance(key, str) or not key or key in nodes or node["hand_id"] not in hand_ids:
            raise ValueError("겹치지 않는 소유 마디가 필요합니다")
        if node["kind"] not in {"wrist", "palm", "joint", "tip"}:
            raise ValueError("알 수 없는 마디 종류")

        if (not isinstance(point, list) or len(point) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in point)
                or type(confidence) not in (int, float) or not math.isfinite(confidence)
                or not 0 <= confidence <= 1):
            raise ValueError("올바르지 않은 관찰값")

        nodes[key] = node

    pairs = []
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or any(x not in nodes for x in edge):
            raise ValueError("선의 끝 마디가 없습니다")

        pair = tuple(edge)
        if pair in pairs:
            raise ValueError("선이 중복됩니다")

        pairs.append(pair)

    return hands, nodes, pairs


def _assess_hand(hand, nodes, edges):
    """손 하나의 연결·분기·보이는 끝점을 따로 검사한다."""
    owned = {key: node for key, node in nodes.items() if node["hand_id"] == hand["id"]}
    result = dict(hand_id=hand["id"], state="unassessed", reasons=[],
                  visible_digit_branches=None, complete_visible_chains=None, total_finger_count=None)
    if not owned or any(n["confidence"] < .5 for n in owned.values()):
        result["reasons"] = ["finger_observation_uncertain"]
        return result

    issues = set()
    children, parents = {key: [] for key in owned}, {key: [] for key in owned}
    for a, b in edges:
        if (a in owned) != (b in owned):
            issues.add("cross_hand_connection")
        elif a in owned:
            children[a].append(b)
            parents[b].append(a)

    wrists = [key for key, node in owned.items() if node["kind"] == "wrist"]
    palms = [key for key, node in owned.items() if node["kind"] == "palm"]
    if len(wrists) != 1 or len(palms) != 1:
        issues.add("wrist_palm_connection_invalid")
    else:
        wrist, palm = wrists[0], palms[0]
        if parents[wrist] or children[wrist] != [palm] or parents[palm] != [wrist]:
            issues.add("wrist_palm_connection_invalid")

        roots = children[palm]
        result["visible_digit_branches"] = len(roots)
        if len(roots) > 5:
            issues.add("excess_finger_branches")
        elif len(roots) < 5 and hand["visibility"] == "full":
            issues.add("missing_finger_branches")

        reached = {wrist, palm}
        complete = 0
        for start in roots:
            chain, reason = _trace_digit(start, owned, children, parents)
            if reason:
                issues.add(reason)
            if reached.intersection(chain):
                issues.add("shared_finger_connection")

            reached.update(chain)
            if not reason and chain and owned[chain[-1]]["kind"] == "tip":
                complete += 1

        if set(owned) != reached:
            issues.add("disconnected_finger_nodes")

        result["complete_visible_chains"] = complete
        if not issues and complete == 5 and len(roots) == 5 and hand["visibility"] == "full":
            result.update(state="observed_structure_consistent", total_finger_count=5)
        else:
            result["reasons"].append("occluded_or_incomplete_fingers")

    if issues:
        result["state"] = "structure_error_suspected"
        result["reasons"] = sorted(issues)

    return result


def _trace_digit(start, nodes, children, parents):
    """손바닥에서 나온 한 갈래를 추적하며 순환·합쳐짐·재분기를 찾는다."""
    chain = []
    current = start
    while True:
        if current in chain:
            return chain, "cyclic_finger_connection"

        chain.append(current)
        if len(parents[current]) != 1:
            return chain, "shared_finger_connection"
        if nodes[current]["kind"] not in {"joint", "tip"}:
            return chain, "invalid_finger_connection"

        following = children[current]
        if nodes[current]["kind"] == "tip":
            return chain, "tip_has_outgoing_connection" if following else None
        if len(following) > 1:
            return chain, "branched_finger_connection"
        if not following:
            return chain, None  # 가림: 끝점 누락만으로 비정상 손가락이라고 단정하지 않는다.

        current = following[0]
