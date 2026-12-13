"""가변 손가락 관찰 그래프 계약 시험. 실제 이미지 자동 검출 성능 시험이 아니다."""
import copy
import pytest
from genai_lab.core.style_redraw_finger_structure import assess_finger_structure
from genai_lab.core.style_redraw_anatomy import (
    assess_hands, attach_arm_evidence, attach_finger_observation, candidate_anatomy, gate_correction,
)

SHA = "a" * 64


def graph(count=5, visibility="full"):
    def node(key, kind):
        return dict(id=key, hand_id="right", kind=kind, xy=[.5, .5], confidence=.9)

    nodes = [node("w", "wrist"), node("p", "palm")]
    edges = [["w", "p"]]
    for i in range(count):
        nodes.extend([node(f"j{i}", "joint"), node(f"t{i}", "tip")])
        edges.extend([["p", f"j{i}"], [f"j{i}", f"t{i}"]])

    return dict(schema_version=1, source="variable_topology_observation", topology_is_fixed=False,
                image_sha256=SHA, hands=[dict(id="right", visibility=visibility)], nodes=nodes, edges=edges)


def check(g):
    return assess_finger_structure(g, SHA, 1)


def test_five_paths_are_only_structural_evidence():
    result = check(graph())
    assert result["state"] == "observed_structure_consistent"
    assert result["hands"][0]["total_finger_count"] == 5
    assert result["finger_shape"] == "unassessed"  # 좌표가 같아도 비율·형상 합격을 주장하지 않는다.
    assert not result["user_quality_approved"] and not result["automatic_repair_trigger"]


@pytest.mark.parametrize("visibility", ["full", "partial", "unknown"])
def test_six_reliable_branches_are_suspected_even_with_occlusion(visibility):
    result = check(graph(6, visibility))
    assert result["state"] == "structure_error_suspected"
    assert "excess_finger_branches" in result["reasons"]
    assert not result["confirmed_defects"]


@pytest.mark.parametrize("count", [0, 1, 3, 4])
@pytest.mark.parametrize("visibility", ["partial", "unknown"])
def test_hidden_fingers_are_not_invented_or_marked_missing(count, visibility):
    result = check(graph(count, visibility))
    assert result["state"] == "unassessed"
    assert "missing_finger_branches" not in result["reasons"]
    assert result["hands"][0]["total_finger_count"] is None


def test_full_visibility_missing_branch_is_suspected():
    assert "missing_finger_branches" in check(graph(4))["reasons"]


@pytest.mark.parametrize("mutation,reason", [
    (lambda g:g["edges"].append(["j0", "t1"]), "branched_finger_connection"),
    (lambda g:g["edges"].append(["t0", "j1"]), "shared_finger_connection"),
    (lambda g:g["edges"].remove(["j0", "t0"]), "disconnected_finger_nodes"),
    (lambda g:g["edges"].remove(["w", "p"]), "wrist_palm_connection_invalid"),
    (lambda g:g["edges"].append(["t0", "p"]), "tip_has_outgoing_connection"),
])
def test_broken_shared_and_branched_connections(mutation, reason):
    g = graph()
    mutation(g)
    result = check(g)
    assert result["state"] == "structure_error_suspected" and reason in result["reasons"]


def test_two_hands_cannot_share_digit_connection():
    g = graph()
    g["hands"].append(dict(id="left", visibility="partial"))
    g["nodes"].append(dict(id="lw", hand_id="left", kind="wrist", xy=[.2, .2], confidence=.9))
    g["edges"].append(["lw", "j0"])
    assert "cross_hand_connection" in check(g)["reasons"]


def test_fixed_21_point_model_cannot_prove_five_fingers():
    g = graph()
    g["topology_is_fixed"] = True
    assert check(g)["state"] == "unassessed"


@pytest.mark.parametrize("mutation", [
    lambda g:g.update(source=[]), lambda g:g.update(hands=None),
    lambda g:g.update(schema_version=True), lambda g:g["nodes"].append(g["nodes"][0]),
    lambda g:g["nodes"][0].update(xy=[float("nan"), .2]),
    lambda g:g["nodes"][0].update(confidence=float("inf")),
    lambda g:g["edges"].append(["p", "missing"]), lambda g:g["edges"].append(["w", "p"]),
])
def test_malformed_evidence_is_visible_failure_not_exception(mutation):
    g = graph()
    mutation(g)
    assert check(g)["state"] == "unassessed"


def test_low_confidence_extra_digit_is_unknown():
    g = graph(6)
    g["nodes"][-1]["confidence"] = .2
    assert check(g)["state"] == "unassessed"


def test_wrong_image_or_missing_coverage_cannot_pass():
    assert assess_finger_structure(graph(), "b" * 64, 1)["state"] == "unassessed"
    assert assess_finger_structure(graph(), SHA, 2)["state"] == "unassessed"


def record():
    arms = dict(person_count=1, arms=[{}, {}], state="evidence_consistent", issues=[],
                automatic_correction_eligible=True)
    return attach_arm_evidence(dict(assess_hands(1), image_pixel_sha256=SHA), arms)


def test_known_six_branches_block_correction_and_survive_reload():
    before = record()
    original = copy.deepcopy(before)
    result = attach_finger_observation(before, graph(6))
    assert before == original
    assert not result["automatic_correction_eligible"]
    assert not gate_correction(dict(use_correction=True, reason="colour"), result)["use_correction"]
    loaded = candidate_anatomy(dict(hands=1, anatomy=result))
    assert loaded["finger_structure"]["state"] == "structure_error_suspected"
    assert not loaded["automatic_correction_eligible"]
    assert loaded["review_evidence"]["findings"][-1]["code"] == "finger_structure_suspected"


def test_missing_observer_preserves_existing_colour_policy_but_never_claims_finger_pass():
    result = record()
    assert result["automatic_correction_eligible"]
    assert result["finger_structure"]["state"] == "unassessed"
    assert result["review_evidence"]["finger_shape"] == "unassessed"


def test_stale_pass_summary_is_rebuilt():
    result = attach_finger_observation(record(), graph(6))
    result["finger_structure"] = dict(state="passed")
    assert candidate_anatomy(dict(hands=1, anatomy=result))["finger_structure"]["state"] == "structure_error_suspected"


def test_recorded_44b_two_boxes_do_not_mean_five_fingers():
    import json
    from pathlib import Path
    path = Path("outputs/style-training-prep-20261025/hand-guide-seed-validation-gpu-20261108/runs/44-B-with-guide/repair/anatomy-proposed.json")
    if not path.is_file():
        pytest.skip("이 PC의 GPU 결과물은 시험과 함께 배포하지 않음")

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw = raw[0] if isinstance(raw, list) else raw
    result = candidate_anatomy(dict(hands=raw["hands"], anatomy=raw))
    assert result["hands"] == 2
    assert result["finger_structure"]["state"] == "unassessed"
    assert not result["finger_structure"]["confirmed_defects"]


def test_cycle_is_bounded_and_reported():
    g = graph()
    g["nodes"][3]["kind"] = "joint"
    g["edges"].append(["t0", "j0"])
    result = check(g)
    assert result["state"] == "structure_error_suspected"
    assert "shared_finger_connection" in result["reasons"]


def test_disconnected_extra_wrist_is_not_accepted():
    g = graph()
    g["nodes"].append(dict(id="w2", hand_id="right", kind="wrist", xy=[.2, .2], confidence=.9))
    assert "wrist_palm_connection_invalid" in check(g)["reasons"]


def test_raw_and_composite_get_different_pixel_binding(tmp_path, monkeypatch):
    import numpy as np
    from genai_lab.app.workers import style_redraw_worker as worker
    from genai_lab.core import style_redraw_arm_evidence as arm
    monkeypatch.setattr(worker, "observe_arm_poses", lambda *args: [{}, {}])
    monkeypatch.setattr(worker, "hand_detections", lambda *args: [[], []])
    monkeypatch.setattr(arm, "assess_arm_evidence",
                        lambda *args: dict(state="needs_review", issues=[], person_count=0, arms=[]))
    images = [np.zeros((20, 20, 3), dtype=np.uint8), np.ones((20, 20, 3), dtype=np.uint8)]
    results = worker.inspect_anatomy(tmp_path, images, {}, "finger-cpu")
    assert results[0]["image_pixel_sha256"] != results[1]["image_pixel_sha256"]
    assert all(r["finger_structure"]["state"] == "unassessed" for r in results)
    g = graph()
    g["image_sha256"] = results[0]["image_pixel_sha256"]
    result = attach_finger_observation(results[1], g)
    assert result["finger_structure"]["reasons"] == ["finger_evidence_image_mismatch"]
