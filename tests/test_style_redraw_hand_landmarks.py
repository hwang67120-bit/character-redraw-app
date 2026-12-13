"""고정 관절 출력이 실제 손가락 수 판정으로 오인되지 않는지 검사한다."""
import copy
import pytest
from genai_lab.core.style_redraw_hand_landmarks import summarize_hand_landmarks
from genai_lab.core.style_redraw_finger_structure import assess_finger_structure

SHA = "a" * 64


def pose():
    return dict(state="observed", points=[[[10., 20.] for _ in range(134)]],
                scores=[[.99] * 134])


def test_fixed_slots_never_prove_five_fingers():
    source = pose()
    before = copy.deepcopy(source)
    result = summarize_hand_landmarks(source, 100, 100, SHA)
    assert source == before
    assert len(result["hands"]) == 2
    assert result["hands"][0]["fixed_digit_slots"] == 5
    assert result["observed_finger_count"] is None
    assert result["count_evidence"] is None
    assert not result["automatic_repair_trigger"]
    assert assess_finger_structure(result, SHA, 2)["state"] == "unassessed"


def test_outside_high_confidence_is_not_hidden_or_missing_finger_proof():
    source = pose()
    source["points"][0][92] = [-12., 120.]
    result = summarize_hand_landmarks(source, 100, 100, SHA)
    point = result["hands"][0]["landmarks"][0]
    assert point["xy_pixels"] == [-12., 120.]
    assert point["visibility"] == "unknown" and not point["in_frame"]
    assert result["hidden_finger_count"] is None


@pytest.mark.parametrize("source", [None, {}, {"state": "unassessed", "error": "model unavailable"}])
def test_unavailable_observer_is_explicit(source):
    assert summarize_hand_landmarks(source, 100, 100, SHA)["reasons"] == ["pose_unavailable"]


@pytest.mark.parametrize("kind", ["short", "nan", "scores", "no_person"])
def test_malformed_output_is_not_success(kind):
    source = pose()
    if kind == "short":
        source["points"][0].pop()
    if kind == "nan":
        source["scores"][0][92] = float("nan")
    if kind == "scores":
        source["scores"] = []
    if kind == "no_person":
        source["points"] = []
        source["scores"] = []

    assert summarize_hand_landmarks(source, 100, 100, SHA)["reasons"] == ["invalid_pose_landmarks"]
