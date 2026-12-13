"""경계 끊김·갈림·가림 미확정과 원본 불변을 검증한다."""
import copy
import json
import cv2
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_candidates import observe_finger_candidates
from genai_lab.core.style_redraw_finger_traces import observe_visible_connections, trace_visible_edge


def test_gap_is_not_bridged():
    edge = np.zeros((30, 40), bool)
    edge[15, 3:15] = True
    edge[15, 17:35] = True
    result = trace_visible_edge(edge, (3, 15), (1, 0))
    assert result["stop_reason"] == "visible_edge_end" and result["path"][-1] == [14, 15]
    assert all(edge[y, x] for x, y in result["path"])


def test_t_junction_stops_without_claiming_occlusion_or_choosing_hand():
    edge = np.zeros((40, 40), bool)
    edge[10, 5:35] = True
    edge[10:35, 20] = True
    result = trace_visible_edge(edge, (20, 30), (0, -1))
    assert result["stop_reason"] == "junction" and result["path"][-1] == [20, 10]
    j = result["junction"]
    assert j["shape"] == "T_shape_hypothesis" and j["front_hand_id"] is None and j["back_hand_id"] is None
    assert not j["occlusion_confirmed"]


def test_crossing_not_guessed_as_depth():
    edge = np.zeros((40, 40), bool)
    edge[20, 5:35] = True
    edge[5:35, 20] = True
    result = trace_visible_edge(edge, (20, 30), (0, -1))
    assert result["junction"]["shape"] == "crossing_or_complex_junction"
    assert result["path"][-1] == [20, 20]


def test_junction_at_seed_does_not_pick_branch():
    edge = np.zeros((40, 40), bool)
    edge[10, 5:35] = True
    edge[10:35, 20] = True
    result = trace_visible_edge(edge, (20, 10), (1, 0))
    assert len(result["path"]) == 1 and result["stop_reason"] == "junction"


def test_corner_is_not_false_branch():
    edge = np.zeros((30, 30), bool)
    edge[10, 5:15] = True
    edge[10:20, 14] = True
    result = trace_visible_edge(edge, (5, 10), (1, 0))
    assert result["path"][-1] == [14, 19] and result["stop_reason"] == "visible_edge_end"


def test_crop_boundary_is_not_finger_end():
    edge = np.zeros((20, 20), bool)
    edge[10, :15] = True
    assert trace_visible_edge(edge, (12, 10), (-1, 0))["stop_reason"] == "crop_boundary"


def test_closed_contour_does_not_duplicate_end_or_run_forever():
    edge = np.zeros((30, 30), np.uint8)
    cv2.rectangle(edge, (5, 5), (25, 25), 1, 1)
    result = trace_visible_edge(edge.astype(bool), (15, 5), (1, 0))
    assert result["stop_reason"] == "closed_boundary"
    assert len(result["path"]) == len(set(map(tuple, result["path"])))


def test_trace_budget_is_explicit():
    edge = np.zeros((20, 30), bool)
    edge[10, 3:25] = True
    result = trace_visible_edge(edge, (3, 10), (1, 0), max_steps=5)
    assert len(result["path"]) == 5 and result["stop_reason"] == "trace_budget"


@pytest.mark.parametrize("bad", ["dtype", "start", "off_edge", "direction", "nan", "budget"])
def test_invalid_trace_input_fails(bad):
    edge = np.zeros((20, 30), bool)
    edge[10, 3:25] = True
    start = (3, 10)
    direction = (1, 0)
    budget = 100
    if bad == "dtype":
        edge = edge.astype(np.uint8)
    if bad == "start":
        start = (-1, 10)
    if bad == "off_edge":
        start = (3, 11)
    if bad == "direction":
        direction = (0, 0)
    if bad == "nan":
        direction = (float("nan"), 1)
    if bad == "budget":
        budget = 1

    with pytest.raises(ValueError):
        trace_visible_edge(edge, start, direction, budget)


def picture():
    image = np.zeros((180, 220, 3), np.uint8)
    cv2.rectangle(image, (20, 60), (200, 160), (160, 160, 160), -1)
    for x in range(30, 200, 24):
        cv2.rectangle(image, (x, 20), (x + 12, 100), (160, 160, 160), -1)
        cv2.circle(image, (x + 6, 20), 6, (160, 160, 160), -1)

    return image


def test_all_candidates_preserved_without_counting_as_digits():
    image = picture()
    original = image.copy()
    observation = observe_finger_candidates(image, [dict(id="r", box=[0, 0, 220, 180])])
    old = copy.deepcopy(observation)
    result = observe_visible_connections(image, observation)
    assert len(result["regions"][0]["candidates"]) == len(observation["regions"][0]["candidates"]) > 5
    assert result["observed_finger_count"] is None and not result["automatic_repair_trigger"]
    assert np.array_equal(image, original) and observation == old
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for c in result["regions"][0]["candidates"]:
        assert c["owner_hand_id"] is None and c["root_xy"] is None and not c["confirmed_finger"]


@pytest.mark.parametrize("bad", ["sha", "source", "tip", "path", "box", "duplicate"])
def test_input_evidence_is_checked(bad):
    image = picture()
    obs = observe_finger_candidates(image, [dict(id="r", box=[0, 0, 220, 180])])
    c = obs["regions"][0]["candidates"][0]
    if bad == "sha":
        obs["image_sha256"] = "0" * 64
    if bad == "source":
        obs["source"] = "manual_annotation"
    if bad == "tip":
        c["tip_xy"] = [float("nan"), 0]
    if bad == "path":
        c["boundary_paths"][0][1] = [219, 179]
    if bad == "box":
        obs["regions"][0]["box"] = [0, 0, 221, 180]
    if bad == "duplicate":
        obs["regions"][0]["candidates"].append(copy.deepcopy(c))

    with pytest.raises(ValueError):
        observe_visible_connections(image, obs)


def test_short_returning_contour_is_unknown_not_execution_failure():
    from genai_lab.core.style_redraw_finger_traces import _initial_direction
    assert _initial_direction(np.array([[4, 4], [5, 4], [4, 4], [5, 4], [4, 4]], float)) is None
    assert np.array_equal(_initial_direction(np.array([[4, 4], [5, 4], [4, 4], [5, 4], [6, 4]], float)), [2, 0])
