import copy
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_ownership import image_digest
from genai_lab.core.style_redraw_hand_local_evidence import observe_local_hand_details

def data(xy=(20, 20), count=0):
    rgb = np.zeros((50, 50, 3), np.uint8)
    sha = image_digest(rgb)
    g = dict(image_sha256=sha, model_hands=[dict(person_index=0, model_hand_slot="s",
        nodes=[dict(index=4, xy_pixels=list(xy), digit_hypothesis="thumb", role_hypothesis="tip")])])
    b = dict(image_sha256=sha, regions=[dict(id="r", candidates=[
        dict(id=str(i), tip_xy=[20, 20]) for i in range(count)])])
    return rgb, g, b

def test_blank_is_not_fingertip_or_joint():
    r = observe_local_hand_details(*data())
    assert r["nodes"][0]["state"] == "local_edge_uncertain"
    assert r["nodes"][0]["nail"] == r["nodes"][0]["joint_fold"] == "unassessed"
    assert r["confirmed_fingertips"] == 0 and not r["automatic_repair_trigger"]

def test_more_than_five_candidates_preserved_without_assignment():
    r = observe_local_hand_details(*data(count=12))
    assert len(r["nodes"][0]["nearby_candidates"]) == 12
    assert not r["nodes"][0]["hand_assignment_verified"]

@pytest.mark.parametrize("xy", [(-1, 20), (50, 20)])
def test_outside_not_clamped(xy):
    r = observe_local_hand_details(*data(xy))
    assert r["nodes"][0]["state"] == "out_of_frame" and r["nodes"][0]["windows"] == []

def test_border_window_keeps_clipping_flag():
    r = observe_local_hand_details(*data((1, 1)))
    assert all(w["clipped"] for w in r["nodes"][0]["windows"])

def test_wrong_source_rejected():
    a = list(data())
    a[2]["image_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        observe_local_hand_details(*a)

def test_input_coordinates_unchanged():
    a = data()
    before = copy.deepcopy(a[1:])
    observe_local_hand_details(*a)
    assert a[1:] == before

def test_closed_shapes_not_semantic_nails():
    a = list(data())
    a[0][10:30, 10:30] = 255
    a[1]["image_sha256"] = a[2]["image_sha256"] = image_digest(a[0])
    r = observe_local_hand_details(*a)
    assert all(not w["closed_contour_is_nail"] for w in r["nodes"][0]["windows"])

def test_far_candidate_still_observed_independently():
    a = list(data(count=1))
    a[2]["regions"][0]["candidates"][0]["tip_xy"] = [49, 49]
    r = observe_local_hand_details(*a)
    assert r["nodes"][0]["nearby_candidates"] == []
    assert len(r["independent_candidate_observations"]) == 1
    c = r["independent_candidate_observations"][0]
    assert c["xy_pixels"] == [49, 49] and len(c["windows"]) == 2
    assert not c["hand_assignment_verified"]

@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_coordinate_rejected(bad):
    a = list(data())
    a[1]["model_hands"][0]["nodes"][0]["xy_pixels"] = [bad, 1]
    with pytest.raises(ValueError):
        observe_local_hand_details(*a)
