"""가변 경계 후보 계약. 후보 수는 손가락 수가 아니다."""
import copy
import cv2
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_candidates import observe_finger_candidates, _merge_repeated_turns
from genai_lab.core.style_redraw_finger_structure import assess_finger_structure

def region(w=240, h=180):
    return [dict(id="r", box=[0, 0, w, h], basis="test")]

def test_empty_and_missing_are_not_normal_hands():
    image = np.zeros((180, 240, 3), np.uint8)
    result = observe_finger_candidates(image, region())
    assert result["regions"][0]["candidate_count"] == 0
    assert result["observed_finger_count"] is None
    assert observe_finger_candidates(image, [])["state"] == "unassessed"
    assert not result["automatic_repair_trigger"]

def test_no_five_limit_and_duplicates_are_not_repeatability():
    rows = []
    for x in range(8):
        for p in (0, 1):
            rows.append(dict(tip_xy=[x * 20, 25], boundary_paths=[[[x * 20, 25], [x * 20, 30]]],
                             geometric_score=1, pass_id=p))

    assert len(_merge_repeated_turns(rows, 3, 3)) == 8
    for row in rows:
        row["pass_id"] = 0

    assert _merge_repeated_turns(rows, 3, 3) == []

def test_proposals_cannot_enter_finger_count_graph():
    image = np.zeros((180, 240, 3), np.uint8)
    cv2.circle(image, (120, 90), 30, (240, 220, 200), -1)
    result = observe_finger_candidates(image, region())
    assert assess_finger_structure(result, result["image_sha256"], 1)["state"] == "unassessed"

@pytest.mark.parametrize("box", [[-1, 0, 20, 20], [0, 0, 300, 20], [0, 0, 1, 1], [0., 0, 20, 20]])
def test_invalid_crop_is_explicit(box):
    with pytest.raises(ValueError):
        observe_finger_candidates(np.zeros((180, 240, 3), np.uint8), [dict(id="x", box=box)])

def test_geometry_paths_stay_on_observed_pixels_and_input_unchanged():
    image = np.zeros((180, 240, 3), np.uint8)
    for x in (40, 90, 140, 190):
        cv2.ellipse(image, (x, 80), (15, 45), 0, 0, 360, (230, 200, 180), -1)

    old = image.copy()
    result = observe_finger_candidates(image, region())
    assert np.array_equal(image, old)
    assert result["regions"][0]["candidate_count"] > 0
    for c in result["regions"][0]["candidates"]:
        assert c["hand_id"] is None and c["finger_identity"] is None
        assert len(c["supporting_passes"]) >= 2
        assert not c["repeatability_is_probability"]
        for path in c["boundary_paths"]:
            assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) <= 1.5

def test_translated_roi_coordinates():
    crop = np.zeros((180, 240, 3), np.uint8)
    cv2.ellipse(crop, (100, 80), (15, 45), 0, 0, 360, (240, 220, 210), -1)
    full = np.zeros((260, 330, 3), np.uint8)
    full[30:210, 40:280] = crop
    a = observe_finger_candidates(crop, region())["regions"][0]["candidates"]
    b = observe_finger_candidates(full, [dict(id="r", box=[40, 30, 280, 210])])["regions"][0]["candidates"]
    assert len(a) > 0 and len(a) == len(b)
    for first, second in zip(a, b):
        assert np.allclose(np.array(first["tip_xy"]) + [40, 30], second["tip_xy"])


def test_image_driven_output_can_exceed_five():
    image = np.zeros((200, 480, 3), np.uint8)
    for x in range(30, 480, 60):
        cv2.ellipse(image, (x, 90), (12, 55), 0, 0, 360, (240, 220, 190), -1)

    result = observe_finger_candidates(image, region(480, 200))
    assert result["regions"][0]["candidate_count"] > 5
    assert result["observed_finger_count"] is None
