from PIL import Image, ImageDraw
from genai_lab.core.style_redraw_repair_content import review_hand_repair_content
def fixtures():
    im = Image.new("RGB", (100, 100))
    mask = Image.new("L", im.size)
    ImageDraw.Draw(mask).rectangle((20, 20, 60, 60), fill=255)
    return im, mask
def test_new_face_inside_hand_is_rejected():
    im, mask = fixtures()
    rows = iter([[], [dict(box=[25, 25, 50, 50], confidence=.9)]])
    result = review_hand_repair_content(im, im, mask, lambda _:next(rows))
    assert result["state"] == "reject" and not result["automatic_adoption"]
def test_original_face_outside_mask_is_not_a_new_defect():
    im, mask = fixtures()
    face = [dict(box=[70, 0, 95, 15], confidence=.9)]
    result = review_hand_repair_content(im, im, mask, lambda _:face)
    assert result["state"] == "review_pending" and not result["automatic_adoption"]
def test_observer_failure_is_not_pass():
    im, mask = fixtures()

    def fail(_):
        raise RuntimeError("unavailable")

    result = review_hand_repair_content(im, im, mask, fail)
    assert result["reason"] == "face_observer_failed"
