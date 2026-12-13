import pytest
from PIL import Image
from genai_lab.core.style_redraw_finger_focus import (
    candidate_pixel_sha256, prepare_index_tip_repair, inspect_finger_focus_masks,
)


def feedback(image):
    return dict(candidate_pixel_sha256=candidate_pixel_sha256(image),
                middle_finger="accepted", index_tip="needs_correction")


def test_verdict_bound_to_pixels_not_encoding_and_no_automatic_adoption():
    image = Image.new("RGB", (40, 40), "white")
    plan = prepare_index_tip_repair(image, feedback(image), "Fixed style and clothes.")
    assert plan["state"] == "requires_region_review"
    assert not plan["executable"] and not plan["preservation_verified"]
    assert not plan["user_quality_approved"]
    assert "already accepted middle finger unchanged" in plan["prompt"]
    assert "keep the occlusion" in plan["prompt"]
    changed = image.copy()
    changed.putpixel((0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        prepare_index_tip_repair(changed, feedback(image), "Fixed style")


@pytest.mark.parametrize("field,value", [("middle_finger", "unknown"), ("index_tip", "accepted")])
def test_incomplete_or_different_verdict_rejected(field, value):
    image = Image.new("RGB", (40, 40))
    verdict = feedback(image)
    verdict[field] = value
    with pytest.raises(ValueError):
        prepare_index_tip_repair(image, verdict, "Fixed style")


def masks():
    edit = Image.new("L", (40, 40))
    edit.paste(255, (4, 4, 10, 10))
    keep = Image.new("L", (40, 40))
    keep.paste(255, (20, 20, 30, 30))
    return edit, keep


def test_unreviewed_regions_never_ready():
    edit, keep = masks()
    assert "finger_regions_not_reviewed" in inspect_finger_focus_masks(edit.size, edit, keep)["reasons"]


@pytest.mark.parametrize("point", [(22, 22), (19, 20)])
def test_overlap_or_blend_margin_blocks_middle_finger_change(point):
    edit, keep = masks()
    edit.putpixel(point, 255)
    result = inspect_finger_focus_masks(edit.size, edit, keep, regions_reviewed=True)
    assert result["state"] == "blocked"
    assert result["protected_margin_overlap_pixels"] > 0


def test_separation_is_not_finger_quality_or_execution_approval():
    edit, keep = masks()
    result = inspect_finger_focus_masks(edit.size, edit, keep, regions_reviewed=True)
    assert result["state"] == "spatially_disjoint_other_guards_required"
    assert not result["executable"] and not result["finger_identity_assessed"]


@pytest.mark.parametrize("failure", ["missing", "size", "empty", "soft"])
def test_incomplete_masks_block(failure):
    edit, keep = masks()
    if failure == "missing":
        keep = None
    if failure == "size":
        keep = Image.new("L", (1, 1), 255)
    if failure == "empty":
        keep = Image.new("L", edit.size)
    if failure == "soft":
        keep.putpixel((22, 22), 120)

    assert inspect_finger_focus_masks(edit.size, edit, keep, regions_reviewed=True)["state"] == "blocked"
