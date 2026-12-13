import pytest
from PIL import Image
from genai_lab.core.style_redraw_contour_guard import inspect_contour_presence, source_pixel_sha256


def setup():
    im = Image.new("RGB", (64, 64), (20, 20, 20))
    im.paste((160, 120, 100), (20, 10, 60, 60))
    profile = dict(size=[64, 64], source_pixel_sha256=source_pixel_sha256(im),
        basis="agent_local_contour_proposal_not_anatomy_ground_truth",
        foreground_reference=[[48, 20], [50, 24]], background_reference=[[6, 12], [7, 20]],
        required_foreground=[[23, 30], [24, 34]], required_background=[[15, 30], [15, 34]])
    return im, profile


def test_unchanged_or_bright_foreground_is_not_anatomy_approval():
    im, p = setup()
    candidate = im.copy()
    candidate.paste((170, 130, 110), (21, 28, 27, 37))
    result = inspect_contour_presence(im, candidate, p)
    assert result["state"] == "contour_samples_consistent_shape_unverified"
    assert not result["anatomy_assessed"] and not result["automatic_adoption"]


@pytest.mark.parametrize("failure", ["missing", "invaded"])
def test_absent_or_expanded_contour_is_blocked(failure):
    im, p = setup()
    candidate = im.copy()
    if failure == "missing":
        candidate.paste((20, 20, 20), (20, 25, 28, 40))
    else:
        candidate.paste((160, 120, 100), (12, 25, 20, 40))

    assert inspect_contour_presence(im, candidate, p)["state"] == "blocked_contour_mismatch"


@pytest.mark.parametrize("failure", ["wrong_source", "size", "mode", "border", "missing_profile", "colour_shift", "low_contrast"])
def test_uncertainty_or_invalid_evidence_never_passes(failure):
    im, p = setup()
    candidate = im.copy()
    if failure == "wrong_source":
        p["source_pixel_sha256"] = "bad"
    if failure == "size":
        candidate = candidate.resize((32, 32))
    if failure == "mode":
        candidate = candidate.convert("L")
    if failure == "border":
        p["required_foreground"] = [[0, 0]]
    if failure == "missing_profile":
        del p["required_foreground"]
    if failure == "colour_shift":
        candidate.paste((255, 255, 255), (40, 10, 60, 30))

    if failure == "low_contrast":
        im = Image.new("RGB", im.size, (80, 80, 80))
        candidate = im.copy()
        p["source_pixel_sha256"] = source_pixel_sha256(im)

    assert inspect_contour_presence(im, candidate, p)["state"] == "unassessed"
