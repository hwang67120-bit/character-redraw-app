import copy, json
import numpy as np
import pytest
from genai_lab.core.style_redraw_finger_semantics import (make_semantic_view, parse_semantic_response,
    summarize_semantic_views, PROMPT_SHA256)
from genai_lab.core.style_redraw_finger_ownership import image_digest

def valid_fields():
    return dict(
        kind="fingertip",
        nail="visible",
        joint_fold="not_visible",
        palm_connection="occluded",
        reason="Nail at the rounded endpoint."
    )
def views():
    rgb = np.zeros((200, 240, 3), np.uint8)
    candidate = dict(id="r:6", tip_xy=[120.5, 100.25])
    records = []
    for radius in (32, 64):
        _, _, e = make_semantic_view(rgb, candidate, radius)
        records.append(dict(evidence=e, prompt_sha256=PROMPT_SHA256, model_manifest_sha256="fixture",
            status="observed", fields=valid_fields()))

    return rgb, records

def test_crop_coordinate_roundtrip_and_original_unchanged():
    rgb = np.arange(200 * 240 * 3, dtype=np.uint8).reshape(200, 240, 3)
    before = rgb.copy()
    clean, marked, e = make_semantic_view(rgb, dict(id="r", tip_xy=[3.5, 4.25]), 32)
    assert np.array_equal(rgb, before)
    assert [e["target_crop_xy"][i] + e["crop_box"][i] for i in range(2)] == e["target_xy"]
    assert e["screen_clipped"] and clean.size == marked.size
    assert e["clean_crop_pixel_sha256"] != e["marked_crop_pixel_sha256"]
    assert e["image_sha256"] == image_digest(rgb)

def test_matching_predictions_never_certify_finger_count_or_owner():
    rgb, rows = views()
    old = copy.deepcopy(rows)
    result = summarize_semantic_views("r:6", image_digest(rgb), rows)
    assert result["state"] == "consistent_semantic_hypothesis"
    assert result["kind_hypothesis"] == "fingertip"
    assert not result["confirmed_finger"] and not result["count_eligible"]
    assert result["owner_hand_id"] is None and result["root_xy"] is None
    assert result["observed_finger_count"] is None and not result["automatic_repair_trigger"]
    assert rows == old and json.loads(json.dumps(result)) == result

@pytest.mark.parametrize("key,value", [("kind", "knuckle"), ("nail", "uncertain"), ("joint_fold", "visible"), ("palm_connection", "visible")])
def test_context_conflicts_abstain(key, value):
    rgb, rows = views()
    rows[1]["fields"][key] = value
    result = summarize_semantic_views("r:6", image_digest(rgb), rows)
    assert result["state"] == "context_disagreement" and result["kind_hypothesis"] is None

def test_execution_failure_is_not_non_hand_or_success():
    rgb, rows = views()
    rows[0]["status"] = "failed"
    rows[0]["fields"] = None
    assert summarize_semantic_views("r:6", image_digest(rgb), rows)["reason"] == "semantic_execution_or_response_failed"

def test_contradictory_non_hand_not_accepted():
    rgb, rows = views()
    for row in rows:
        row["fields"]["kind"] = "non_hand"

    assert summarize_semantic_views("r:6", image_digest(rgb), rows)["reason"] == "contradictory_non_hand_evidence"

@pytest.mark.parametrize("change", ["count", "owner", "unknown_enum", "empty_reason", "duplicate", "truncated", "trailing"])
def test_invalid_raw_answer_preserves_failure(change):
    fields = valid_fields()
    truncated = False
    if change == "count":
        fields["finger_count"] = 5
    if change == "owner":
        fields["owner_hand_id"] = "right"
    if change == "unknown_enum":
        fields["kind"] = "normal_hand"
    if change == "empty_reason":
        fields["reason"] = ""

    raw = json.dumps(fields)
    if change == "duplicate":
        raw = raw[:-1] + ', "kind":"knuckle"}'
    if change == "truncated":
        truncated = True
    if change == "trailing":
        raw += " explanatory prose"

    with pytest.raises(ValueError):
        parse_semantic_response(raw, truncated)

@pytest.mark.parametrize("change", ["source", "point", "model", "prompt", "scale"])
def test_wrong_evidence_cannot_mix(change):
    rgb, rows = views()
    if change == "source":
        rows[0]["evidence"]["image_sha256"] = "bad"
    if change == "point":
        rows[0]["evidence"]["target_xy"] = [1, 2]
    if change == "model":
        rows[0]["model_manifest_sha256"] = "different"
    if change == "prompt":
        rows[0]["prompt_sha256"] = "bad"
    if change == "scale":
        rows[0]["evidence"]["radius"] = 64

    with pytest.raises(ValueError):
        summarize_semantic_views("r:6", image_digest(rgb), rows)

@pytest.mark.parametrize("point", [[float("nan"), 20], [-1, 20], [240, 20]])
def test_invalid_crop_does_not_clamp_candidate(point):
    with pytest.raises(ValueError):
        make_semantic_view(np.zeros((200, 240, 3), np.uint8), dict(id="r", tip_xy=point), 32)

def test_long_reason_warns_without_discarding_valid_visual_fields():
    from genai_lab.core.style_redraw_finger_semantics import semantic_response_warnings
    fields = valid_fields()
    fields["reason"] = "a" * 141
    result = parse_semantic_response(json.dumps(fields))
    assert result == fields
    assert semantic_response_warnings(result) == ["reason_exceeds_requested_length"]

def test_extremely_large_reason_rejected_as_response_contract_error():
    fields = valid_fields()
    fields["reason"] = "a" * 2049
    with pytest.raises(ValueError):
        parse_semantic_response(json.dumps(fields))

@pytest.mark.parametrize("kind,surface_state", [
    ("fingertip", "outside_predicted_hands"), ("knuckle", "outside_predicted_hands"),
    ("non_hand", "internal_surface_hypothesis")])
def test_cross_evidence_conflict_never_overrides_mask_or_model_as_truth(kind, surface_state):
    from genai_lab.core.style_redraw_finger_semantics import reconcile_semantic_surface
    rgb, records = views()
    for row in records:
        row["fields"].update(kind=kind, nail="uncertain", joint_fold="uncertain", palm_connection="uncertain")

    semantic = summarize_semantic_views("r:6", image_digest(rgb), records)
    source = dict(source="tip_surface_evidence", image_sha256=image_digest(rgb),
                regions=[dict(candidates=[dict(id="r:6", state=surface_state)])])
    old = copy.deepcopy(semantic)
    result = reconcile_semantic_surface(semantic, source)
    assert result["state"] == "cross_evidence_conflict" and result["kind_hypothesis"] is None
    assert result["model_kind_hypothesis"] == kind and result["owner_hand_id"] is None
    assert not result["automatic_repair_trigger"] and semantic == old

def test_matching_geometry_does_not_turn_hypothesis_into_confirmed_finger():
    from genai_lab.core.style_redraw_finger_semantics import reconcile_semantic_surface
    rgb, records = views()
    semantic = summarize_semantic_views("r:6", image_digest(rgb), records)
    source = dict(source="tip_surface_evidence", image_sha256=image_digest(rgb),
                regions=[dict(candidates=[dict(id="r:6", state="protrusion_anatomy_unknown")])])
    result = reconcile_semantic_surface(semantic, source)
    assert not result["confirmed_finger"] and not result["count_eligible"]
    source["image_sha256"] = "wrong"
    with pytest.raises(ValueError):
        reconcile_semantic_surface(semantic, source)
