
import copy
import pytest
from genai_lab.core.style_redraw_finger_evaluation import evaluate_detail_predictions

def refs():
    return [dict(case_id="F", candidate_id=str(i), image_sha256="a" * 64, target_xy=[i, 2],
        kind=kind, review_status="assistant_draft", reviewer="draft")
        for i, kind in enumerate(("fingertip", "knuckle", "non_hand"))]
def preds():
    return [dict(case_id=r["case_id"], candidate_id=r["candidate_id"], image_sha256=r["image_sha256"],
        target_xy=r["target_xy"], kind=r["kind"], status="observed") for r in refs()]

def test_all_abstain_not_success():
    p = preds()
    for r in p:
        r["kind"] = None

    out = evaluate_detail_predictions(refs(), p)
    m = out["provisional_comparison"]
    assert m["coverage"] == 0 and m["answered_match_rate"] is None
    assert m["all_target_match_rate"] == 0 and m["reference_tip_not_matched"] == 1
    assert out["validated_metrics"] is None

def test_false_tips_and_missed_tip_separate():
    p = preds()
    p[0]["kind"] = "knuckle"
    p[1]["kind"] = "fingertip"
    p[2]["kind"] = "fingertip"
    m = evaluate_detail_predictions(refs(), p)["provisional_comparison"]
    assert m["false_tip_count"] == 2 and m["reference_tip_not_matched"] == 1

def test_missing_failure_abstain_separate():
    p = preds()
    p[0]["status"] = "failed"
    p[1]["kind"] = "uncertain"
    p.pop()
    counts = evaluate_detail_predictions(refs(), p)["provisional_comparison"]["counts"]
    assert counts == dict(execution_failed=1, abstained=1, missing=1)

def test_uncertain_reference_excluded():
    r = refs()
    r[0]["kind"] = "uncertain"
    m = evaluate_detail_predictions(r, preds())["provisional_comparison"]
    assert m["scorable_count"] == 2 and m["counts"]["reference_uncertain"] == 1

def test_draft_match_is_not_validated_accuracy():
    out = evaluate_detail_predictions(refs(), preds())
    assert out["provisional_comparison"]["answered_match_rate"] == 1
    assert out["validated_metrics"] is None and not out["quality_approved"]

def test_human_confirmed_metrics_still_not_auto_repair():
    r = refs()
    for x in r:
        x.update(review_status="human_confirmed", reviewer="test_fixture_only")

    out = evaluate_detail_predictions(r, preds())
    assert out["validated_metrics"] is not None and not out["automatic_repair_trigger"]

@pytest.mark.parametrize("bad", ["digest", "coordinate", "duplicate", "unknown", "status", "kind"])
def test_predictions_bound_to_exact_source(bad):
    p = preds()
    if bad == "digest":
        p[0]["image_sha256"] = "b" * 64
    if bad == "coordinate":
        p[0]["target_xy"] = [3, 4]
    if bad == "duplicate":
        p.append(copy.deepcopy(p[0]))
    if bad == "unknown":
        p[0]["candidate_id"] = "other"
    if bad == "status":
        p[0]["status"] = "success"
    if bad == "kind":
        p[0]["kind"] = "six_fingers"

    with pytest.raises(ValueError):
        evaluate_detail_predictions(refs(), p)

def test_no_mutation():
    r = refs()
    p = preds()
    old = copy.deepcopy((r, p))
    evaluate_detail_predictions(r, p)
    assert (r, p) == old

def test_duplicate_reference_rejected():
    r = refs()
    r.append(copy.deepcopy(r[0]))
    with pytest.raises(ValueError):
        evaluate_detail_predictions(r, preds())

def test_empty_reference_has_no_accuracy():
    m = evaluate_detail_predictions([], [])["provisional_comparison"]
    assert m["coverage"] is None and m["all_target_match_rate"] is None
