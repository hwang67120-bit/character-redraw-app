
"""위치별 검토 라벨과 판독 결과를 대조한다. 보류를 정답으로 세지 않는다."""
from collections import Counter
import math
import re

KINDS = {"fingertip", "knuckle", "finger_gap", "hand_surface", "non_hand", "uncertain"}
def _key(row):
    """평가 줄을 가리키는 열쇠.

    입력: row — 평가 줄(dict).
    반환: (case_id, candidate_id).
    """
    return row["case_id"], row["candidate_id"]

def _validate_reference(rows):
    """이미지·좌표·라벨 작성자를 고정하고 중복 대상을 거부한다."""
    keys = set()
    for row in rows:
        key = _key(row)
        if key in keys or any(not isinstance(x, str) or not x for x in key):
            raise ValueError("겹치지 않고 비어 있지 않은 대상 id가 필요합니다")

        keys.add(key)
        if not re.fullmatch("[0-9a-f]{64}", row.get("image_sha256", "")):
            raise ValueError("원본 이미지 확인값이 필요합니다")

        xy = row.get("target_xy")
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in xy)
        ):
            raise ValueError("유한한 원본 대상 좌표가 필요합니다")

        if row.get("kind") not in KINDS or row.get("review_status") not in ("assistant_draft", "human_confirmed"):
            raise ValueError("기준 종류와 검토 상태를 명시해야 합니다")
        if not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
            raise ValueError("기준 검토자가 필요합니다")

def evaluate_detail_predictions(references, predictions):
    """같은 위치의 결과를 맞음·오분류·보류·실행실패·누락으로 구분한다."""
    _validate_reference(references)
    refmap = {_key(r): r for r in references}
    predmap = {}
    for pred in predictions:
        key = _key(pred)
        if key in predmap or key not in refmap:
            raise ValueError("예측 대상이 중복되거나 알 수 없습니다")

        ref = refmap[key]
        if pred.get("image_sha256") != ref["image_sha256"] or pred.get("target_xy") != ref["target_xy"]:
            raise ValueError("예측의 이미지나 대상이 맞지 않습니다")
        if pred.get("status") not in ("observed", "failed"):
            raise ValueError("예측 실행 상태가 필요합니다")
        if pred.get("kind") not in KINDS | {None}:
            raise ValueError("알 수 없는 예측 종류")

        predmap[key] = pred

    rows = []
    for key, ref in refmap.items():
        pred = predmap.get(key)
        kind = pred.get("kind") if pred else None
        if ref["kind"] == "uncertain":
            state = "reference_uncertain"
        elif pred is None:
            state = "missing"
        elif pred["status"] == "failed":
            state = "execution_failed"
        elif kind in (None, "uncertain"):
            state = "abstained"
        elif kind == ref["kind"]:
            state = "matched_reference"
        else:
            state = "misclassified"

        rows.append(dict(case_id=key[0], candidate_id=key[1], reference_kind=ref["kind"],
                         predicted_kind=kind, state=state, review_status=ref["review_status"]))

    assessed = [r for r in rows if r["state"] != "reference_uncertain"]
    counts = Counter(r["state"] for r in rows)
    answered = counts["matched_reference"] + counts["misclassified"]
    metrics = dict(reference_count=len(rows), scorable_count=len(assessed), counts=dict(counts),
        answered_count=answered, coverage=answered / len(assessed) if assessed else None,
        answered_match_rate=counts["matched_reference"] / answered if answered else None,
        all_target_match_rate=counts["matched_reference"] / len(assessed) if assessed else None,
        false_tip_count=sum(r["predicted_kind"] == "fingertip" and r["reference_kind"] != "fingertip" for r in assessed if r["state"] == "misclassified"),
        reference_tip_not_matched=sum(r["reference_kind"] == "fingertip" and r["state"] != "matched_reference" for r in assessed))
    confirmed = bool(references) and all(r["review_status"] == "human_confirmed" for r in references)
    return dict(schema_version=1, source="target_bound_detail_audit", rows=rows,
        provisional_comparison=metrics, validated_metrics=metrics if confirmed else None,
        reference_fully_confirmed=confirmed, automatic_repair_trigger=False,
        observed_finger_count=None, quality_approved=False,
        limitation="review labels do not establish generalization or hand ownership")
