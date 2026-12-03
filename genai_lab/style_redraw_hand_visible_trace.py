"""팔 쪽 진입 가설에서 배타적인 관찰 영역만 추적한다. 손가락 개수는 확정하지 않는다."""
from collections import Counter
from copy import deepcopy
import hashlib

import cv2
import numpy as np

from .style_redraw_finger_ownership import (
    MIN_MASK_IOU, _mask_iou, _point, _validate_inputs, image_digest,
)
from .style_redraw_hand_binding import _mask_evidence


def mask_stack_digest(stack):
    """반복 마스크의 배열 형식과 바이트를 함께 고정한다."""
    h = hashlib.sha256(str((stack.shape, stack.dtype.str)).encode("ascii"))
    h.update(np.ascontiguousarray(stack).tobytes())
    return h.hexdigest()


def _validate_entry_source(entry_source, stacks, digest):
    """다른 이미지나 다른 분할 결과에서 가져온 시작점을 거부한다."""
    if (entry_source.get("image_sha256") != digest
            or entry_source.get("coordinate_space") != "original_image_pixels"
            or not entry_source.get("record_file_sha256")):
        raise ValueError("진입 이미지와 기록의 출처가 맞아야 합니다")

    expected = {k: mask_stack_digest(s) for k, s in stacks.items()}
    if entry_source.get("mask_stack_sha256") != expected:
        raise ValueError("진입 마스크 근거가 맞지 않습니다")


def _seed_component(record, stacks, core, conflict):
    """원래 진입점의 반복 관측이 같은 배타적 연결 성분을 가리키는지 검사한다."""
    ident = record.get("stable_entry_owner")
    result = dict(pose_slot=record["pose_slot"], hand_hypothesis=ident, state="unassessed",
                reason=None, seeds=[], reachable_pixels=0, overlap_frontier_pixels=0,
                coordinate_adjusted=False, anatomical_connection_verified=False)
    if record.get("state") != "consistent_entry_hypothesis" or ident is None:
        return dict(result, reason="entry_not_consistent"), None
    if ident not in stacks:
        raise ValueError("알 수 없는 진입 손")
    if _mask_iou(stacks[ident]) < MIN_MASK_IOU:
        return dict(result, reason="mask_unstable"), None

    trials = record.get("trials", [])
    pass_count = len(stacks[ident])
    if not trials or any(type(t.get("mask_pass")) is not int or
                         not 0 <= t["mask_pass"] < pass_count for t in trials):
        raise ValueError("올바른 진입 실행 번호가 필요합니다")
    if any(t.get("state") != "unique_contact" or t.get("owner") != ident for t in trials):
        return dict(result, reason="entry_trials_disagree"), None

    allowed = core[ident] & ~conflict
    _, labels = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
    supported_passes = set()
    components = set()
    for trial in trials:
        x, y = _point(trial["point"], allowed.shape)
        reason = ("overlap" if conflict[y, x] else
                "outside_common_mask" if not core[ident][y, x] else "supported")
        result["seeds"].append(dict(xy=[x, y], mask_pass=trial["mask_pass"], reason=reason))
        if reason == "supported":
            supported_passes.add(trial["mask_pass"])
            components.add(int(labels[y, x]))

    if supported_passes != set(range(pass_count)):
        return dict(result, reason="common_seed_missing_in_some_passes"), None
    if len(components) != 1:
        return dict(result, reason="entry_seeds_in_different_components"), None

    component = labels == next(iter(components))

    # 대각선으로 다른 영역에 넘어가지 않도록 4방향 이웃만 사용한다.
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    frontier = cv2.dilate(component.astype(np.uint8), cross).astype(bool) & conflict
    result.update(state="visible_region_traced", reason="common_exclusive_component_only",
                  reachable_pixels=int(component.sum()), overlap_frontier_pixels=int(frontier.sum()),
                  seed_support_passes=sorted(supported_passes))
    return result, component


def _candidate_reachability(candidate, cores, possible, conflict, components):
    """끝 후보가 추적 영역에 포함되는지만 검사한다. 주름을 손가락으로 승격하지 않는다."""
    x, y = _point(candidate["tip_xy"], conflict.shape)
    base = dict(state="unassessed", region_owner_hypothesis=None, confirmed_finger=False,
              observed_finger_count=None, path_is_anatomical_finger_axis=False)
    if conflict[y, x]:
        return dict(base, reason="overlap_boundary_not_crossed")

    owners = [k for k, m in cores.items() if m[y, x]]
    if len(owners) != 1:
        reason = "mask_passes_disagree" if any(m[y, x] for m in possible.values()) else "outside_hand_masks"
        return dict(base, reason=reason)

    ident = owners[0]
    if ident not in components:
        return dict(base, reason="entry_component_unavailable")
    if not components[ident][y, x]:
        return dict(base, reason="disconnected_visible_component")

    return dict(base, state="reachable_boundary_candidate", reason="same_exclusive_observed_region",
                region_owner_hypothesis=ident)


def trace_visible_connections(rgb, observation, hands, mask_stacks, provenance, entry_records, entry_source):
    """원본 근거를 검증하고 진입점→배타적 영역→후보 도달성 순서로 결과를 반환한다."""
    digest = image_digest(rgb)
    _validate_inputs(observation, hands, mask_stacks, provenance, digest, np.asarray(rgb).shape[:2])
    _validate_entry_source(entry_source, mask_stacks, digest)
    if not hands:
        raise ValueError("진입 추적에는 손 가설이 필요합니다")

    slots = [r["pose_slot"] for r in entry_records]
    if len(slots) != len(set(slots)):
        raise ValueError("겹치지 않는 진입 자세 자리가 필요합니다")

    cores, possible, conflict = _mask_evidence(hands, mask_stacks)
    claims = Counter(r.get("stable_entry_owner") for r in entry_records
                   if r.get("stable_entry_owner") is not None)
    states = []
    components = {}
    for record in entry_records:
        ident = record.get("stable_entry_owner")
        if ident is not None and claims[ident] > 1:
            states.append(dict(pose_slot=record["pose_slot"], hand_hypothesis=ident,
                               state="unassessed", reason="multiple_entries_claim_same_hand",
                               seeds=[], reachable_pixels=0, overlap_frontier_pixels=0))
            continue

        state, component = _seed_component(record, mask_stacks, cores, conflict)
        states.append(state)
        if component is not None:
            components[ident] = component

    result = deepcopy(observation)
    result.update(source="visible_connection_hypotheses", entry_states=states,
        entry_provenance=deepcopy(entry_source), image_sha256=digest,
        observed_finger_count=None, count_evidence=None, confirmed_defects=[],
        automatic_repair_trigger=False, user_quality_approved=False,
        anatomical_connection_verified=False,
        reasons=["mask_connections_are_not_finger_identity", "occlusion_is_not_completed"])
    for region in result["regions"]:
        region["observed_finger_count"] = None
        for candidate in region["candidates"]:
            candidate["visible_connection"] = _candidate_reachability(candidate, cores, possible, conflict, components)
            candidate["hand_id"] = None
            candidate["finger_identity"] = None

    result["summary"] = dict(
        entry_states=dict(Counter(s["state"] for s in states)),
        candidate_states=dict(Counter(c["visible_connection"]["reason"]
            for r in result["regions"] for c in r["candidates"])),
        conflict_pixels=int(conflict.sum()), confirmed_finger_count=None)
    return result, components
