
import copy, json
import numpy as np
import pytest
from genai_lab.core.style_redraw_hand_visible_trace import trace_visible_connections, mask_stack_digest
from genai_lab.core.style_redraw_finger_ownership import image_digest

def fixture():
    rgb = np.zeros((30, 30, 3), np.uint8)
    digest = image_digest(rgb)
    a = np.zeros((30, 30), bool)
    a[2:28, 2:20] = True
    b = np.zeros_like(a)
    b[2:28, 24:28] = True
    stacks = {"a": np.stack([a] * 3), "b": np.stack([b] * 3)}
    hands = [dict(id=k, box=[0, 0, 30, 30]) for k in stacks]
    obs = dict(source="pixel_boundary_candidates", schema_version=1, image_sha256=digest,
        regions=[dict(candidates=[dict(tip_xy=[10, 5])])])
    prov = dict(image_sha256=digest, coordinate_space="original_image_pixels", checkpoint_sha256="fixture")
    records = [dict(pose_slot="p", state="consistent_entry_hypothesis", stable_entry_owner="a",
        trials=[dict(state="unique_contact", owner="a", point=[10, 25], mask_pass=i) for i in range(3)])]
    return [rgb, obs, hands, stacks, prov, records]

def run(args, source=None):
    source = source or dict(image_sha256=image_digest(args[0]), coordinate_space="original_image_pixels",
        record_file_sha256="fixture", mask_stack_sha256={k: mask_stack_digest(s) for k, s in args[3].items()})
    return trace_visible_connections(*args, source)

def reason(result):
    return result["regions"][0]["candidates"][0]["visible_connection"]["reason"]

def test_exclusive_reach_does_not_confirm_finger_or_mutate():
    a = fixture()
    before = copy.deepcopy(a)
    r, m = run(a)
    assert reason(r) == "same_exclusive_observed_region"
    assert r["observed_finger_count"] is None and not r["automatic_repair_trigger"]
    assert not r["anatomical_connection_verified"]
    assert a[1] == before[1] and a[5] == before[5]
    assert all(np.array_equal(a[3][k], before[3][k]) for k in m)
    json.dumps(r, allow_nan=False)

@pytest.mark.parametrize("barrier", ["overlap", "gap"])
def test_barrier_not_crossed(barrier):
    a = fixture()
    if barrier == "overlap":
        a[3]["b"][:, 14:16, 2:28] = True
    else:
        a[3]["a"][:, 14:16, :] = False

    r, m = run(a)
    assert reason(r) == "disconnected_visible_component"
    assert not m["a"][5, 10]
    assert np.all(m["a"] <= np.all(a[3]["a"], axis=0))
    assert not np.any(m["a"] & np.any(a[3]["b"], axis=0))

def test_overlap_tip_unknown():
    a = fixture()
    a[3]["b"][:, 5, 10] = True
    assert reason(run(a)[0]) == "overlap_boundary_not_crossed"

def test_seed_not_snapped():
    a = fixture()
    for t in a[5][0]["trials"]:
        t["point"] = [1, 25]

    r, m = run(a)
    assert not m and r["entry_states"][0]["reason"] == "common_seed_missing_in_some_passes"
    assert all(s["xy"] == [1, 25] for s in r["entry_states"][0]["seeds"])

def test_every_pass_needs_common_seed():
    a = fixture()
    a[5][0]["trials"][2]["point"] = [1, 25]
    assert not run(a)[1]

def test_split_entry_components_unknown():
    a = fixture()
    a[3]["a"][:, 14:16, :] = False
    a[5][0]["trials"][2]["point"] = [10, 5]
    assert run(a)[0]["entry_states"][0]["reason"] == "entry_seeds_in_different_components"

def test_two_slots_same_owner_unknown():
    a = fixture()
    b = copy.deepcopy(a[5][0])
    b["pose_slot"] = "q"
    a[5].append(b)
    r, m = run(a)
    assert not m and all(x["reason"] == "multiple_entries_claim_same_hand" for x in r["entry_states"])

@pytest.mark.parametrize("field", ["image", "mask", "record"])
def test_bad_source_rejected(field):
    a = fixture()
    s = dict(image_sha256=image_digest(a[0]), coordinate_space="original_image_pixels",
        record_file_sha256="fixture", mask_stack_sha256={k: mask_stack_digest(v) for k, v in a[3].items()})
    if field == "image":
        s["image_sha256"] = "bad"
    if field == "mask":
        s["mask_stack_sha256"]["a"] = "bad"
    if field == "record":
        s["record_file_sha256"] = ""

    with pytest.raises(ValueError):
        run(a, s)

def test_unstable_masks_unknown():
    a = fixture()
    a[3]["a"][2, :, 2:15] = False
    assert run(a)[0]["entry_states"][0]["reason"] == "mask_unstable"

def test_inconsistent_entry_unknown():
    a = fixture()
    a[5][0]["state"] = "ambiguous_or_unstable_entry"
    assert not run(a)[1]

def test_diagonal_is_not_connected():
    a = fixture()
    a[3]["a"][:] = False
    a[3]["a"][:, 20:27, 8:13] = True
    a[3]["a"][:, 15:20, 13:18] = True
    a[1]["regions"][0]["candidates"][0]["tip_xy"] = [15, 17]
    assert reason(run(a)[0]) == "disconnected_visible_component"

def test_no_five_candidate_cap():
    a = fixture()
    a[1]["regions"][0]["candidates"] = [dict(tip_xy=[x, 5]) for x in range(3, 19)]
    r, _ = run(a)
    assert len(r["regions"][0]["candidates"]) == 16
    assert all(not c["visible_connection"]["confirmed_finger"] for c in r["regions"][0]["candidates"])

def test_unknown_entry_owner_rejected():
    a = fixture()
    a[5][0]["stable_entry_owner"] = "unknown"
    with pytest.raises(ValueError):
        run(a)
