import copy
import numpy as np
import pytest
from PIL import Image, ImageDraw
from genai_lab.core.style_redraw_hand_space import inspect_hand_space
from genai_lab.core.style_redraw_local_repair import build_repair_mask


def fixture():
    mask = Image.new('L', (100, 100))
    ImageDraw.Draw(mask).rectangle((10, 10, 59, 59), fill=255)
    plan = {
        'canvas_size': [100, 100],
        'targets': [{'id': 'repair_hand', 'visibility': 'visible', 'action': 'reconstruct', 'box': [20, 20, 40, 40], 'margin_pixels': 5, 'basis': 'planned_pose_not_anatomy_ground_truth'}]
    }
    return mask, plan


def check(mask, plan, blend=None, protected=None):
    return inspect_hand_space(mask.size, mask, blend or mask, plan, protected_mask=protected)


def test_full_envelope_passes_without_changing_mask():
    mask, plan = fixture()
    before = np.asarray(mask).copy()
    r = check(mask, plan)
    assert r['state'] == 'ready' and not r['anatomy_assessed'] and not r['user_quality_approved']
    np.testing.assert_array_equal(before, mask)


def test_wrist_inside_but_fingers_outside_is_blocked():
    mask, plan = fixture()
    plan['targets'][0]['box'] = [5, 20, 35, 40]
    assert check(mask, plan)['targets'][0]['missing_support_pixels'] > 0
    assert check(mask, plan)['state'] == 'blocked'


def test_small_internal_hole_is_blocked_not_just_bounding_box():
    mask, plan = fixture()
    mask.putpixel((30, 30), 0)
    assert check(mask, plan)['targets'][0]['missing_support_pixels'] == 1


def test_blend_transition_inside_hand_is_blocked():
    mask, plan = fixture()
    blend = mask.copy()
    blend.putpixel((30, 30), 241)
    r = check(mask, plan, blend)
    assert r['state'] == 'blocked'
    assert r['targets'][0]['weak_blend_pixels'] == 1


def test_protected_hand_space_is_blocked_even_when_mask_covers_it():
    mask, plan = fixture()
    keep = Image.new('L', mask.size)
    keep.putpixel((16, 16), 255)
    assert check(mask, plan, protected=keep)['targets'][0]['protected_pixels'] == 1


@pytest.mark.parametrize('visibility', ['occluded', 'out_of_frame'])
def test_known_hidden_hand_is_not_invented(visibility):
    mask, plan = fixture()
    plan['targets'] = [dict(id='hidden', visibility=visibility, action='preserve', basis='explicit_existing_framing')]
    r = check(mask, plan)
    assert r['state'] == 'not_assessed' and not r['anatomy_assessed']
    hard, _, r = build_repair_mask(mask.size, {}, user_mask=mask, hand_space_plan=plan)
    assert hard is not None and r['hand_space']['state'] == 'not_assessed'
    assert build_repair_mask(mask.size, {}, user_mask=mask, hand_space_plan=plan, require_hand_space=True)[0] is None


def test_visible_and_hidden_targets_are_independent():
    mask, plan = fixture()
    plan['targets'].append(dict(id='hidden', visibility='occluded', action='preserve', basis='pose_plan'))
    r = check(mask, plan)
    assert r['state'] == 'ready'
    assert r['targets'][1]['state'] == 'not_assessed'


@pytest.mark.parametrize('bad', ['missing', 'empty', 'size', 'nan', 'bool', 'margin', 'negative', 'canvas', 'unknown', 'duplicate', 'basis', 'hidden_reconstruct'])
def test_invalid_or_missing_plan_cannot_pass(bad):
    mask, plan = fixture()
    t = plan['targets'][0]
    if bad == 'missing':
        plan = None
    elif bad == 'empty':
        plan['targets'] = []
    elif bad == 'size':
        plan['canvas_size'] = [200, 100]
    elif bad == 'nan':
        t['box'][0] = float('nan')
    elif bad == 'bool':
        t['box'][0] = True
    elif bad == 'margin':
        t['margin_pixels'] = 0
    elif bad == 'negative':
        t['box'][0] = -5
    elif bad == 'canvas':
        t['box'] = [1, 20, 20, 40]
    elif bad == 'unknown':
        t['visibility'] = 'unknown'
    elif bad == 'duplicate':
        plan['targets'].append(copy.deepcopy(t))
    elif bad == 'basis':
        t['basis'] = ''
    elif bad == 'hidden_reconstruct':
        t['visibility'] = 'occluded'

    assert check(mask, plan)['state'] == 'blocked'


def test_required_plan_missing_blocks_at_mask_preflight():
    mask, _ = fixture()
    hard, soft, r = build_repair_mask(mask.size, {}, user_mask=mask, require_hand_space=True)
    assert hard is soft is None and r['hand_space']['state'] == 'blocked'


def test_legacy_request_explicitly_records_unassessed_not_passed():
    mask, _ = fixture()
    hard, _, r = build_repair_mask(mask.size, {}, user_mask=mask)
    assert hard is not None and r['hand_space']['state'] == 'not_assessed'


from genai_lab.core.style_redraw_hand_space import inspect_generated_hand_space, build_hand_repair_instruction


def raw_record(boxes):
    return dict(image_size=[100, 100], detections=[dict(box=b, confidence=.9) for b in boxes])


def test_generated_box_inside_does_not_claim_finger_or_contour_quality():
    mask, plan = fixture()
    r = inspect_generated_hand_space(mask.size, mask, mask, plan, raw_record([[20, 20, 40, 40]]))
    assert r['state'] == 'space_ready_shape_review_required'
    assert r['finger_shape'] == r['contour_completeness'] == 'unassessed'
    assert not r['anatomy_assessed'] and not r['user_quality_approved']


@pytest.mark.parametrize('failure', ['missing', 'moved', 'duplicate', 'weak', 'protected', 'transition', 'size', 'nan', 'confidence', 'extra'])
def test_generated_hand_cannot_silently_pass_spatial_or_evidence_failure(failure):
    mask, plan = fixture()
    blend = mask.copy()
    keep = Image.new('L', mask.size)
    record = raw_record([[20, 20, 40, 40]])
    if failure == 'missing':
        record['detections'] = []
    elif failure == 'moved':
        record = raw_record([[0, 20, 30, 40]])
    elif failure == 'duplicate':
        record = raw_record([[20, 20, 40, 40], [25, 22, 43, 42]])
    elif failure == 'weak':
        record['detections'][0]['confidence'] = .2
    elif failure == 'protected':
        record = raw_record([[20, 20, 48, 40]])
        keep.putpixel((50, 30), 255)
    elif failure == 'transition':
        record = raw_record([[20, 20, 48, 40]])
        blend.putpixel((47, 30), 241)
    elif failure == 'size':
        record['image_size'] = [200, 100]
    elif failure == 'nan':
        record['detections'][0]['box'][0] = float('nan')
    elif failure == 'confidence':
        record['detections'][0]['confidence'] = float('nan')
    elif failure == 'extra':
        record = raw_record([[20, 20, 40, 40], [50, 50, 57, 57]])

    r = inspect_generated_hand_space(mask.size, mask, blend, plan, record, protected_mask=keep)
    assert r['state'] == 'blocked' and r['reasons']


def test_protected_untouched_hand_outside_edit_does_not_block_target():
    mask, plan = fixture()
    r = inspect_generated_hand_space(mask.size, mask, mask, plan, raw_record([[20, 20, 40, 40], [70, 70, 80, 80]]))
    assert r['state'] == 'space_ready_shape_review_required' and len(r['matches']) == 1


def test_closed_fist_instruction_preserves_occlusion_and_anatomy_constraints():
    _, plan = fixture()
    plan['targets'][0].update(pose='closed_fist', location_description='the waist beside the vest')
    text = build_hand_repair_instruction(plan)
    assert 'curled fingertip ends' in text and 'do not expose all five fingertips' in text
    assert 'stretch the forearm' in text and 'move the shoulder' in text
    plan['targets'][0]['visibility'] = 'out_of_frame'
    assert build_hand_repair_instruction(plan) == ''



def test_untouched_hand_at_canvas_edge_does_not_expand_framing():
    mask, plan = fixture()
    r = inspect_generated_hand_space(mask.size, mask, mask, plan, raw_record([[20, 20, 40, 40], [70, 70, 100, 100]]))
    assert r['state'] == 'space_ready_shape_review_required'
    assert len(r['matches']) == 1 and not r['mask_expanded']
