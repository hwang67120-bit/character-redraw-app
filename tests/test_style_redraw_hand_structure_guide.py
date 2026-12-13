import copy
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from test_style_redraw_hand_structure_plan import inputs
from test_style_redraw_repair_canvas import pipeline
from test_style_redraw_structure_reference import owner_for
from genai_lab.core.style_redraw_hand_structure_plan import build_hand_structure_plan
from genai_lab.core.style_redraw_hand_structure_guide import (
    make_guide_packet, bind_hand_structure_guide, render_hand_structure_guide)
from genai_lab.core.style_redraw_local_repair import draw_shared_inpaint, restore_outside_mask


def packet_fixture(count=1):
    record, args = inputs()
    plan = build_hand_structure_plan(record, **args)
    mask = Image.new("L", (1024, 1360))
    ImageDraw.Draw(mask).rectangle((300, 780, 730, 1110), fill=255)
    candidate = Image.new("RGB", mask.size, "green")
    return plan, candidate, mask, make_guide_packet(plan, candidate, mask, "Keep identity and style.", count)


def test_guide_is_only_proposal_without_finger_or_size_geometry():
    plan, candidate, edit, packet = packet_fixture()
    before = copy.deepcopy(plan)
    image, mask, audit = render_hand_structure_guide(plan, edit)
    assert plan == before and audit["quality_verified"] is False
    assert not np.any((np.asarray(mask) > 0) & (np.asarray(edit) == 0))
    assert np.all(np.asarray(image)[np.asarray(mask) == 0] == 128)
    altered = copy.deepcopy(plan)
    for h in altered["hands"]:
        h["size"]["proposed_box_size_range_px"] = {"width": [1, 999]}

    image2, mask2, _ = render_hand_structure_guide(altered, edit)
    assert image.tobytes() == image2.tobytes() and mask.tobytes() == mask2.tobytes()


@pytest.mark.parametrize("bad", ["depth", "joints", "outside", "empty", "nan"])
def test_uncertain_or_conflicting_plan_blocks(bad):
    plan, candidate, edit, packet = packet_fixture()
    if bad == "depth":
        plan["occlusion"]["hand_to_hand_depth_order"] = "left_front"
    if bad == "joints":
        plan["hands"][0]["finger_joints"] = [[1, 2]]
    if bad == "outside":
        plan["hands"][0]["wrist_px"] = [10, 10]
    if bad == "empty":
        edit.paste(0, (0, 0, *edit.size))
    if bad == "nan":
        plan["hands"][0]["visible_detection_box_px"][0] = float("nan")

    with pytest.raises(ValueError):
        render_hand_structure_guide(plan, edit)


@pytest.mark.parametrize("count", [1, 2])
def test_bound_guide_reaches_actual_cpu_transformer_with_pure_noise(count, monkeypatch):
    import genai_lab.core.flux_prompt_delivery as delivery
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU 금지"))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda:0)
    plan, candidate, edit, packet = packet_fixture(count)
    seen = []

    def condition(pipe, prompt):
        seen.append(prompt)
        return {"prompt_embeds": torch.zeros(1, 3, 8)}, {}

    monkeypatch.setattr(delivery, "build_flux_condition", condition)
    owner = owner_for(pipeline())
    calls = []
    hook = owner.transformer.register_forward_pre_hook(
        lambda m, a, k:calls.append(k["img_ids"].clone()), with_kwargs=True
    )
    bound = bind_hand_structure_guide(lambda **kw:draw_shared_inpaint(owner, **kw), packet)
    result = bound(image=candidate, mask_image=edit,
        image_reference=[Image.new("RGB", (112, 112), "blue") for _ in range(count)],
        prompt=packet["prompt"], seed=43, strength=.8, width=1024, height=1360, num_inference_steps=4,
        guidance_scale=1., padding_mask_crop=None, initialization_policy="pure_noise_joint_region_v1")
    hook.remove()
    assert len(calls) == 4 and seen == [packet["prompt"]]
    assert (calls[0][0, :, 0] == 10 * (count + 2)).any()
    assert result.info["repair_initialization_audit"]["initial_equals_noise"]
    assert result.info["hand_structure_delivery"]["delivered"]
    assert restore_outside_mask(candidate, result, edit)[1] == 0


@pytest.mark.parametrize("bad", ["candidate", "mask", "prompt", "count", "duplicate"])
def test_binding_rejects_mismatched_target_before_draw(bad):
    plan, candidate, edit, packet = packet_fixture()
    bound = bind_hand_structure_guide(lambda **kw:pytest.fail("그리기가 돌면 안 됨"), packet)
    kw = dict(image=candidate, mask_image=edit, image_reference=[candidate], prompt=packet["prompt"])
    if bad == "candidate":
        kw["image"] = Image.new("RGB", candidate.size, "red")
    if bad == "mask":
        kw["mask_image"] = Image.new("L", candidate.size)
    if bad == "prompt":
        kw["prompt"] = "changed"
    if bad == "count":
        kw["image_reference"] = []
    if bad == "duplicate":
        kw["structure_mask"] = edit

    with pytest.raises(ValueError):
        bound(**kw)


def test_missing_delivery_proof_is_not_reported_as_success():
    plan, candidate, edit, packet = packet_fixture()
    bound = bind_hand_structure_guide(lambda **kw:candidate.copy(), packet)
    with pytest.raises(ValueError, match="전달 증거"):
        bound(image=candidate, mask_image=edit, image_reference=[candidate], prompt=packet["prompt"])
