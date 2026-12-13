"""설치 파이프라인의 실제 transformer 호출까지 CPU 대역으로 참조 전달을 검증한다."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from test_style_redraw_repair_canvas import pipeline, fixtures, invoke
from genai_lab.core.style_redraw_local_repair import (
    create_shared_inpaint, encode_repair_canvas, restore_outside_mask, draw_shared_inpaint,
)
from genai_lab.core.style_redraw_structure_reference import validate_structure_reference, append_structure_instruction


def guide_inputs(size):
    guide = Image.new("RGB", size, (128, 128, 128))
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rectangle((32, 32, 63, 63), fill=255)
    ImageDraw.Draw(guide).line([(34, 38), (46, 55), (59, 40)], fill="black", width=3)
    return guide, mask


def owner_for(base):
    return SimpleNamespace(config=base.config, components=base.components,
                           maybe_free_model_hooks=lambda:None, **base.components)


@pytest.mark.parametrize("reference_count", [1, 2])
def test_guide_reaches_transformer_without_changing_existing_reference_tokens(reference_count, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU를 초기화하면 안 됨"))
    image, mask = fixtures((112, 128))
    guide, region = guide_inputs(image.size)
    refs = [Image.new("RGB", (112, 112), c) for c in ["blue", "red"][:reference_count]]
    base = pipeline()
    observed = []
    for enabled in (False, True):
        options = dict(structure_reference=guide, structure_mask=region) if enabled else {}
        p = create_shared_inpaint(owner_for(base), reference_image=image, reference_mask=mask, **options)
        p.set_progress_bar_config(disable=True)
        states = []

        def receive(module, args, kwargs):
            states.append((kwargs["hidden_states"].detach().clone(), kwargs["img_ids"].detach().clone()))

        hook = p.transformer.register_forward_pre_hook(receive, with_kwargs=True)
        latent = encode_repair_canvas(p, image, mask, torch.Generator().manual_seed(44))
        result = invoke(p, latent, mask, .8, refs)
        hook.remove()
        assert states
        values, ids = states[0]
        reference = ids[0, :, 0] > 0
        observed.append((values[:, reference], ids[:, reference], p.repair_reference_audit))
        restored, count = restore_outside_mask(image, result, mask)
        assert count == 0
        np.testing.assert_array_equal(
            np.asarray(restored)[np.asarray(mask) == 0], np.asarray(image)[np.asarray(mask) == 0]
        )

    old, oldids, _ = observed[0]
    new, newids, audit = observed[1]
    torch.testing.assert_close(new[:, :old.shape[1]], old, rtol=0, atol=0)
    torch.testing.assert_close(newids[:, :old.shape[1]], oldids, rtol=0, atol=0)
    tail = newids[:, old.shape[1]:]
    assert tail.shape[1] == 4 and torch.isfinite(new).all()
    assert tail[0, :, 0].tolist() == [10 * (reference_count + 2)] * 4
    assert tail[0, :, 1:3].tolist() == [[2, 2], [2, 3], [3, 2], [3, 3]]
    assert audit["structure_reference"]["retained_tokens"] == 4
    assert audit["structure_reference"]["image_number"] == reference_count + 2


def test_guide_is_normalized_once_and_ignored_background_cannot_leak():
    from genai_lab.core.style_redraw_structure_reference import encode_structure_reference
    base = pipeline()
    image, mask = guide_inputs((112, 128))
    calls = []

    def encode(p, im, region, generator):
        calls.append(np.array(im))
        return torch.full((1, 128, 8, 7), 2.)

    first, keep, audit = encode_structure_reference(base, image, mask, None, encode)
    expected = (2. - .4) / (2. + 1e-5)**.5
    torch.testing.assert_close(first, torch.full_like(first, expected))
    changed = np.array(image)
    changed[np.asarray(mask) == 0] = 255
    second, keep2, audit2 = encode_structure_reference(base, Image.fromarray(changed), mask, None, encode)
    assert len(calls) == 2 and keep.sum() == 4
    np.testing.assert_array_equal(calls[0], calls[1])
    assert audit == audit2
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize("bad", ["no_image", "no_mask", "size", "mode", "empty", "full", "soft", "grid"])
def test_invalid_guide_blocks_before_model_encoding(bad):
    image, mask = guide_inputs((112, 128))
    size = image.size
    if bad == "no_image":
        image = None
    if bad == "no_mask":
        mask = None
    if bad == "size":
        image = image.resize((128, 128))
    if bad == "mode":
        image = image.convert("L")
    if bad == "empty":
        mask = Image.new("L", size)
    if bad == "full":
        mask = Image.new("L", size, 255)
    if bad == "soft":
        mask.putpixel((40, 40), 128)

    if bad == "grid":
        size = (113, 128)
        image = image.resize(size)
        mask = mask.resize(size, Image.Resampling.NEAREST)

    with pytest.raises(ValueError):
        validate_structure_reference(image, mask, size)


@pytest.mark.parametrize("count", [1, 2])
def test_draw_adapter_delivers_guide_and_instruction(count, monkeypatch):
    import genai_lab.core.flux_prompt_delivery as delivery
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU를 초기화하면 안 됨"))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda:0)
    text = []

    def condition(p, prompt):
        text.append(prompt)
        return {"prompt_embeds": torch.zeros(1, 3, 8)}, {}

    monkeypatch.setattr(delivery, "build_flux_condition", condition)
    image, mask = fixtures((112, 128))
    guide, region = guide_inputs(image.size)
    base = pipeline()
    owner = owner_for(base)
    result = draw_shared_inpaint(owner, image=image, mask_image=mask,
        image_reference=[Image.new("RGB", (112, 112), "blue") for _ in range(count)],
        prompt="Keep original identity.", seed=44, strength=.8, width=112, height=128,
        num_inference_steps=4, guidance_scale=1., padding_mask_crop=None,
        structure_reference=guide, structure_mask=region)
    assert text == [append_structure_instruction("Keep original identity.", count)]
    assert f"Image {count+2}" in text[0]
    assert result.info["repair_reference_audit"]["structure_reference"]["retained_tokens"] == 4
    assert result.size == image.size


def test_inputs_are_copied_and_missing_canvas_is_rejected():
    image, mask = guide_inputs((112, 128))
    copy, region = validate_structure_reference(image, mask, image.size)
    image.paste("red", (0, 0, 112, 128))
    mask.paste(0, (0, 0, 112, 128))
    assert copy.getpixel((0, 0)) == (128, 128, 128) and region.getbbox() is not None
    with pytest.raises(ValueError, match="참조 캔버스"):
        create_shared_inpaint(owner_for(pipeline()), structure_reference=copy, structure_mask=region)


@pytest.mark.parametrize("count", [1, 2])
def test_paired_hand_prompt_is_delivered_unchanged_through_draw(count, monkeypatch):
    import genai_lab.core.flux_prompt_delivery as delivery
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("GPU를 초기화하면 안 됨"))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    prompt = (f"Image {count+1} is the editing canvas; image {count+2} is a schematic, not anatomy truth. "
              "screen-left wrist; screen-right wrist; two distinct connected hands; "
              "keep hidden fingers hidden. Do not reproduce diagram colours or lines.")
    seen = []

    def condition(p, actual):
        seen.append(actual)
        return {"prompt_embeds": torch.zeros(1, 3, 8)}, {}

    monkeypatch.setattr(delivery, "build_flux_condition", condition)
    image, mask = fixtures((112, 128))
    guide, region = guide_inputs(image.size)
    result = draw_shared_inpaint(owner_for(pipeline()), image=image, mask_image=mask,
        image_reference=[Image.new("RGB", (112, 112), "blue") for _ in range(count)],
        prompt=prompt, seed=43, strength=.6, width=112, height=128, num_inference_steps=4,
        guidance_scale=1., padding_mask_crop=None, structure_reference=guide, structure_mask=region,
        structure_purpose="paired_hands")
    assert seen == [prompt] and "bent index finger" not in seen[0]
    assert result.info["repair_reference_audit"]["structure_reference"]["image_number"] == count + 2


@pytest.mark.parametrize("bad", ["number", "missing", "index", "count"])
def test_paired_hand_invalid_instruction_rejected(bad):
    from genai_lab.core.style_redraw_structure_reference import validate_paired_hand_instruction
    prompt = ("Image 2 is the editing canvas; image 3 is a schematic, not anatomy truth. "
            "screen-left wrist; screen-right wrist; two distinct connected hands; "
            "keep hidden fingers hidden. Do not reproduce diagram colours or lines.")
    count = 1
    if bad == "number":
        prompt = prompt.replace("Image 2", "Image 3")
    if bad == "missing":
        prompt = prompt.replace("screen-right wrist", "wrist")
    if bad == "index":
        prompt += " bent index finger"
    if bad == "count":
        count = 0

    with pytest.raises(ValueError):
        validate_paired_hand_instruction(prompt, count)
