"""CPU 실제 참조 경로: 손 주변 전용 모드에서 외부 참조가 Transformer에 도달하지 않는다."""
import numpy as np
import pytest
import torch
from PIL import Image
from test_style_redraw_repair_canvas import pipeline, fixtures
from test_style_redraw_structure_reference import owner_for
from genai_lab.core.style_redraw_local_repair import (
    create_shared_inpaint, encode_repair_canvas, filter_canvas_reference_tokens,
)

def observe(color):
    image, mask = fixtures((112, 128))
    p = create_shared_inpaint(owner_for(pipeline()), reference_image=image, reference_mask=mask,
        initialization_policy="pure_noise_joint_region_v1", reference_policy="masked_canvas_only_v1")
    seen = []
    original = p.prepare_image_latents

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append(tuple(x.detach().clone() for x in result))
        return result

    p.prepare_image_latents = capture
    latent = encode_repair_canvas(p, image, mask, None)
    result = p(image=latent, mask_image=mask, image_reference=[Image.new("RGB", (112, 112), color)],
        width=112, height=128, prompt_embeds=torch.zeros(1, 3, 8), num_inference_steps=4,
        strength=.8, guidance_scale=1., generator=torch.Generator().manual_seed(43),
        padding_mask_crop=None).images[0]
    return p, seen, result

def test_external_reference_is_absent_from_delivered_tokens(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU 금지"))
    a, sa, ia = observe("red")
    b, sb, ib = observe("blue")
    assert len(sa) == len(sb) == 1
    assert all(torch.equal(x, y) for x, y in zip(sa[0], sb[0]))
    assert set(sa[0][1][0, :, 0].tolist()) == {10.}
    audit = a.repair_reference_audit
    assert audit["original_reference_count"] == 0 and audit["ignored_external_reference_count"] == 1
    assert audit["delivered_reference_tokens"] == audit["retained_canvas_tokens"]
    assert np.array_equal(np.asarray(ia), np.asarray(ib))

def test_zero_prefix_requires_explicit_canvas_only_policy():
    latents = torch.zeros(1, 4, 2)
    ids = torch.zeros(1, 4, 3)
    keep = torch.tensor([True, False, True, False])
    with pytest.raises(ValueError):
        filter_canvas_reference_tokens(latents, ids, keep)

    got = filter_canvas_reference_tokens(latents, ids, keep, allow_canvas_only=True)
    assert got[0].shape[1] == 2

def test_invalid_reference_policy_rejected():
    with pytest.raises(ValueError):
        create_shared_inpaint(owner_for(pipeline()), reference_policy="unknown")
