"""설치된 인페인트의 실제 전처리·스케줄러·마스크·후처리를 CPU에서 검사한다.
VAE와 transformer 계산만 작은 대역으로 대체한다. 이미지 품질/GPU 메모리 검증은 아니다.
"""
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler
from genai_lab.core.style_redraw_local_repair import create_shared_inpaint, encode_repair_canvas, restore_outside_mask

class CpuModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.anchor.device

    @property
    def dtype(self):
        return self.anchor.dtype

class CpuVae(CpuModule):
    config = SimpleNamespace(block_out_channels=[1, 1, 1, 1], latent_channels=32, batch_norm_eps=1e-5)
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm2d(128)
        self.bn.running_mean.fill_(0.4)
        self.bn.running_var.fill_(2.0)
        self.encoded_sizes = []
    def encode(self, x):
        self.encoded_sizes.append(tuple(x.shape))
        z = torch.nn.functional.avg_pool2d(x.mean(1, keepdim=True), 8).repeat(1, 32, 1, 1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda:z))
    def decode(self, z, return_dict=False):
        return (torch.nn.functional.interpolate(z[:, :3], scale_factor=8, mode="nearest"),)

class CpuTransformer(CpuModule):
    config = SimpleNamespace(in_channels=128)
    def cache_context(self, *args):
        return nullcontext()
    def forward(self, hidden_states, **kwargs):
        return (torch.zeros_like(hidden_states),)

class Tokenizer:
    pass

def pipeline(image=None, mask=None):
    vae = CpuVae()
    components = dict(vae=vae, transformer=CpuTransformer(), text_encoder=CpuModule(),
                    tokenizer=Tokenizer(), scheduler=FlowMatchEulerDiscreteScheduler())
    p = create_shared_inpaint(
        SimpleNamespace(config=SimpleNamespace(is_distilled=True), components=components, **components),
        reference_image=image,
        reference_mask=mask
    )
    p.set_progress_bar_config(disable=True)
    return p

def fixtures(size):
    w, h = size
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.arange(w, dtype=np.uint16)[None, :] % 256
    rgb[:, :, 1] = np.arange(h, dtype=np.uint16)[:, None] % 256
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 4:h // 2, w // 4:w // 2] = 255
    return Image.fromarray(rgb), Image.fromarray(mask)

def invoke(p, image, mask, strength, refs):
    return p(image=image, mask_image=mask, image_reference=refs,
             width=mask.width, height=mask.height, prompt_embeds=torch.zeros(1, 3, 8),
             num_inference_steps=4, guidance_scale=1., strength=strength,
             generator=torch.Generator().manual_seed(44), padding_mask_crop=None).images[0]

@pytest.mark.parametrize("size", [(1024, 1360), (1360, 1024)])
@pytest.mark.parametrize("strength", [.6, .8])
def test_real_pipeline_keeps_canvas_mask_and_reference_order(size, strength, monkeypatch):
    # GPU 초기화 시도가 있으면 즉시 실패한다.
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU를 초기화하면 안 됨"))
    image, mask = fixtures(size)
    p = pipeline(image, mask)
    original = np.array(image)
    original_mask = np.array(mask)
    refs = [Image.new("RGB", (112, 112), "blue"), Image.new("RGB", (112, 112), "red")]
    received = {}
    preprocess = p.mask_processor.preprocess

    def observe_mask(*args, **kw):
        result = preprocess(*args, **kw)
        received["mask"] = result.clone()
        return result

    monkeypatch.setattr(p.mask_processor, "preprocess", observe_mask)
    prepare = p.prepare_image_latents

    def observe_refs(images, *args, **kw):
        result = prepare(images, *args, **kw)
        received["ids"] = result[1].clone()
        return result

    monkeypatch.setattr(p, "prepare_image_latents", observe_refs)
    latent = encode_repair_canvas(p, image, mask, torch.Generator().manual_seed(44))
    assert latent.device.type == "cpu" and not latent.requires_grad
    result = invoke(p, latent, mask, strength, refs)
    assert result.size == size and result.mode == "RGB"
    assert p.vae.encoded_sizes[0] == (1, 3, size[1], size[0])
    np.testing.assert_array_equal(received["mask"][0, 0].numpy(), original_mask / 255)
    ids = received["ids"][0, :, 0].tolist()
    assert ids[:98] == [10.] * 49 + [20.] * 49
    assert all(v == 30. for v in ids[98:])
    assert len(ids) == 98 + p.repair_reference_audit["retained_canvas_tokens"]
    assert p.repair_reference_audit["excluded_tokens"] > 0
    restored, changed = restore_outside_mask(image, result, mask)
    assert changed == 0
    np.testing.assert_array_equal(np.asarray(restored)[original_mask == 0], original[original_mask == 0])
    np.testing.assert_array_equal(np.asarray(image), original)
    np.testing.assert_array_equal(np.asarray(mask), original_mask)

def test_old_pil_entry_reproduces_shrink():
    from diffusers import Flux2KleinInpaintPipeline
    base = pipeline()
    p = Flux2KleinInpaintPipeline(**base.components, is_distilled=True)
    image, mask = fixtures((1024, 1360))
    result = invoke(p, image, mask, .6, [Image.new("RGB", (112, 112))])
    assert result.size == (880, 1168)

def test_latent_entry_matches_pil_at_small_size_without_double_normalization():
    image, mask = fixtures((112, 128))
    p = pipeline(image, mask)
    refs = [Image.new("RGB", (112, 112), "blue")]
    a = invoke(p, image, mask, .6, refs)
    q = pipeline(image, mask)
    latent = encode_repair_canvas(q, image, mask, torch.Generator().manual_seed(44))
    b = invoke(q, latent, mask, .6, refs)
    np.testing.assert_array_equal(a, b)

def test_invalid_grid_or_mask_rejected_before_vae():
    p = pipeline()
    with pytest.raises(ValueError):
        encode_repair_canvas(p, Image.new("RGB", (1025, 1360)), Image.new("L", (1025, 1360)), None)

    with pytest.raises(ValueError):
        encode_repair_canvas(p, Image.new("RGB", (1024, 1360)), Image.new("L", (880, 1168)), None)

    assert not p.vae.encoded_sizes

@pytest.mark.parametrize("strength", [.6, .8])
def test_complete_draw_adapter_preserves_full_canvas(strength, monkeypatch):
    from genai_lab.core.style_redraw_local_repair import draw_shared_inpaint
    import genai_lab.core.flux_prompt_delivery as delivery
    p = pipeline()
    cleaned = []
    owner = SimpleNamespace(config=p.config, components=p.components,
                          maybe_free_model_hooks=lambda:cleaned.append(True), **p.components)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU를 초기화하면 안 됨"))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda:0)
    monkeypatch.setattr(delivery, "build_flux_condition",
                        lambda pipe, prompt:({"prompt_embeds": torch.zeros(1, 362, 8)}, {}))
    image, mask = fixtures((1024, 1360))
    result = draw_shared_inpaint(owner, image=image, mask_image=mask,
        image_reference=[Image.new("RGB", (112, 112), "blue")], prompt="fixed prompt", seed=44,
        strength=strength, width=1024, height=1360, num_inference_steps=4,
        guidance_scale=1., padding_mask_crop=None)
    assert result.size == image.size and cleaned == [True]


@pytest.mark.parametrize("reference_count", [1, 2])
@pytest.mark.parametrize("thin_mask", [False, True])
def test_actual_model_reference_is_independent_of_rejected_pixels(reference_count, thin_mask, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda:pytest.fail("GPU를 초기화하면 안 됨"))
    image, mask = fixtures((112, 128))
    if thin_mask:
        mask = Image.new("L", image.size)
        mask.putpixel((37, 43), 1)

    support = np.asarray(mask) > 0
    original = np.asarray(image).copy()
    changed = original.copy()
    changed[support] = 255
    other = Image.fromarray(changed)
    refs = [Image.new("RGB", (112, 112), c) for c in ["blue", "red"][:reference_count]]
    observed = []
    for candidate in [image, other]:
        p = pipeline(candidate, mask)
        incoming = []

        def receive(module, args, kwargs):
            incoming.append((kwargs["hidden_states"].detach().clone(), kwargs["img_ids"].detach().clone()))

        hook = p.transformer.register_forward_pre_hook(receive, with_kwargs=True)
        latent = encode_repair_canvas(p, candidate, mask, torch.Generator().manual_seed(44))
        result = invoke(p, latent, mask, .8, refs)
        hook.remove()

        # 설치된 파이프라인의 트랜스포머에 실제로 닿은 참조 접미사를 잡는다.
        states, ids = incoming[0]
        reference = ids[0, :, 0] > 0
        observed.append((states[:, reference], ids[:, reference], p.repair_reference_audit))
        merged, count = restore_outside_mask(candidate, result, mask)
        assert count == 0
        np.testing.assert_array_equal(np.asarray(merged)[~support], original[~support])

    torch.testing.assert_close(observed[0][0], observed[1][0], rtol=0, atol=0)
    torch.testing.assert_close(observed[0][1], observed[1][1], rtol=0, atol=0)
    assert observed[0][2]["sanitized_rgb_sha256"] == observed[1][2]["sanitized_rgb_sha256"]
    ids = observed[0][1][0]
    assert (ids[:, 0] == 10).sum() == 49
    if reference_count == 2:
        assert (ids[:, 0] == 20).sum() == 49
    if thin_mask:
        assert observed[0][2]["excluded_tokens"] == 1

    np.testing.assert_array_equal(np.asarray(image), original)


def test_reference_context_required_and_invalid_mask_blocks():
    image, mask = fixtures((112, 128))
    p = pipeline()
    with pytest.raises(ValueError, match="참조 캔버스"):
        invoke(p, encode_repair_canvas(p, image, mask, None), mask, .8, [Image.new("RGB", (112, 112))])

    with pytest.raises(ValueError):
        pipeline(image, Image.new("L", (16, 16)))

    with pytest.raises(ValueError):
        pipeline(image, None)

    p = pipeline(image, Image.new("L", image.size, 255))
    with pytest.raises(ValueError, match="남지 않았"):
        invoke(p, encode_repair_canvas(p, image, mask, None), mask, .8, [Image.new("RGB", (112, 112))])
