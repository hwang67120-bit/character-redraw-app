"""원본 그림에서 출발하는 다시 그리기(몸 고정 시험, 2026-11-18~19, GPU 효과 확인 전).

왜: 지금 직접 생성은 잡음에서 새로 그린다. 원본 캐릭터는 참조 토큰(Image 1)과 문장으로만 전달돼, 중성적인 몸(어깨 폭·평평한 가슴·
가는 팔다리)을 붙잡는 그림 조건이 없다. 의상 그림 속 착용자 몸이나 옷 종류가 끌고 오는 체형이 그 빈자리를 채운다
(direct-outfits-five-20261117). 여기서는 원본 그림을 시작값에 섞어 몸 윤곽·자세·손·소품 배치를 그림으로 고정한다.

방식(2026-11-19 개정): 지금 직접 생성과 **같은 Flux2KleinPipeline 경로**를 그대로 쓰고 시작값과 단계만 바꾼다.
    시작값 = σ0·잡음 + (1−σ0)·원본 잠재값  (잡음은 직접 생성과 같은 seed·같은 방식으로 만든 것)
    단계   = 직접 생성 4단계 일정의 뒷부분만(σ0부터)
그래서 참조 그림 처리·문장 전달·LoRA·메모리 사용이 직접 생성과 같고, 바뀌는 것은 시작점 하나다.
strength 1.0이면 시작값이 잡음 그대로라 직접 생성 결과와 같아야 한다(시험의 첫 확인).

인페인트 파이프라인을 쓰지 않는 이유(2026-11-19 GPU 실패 두 번에서 확인):
    ① PIL 원본이 100만 화소를 넘으면 880x1168로 줄여 그 크기로 생성한다(시작 sigma 0.9672 불일치).
    ② 참조 그림 여러 장을 첫 장 크기로 잘라 맞춘다(세로로 긴 의상 사진의 위아래가 잘림) — 직접 생성과 조건이 달라진다.
    ③ 그 결과 직접 생성보다 메모리를 더 써서 6.5 GiB 상한에서 실패했다(Windows PyTorch는 expandable_segments 미지원).

1024x1360·4단계 일정(지수형 동적 이동 적용 뒤 sigma): 1.000, 0.922, 0.799, 0.569
    strength 1.0 → 4단계(원본 0%), 0.75 → 3단계(약 8%), 0.5 → 2단계(약 20%), 0.25 → 1단계(약 43%)

한계(시험으로 확인할 것): 원본 몸과 원본 옷은 같은 픽셀이라, 원본을 많이 남길수록 예전 옷 색·모양도 남는다.
원본 그림체가 남아 목표 그림체와 섞일 수 있다. 단계 수가 줄어 세부가 거칠어질 수 있다.
"""
import math

STEPS = 4
ALLOWED_STRENGTHS = (0.25, 0.5, 0.75, 1.0)   # 4단계에서 시작 시점이 실제로 달라지는 값만 허용(0.9는 1.0과 같은 시점)


def _empirical_mu(image_seq_len, num_steps):
    """diffusers pipeline_flux2_klein.compute_empirical_mu와 같은 식."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return a2 * image_seq_len + b2

    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    return a * num_steps + (m_200 - 200.0 * a)


def base_sigmas(steps=STEPS):
    """이동 전 일정: np.linspace(1.0, 1/steps, steps)와 같다."""
    return [1.0 - i * (1.0 - 1.0 / steps) / (steps - 1) for i in range(steps)] if steps > 1 else [1.0]


def _shift(sigmas, mu):
    return [math.exp(mu) / (math.exp(mu) + (1.0 / s - 1.0)) for s in sigmas]


def sigma_schedule(width, height, steps=STEPS):
    """직접 생성 4단계의 실제 sigma 목록(스케줄러 설정: use_dynamic_shifting, time_shift_type=exponential)."""
    if width % 16 or height % 16:
        raise ValueError("크기는 16의 배수여야 합니다.")

    return _shift(base_sigmas(steps), _empirical_mu((width // 16) * (height // 16), steps))


def start_index(strength, steps=STEPS):
    """diffusers get_timesteps와 같은 계산: 몇 번째 sigma에서 시작하는가."""
    return int(max(steps - min(steps * strength, steps), 0))


def start_sigma(width, height, strength, steps=STEPS):
    return sigma_schedule(width, height, steps)[start_index(strength, steps)]


def tail_plan(width, height, strength, steps=STEPS):
    """파이프라인에 넘길 이동 전 sigma 꼬리와, 이동 뒤 기대 sigma. 큰 그림(토큰 4300개 초과)은 mu가 단계 수와 무관해
    꼬리만 넘겨도 직접 생성 4단계의 뒷부분과 같은 sigma가 된다. 작은 그림은 mu가 단계 수에 따라 달라 허용하지 않는다."""
    if (width // 16) * (height // 16) <= 4300:
        raise ValueError("꼬리 일정은 토큰 4300개 초과 크기에서만 직접 생성과 같아집니다.")

    index = start_index(strength, steps)
    tail = base_sigmas(steps)[index:]
    expected = sigma_schedule(width, height, steps)[index:]
    if abs(_shift(tail, _empirical_mu((width // 16) * (height // 16), len(tail)))[0] - expected[0]) > 1e-9:
        raise ValueError("꼬리 일정의 이동 결과가 4단계 일정과 다릅니다.")

    return tail, expected


def mix_start(noise, source_latents, sigma):
    """FlowMatch scale_noise와 같은 식: σ·잡음 + (1−σ)·원본."""
    if noise.shape != source_latents.shape:
        raise ValueError("잡음과 원본 잠재값의 모양이 다릅니다.")
    if not 0.0 < sigma <= 1.0:
        raise ValueError("sigma는 0보다 크고 1 이하여야 합니다.")

    return sigma * noise + (1.0 - sigma) * source_latents


def condition_dtype(pipe, condition):
    """잡음 dtype: 긴 문장(prompt_embeds 전달)은 그 dtype, 짧은 문장(256토큰 이하, prompt 전달)은 파이프라인이 문장을
    인코딩할 text_encoder의 dtype — 파이프라인 prepare_latents가 쓰는 prompt_embeds.dtype과 같다.
    짧은 문장에서 prompt_embeds를 찾다 멈췄다(androgynous-batch 첫 실행, C 문장 254토큰)."""
    if "prompt_embeds" in condition:
        return condition["prompt_embeds"].dtype

    return pipe.text_encoder.dtype


def validate_request(source, references, strength, width, height):
    from PIL import Image
    if strength not in ALLOWED_STRENGTHS:
        raise ValueError(f"strength는 {ALLOWED_STRENGTHS} 중 하나여야 합니다(4단계에서 구분되는 시작 시점).")
    if not isinstance(source, Image.Image) or source.mode != "RGB" or source.size != (width, height):
        raise ValueError("원본은 생성 크기와 같은 RGB 그림이어야 합니다(자동 크기 조정 없음).")
    if not isinstance(references, list) or not references or references[0] is not source:
        raise ValueError("참조 목록의 첫 그림은 원본(Image 1)이어야 합니다.")
    if width % 16 or height % 16:
        raise ValueError("크기는 16의 배수여야 합니다.")


def draw_from_source(pipe, *, source, references, prompt, seed, strength, width=1024, height=1360, base_length=256):
    """승인된 GPU 시험에서만 호출. pipe는 직접 생성과 같은, LoRA까지 올린 Flux2KleinPipeline.
    참조·문장·크기는 직접 생성과 같은 방식으로 넘긴다. 반환: (그림, 기록)."""
    import hashlib
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    validate_request(source, references, strength, width, height)
    tail, expected = tail_plan(width, height, strength)
    try:
        condition, audit = build_flux_condition(pipe, prompt, base_length)
        dtype = condition_dtype(pipe, condition)
        device = pipe._execution_device

        # 직접 생성의 prepare_latents와 같은 모양·seed·호출로 잡음을 만든다(strength 1.0이면 직접 생성과 같은 결과여야 함).
        channels = pipe.transformer.config.in_channels
        shape = (1, channels, height // 16, width // 16)
        noise = randn_tensor(
            shape, generator=torch.Generator(device="cpu").manual_seed(seed), device=device, dtype=dtype
        )
        sigma0 = expected[0]
        if strength == 1.0:
            start = noise
        else:
            with torch.no_grad():
                pixels = pipe.image_processor.preprocess(source, height=height, width=width)
                if tuple(pixels.shape) != (1, 3, height, width):
                    raise ValueError("원본 전처리에서 크기가 바뀌었습니다.")

                pixels = pixels.to(device=device, dtype=pipe.vae.dtype)
                source_latents = pipe._encode_vae_image(pixels, torch.Generator(device="cpu").manual_seed(seed))

            if tuple(source_latents.shape) != shape:
                raise ValueError(f"원본 잠재값 모양 {tuple(source_latents.shape)} ≠ 잡음 {shape}")

            start = mix_start(noise.float(), source_latents.float(), sigma0).to(dtype)
            del pixels, source_latents
            torch.cuda.empty_cache()

        image = pipe(image=references, **condition, latents=start, sigmas=tail, num_inference_steps=len(tail),
                     width=width, height=height, guidance_scale=1.0,
                     generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
        actual = [round(float(s), 4) for s in pipe.scheduler.sigmas[:len(tail)]]
        if any(abs(a - e) > 1e-3 for a, e in zip(actual, expected)):
            raise ValueError(f"sigma 일정 불일치: 기대 {[round(e, 4) for e in expected]}, 실제 {actual}")
        if image.size != (width, height):
            raise ValueError(f"결과 크기 불일치: {image.size}, 기대 {(width, height)}")

        record = dict(method="source_anchored_direct_v2", strength=strength, steps_run=len(tail), sigmas=actual,
                      start_sigma=actual[0], source_coefficient=round(1 - actual[0], 4), seed=seed,
                      # 직접 생성 시험의 noise.json과 같은 형식(묶은 잠재값)으로 남겨 같은 잡음인지 대조한다.
                      noise_sha256=hashlib.sha256(pipe._pack_latents(noise).detach().contiguous().cpu()
                                                  .view(torch.uint8).numpy().tobytes()).hexdigest(),
                      prompt_delivery=audit, quality_verified=False)
        return image, record
    finally:
        pipe.maybe_free_model_hooks()
