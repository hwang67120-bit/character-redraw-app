"""가슴 부위만 처음부터 '남성 가슴'으로 그리기 — 부위별 예측 합성(2026-11-19, GPU 효과 확인 전, 시험 코드).

왜: 의상 그림에 가슴 있는 마네킹·착용자가 있으면, 원본이 중성 체형이어도 가슴이 B컵으로 그려진다. 문장만 바꾸면 그대로였고
(word-comparison-20261119), 원본에서 출발하면 옷이 안 바뀌었다(source-anchored-4df7ac53-20261119). 사용자 결론(11/19):
"처음부터 특정 부위만 남자로 그리는 것이 가장 확실하고 쉬운 방법".

방식(MultiDiffusion, Bar-Tal 외 2023, arXiv:2302.08113의 영역별 예측 합성): 매 단계 트랜스포머를 두 번 부른다.
    ① 기본: 지금과 같은 입력(원본 + 의상 그림 + 전체 문장) → 화면 전체 예측
    ② 가슴: 의상 그림·원본 참조 없이 '남성 가슴' 문장만 → 같은 잠재값의 예측
    가슴 영역(원본 관절로 정한 부드러운 타원) 안에서만 ②로 바꿔 섞는다. 영역 밖은 ①과 같다.
②에서 의상 그림을 빼는 이유: 가슴 볼륨은 의상 그림 속 마네킹 가슴을 타고 오는 것으로 보인다(문장 비교에서 확인).
원본 참조를 빼는 이유: 원본의 예전 옷이 가슴 영역에 다시 그려지는 것을 막는다(몸 고정 시험에서 확인한 위험).

안전(2026-11-19 사용자 지적 반영): 가슴을 '줄이는' 방향의 문장만 받는다(키우는 낱말 거부). 앱에 연결하지 않은 시험 코드다.
한계: 영역은 원본 관절 기준이라 결과 자세가 원본과 많이 다르면 어긋난다. 영역 경계에 이음매가 생길 수 있다. 트랜스포머 호출이
두 배라 생성 시간이 늘어난다(②는 참조 토큰이 없어 기본보다 가볍다).
"""
import re

import numpy as np

# easy_dwpose Wholebody 출력은 OpenPose 순서(목 삽입): 2 오른어깨·5 왼어깨·8 오른골반·11 왼골반 (COCO 순서 아님, 11/19 확인)
SHOULDERS, HIPS = (2, 5), (8, 11)
MIN_SCORE = 0.4
TOP, BOTTOM = 0.08, 0.55                  # 어깨→골반 거리에서 가슴 영역의 위·아래 비율
HALF_WIDTH = 0.62                         # 어깨 폭 대비 영역 반폭(옆 윤곽까지 포함)
SOFT = 0.35                               # 경계 부드러움(초타원 거리 1~1+SOFT 사이에서 1→0)
PATCH = 16                                # 토큰 하나 = 16x16 화소
ENLARGING = re.compile(r"\b(large|huge|big|busty|voluptuous|cleavage|curvy|bust|breasts?)\b", re.I)


def chest_weights(points, scores, width, height, top=None, bottom=None, half_width=None):
    """원본 관절에서 토큰 격자(height/16 x width/16)의 가슴 가중치(0~1)를 만든다. 반환: (가중치, 기록).
    top·bottom·half_width를 주면 모듈 상수 대신 쓴다(가슴 합성은 배를 덜 덮도록 더 짧게 쓴다)."""
    top = TOP if top is None else top
    bottom = BOTTOM if bottom is None else bottom
    half_width = HALF_WIDTH if half_width is None else half_width
    if not 0.0 <= top < bottom <= 1.0 or not 0.0 < half_width <= 1.5:
        raise ValueError("가슴 영역 비율이 올바르지 않습니다.")

    points, scores = np.asarray(points, float), np.asarray(scores, float)
    if width % PATCH or height % PATCH:
        raise ValueError("크기는 16의 배수여야 합니다.")

    need = SHOULDERS + HIPS
    if points.shape[0] < 12 or any(scores[i] < MIN_SCORE for i in need):
        raise ValueError("어깨·골반 관절 신뢰도가 낮아 가슴 영역을 정할 수 없습니다.")

    shoulder_y = points[list(SHOULDERS), 1].mean()
    hip_y = points[list(HIPS), 1].mean()
    shoulder_w = abs(points[SHOULDERS[0], 0] - points[SHOULDERS[1], 0])
    torso = hip_y - shoulder_y
    shoulder_dy = abs(points[SHOULDERS[0], 1] - points[SHOULDERS[1], 1])
    hip_dy = abs(points[HIPS[0], 1] - points[HIPS[1], 1])
    if shoulder_w < 20 or torso < 0.3 * shoulder_w or shoulder_dy > 0.5 * shoulder_w or hip_dy > 0.5 * shoulder_w:
        raise ValueError("서 있는 정면 상체가 아니어서 가슴 영역을 정하지 않습니다.")

    cx = points[list(SHOULDERS), 0].mean()
    top, bottom = shoulder_y + top * torso, shoulder_y + bottom * torso
    cy, half_h, half_w = (top + bottom) / 2, (bottom - top) / 2, half_width * shoulder_w
    rows, cols = height // PATCH, width // PATCH
    y = (np.arange(rows) + 0.5)[:, None] * PATCH
    x = (np.arange(cols) + 0.5)[None, :] * PATCH
    r = np.abs((x - cx) / half_w) ** 4 + np.abs((y - cy) / half_h) ** 4
    weights = np.clip((1 + SOFT - r) / SOFT, 0, 1)
    record = dict(centre=[round(float(cx), 1), round(float(cy), 1)], half_size=[round(float(half_w), 1), round(float(half_h), 1)],
                  tokens_full=int((weights >= 1).sum()), tokens_any=int((weights > 0).sum()), grid=[rows, cols])
    return weights.astype(np.float32), record


CONTEXT_MARGIN = 2                        # region 모드에서 가슴 예측이 함께 보는 영역 바깥 여유 칸(토큰, 32px)
STEPS = 4                                 # FLUX.2-klein 증류 4단계(guidance 1 → 단계마다 트랜스포머 한 번)


def validate_step_strengths(strengths):
    """단계별 세기(길이 4, 각 0~1, 하나 이상 0보다 큼)를 확인해 float 튜플로 돌려준다."""
    values = tuple(float(s) for s in strengths)
    if len(values) != STEPS or any(not 0.0 <= s <= 1.0 for s in values) or not any(s > 0 for s in values):
        raise ValueError("단계별 세기는 0~1 값 4개이고 하나 이상 0보다 커야 합니다.")

    return values


def dilate_grid(mask, radius):
    """토큰 격자 불리언 영역을 정사각 이웃으로 넓힌다."""
    mask = np.asarray(mask, bool)
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)] |= \
                mask[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]

    return out


def validate_chest_prompt(text):
    """줄이는 방향만 허용한다. 볼륨을 키우는 낱말이 있으면 거부(오용 방지)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("가슴 영역 문장이 비었습니다.")

    found = ENLARGING.findall(text)
    if found:
        raise ValueError("가슴 영역 문장에 볼륨을 키우는 낱말이 있습니다: " + ", ".join(sorted(set(found))))

    return text


def blend_target(main, chest, weights_tokens):
    """기본 예측의 앞 n개(생성 대상) 토큰만 가슴 예측 쪽으로 섞는다. 나머지(참조 토큰)는 그대로."""
    n = chest.shape[1]
    w = weights_tokens.to(device=main.device, dtype=main.dtype).view(1, n, 1)
    out = main.clone()
    out[:, :n] = main[:, :n] + w * (chest[:, :n] - main[:, :n])
    return out


class RegionalChest:
    """pipe.transformer.forward를 감싸 매 호출마다 가슴 예측을 섞는다. with 문으로 쓰고 끝나면 원래대로 돌린다."""

    def __init__(self, pipe, weights, chest_embeds, chest_text_ids, active_steps=None, chest_references=None,
                 chest_context="full", context_margin=CONTEXT_MARGIN, step_strengths=None):
        import torch
        if chest_context not in ("full", "region"):
            raise ValueError("chest_context는 full 또는 region이어야 합니다.")
        if step_strengths is not None and active_steps is not None:
            raise ValueError("active_steps와 step_strengths는 함께 쓰지 않습니다.")

        # step_strengths: 호출(단계)마다 가슴 가중치에 곱할 세기. 0이면 그 단계는 가슴 예측을 부르지 않는다.
        # 2026-11-19 GPU: 2단계 × 1.0은 평평하지만 뭉개짐, 1단계 × 1.0·세기 0.5는 덜 평평 → 줄여 가는 세기를 시험.
        self.step_strengths = None if step_strengths is None else validate_step_strengths(step_strengths)
        self.pipe, self.original = pipe, pipe.transformer.forward
        self.grid = torch.as_tensor(weights)

        # region: 가슴 예측이 가슴 영역(+여유 칸) 토큰만 보게 한다 — 얼굴·골반을 보고 성별을 추측하지 못하게(11/19 T05 A컵 대책).
        self.chest_context = chest_context
        self.region = (torch.as_tensor(dilate_grid(np.asarray(weights) > 0, context_margin))
                       if chest_context == "region" else None)
        self.embeds, self.text_ids = chest_embeds, chest_text_ids
        self.references = chest_references        # None 또는 (묶은 잠재값 (1,N,C), 위치 ID (1,N,4)) — 가슴 예측 전용 참조
        self.active_steps = active_steps          # None = 모든 단계, k = 처음 k단계만 섞음
        self.calls, self.blended_calls, self.blended_tokens, self.context_tokens = 0, 0, 0, 0

    def forward(self, *args, **kw):
        if args:
            raise ValueError("트랜스포머는 이름 붙은 인자로만 호출돼야 합니다.")

        main = self.original(**kw)[0]
        self.calls += 1
        if self.active_steps is not None and self.calls > self.active_steps:
            return (main,)                         # 뒤 단계는 기본 예측 그대로(옷 무늬·세부)

        strength = 1.0
        if self.step_strengths is not None:
            strength = self.step_strengths[self.calls - 1] if self.calls <= len(self.step_strengths) else 0.0
            if strength == 0.0:
                return (main,)

        ids = kw["img_ids"][0]
        target = ids[:, 0] == 0
        n = int(target.sum())
        if n == 0 or not bool(target[:n].all()):
            raise ValueError("생성 대상 토큰이 앞쪽에 모여 있지 않습니다.")

        rows, cols = ids[:n, 1].long().cpu(), ids[:n, 2].long().cpu()
        if int(rows.max()) >= self.grid.shape[0] or int(cols.max()) >= self.grid.shape[1]:
            raise ValueError("가슴 가중치 격자와 생성 크기가 다릅니다.")

        import torch
        region_tokens = self.grid[rows, cols]
        weights_tokens = region_tokens * strength
        if self.region is None:
            keep = torch.arange(n)
        else:
            keep = torch.nonzero(self.region[rows, cols]).flatten()
            if len(keep) == 0:
                raise ValueError("가슴 영역 토큰이 없습니다.")

        device_keep = keep.to(kw["hidden_states"].device)
        hidden = kw["hidden_states"][:, :n].index_select(1, device_keep)
        img_ids = kw["img_ids"][:, :n].index_select(1, keep.to(kw["img_ids"].device))
        if self.references is not None:
            ref_latents, ref_ids = self.references
            hidden = torch.cat([hidden, ref_latents.to(device=hidden.device, dtype=hidden.dtype)], dim=1)
            img_ids = torch.cat([img_ids, ref_ids.to(device=img_ids.device, dtype=img_ids.dtype)], dim=1)

        chest_kw = dict(
            kw, hidden_states=hidden, img_ids=img_ids, encoder_hidden_states=self.embeds, txt_ids=self.text_ids
        )
        part = self.original(**chest_kw)[0][:, :len(keep)]
        chest = main[:, :n].clone()                # 영역 밖은 기본 예측(가중치 0이라 섞여도 변화 없음)
        chest[:, device_keep] = part.to(chest.dtype)
        self.context_tokens = int(len(keep))
        self.blended_calls += 1
        self.blended_tokens = int((region_tokens > 0).sum())
        return (blend_target(main, chest, weights_tokens),)

    def __enter__(self):
        self.pipe.transformer.forward = self.forward
        return self

    def __exit__(self, *exc):
        self.pipe.transformer.forward = self.original
        return False


def encode_chest_prompt(pipe, text, base_length=256):
    """가슴 영역 문장을 기본 생성과 같은 방식으로 인코딩한다(잘림 금지)."""
    import torch
    from genai_lab.core.flux_prompt_delivery import plan_flux_prompt
    validate_chest_prompt(text)
    plan = plan_flux_prompt(pipe.tokenizer, text, base_length)
    if plan["truncated"]:
        raise ValueError("가슴 영역 문장이 입력 한도를 넘었습니다.")

    length = plan.get("encoding_length") or base_length
    with torch.inference_mode():
        embeds, text_ids = pipe.encode_prompt(prompt=text, device=pipe._execution_device, num_images_per_prompt=1,
                                              max_sequence_length=length)

    return embeds, text_ids, plan


def encode_chest_references(pipe, images, seed):
    """가슴 예측 전용 참조(착용자 없는 의상 조각판 등)를 직접 생성과 같은 규칙으로 잠재값·위치 ID로 만든다
    (100만 화소 넘으면 줄임, 16의 배수로 자름, resize_mode=crop — pipeline_flux2_klein 참조 처리와 같음)."""
    import torch
    processed = []
    for img in images:
        w, h = img.size
        if w * h > 1024 * 1024:
            img = pipe.image_processor._resize_to_target_area(img, 1024 * 1024)
            w, h = img.size

        step = pipe.vae_scale_factor * 2
        processed.append(pipe.image_processor.preprocess(img, height=(h // step) * step, width=(w // step) * step, resize_mode="crop"))

    with torch.no_grad():
        latents, ids = pipe.prepare_image_latents(images=processed, batch_size=1,
                                                  generator=torch.Generator(device="cpu").manual_seed(seed),
                                                  device=pipe._execution_device, dtype=pipe.vae.dtype)

    return latents, ids


def draw_with_regional_chest(pipe, *, references, prompt, chest_prompt, weights, seed, width=1024, height=1360, base_length=256,
                             chest_steps=4, chest_references=None, chest_context="full", chest_strengths=None):
    """승인된 GPU 시험에서만 호출. 기본 입력은 직접 생성과 같다. 반환: (그림, 기록).
    chest_steps: 가슴 예측을 섞을 처음 단계 수(1~4). 2026-11-19 GPU: 4단계 모두 섞으면 가슴 영역 상의가 사라지고 근육질 맨가슴이 됨 →
    볼륨 같은 큰 모양은 초반에 정해지고 옷 무늬는 뒤 단계에서 그려진다는 가정으로 초반만 섞는다.
    chest_strengths: 단계마다의 세기 4개(예: (1.0, 0.5, 0, 0)). 주면 chest_steps 대신 쓴다(0인 단계는 섞지 않음)."""
    import torch
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    if np.asarray(weights).shape != (height // PATCH, width // PATCH):
        raise ValueError("가슴 가중치 격자 크기가 생성 크기와 다릅니다.")
    if type(chest_steps) is not int or not 1 <= chest_steps <= 4:
        raise ValueError("chest_steps는 1~4 정수여야 합니다.")

    if chest_strengths is not None:
        chest_strengths = validate_step_strengths(chest_strengths)
        expected_blends = sum(1 for s in chest_strengths if s > 0)
        steps_arg = dict(step_strengths=chest_strengths)
    else:
        expected_blends = chest_steps
        steps_arg = dict(active_steps=chest_steps)

    try:
        condition, audit = build_flux_condition(pipe, prompt, base_length)
        embeds, text_ids, chest_audit = encode_chest_prompt(pipe, chest_prompt, base_length)
        chest_refs = encode_chest_references(pipe, chest_references, seed) if chest_references else None
        with RegionalChest(pipe, weights, embeds, text_ids, chest_references=chest_refs,
                           chest_context=chest_context, **steps_arg) as regional:
            image = pipe(image=references, **condition, width=width, height=height, num_inference_steps=STEPS,
                         guidance_scale=1.0, generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]

        if regional.calls != STEPS or regional.blended_calls != expected_blends:
            raise ValueError(f"호출 수 {regional.calls}/섞은 단계 {regional.blended_calls} ≠ {STEPS}/{expected_blends}")
        if image.size != (width, height):
            raise ValueError(f"결과 크기 불일치: {image.size}")

        record = dict(method="regional_chest_v2", seed=seed, calls=regional.calls,
                      chest_steps=None if chest_strengths else chest_steps,
                      chest_strengths=list(chest_strengths) if chest_strengths else None,
                      blended_calls=regional.blended_calls, blended_tokens=regional.blended_tokens,
                      chest_context=chest_context, context_tokens=regional.context_tokens,
                      chest_prompt=chest_prompt, chest_prompt_tokens=chest_audit.get("token_count"),
                      prompt_delivery=audit, references_in_chest_pass=len(chest_references or []), quality_verified=False)
        return image, record
    finally:
        pipe.maybe_free_model_hooks()
