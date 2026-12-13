"""오리지널 중성 캐릭터 만들기(2026-11-21, 사용자 '오리지널 캐릭터 생성 단계 붙여 줘'). 시험 도구 — 앱에 연결하지 않는다.

왜: 사용자가 모은 그림 56장 중 거르기 통과는 5장뿐이었다. 대부분 팔을 몸에 붙인 자세였고, 이 계열 그림은 노골적인 것이
많아 고르기도 어렵다. 그림체 LoRA 자료처럼 모델로 오리지널 캐릭터를 직접 만들면
    - 자세를 처음부터 통과하기 쉬운 것(두 팔이 몸에서 떨어짐)으로 정할 수 있고,
    - 노골적인 그림을 찾을 필요가 없고,
    - 출처가 분명하다(FLUX.2-klein-4B, Apache-2.0 + 직접 학습한 그림체 LoRA).
만든 그림은 일반 입력처럼 일괄 도구의 거르기(screen)부터 같은 흐름을 탄다.

얼굴·머리·옷 조합은 seed로 정해지는 무작위 선택이다(같은 seed = 같은 문장). 가슴은 여기서 누르지 않는다 — 문장으로
누르면 근육선이 생겼다(N1-negation-words). 가슴은 뒤의 평평한 가슴 흐름이 맡는다.
"""
import random

HAIR = ("short silver hair with a side-swept fringe", "a chin-length black bob", "short messy pastel pink hair", "blond hair tied back in a high ponytail",
        "short pastel blue hair", "short wavy auburn hair", "short two-tone white and black hair", "dark green hair tied back in a high ponytail",
        "short lavender hair", "short fluffy light brown hair with a hair clip", "straight white hair to the chin", "short red hair with an ahoge")
EYES = ("blue", "golden", "green", "violet", "grey", "red", "amber", "teal")
SKIN = ("fair", "light", "pale", "light tan", "light olive")
# 2판(11/21): 1판 8명이 모두 비슷한 얼굴이라 얼굴형·눈매·표정을 따로 고른다.
FACE = ("a small oval face with large droopy eyes", "a soft round face with big gentle eyes", "a heart-shaped face with sharp cat-like eyes",
        "a narrow face with sleepy half-lidded eyes", "a soft face with upturned almond eyes", "a delicate face with long lashes and round eyes")
EXPRESSION = ("a shy smile", "a calm, slightly bored look", "a cheerful open-mouthed smile", "a faintly embarrassed blush",
              "a playful smirk", "a gentle closed-mouth smile")
OUTFIT = ("an oversized hoodie and shorts", "a loose knit sweater and jeans", "a white shirt with a ribbon tie and a pleated skirt",
          "a long-sleeved maid dress with an apron", "a sleeveless turtleneck top and wide trousers", "a sailor-style top and shorts",
          "a cardigan over a T-shirt and a long skirt", "a sporty track jacket zipped all the way up to the collar and track pants", "a short-sleeved shirt and suspender shorts")
# 1판의 '한 손 머리·한 팔 옆'·'두 팔 머리 위'는 거르기에서 팔이 몸에 붙었다고 멈췄다(5006·5007) → 팔을 옆으로 벌리는 자세로 바꿈.
# 3판: 2판에 넣은 '허리 높이로 벌림'(5008)·'가슴 높이로 벌림'(5009)도 모델이 팔을 낮게 내려 거르기에서 멈췄다 →
# 통과한 자세(손을 어깨 위로 듦: 5010·5011·5012)와 같은 계열로 바꿈.
POSE = ("Both hands raised beside the face with open palms facing forward, elbows held out to the sides.",
        "Waving with both hands raised at shoulder height, elbows away from the body.",
        "Both hands resting behind the head, elbows spread wide.",
        "Both hands raised to shoulder height with palms facing forward, elbows bent and held out to the sides.",
        "One hand waving at shoulder height, the other hand resting on the hip with the elbow pointing out to the side.")
# 2판(11/21): 1판은 'man'이 그림체 LoRA 학습 문장의 'man … masculine face / broad-shouldered'와 묶여 8명 모두 근육질 성인 남성이 됐다.
# 'man'을 쓰지 않고 'femboy'(그림체 학습 문장에 없음)로 말하고, 근육은 부정 낱말 대신 부드러운 몸을 긍정 표현으로 적는다.
# 가슴은 여전히 문장으로 누르지 않는다(뒤의 평평한 가슴 흐름이 맡음).
# 3판(11/21): 2판 5008의 위팔 근육 윤곽 — 그림체 STYLE의 'hard direct light with crisp cast shadows'가 피부 명암을 근육선처럼
# 만든다고 봄 → 피부에만 부드럽고 고른 빛(조명 전체는 그림체 그대로).
# 4판(11/21): 5017(손 머리 뒤·민소매) 원본의 겨드랑이 털이 C·다듬기까지 남음(사용자 '마음에 걸림') →
# 'smooth clean underarms'를 긍정 표현으로. 이미 만든 그림은 underarm_redraw로 그 부분만 다시 그린다.
# 5판(11/21): 5024(땋은 머리)·5025(어깨 앞 긴 머리)는 가슴 앞 머리 때문에 합성이 깨졌다(겹침 0.39) →
# 'Long hair falls behind the shoulders.' 긴 머리 + 치마·메이드에서 여성처럼 그려지는 것(5015·5024·5025)도 줄이려는 뜻.
# 6판(11/21): 5판 문장의 'long hair'가 긴 머리를 불러 짧은 머리로 고른 캐릭터까지 긴 머리가 됐다(5026·5030·5033 등,
# 'hairless'가 털을 부른 것과 같은 현상) → 문장은 빼고, 가슴 앞으로 내려오는 머리 선택지(옆 땋은 머리·어깨까지 웨이브·
# 낮은 포니테일, 5024·5025·5032)를 뒤로 높이 묶은 머리·짧은 머리로, 길이 말이 없던 선택지(분홍 5027 등)는 short를 붙임.
# 머리 선택지에 "long"을 쓰지 않는다.
# 7판(11/21): 지퍼 재킷이 두 번 연속 열려 맨몸 복근이 그려졌다(5029·5038) → '목까지 지퍼를 잠근 트랙 재킷'.
# 8판(11/22): 피스 사인은 4단계 빠른 모델이 손가락 3개로 자주 그린다(5010 학습 자료, 중성 LoRA 시험 6000 — LoRA 없이도 같음,
# 사용자 '손가락이 가장 어려움') → 피스 사인 자세 2개를 손바닥 펴기·손 흔들기+머리 뒤로 바꿈. 자세는 5개 그대로(옷 9개와 서로소).
# 9판(11/22): 겨드랑이 털은 손 머리 뒤 자세에서 거의 다 나왔다(5017·5027·5032·5037·6002) → 8판의 '한 손 머리 뒤'를
# '한 손 허리'로. 원래 있던 '두 손 머리 뒤'는 남기고 자동 겨드랑이 보정에 맡긴다.
PROMPT = ("{trigger} {style}. Original adult character: a slender androgynous femboy in his early twenties with {face}, "
          "soft feminine features with smooth cheeks and a gentle jaw, {expression}, {skin} skin, {hair} and {eyes} eyes. "
          "Narrow sloping shoulders, slim soft arms, smooth clean underarms, a smooth soft stomach and a delicate slim build, wearing {outfit}. "
          "Soft, even light and gentle shading on the skin. {pose} "
          "Thigh-up view, facing the viewer, centered, plain light background. Both arms are clearly away from the sides of the body "
          "and nothing covers the chest. A single character, nonsexual, fully clothed.")
LICENSE = "FLUX.2-klein-4B (Apache-2.0) + own style LoRA gnlbq4 (trained on Qwen-Image-2512 Apache-2.0 originals)"


def character(seed, outfit=None):
    """seed로 정해지는 조합과 문장. outfit을 주면 옷만 바꾼다(중성 일반화 시험, 11/22). 반환: dict(seed, choices, prompt).

    자세·옷은 seed 차례로 돌린다(1판은 무작위라 '손 머리 뒤'·'멜빵 반바지'가 겹쳤다). 5와 9는 서로소라 이어진 seed 45개가
    자세×옷 조합을 한 번씩 지난다. 나머지는 seed 무작위.
    """
    from genai_lab.experiments.androgynous_batch import check_garment_text
    from genai_lab.core.style_redraw_flux import STYLE, STYLE_LORA_TRIGGER
    if outfit:
        check_garment_text(outfit)               # 제한 수영복(사용자 11/22)

    seed = int(seed)
    rng = random.Random(seed)
    choices = dict(hair=rng.choice(HAIR), eyes=rng.choice(EYES), skin=rng.choice(SKIN), face=rng.choice(FACE),
                   expression=rng.choice(EXPRESSION), outfit=outfit or OUTFIT[seed % len(OUTFIT)], pose=POSE[seed % len(POSE)])
    prompt = PROMPT.format(trigger=STYLE_LORA_TRIGGER, style=STYLE, **choices)
    return dict(seed=seed, choices=choices, prompt=prompt, prompt_version=9)


def generate(pipe, seed, width=1024, height=1360):
    """승인된 GPU 실행에서만 호출. 반환: (그림, 기록)."""
    import torch
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    spec = character(seed)
    condition, audit = build_flux_condition(pipe, spec["prompt"], 256)
    image = pipe(**condition, width=width, height=height, num_inference_steps=4, guidance_scale=1.0,
                 generator=torch.Generator(device="cpu").manual_seed(int(seed))).images[0]
    return image, dict(spec, prompt_tokens=audit.get("token_count"), license=LICENSE, origin="generated")
