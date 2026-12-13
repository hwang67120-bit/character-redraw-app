"""사용자 화면의 장면 자동 조합(D-153, 2판 D-155).

고정 장면 몇 개에서 고르지 않고, 장소 · 동작 · 표정 · 시간/빛 · 조명 설계 · 색 구성 · 날씨 · 카메라를 각각 무작위로 골라 매번 새 장면 문장을 만든다.
늘 지키는 것: 전신(머리부터 발끝까지), 배경 있음, 동일성 확인 가능(얼굴이 보이는 자세만 — 뒷모습·얼굴 가림·눈 감기·손 숨기기 제외).
2판(2026-10-22 사용자 "색감·빛·비율·표정·해상도 차이, 한눈에 예쁜 작품"):
- 비율을 망가뜨린 카메라(높은 각도·넓게 잡은 화면)와 형광처럼 번진 안개를 뺐다(첫 GUI 결과: 머리 크고 다리 가늘게 왜곡, 푸른 안개 빛남).
- 조명 설계(역광·테두리 빛·창가 햇빛 등)와 색 구성을 넣었다. 색 구성은 '배경과 조명에만' — 캐릭터 고유 색은 지시문의 색 유지 문장이 지킨다.
- 표정과 몸짓(무게중심·손 위치·고개 기울기)을 구체적으로 썼다.
광택·반짝이를 줄이는 문장은 넣지 않았다 — 그림체 단계에서 한 요인으로 따로 시험한다(STYLE_STAGE_DESIGN 3-2).
3판(2026-10-31 D-232, 사용자가 고정 그림체 60장 중 실패 10장·방향이 맞는 6장을 고름): 실패의 대부분이 앉기·무릎 꿇기 자세
(다리·비율이 어긋남, 앉은 자세는 D-113 지원 범위 밖), 강한 역광·렌즈 번짐·강한 측광, 진한 색 조합, 교실(어려 보이는 쪽)이었고,
방향이 맞는 6장은 모두 서 있는 자세 + 부드러운 빛 + 밝은 파스텔 색이었다 → 그 동작·빛·색·장소를 뺐다.
장면 문장은 기존 요청 검사(free_generation.check_request)를 그대로 지난다. 평가 세트·개발 화면의 '요청 없음 = 고정 자세 + 흰 배경'(D-098)은 그대로다.
"""
import random

VERSION = 10
# 10판: 사용자 11/13 결정. 자동 장면은 정적인 1·5·13만; 팔 올리기·점프 제외.
# 9판(2026-11-10 인체 단계 종료, docs/ANATOMY_STAGE_CLOSURE_PLAN_20261110.md): 무작위 동작을 사용자 인체 판정으로 고른 5개로 줄였다(손에 물건을 든 동작은 모두 뺌)
# (아래 RANDOM_ACTION_NUMBERS). 나머지 12개는 지우지 않고 직접 요청할 때 경고만 한다(direct_request_warning). 책 손 참조 자동 연결은
# 통제 시험 3/3 뒤 실제 앱에서 0/3이라 넣지 않았다(anatomy-closure-app-check-20261110).
# 8판(D-251): 표정은 미소 계열만(무표정은 입이 거의 그려지지 않음, 아래 EXPRESSIONS).
# 4판(D-242, 사용자 11/1 "나중 연동을 생각해 배경 품질도"): 배경을 원근이 있는 장소로 — 앞·중간·먼 배경, 공기 원근, 캐릭터와 같은 마감.
# 7판(D-250, 사용자 11/5 S61 "오른쪽이 더 좋음 — 빛 과하지 않고 볼터치 사라짐"): 옅은 안개 대신 모든 면을 선명하게.
FULL_BODY_TEXT = ("Full-body shot: the whole character is visible from head to feet. The background is a richly detailed place with clear "
                  "depth: a foreground, a middle ground and a distant background, natural perspective, every surface sharp and crisp with "
                  "no blur or haze, painted with the same polish as the character.")

OUTDOOR = (
    "on a quiet city street with warm shop lights and potted plants", "in a forest clearing", "on a rooftop overlooking the city",
    "on a stone bridge over a river", "in a park with autumn trees", "on a sandy beach by the sea", "in a snowy mountain village",
    "in a field of tall grass under a wide sky", "on an empty train station platform", "in an old town alley with paper lanterns",
    "by a calm lake surrounded by mountains", "in a desert with distant dunes", "in a castle courtyard", "at a seaside harbor with small boats",
    "in a bamboo forest", "on a hill overlooking the countryside", "in a garden with stone paths", "at a shrine with red gates",
    "in front of ancient stone ruins", "on a balcony above a canal town",
)
INDOOR = (
    "in a cozy cafe with wooden tables", "in a library with tall bookshelves", "in a greenhouse full of plants", "in a quiet museum hall", "in a kitchen with morning light through the window",
    "in an artist studio with canvases", "in a grand castle hall with tall pillars", "in a small bookstore with warm shelves",
    "in an aquarium tunnel with blue water light",
)
ACTIONS = (
    "standing with the weight on one leg, one hand on the hip and the head slightly tilted",
    "giving a peace sign near the cheek with the other hand relaxed at the side",
    "walking with a light step, one arm swinging forward",
    "turning slightly with a glance over the shoulder, the face toward the viewer",
    "leaning against a wall with one foot crossed over the other and the arms loosely folded in front",
    "stretching one arm up toward the sky with a lively pose",
    "holding an open umbrella over one shoulder",
    "holding a book against the chest with both hands",
    "holding a cup of tea in both hands near the chest",
    "jumping lightly with both feet off the ground and the arms spread",
    "spinning in place with the arms out and a light motion",
    "stepping forward with one hand raised in a small wave",
    "pointing ahead with one hand while the other rests on the hip",
    "carrying a paper shopping bag in one hand, the other hand at the side",
    "reaching up to touch a hanging branch",
    "standing on tiptoes with the hands joined in front",
    "leaning forward slightly with the hands clasped in front and a playful pose",
)
# 9판: 무작위로 고르는 동작(번호는 ACTIONS의 1부터 센 순서). 근거는 사용자 인체 판정 —
# 5/6 이상(5 팔짱·10 점프)과 3~4/6(1·6), 13은 확인 시험 5/6을 함께 본 예외. 후보 3장 중 고르는 것을 전제로 한다.
# 뺀 것: 손에 물건을 든 동작 전부(사용자 11/10 "물건이 손에 있는 것만으로도 계산할 게 많아진다") — 7 우산(인체 6/6이지만 손잡이 오류), 14 쇼핑백,
# 8 책·9 찻잔(사용자 11/10 "책과 찻잔 무작위에서 빼자" — 두 손으로 물건 쥐기는 캐릭터에 따라 0/3), 4 돌아보기 0/6, 3 걷기 2/6, 16 두 손 모으기 2/6, 판정 자료가 없는 2·11·12·14·15·17.
RANDOM_ACTION_NUMBERS = (1, 5, 13)
RANDOM_ACTIONS = tuple(ACTIONS[number - 1] for number in RANDOM_ACTION_NUMBERS)
# 무작위에 남겼지만 손이 자주 어긋난 동작: 13 가리키기(2/6과 5/6). 자동 장면이 이 동작이면 후보를 확인하라고 알린다.
# 8 책·9 찻잔은 한 캐릭터 3/3, 다른 캐릭터 0/3이고 책 손 참조도 실제 앱에서 0/3이라 무작위에서 뺐다. 직접 쓰면 주의 알림(CAUTION_WORDS).
CAUTION_ACTION_NUMBERS = (13,)
# 직접 쓴 장면에서 무작위에서 뺀 동작을 알아보는 말(막지 않고 알리기만 한다). (번호, 판정 여부, 낱말들)
DIRECT_WARNING_WORDS = (
    (4, True, ("over the shoulder", "over her shoulder", "over his shoulder", "looking back", "돌아보")),
    (3, True, ("walking", "걷는", "걸으", "걸어")),
    (16, True, ("tiptoe", "까치발")),
    (17, False, ("clasped", "hands joined", "손을 모", "두 손 모")),
    (2, False, ("peace sign", "v sign", "브이")),
    (11, False, ("spinning", "twirl", "빙글", "돌며")),
    (12, False, ("waving", "a wave", "small wave", "wave at", "wave to", "손을 흔", "손 흔")),
    (14, False, ("shopping bag", "쇼핑백")),
    (15, False, ("branch", "나뭇가지")),
)
# 무작위에 남긴 주의 동작을 직접 썼을 때
CAUTION_WORDS = ("holding a book", "book against", "책을", "cup of tea", "teacup", "찻잔", "pointing", "가리키")
CAUTION_WARNING = "이 동작은 손이 어긋나게 그려질 때가 있습니다. 후보 3장의 손을 꼭 확인해 주세요."
JUDGED_WARNING = "이 동작은 판정에서 손·팔이 어긋난 그림이 많았습니다. 만들 수는 있지만 후보 3장의 손과 팔을 꼭 확인해 주세요."
UNJUDGED_WARNING = "이 동작은 아직 확인하지 못했습니다. 만들 수는 있지만 후보 3장의 손과 팔을 꼭 확인해 주세요."


def direct_request_warning(text):
    """직접 쓴 장면이 무작위에서 뺀 동작이면 알림 문장, 아니면 빈 문자열. 요청을 막지 않는다."""
    lowered = (text or "").lower()
    for _number, judged, words in DIRECT_WARNING_WORDS:
        if any(word in lowered for word in words):
            return JUDGED_WARNING if judged else UNJUDGED_WARNING

    return CAUTION_WARNING if any(word in lowered for word in CAUTION_WORDS) else ""


def composed_scene_caution(scene):
    """자동 조합 장면의 동작이 주의 동작(13)이면 알림 문장, 아니면 빈 문자열."""
    if not isinstance(scene, dict) or scene.get("source") != "scene_composer":
        return ""

    action = (scene.get("parts") or {}).get("action")
    return CAUTION_WARNING if action in tuple(ACTIONS[number - 1] for number in CAUTION_ACTION_NUMBERS) else ""


# 8판(D-251, 사용자 11/5 "입이 생성이 제대로 안 된 것 같아" → (가)): 무표정 4개(차분·쿨, 편안, 궁금, 꿈꾸는)를 뺐다. 새 그림체(+1000)에서
# 무표정은 입이 흐린 점·짧은 선으로만 남고(S70·S71), '작게 다문 입을 또렷하게'를 덧붙여도 그대로였으며(S73), 같은 입력·시드에서
# 미소 문장만 입 모양이 또렷했다(S72). 얼굴을 크게 다시 그리는 얼굴 다듬기 뒤에도 무표정 입은 작았다(S70 N5·N7).
NEUTRAL_EXPRESSIONS_REMOVED = (
    "with a calm, cool expression", "with a soft, relaxed expression", "with a curious look", "with a dreamy look"
)
EXPRESSIONS = (
    "with a confident smile", "with a playful grin", "with a gentle smile",
    "with a slightly shy smile", "with a cheerful open-mouthed smile",
    "with a proud, smug smile",
)
# 6판(D-248): '머리카락을 귀 뒤로 넘기기'는 짧은 머리를 길게·묶은 머리로 바꿈(T009 S54 — 3장 모두 short_hair 잃음, 자동 고치기·
# 머리 길이 강조 문장으로도 1/3만 돌아옴, 동작만 바꾸면 3/3 짧은 곱슬머리) → 동작에서 뺐다.
# 5판(D-246): '작은 고양이를 쓰다듬기'는 고양이 한 마리가 두 마리로 그려짐(C005, S50 F1, S51 U004 — 세 번째) → 동작에서 뺐다.
# 4판: 장소 문장에서 글자를 부르는 말(neon signs)을 뺐다 — 네온 거리에서 가짜 한자 간판이 생기고 태그 검사는 못 잡음(S39).
# '간판에 글자 없음' 문장은 빈 간판을 새로 세웠다(D-225) → 부르는 말 자체를 없앤다.
# 시간대(낮/밤)를 먼저 고르고 그에 맞는 시간·조명만 고른다(1판 견본에 '햇빛 숲 + 밤 가로등' 같은 모순이 있었다).
# 조명 문장에 'from behind'를 쓰지 않는다 — 요청 규칙이 뒷모습으로 읽어 눈 색·피부 검사를 뺀다(free_generation.BACK_VIEW_REQUEST).
TIME = {
    ("outdoor", "day"): ("in soft morning light", "under the bright midday sun", "at golden hour", "at sunset", "on an overcast day"),
    ("outdoor", "night"): ("at dusk", "at night under street lamps", "under a starry night sky"),
    ("indoor", "day"): ("in the morning", "at midday", "in the late afternoon"),
    ("indoor", "night"): ("in the evening", "at night"),
}
# 7판(D-250, S61 B): 부드러운 역광·테두리 빛·네온 대신 또렷한 그림자 하나(목표 그림 분석: 강한 햇빛·또렷한 그림자).
LIGHT_V7 = "hard direct light with crisp cast shadows"
LIGHTING = {
    key: (LIGHT_V7,) for key in (("outdoor", "day"), ("outdoor", "night"), ("indoor", "day"), ("indoor", "night"))
}
# 7판(D-250, S61 B): 진한 두 색 조합 대신 낮은 채도 + 작은 포인트 색(목표 채도 0.23~0.31).
PALETTES = ("muted",)
PALETTE_TEXT = "Color design: muted, desaturated colours with a few small vivid accents in the background and lighting only."
WEATHER = ("", "", "", "", "with light rain falling", "with snow falling gently", "with cherry petals drifting in the wind",
           "with autumn leaves blowing", "with a gentle breeze moving the scene")
CAMERA = (
    "eye-level view", "eye-level view", "eye-level view", "slightly low camera angle", "three-quarter view at eye level"
)


def compose_scene(seed):
    """seed마다 같은 장면(재현용). 반환: dict(text, parts, seed, version, source)."""
    rng = random.Random(seed)
    indoor = rng.random() < 0.3
    key = ("indoor" if indoor else "outdoor", "night" if rng.random() < 0.3 else "day")
    parts = dict(indoor=indoor, period=key[1], place=rng.choice(INDOOR if indoor else OUTDOOR), action=rng.choice(RANDOM_ACTIONS),
                 expression=rng.choice(EXPRESSIONS), time=rng.choice(TIME[key]),
                 lighting=rng.choice(LIGHTING[key]), palette=rng.choice(PALETTES),
                 weather="" if indoor else rng.choice(WEATHER), camera=rng.choice(CAMERA))
    scene = f"{parts['action']}, {parts['expression']}, {parts['place']} {parts['time']}" + (
        f", {parts['weather']}" if parts["weather"] else ""
    )
    text = (f"The character is {scene}. Lighting: {parts['lighting']}. "
            f"{PALETTE_TEXT} "
            f"{parts['camera'][0].upper() + parts['camera'][1:]}, natural body proportions. {FULL_BODY_TEXT}")
    return dict(text=text, seed=seed, version=VERSION, parts=parts, source="scene_composer")


def complete_user_scene(text, seed):
    """사람이 쓴 장면. 배경 말이 없으면 장소·빛을 덧붙인다(흰 배경 대신 장면). 구도는 기존 규칙(전신 문장)에 맡긴다."""
    from genai_lab.core.free_generation import mentions_background
    text = (text or "").strip()
    if not text:
        raise ValueError("장면 문장이 비어 있습니다.")
    if mentions_background(text):
        return dict(text=text, seed=seed, version=VERSION, parts=dict(user=text), source="user")

    auto = compose_scene(seed)["parts"]
    return dict(text=f"{text.rstrip('.')}. Setting: {auto['place']} {auto['time']}, lighting: {auto['lighting']}, with a detailed background.",
                seed=seed, version=VERSION, parts=dict(user=text, place=auto["place"], time=auto["time"], lighting=auto["lighting"]),
                source="user+scene_composer")
