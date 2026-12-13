"""모드 B(FLUX, D-210) 준비 단계의 입력 도우미: 얼굴 상자와 특징 문장(특징표·태그에서 자동으로 만든다). 생성은 하지 않는다.

예전 SDXL 경로(그림체 참조·의상 참조·표준 자세·입력 묶음)는 D-216에서 지웠다 — 기록은 git 역사와 DECISIONS.md.
"""
import numpy as np

FACE_BOX_SCALE = 1.6
POINT_SCORE = 0.3
MAX_GARMENT_WORDS = 6
GARMENT_DETAIL = r"sleeves|collared|buttons?$|^open |^dress shirt$|^sleeves "
# 피부 낱말: 얼굴 피부 Lab L* 기준. 45·60은 자유 생성(D-136)과 같다. 60~72는 밝은 면을 재 짙은 피부도 들어와(V006) 낱말 없이
# 얼굴 참조에 맡기고, 72 이상만 fair skin(이 경로에서 새로 둔 값, S4 판정으로 확인).
SKIN_WORDS = ((45, "dark brown skin"), (60, "brown skin"), (72, ""), (101, "fair skin"))
# 특징표 머리 모양 목록(자유 생성과 공유)에 없는 드문 머리 모양 태그. 이 경로에서만 문장에 더한다(D-196 N004 투블럭).
EXTRA_HAIR_STYLE_TAGS = ("dreadlocks", "undercut", "afro", "cornrows", "mohawk", "buzz_cut")
TAG_THRESHOLD = 0.5
# 머리 장식 세부 종류(3.2, D-259): 'star_hair_ornament'처럼 '<종류>_hair_ornament' 태그는 점수가 낮게 나와도(레서판다 별 장식 0.24) 맞았다.
# 문장에 'hair ornament'조차 없으면 모델이 기본 금색 장식을 그렸고, 종류 낱말을 붙이자 6/6 별 장식(hair-rewrite-trial-20261127).
ORNAMENT_KIND_MIN = 0.2
GENDER_WORDS = {"male": "adult man", "female": "adult woman"}
BODY_BUILD_WORDS = {
    "slender": "slender build, narrow shoulders and fine limbs",
    "feminine_slender": "feminine slender build, narrow shoulders, delicate limbs and soft contours",
}


def confirmed_build_row(value=None):
    """사용자가 확인한 체형만 전달한다. 미지정은 측정 실패로 남기며 성별에서 추측하지 않는다."""
    if value is None:
        return _row("build", "", "체형")
    if value not in BODY_BUILD_WORDS:
        raise ValueError("확정 체형은 slender·feminine_slender 또는 None이어야 합니다.")

    return dict(name="build", text=BODY_BUILD_WORDS[value], description_ko="사용자 확인 체형",
                status="user_confirmed", evidence="사용자가 원본과 대조해 확인한 체형. 자동 측정 아님.", value=value)

EVIDENCE = "자동 측정(특징표·태그, style_redraw_inputs). 사람 확인 전."
# 옷 상태 태그 → 그 상태가 붙는 옷 이름(D-225). 따로 낱말로 두면 세부 낱말로 뒤로 밀려 6개 제한에서 잘렸다(U005 열린 셔츠가 잠김).
OPEN_STATE_TAGS = {"open_shirt": "shirt", "unbuttoned_shirt": "shirt", "open_jacket": "jacket", "open_coat": "coat",
                   "open_cardigan": "cardigan", "open_vest": "vest", "open_hoodie": "hoodie"}


class StyleRedrawInputError(ValueError):
    """모드 B 준비를 멈추고 이유를 알려야 하는 입력 문제."""


def face_box(face_points, face_scores, size, scale=FACE_BOX_SCALE):
    """DWPose 얼굴 점(점수 0.3 이상)을 감싸는 정사각형 x1.6. 시험(detect_pose_v001)과 같은 규칙."""
    points = np.asarray(face_points, dtype=float).reshape(-1, 2)
    scores = np.asarray(face_scores, dtype=float).reshape(-1)
    points = points[scores >= POINT_SCORE]
    if len(points) < 5:
        raise StyleRedrawInputError("얼굴을 찾지 못했습니다. 얼굴이 잘 보이는 그림을 넣어 주세요.")

    cx, cy = points.mean(0)
    side = scale * max(np.ptp(points[:, 0]), np.ptp(points[:, 1]))
    w, h = size
    return [
        int(max(0, cx - side / 2)), int(max(0, cy - side / 2)), int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    ]


def _plain(tag):
    """태그의 밑줄을 빈칸으로 바꾼다.

    입력: tag — 태그.
    반환: str.
    """
    return tag.replace("_", " ")


def _measured(items, key):
    """측정된 항목만 꺼낸다.

    입력: items — 측정 결과(dict), key — 항목 이름.
    반환: dict — 그 항목. 측정되지 않았으면 None.
    """
    item = items.get(key) or {}
    return item if item.get("state") == "measured" else None


def garment_words(character_scores, threshold=0.35):    # 0.35 = ClothingDesignAnalysisSettings.score_threshold
    """캐릭터 그림의 옷 태그(점수순, 자세·머리 장식 태그 제외)를 낱말로. 지금 앱의 옷 태그 거르기와 같은 규칙."""
    from genai_lab.core.character_features import HEAD_ACCESSORY_TAGS
    from genai_lab.core.free_generation import POSE_TAG
    from genai_lab.core.reference_features import tag_scope
    from genai_lab.core.reference_tag_policy import excluded_garment_tag
    import re
    found = [(_plain(tag), float(score)) for tag, score in (character_scores or {}).items()
             if float(score) >= threshold and tag_scope(tag) == "garment" and not excluded_garment_tag(tag)
             and not re.search(POSE_TAG, tag) and tag not in HEAD_ACCESSORY_TAGS]
    words = [w for w, _ in sorted(found, key=lambda kv: -kv[1])]

    # 색·종류가 붙은 낱말(white shirt)이 있으면 같은 이름의 일반 낱말(shirt)은 뺀다 — 6개 제한에서 색 있는 옷이 잘리지 않게.
    words = [w for w in words if not any(o != w and o.endswith(" " + w) for o in words)]

    # 소매·깃·단추 같은 세부 낱말은 옷 이름 뒤로(T014: 세부 낱말이 자리를 차지해 조끼가 잘림).
    opened = [
        base for tag, base in OPEN_STATE_TAGS.items() if float((character_scores or {}).get(tag, 0.0)) >= threshold
    ]
    words = [
        w for w in words if not (w.startswith(("open ", "unbuttoned ")) or w == "open clothes")
    ]  # 상태는 아래에서 옷에 붙인다
    words = sorted(words, key=lambda w: bool(re.search(GARMENT_DETAIL, w)))[:MAX_GARMENT_WORDS]
    for base in dict.fromkeys(opened):
        at = next((i for i, w in enumerate(words) if w == base or w.endswith(" " + base)), None)
        if at is None:
            words = [f"open {base}"] + words[:MAX_GARMENT_WORDS - 1]
        else:
            words[at] = f"open {words[at]} (unbuttoned, worn open)"

    return words


def _row(name, text, description_ko):
    """입력 요약표의 한 줄을 만든다.

    입력: name — 항목 이름, text — 문장에 들어갈 글(없으면 빈 글), description_ko — 한글 설명.
    반환: dict — 글이 있으면 status "automatic_measurement", 없으면 "unmeasured"(설명에 '재지 못함'을 덧붙인다).
    """
    if text:
        return dict(
            name=name, text=text, description_ko=description_ko, evidence=EVIDENCE, status="automatic_measurement"
        )

    return dict(name=name, text="", description_ko=description_ko + " — 재지 못함(참조 그림에 맡김)", evidence=EVIDENCE,
                status="unmeasured")


def hair_ornament_kinds(character_scores, head_scores=None):
    """'<종류>_hair_ornament' 태그: 전신 ORNAMENT_KIND_MIN 이상 또는 머리 확대 0.5 이상(D-260), 강한 순.
    일반 'hair_ornament'는 종류가 없어 넣지 않는다."""
    from genai_lab.core.head_close_up import ornament_kinds
    return ornament_kinds(character_scores, head_scores)


def trait_rows(features, character_scores, confirmed_gender=None, confirmed_body_build=None, head_scores=None, iris=None,
               braid=None):
    """특징표(character_features)와 태그 점수로 눈·피부·머리·옷·체형 문장을 만든다. 재지 못한 항목은 빈 문장(unmeasured)으로
    두고 참조 그림에 맡긴다 — 추측해서 채우지 않는다(시각 조건 우선).
    성별 낱말은 사람이 확정한 성별(캐릭터 기억·확인)이 있을 때만 쓴다. 자동 태그 추정은 넣지 않는다 — S4에서 태그가 남성 둘을
    1girl 0.97·1.00으로 읽었고, 그 낱말로 성별이 바뀌어 사용자 판정 0%·50%가 됐다(D-198).
    iris: 원본 홍채 측정(iris_colour.measure_iris). 자동 눈 색 태그와 다른 계열이면 측정 색 낱말 + 홍채 문장으로 바꾼다(D-261).
    braid: 원본 땋은 머리 측정(braid_shape.measure_braid). 짧은 한쪽 땋은 머리면 머리 행에 문장을 붙인다(D-262)."""
    items = (features or {}).get("items", {})
    eye = _measured(items, "eye_color")
    eye_tags = list(eye.get("tags", [])) if eye else []
    eyes = ", ".join(_plain(t) for t in eye_tags)
    from genai_lab.core.iris_colour import iris_rewrite
    rewrite = iris_rewrite(eye_tags, iris or {})
    skin = _measured(items, "skin")
    lab = (((skin or {}).get("color") or {}).get("lab")) if skin else None
    skin_text = next((word for limit, word in SKIN_WORDS if float(lab[0]) < limit), "") if lab else ""
    hair = []
    length = _measured(items, "hair_length")
    if length and length.get("value"):
        hair.append(_plain(length["value"]).replace(" hair", ""))

    colour = _measured(items, "hair_color")
    if colour:
        hair.extend(_plain(t).replace(" hair", "") for t in colour.get("tags", []))

    hair_text = (" ".join(hair) + " hair") if hair else ""
    style = _measured(items, "hair_style")
    styles = list(style.get("values") or []) if style else []
    styles += [t for t in EXTRA_HAIR_STYLE_TAGS
               if float((character_scores or {}).get(t, 0.0)) >= TAG_THRESHOLD and t not in styles]
    if styles:
        hair_text = ", ".join(([hair_text] if hair_text else []) + [_plain(v) for v in styles])

    # 머리 확대 태그(3.2, D-260): 전신 그림에서 놓친 이름 있는 머리 모양(앞머리 종류·언더컷 등)과 장식 종류, 얼굴 표시(흉터·송곳니 등).
    from genai_lab.core.head_close_up import gained_words
    shapes, marks = gained_words(head_scores, hair_text) if head_scores else ([], [])
    extras = shapes + hair_ornament_kinds(character_scores, head_scores)
    if extras:
        hair_text = ", ".join(([hair_text] if hair_text else []) + [_plain(v) for v in extras])
    if marks:
        hair_text = (hair_text + "; " if hair_text else "") + ", ".join(_plain(v) for v in marks)

    clothes = ", ".join(garment_words(character_scores))

    # 성별 확인은 체격 측정이 아니다. 체격을 재지 않았으면 측정 성공으로 표시하지 않는다.
    gender = _row("gender", GENDER_WORDS.get(confirmed_gender, ""), "성별")
    if gender["text"]:
        gender.update(status="user_confirmed", evidence="사용자가 확인한 성별. 체형 측정값 아님.")

    eyes_row = _row("eyes", eyes, "눈")
    if rewrite:
        eyes_row = _row("eyes", rewrite[0], "눈")
        eyes_row.update(sentence=rewrite[1], replaced_tags=eye_tags, iris=iris,
                        evidence=EVIDENCE + " 눈 색 태그가 원본 홍채 측정과 달라 측정 색으로 바꿈(D-261).")

    hair_row = _row("hair", hair_text, "머리")
    if braid is not None:
        from genai_lab.core.braid_shape import braid_sentence
        sentence, reason = braid_sentence(braid)
        hair_row["braid"] = dict(braid, sentence_reason=reason)
        if sentence:
            hair_row["sentence"] = sentence

    return [eyes_row, _row("skin", skin_text, "피부"), hair_row,
            _row("clothes", clothes, "옷"), gender, confirmed_build_row(confirmed_body_build)]
