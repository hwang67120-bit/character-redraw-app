"""고정 그림체와 입력별 조건을 짧은 항목으로 조립한다. 임의 문장 절단·모델 설정 변경은 하지 않는다."""
from genai_lab.core.style_redraw_flux import (
    STYLE, STYLE_LORA_TRIGGER, FULL_BODY_FRAMING, UPPER_FRAMING, COWBOY_FRAMING, BACKGROUND,
)
from genai_lab.core.style_redraw_quality import outside_frame

BACKGROUND_DETAIL = ("The background is a richly detailed place with clear depth: a foreground, a middle ground and a distant "
                     "background, natural perspective and soft atmospheric haze, painted with the same polish as the character.")


BACKGROUND_DETAIL_V8 = ("The background is a richly detailed place with clear depth: a foreground, a middle ground and a distant "
                        "background, natural perspective, every surface sharp and crisp with no blur or haze, painted with the same polish as the character.")
BACKGROUND_COMPACT_V8 = ("Detailed foreground, middle ground and distance; natural perspective, all surfaces crisp without blur or haze, "
                         "matching the character's polish.")
UPPER_SCENE_FRAMING = "Upper-body shot: match the visible extent of image 1; do not extend unseen legs or feet."

# 한 자세(3.0, 2026-11-26): 의상 그림의 마네킹이 선 자세·다리·발이 장면 자세와 함께 전달돼 다리가 꼬이거나 신발이 셋 그려졌다
# (같은 장면에서 의상 없이 3/3 정상, 의상 넣으면 seed 43 신발 셋 → 아래 두 구절로 고쳐 쓰자 두 발로 정상, 나머지 그림은 거의 그대로).
# 문장을 덧붙이지 않고 기존 구절을 고쳐 쓴다. 입력 한도(3.1부터 1024토큰)를 넘으면 작업 프로세스가 예전 구절로 다시 조립한다.
GARMENT_POSE_FREE = "; shape/colour/details only; ignore the mannequin's build, stance, legs and feet."
GARMENT_POSE_LEGACY = "; shape/colour/details, not mannequin build."
# 겹치는 옷 낱말 정리('shirt'·'shoes'·'socks' 빼기)는 넣지 않는다: 같은 실패 사례에서 그 세 낱말만 빼자 seed 42·43에 여분 다리가
# 처음 그림부터 생겼다(11/26 D, 486토큰·잘림 없음). 옷 목록은 검사 계약 그대로 전달한다.


def compact_scene(scene, shot=None):
    """앱이 붙인 정형 장황 문구만 줄인다. 사용자의 자유 문장은 임의로 요약하지 않는다."""
    text = scene.strip()
    text = text.replace(FULL_BODY_FRAMING, "").replace(UPPER_FRAMING, "").replace(COWBOY_FRAMING, "")
    text = text.replace(BACKGROUND_DETAIL, "Detailed layered background, atmospheric perspective.")
    text = text.replace(BACKGROUND_DETAIL_V8, BACKGROUND_COMPACT_V8)

    # 고정 그림체 항목에 같은 광원 문장이 있을 때만 장면의 정확히 같은 문장을 중복 제거한다.
    light = "hard direct light with crisp cast shadows"
    if light in STYLE:
        text = text.replace("Lighting: " + light + ".", "")

    text = text.replace(
        "Color design: muted, desaturated colours with a few small vivid accents in the background and lighting only.",
        "Background/light only: muted, desaturated colours with a few small vivid accents.")
    if shot and shot.startswith("Upper-body"):
        text = text.replace(UPPER_SCENE_FRAMING, "")

    text = text.removeprefix("The character is ")

    # 기존 선반 동작에서 위치가 불분명한 반대 손에만 접촉 지점을 지정한다.
    action, comma, rest = text.partition(",")
    if action.rstrip(".") == ("turning the torso to reach back with one hand for an item on a shelf "
                             "while the opposite arm stays forward"):
        action = ("turning toward the shelf, far hand gripping the shelf edge at shoulder height, "
                  "near hand resting at the front of the waist. Keep the two wrists visibly apart")
        text = action + comma + rest

    text = text.replace(", with a ", ", ").replace(" in the morning.", " morning.")
    text = text.replace("Color design: a ", "Background/light palette: ")
    text = text.replace(" palette in the background and lighting only.", ".")
    text = text.replace(", natural body proportions.", ".")
    return " ".join(text.split())


def compact_parts(parts, kinds):
    """귀·꼬리·날개의 존재/부재와 알려진 종류를 모두 전달한다."""
    if parts is None:
        return "Keep any original animal ears/tail/wings."

    names = {"ears": "animal ears", "tail": "tail", "wings": "wings"}
    if set(parts) - set(names) or len(parts) != len(set(parts)):
        raise ValueError("확정 부위가 잘못되었습니다.")

    kinds = kinds or {}
    present = []
    for part in parts:
        name = str(kinds.get(part) or names[part]).replace("_", " ")
        if part == "ears" and kinds.get("ears_floppy"):
            name = "floppy " + name
        elif part == "ears" and kinds.get("ears_shape"):
            # 원본 귀 윤곽에서 잰 모양 낱말(ear_shape.shape_words, 12/02): 종류 낱말이 약한 둥근 귀가 높고 뾰족한 귀로 그려지는 것을 줄이려는 것
            name = str(kinds["ears_shape"]) + " " + name

        present.append(name)

    absent = [name for part, name in names.items() if part not in parts]
    return ("Keep original " + ", ".join(present) + " (shape/count/colour/position). " if present else "") + (
        "No " + "/".join(absent) + "." if absent else "")



def initial_arm_proportions(scene):
    """첫 생성에서 보이는 팔의 구조를 정한다. 원본 자세와 새 장면을 구분한다."""
    if not scene:
        return "Follow image 1's visible shoulder, elbow and wrist positions, limb lengths and perspective."

    return ("Pose around ribcage/collarbones; neck slopes into a rounded shoulder cap. "
            "Each visible arm: its own shoulder, one elbow, wrist. "
            "Upper arm/forearm: comparable anatomical lengths excluding hands; near 1:1 in side view "
            "when both lie in the picture plane. Allow foreshortening in depth. "
            "Fabric follows the arm, folding at its actual bend.")


def scene_arm_instruction(shot, one_pose=True):
    """새 동작은 기존 팔(전신이면 팔과 다리, 3.0 한 자세)을 이동시킨다. 상반신은 하체 확장 대신 팔의 배치로 화면 여유를 확보한다."""
    limbs = "arms and legs" if one_pose and not (shot.startswith("Upper-body") or shot.startswith("Cowboy")) else "arms"
    placement = ("Keep the head-to-waist crop, no legs; bend the elbows and place the hands within the torso crop. "
                 if shot.startswith("Upper-body") else
                 "Keep the head-to-mid-thigh crop, no lower legs or feet; bend the elbows to fit the arms. "
                 if shot.startswith("Cowboy") else
                 "Keep the full body and hands inside the canvas with space around them. ")
    return (f"Move original {limbs} into one coherent requested pose; replace their old positions, never retain copies. " + placement +
            "Leave space above raised hands and beside elbows. Preserve natural occlusion; never add limbs for hidden hands.")


def corrected_rejection_prompt(prepared, instruction, *, anatomy=False):
    """보존된 준비 입력에 수정 지시를 적용한다. 실패 그림은 모델 참조로 사용하지 않는다."""
    result = dict(prepared)
    prompt = prepared["prompt"]
    sections = dict(prepared.get("prompt_sections") or {})

    # 이전 제품이 붙인 정형 문구만 바꾼다. 장면·사용자 자유 문장은 그대로 유지한다.
    if anatomy and prepared.get("framing"):
        old = "Keep arms connected at the shoulders. Allow hidden or off-frame hands. No duplicate limbs, text, logos, watermarks or extra people."
        integrity = scene_arm_instruction(prepared["framing"]) + " No duplicate limbs, text, logos, watermarks or extra people."
        if sections and prompt == " ".join(sections.values()):
            sections["integrity"] = integrity
            prompt = " ".join(sections.values())
        elif old in prompt:
            prompt = prompt.replace(old, integrity)
            if sections.get("integrity") == old:
                sections["integrity"] = integrity
        else:
            prompt += " " + integrity

        result.update(
            prompt_sections=sections,
            prompt_format_version=max(prepared.get("prompt_format_version", 0), 3 if "anatomy" in sections else 2)
        )

    if sections and prompt == " ".join(sections.values()):
        previous = sections.get("feedback", "")
        if instruction != previous:
            sections["feedback"] = (previous + " " + instruction).strip()

        result["prompt_sections"] = sections
        result["prompt"] = " ".join(sections.values())
    else:
        result["prompt"] = prompt + " " + instruction

    result.pop("prompt_delivery", None)
    return result


def compact_flux_prompt(traits, with_garment=False, body_parts=None, scene=None, body_part_kinds=None,
                        shot=FULL_BODY_FRAMING, gender=None, garment_words=None, one_pose=True):
    """보존 조건을 명시한 문장과 항목별 원문을 반환한다. 길이는 실제 토크나이저로 별도 검사한다.
    one_pose=False는 3.0 이전 구절(입력 한도를 넘을 때 작업 프로세스가 쓰는 짧은 판)."""
    described = "; ".join(row["text"].strip() for row in traits if row.get("text", "").strip()
                          and not (with_garment and row.get("name") == "clothes")
                          and not (gender and row.get("name") == "gender"))
    frame = ("Match image 1's upper-body crop; no legs." if shot.startswith("Upper-body") else
             "Head to mid-thigh; no lower legs/feet." if shot.startswith("Cowboy") else "Full-body head-to-toe view. Pull the camera back to include both feet and space below the soles; do not crop at the thighs or knees.")
    clothes = [word for word in garment_words or [] if not outside_frame(word.replace(" ", "_"), shot)]
    garment = ("Image 2 clothes only" + (": " + ", ".join(clothes) if clothes else "")
               + (GARMENT_POSE_FREE if one_pose else GARMENT_POSE_LEGACY) if with_garment else "Keep image 1 outfit.")
    gender_text = "Adult man, no makeup. " if gender == "male" else "Adult woman. " if gender == "female" else "Adult. "

    # 특징 문장(D-261 홍채): 정체성 낱말 뒤, 보존 문장 앞에. 11/27 시험과 같은 자리.
    measured = "".join(row["sentence"].strip() + " " for row in traits if row.get("sentence", "").strip())
    build_confirmed = any(
        row.get("name") == "build" and row.get("status") == "user_confirmed" and row.get("text") for row in traits
    )
    keep_identity = ("Keep this build and face/colours." if build_confirmed else
                     "Keep face/colours, neck/shoulder width, torso/limb thickness.")
    sections = dict(
        style=f"{STYLE_LORA_TRIGGER} {STYLE}.",
        identity=(f"{gender_text}Image 1: {described}. {measured}"
                  f"{keep_identity}"),
        body=compact_parts(body_parts, body_part_kinds),
        garment=garment,
        framing=frame,
        anatomy=initial_arm_proportions(scene),
        scene=compact_scene(scene, shot) if scene else "Same pose as image 1. " + BACKGROUND,
        integrity=(scene_arm_instruction(shot, one_pose) if scene else "Keep the original pose and crop, including naturally hidden or off-frame limbs.")
                  + " No duplicate limbs, text, logos, watermarks or extra people.")
    return dict(prompt=" ".join(sections.values()), sections=sections, format_version=6, one_pose=one_pose)



def automatic_correction_prompt(prepared, identity_tags, garment_tags):
    """4판의 누락 지시를 짧게 덧붙인다. 모든 요청 항목과 참조 번호를 보존하고 본문은 자르지 않는다."""
    from genai_lab.core.identity_autofix import fixed_prompt, garment_fix_sentence
    prompt = prepared["prompt"]

    # 보존된 이전 시험 문장은 소급해서 다시 조립하지 않는다.
    if prepared.get("prompt_format_version", 0) < 4:
        prompt = fixed_prompt(prompt, identity_tags)
        sentence = garment_fix_sentence(garment_tags)
        if sentence:
            anchor = "Keep the same face,"
            prompt = prompt.replace(anchor, sentence + anchor, 1) if anchor in prompt else prompt + " " + sentence.strip()

        return prompt

    for tags, instruction in (
        (identity_tags, "Restore missing image 1 features; show clearly: "),
        (garment_tags, "Wear missing image 2 outfit items clearly: "),
    ):
        if tags:
            prompt += " " + instruction + ", ".join(t.replace("_", " ") for t in dict.fromkeys(tags)) + "."

    return prompt
