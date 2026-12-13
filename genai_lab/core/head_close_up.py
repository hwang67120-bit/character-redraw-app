"""머리 확대 측정(3.2, D-260). 원본과 결과를 같은 규칙으로 잰다(문장에 넣는 측정 = 결과 검사의 측정).

태거는 그림을 작게 줄여 보므로 전신 그림에서는 머리가 점처럼 되어 땋은 머리·장식·흉터·송곳니·귀 모양을 놓친다
(레서판다 braid 0.02 → 머리 확대 0.66, P4 scar 0.19 → 0.76, P1 undercut 0.40 → 0.78; outputs/face-hair-compare-20261127).
머리 상자 = 관절(코·목·눈·귀)에서 얼굴 크기 s = max(귀 사이, 2.6×눈 사이, 0.9×코-목), 중심은 코에서 0.35s 위, 한 변 2.6s.
"""
OPENPOSE = dict(nose=0, neck=1, right_eye=14, left_eye=15, right_ear=16, left_ear=17)
HEAD_MIN = 0.5
ORNAMENT_FULL_MIN = 0.2          # D-259 전신 그림 기준 그대로
MARKS = ("scar", "scar_on_cheek", "scar_on_face", "scar_across_eye", "scar_on_nose", "fang", "mole", "mole_under_eye",
         "mole_under_mouth", "freckles", "facial_mark", "whisker_markings", "facial_tattoo")
EXTRA_HAIR_SHAPES = ("swept_bangs", "asymmetrical_bangs", "crossed_bangs", "long_bangs", "short_bangs", "hair_over_one_eye",
                     "hair_behind_ear", "one_side_up", "two_side_up", "bob_cut", "undercut", "dreadlocks", "afro", "cornrows",
                     "mohawk", "buzz_cut")
EAR_CHANGED_MIN = 0.5            # 결과에 이만큼 강한 귀 종류가 있는데
EAR_ORIGINAL_MAX = 0.2           # 원본에는 이보다 약하면 '귀 모양 다름'
EAR_KEPT_MIN = 0.35              # 원본에서 0.5 이상이던 귀 종류가 결과에서 이 아래면 '귀 모양 다름'
EAR_MESSAGE = "귀 모양이 원본과 다를 수 있습니다."
# 자리까지 말하는 태그(scar_on_face 등)가 있으면 일반 낱말은 뺀다: 'scar, scar on face'에서 일반 'scar'가 목·가슴에도 번졌다
# (P4 seed 42, identity-32-check-20261127). 좌우 위치 낱말은 넣지 않는다 — P4는 관절·얼굴 랜드마크 모두 코를 한쪽 눈 위에
# 잡아 머리 상자 반쪽 측정이 실제(보는 사람 기준 오른쪽 뺨)와 반대인 '왼쪽'으로 나왔다.
GENERIC_MARKS = dict(scar="scar_", mole="mole_")


def head_box(points):
    """{이름: (x, y)} → [x0, y0, x1, y1] 또는 None."""
    import math

    def dist(a, b):
        return math.dist(points[a], points[b]) if a in points and b in points else 0.0

    s = max(dist("right_ear", "left_ear"), 2.6 * dist("right_eye", "left_eye"), 0.9 * dist("nose", "neck"))
    if "nose" not in points or s <= 0:
        return None

    cx, cy, half = points["nose"][0], points["nose"][1] - 0.35 * s, 1.3 * s
    return [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]


def points_from_pose(pose):
    """pose.json(원본 관절) → {이름: (x, y)}."""
    return {j["joint_name"]: (float(j["x"]), float(j["y"])) for j in (pose or {}).get("joints", [])
            if j.get("detected") and j.get("joint_name") in OPENPOSE}


def points_from_record(record):
    """관절 검사 기록(style_redraw_pose_evidence 한 장) → {이름: (x, y)}."""
    if not isinstance(record, dict) or record.get("state") != "observed":
        return {}

    raw = (record.get("points") or [[]])[0]
    return {name: (float(raw[i][0]), float(raw[i][1])) for name, i in OPENPOSE.items()
            if i < len(raw) and raw[i] and len(raw[i]) >= 2 and min(raw[i][0], raw[i][1]) >= 0}


def close_up(image, box):
    """머리 상자를 원래 해상도로 자른다(밖은 흰색)."""
    from PIL import Image
    image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
    canvas.paste(image.convert("RGB"), (-box[0], -box[1]))
    return canvas


def hair_shapes():
    """머리 확대에서 넣을 이름 있는 머리 모양. 길이·색은 빼고(확대하면 긴 머리가 잘림), 땋은 머리는 뺀다
    (머리 확대 태그 시험: 'braid'를 어깨까지 늘어진 긴 땋은 머리로 그려 레서판다가 원본에서 멀어짐)."""
    from genai_lab.core.character_features import HAIR_LENGTH_TAGS, HAIR_STYLE_TAGS
    return tuple(t for t in HAIR_STYLE_TAGS + EXTRA_HAIR_SHAPES if t not in HAIR_LENGTH_TAGS and "braid" not in t)


def gained_words(head, present_text):
    """머리 확대 태그 → (머리 모양 낱말, 얼굴 표시 낱말). 0.5 이상, 이미 문장에 있는 낱말은 빼고 점수순."""
    present = present_text.replace(",", " ")

    def strong(tags):
        found = sorted(
            ((float(head.get(t, 0.0)), t) for t in tags if float(head.get(t, 0.0)) >= HEAD_MIN), reverse=True
        )
        return [t for _, t in found if t.replace("_", " ") not in present]

    marks = strong(MARKS)
    marks = [m for m in marks if not (m in GENERIC_MARKS and any(o.startswith(GENERIC_MARKS[m]) for o in marks))]
    return strong(hair_shapes()), marks


def ornament_kinds(full, head=None):
    """'<종류>_hair_ornament': 전신 0.2 이상(D-259) 또는 머리 확대 0.5 이상, 강한 순."""
    head = head or {}
    tags = {t for t in set(full or {}) | set(head) if t.endswith("_hair_ornament")
            and (float((full or {}).get(t, 0.0)) >= ORNAMENT_FULL_MIN or float(head.get(t, 0.0)) >= HEAD_MIN)}
    return sorted(tags, key=lambda t: -max(float((full or {}).get(t, 0.0)), float(head.get(t, 0.0))))


def ear_kinds(scores):
    """귀 종류 태그 점수(0.1 이상만, 기록용)."""
    from genai_lab.core.identity_anchors import EAR_KIND_TAGS
    return {t: round(float(scores.get(t, 0.0)), 3) for t in EAR_KIND_TAGS if float(scores.get(t, 0.0)) >= 0.1}


def ear_check(original, result):
    """원본·결과 머리 확대의 귀 종류 비교(계산 층). original/result: 귀 종류 점수 dict.
    결과에 원본에 없던 종류가 강하게 나오거나(0.5 이상, 원본 0.2 미만), 원본의 강한 종류(0.5 이상)가 약해지면(0.35 미만) changed."""
    gained = sorted(t for t, v in result.items() if v >= EAR_CHANGED_MIN and original.get(t, 0.0) < EAR_ORIGINAL_MAX)
    lost = sorted(t for t, v in original.items() if v >= HEAD_MIN and result.get(t, 0.0) < EAR_KEPT_MIN)
    state = "changed" if gained or lost else "kept"
    return dict(state=state, gained=gained, lost=lost, message=EAR_MESSAGE if state == "changed" else "")
