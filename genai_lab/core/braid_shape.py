"""원본 땋은 머리를 재서 짧은 땋은 머리 문장을 만든다(3.2, D-262).

11/28 머리 모양 시험(scripts/style_checks/hair_shape_trial.py, outputs/hair-shape-trial-20261128, 레서판다 seed 42·43·44):
  3.2(문장 없음)          땋은 머리 1/3
  'ends beside the ear'   3/3 있음, 끝점 1/3(42·43 어깨·가슴까지 늘어짐)
  'is short: it ends at ear level, above the jawline, and does not hang down'  3/3 오른쪽·귀 옆(원본과 같음), 머리색 유지
측정 = scripts/style_checks/identity_detail_check의 braid와 같은 규칙: 머리 주변을 얼굴 크기 1.3배 창, 0.33배 간격으로 WD 태그 →
'braid' 0.5 이상 창의 가장 큰 이웃 무리(2개 이상) → 좌우(두 눈 가운데 ±0.15s 밖)·끝점 높이(턱 위 = 귀 옆).
문장은 시험에서 확인한 경우(끝점이 턱 위, 한쪽)만 만든다. 긴 땋은 머리·가운데·불확실은 문장 없음(이유 기록).
창 태그는 머리 확대 태그에서 braid가 0.5 이상일 때만 돈다(다른 그림의 준비 시간은 그대로).
"""
import math

import numpy as np

POINT_MIN = 0.3
BRAID_MIN = 0.5
SIDE = {"left": "left", "right": "right"}
SHORT_SENTENCE = ("A narrow braided section follows the temple on the viewer's {side} and is short: "
                  "it ends at ear level, above the jawline, and does not hang down.")


def pose_points(pose):
    """pose.json → (몸 {이름: (x, y)}, 얼굴 {번호: (x, y)})."""
    body = {j["joint_name"]: (float(j["x"]), float(j["y"])) for j in pose.get("joints", [])
            if j.get("detected") and float(j.get("confidence_score", 1.0)) >= POINT_MIN}
    face = {i: (float(p[0]), float(p[1])) for i, (p, s) in enumerate(zip(pose.get("face_points", []), pose.get("face_scores", [])))
            if p and float(s) >= POINT_MIN}
    return body, face


def face_size(body, face):
    """얼굴 크기 s(identity_detail_check.face_size와 같음)."""
    cands = []
    if face.get(36) and face.get(45):
        cands.append(2.6 * math.dist(face[36], face[45]) / 1.6)
    if body.get("right_eye") and body.get("left_eye"):
        cands.append(2.6 * math.dist(body["right_eye"], body["left_eye"]))
    if body.get("right_ear") and body.get("left_ear"):
        cands.append(math.dist(body["right_ear"], body["left_ear"]))
    if body.get("nose") and body.get("neck"):
        cands.append(0.9 * math.dist(body["nose"], body["neck"]))

    return max(cands) if cands else 0.0


def windows(tagger, image, box, s):
    """머리 주변(머리 상자 폭 1.3배, 위 = 상자 위 ~ 아래 = 상자 아래 + 1.6s)을 1.3s 창·0.33s 간격으로 태그 → [(cx, cy, 점수)]."""
    from PIL import Image
    x0 = box[0] - 0.15 * (box[2] - box[0])
    x1 = box[2] + 0.15 * (box[2] - box[0])
    y0, y1 = box[1], box[3] + 1.6 * s
    win, step = 1.3 * s, 0.33 * s
    rows, y = [], y0
    while y + win <= y1 + 1e-6:
        x = x0
        while x + win <= x1 + 1e-6:
            crop = Image.new("RGB", (int(win), int(win)), "white")
            crop.paste(image, (-int(x), -int(y)))
            rows.append((x + win / 2, y + win / 2, round(float(dict(tagger.analyze(crop).raw_general_scores).get("braid", 0.0)), 3)))
            x += step

        y += step

    return rows


def largest_cluster(points, reach):
    left, best = list(points), []
    while left:
        group = [left.pop(0)]
        queue = list(group)
        while queue:
            x, y, _ = queue.pop()
            near = [p for p in left if math.dist((x, y), p[:2]) <= reach]
            for p in near:
                left.remove(p)

            group += near
            queue += near

        if len(group) > len(best):
            best = group

    return best


def eye_centre(eyes, s):
    """See-through 눈 마스크의 큰 두 덩어리(면적 0.002s² 이상) 가운데 x, 없으면 None."""
    import cv2
    n, _, stats, cents = cv2.connectedComponentsWithStats(np.ascontiguousarray(eyes).astype(np.uint8), connectivity=8)
    comps = sorted((i for i in range(1, n) if stats[i][4] >= 0.002 * s * s), key=lambda i: -stats[i][4])[:2]
    return float((cents[comps[0]][0] + cents[comps[1]][0]) / 2) if len(comps) == 2 else None


def locate(rows, s, centre_x, chin_y, shoulder_y):
    """창 점수 → 땋은 머리 측정(state·present·side·end_level). identity_detail_check와 같은 판정."""
    hot = largest_cluster([r for r in rows if r[2] >= BRAID_MIN], 0.5 * s)
    top = max((v for _, _, v in rows), default=0.0)
    out = dict(windows=len(rows), max_score=round(top, 3))
    if len(hot) < 2:
        return dict(out, state="ok" if top < 0.25 else "uncertain", present=False,
                    reason=None if top < 0.25 else "braid 창이 이웃 없이 하나뿐이거나 0.5 미만")

    mean_x = float(np.mean([x for x, _, _ in hot]))
    end = max(hot, key=lambda r: r[1])
    side = "middle" if abs(mean_x - centre_x) <= 0.15 * s else "left" if mean_x < centre_x else "right"
    level = "ear" if end[1] <= chin_y else "chin_to_shoulder" if end[1] <= shoulder_y else "below_shoulder"
    out.update(state="ok" if side != "middle" else "uncertain", present=True, side=side, end_level=level,
               end=[round(end[0]), round(end[1])], hot_windows=len(hot))
    return out


def braid_sentence(braid):
    """측정 → (문장 또는 None, 이유). 시험에서 확인한 짧은 한쪽 땋은 머리만."""
    if not braid or braid.get("state") != "ok" or not braid.get("present"):
        return None, (braid or {}).get("reason") or "땋은 머리 없음"
    if braid.get("end_level") != "ear":
        return None, f"끝점 {braid.get('end_level')} — 짧은 땋은 머리만 문장으로 넣음(긴 땋은 머리는 시험 전)"

    return SHORT_SENTENCE.format(side=SIDE[braid["side"]]), None


def measure_braid(image, pose, eyes, head_box, head_scores, settings):
    """원본 캔버스 그림·pose.json·눈 마스크·머리 상자·머리 확대 태그 → 측정 dict(state: skipped / ok / uncertain / unmeasured)."""
    score = float((head_scores or {}).get("braid", 0.0))
    if score < BRAID_MIN:
        return dict(state="skipped", reason=f"머리 확대 braid {score:.2f} — 0.5 미만", head_braid=round(score, 3))

    body, face = pose_points(pose)
    s = face_size(body, face)
    if s <= 0 or not head_box:
        return dict(state="unmeasured", reason="얼굴 크기·머리 상자를 정하지 못함")

    centre_x = eye_centre(eyes, s) if eyes is not None else None
    if centre_x is None:
        centre_x = face[30][0] if 30 in face else body.get("nose", (None,))[0]
    if centre_x is None:
        return dict(state="unmeasured", reason="얼굴 가운데를 정하지 못함")

    chin_y = face[8][1] if 8 in face else body["nose"][1] + 0.45 * s
    shoulders = [body[k][1] for k in ("right_shoulder", "left_shoulder") if k in body]
    shoulder_y = max(shoulders) if shoulders else chin_y + 0.6 * s
    from genai_lab.core.clothing_analysis import WdTagSession
    with WdTagSession(settings() if callable(settings) else settings) as tagger:
        rows = windows(tagger, image, head_box, s)

    return dict(locate(rows, s, centre_x, chin_y, shoulder_y), head_braid=round(score, 3), face_size=round(s, 1))
