"""준비 단계(CPU): 관절·전경·부위 분할 → 원본 구도 보존과 움직임 가중치.

결과(작업 폴더): crop.png, alpha.npy, plan.json, eyes-mask.npy, hair-mask.npy, face-mask.npy, weights.npz, masks-check.png
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from genai_lab.app.live_illustration.constants import ANIME_SEG, CH, CW, FACE_POINTS as F


class LiveIllustrationError(RuntimeError):
    """사용자에게 보여 줄 수 있는 준비 실패(예: 얼굴을 못 찾음)."""


# ---------------- 순수 계산(시험 대상) ----------------

def plan_crop(points, size, alpha_full):
    """얼굴을 크게: 폭 = 얼굴 폭 4.2배(어깨가 넓으면 어깨 폭 2.1배까지), 위 = 캐릭터 정수리(전경 맨 위) 바로 위.
    반환: (left, top, width, height) — 캔버스 비율(CW:CH)."""
    W, H = size
    face = points[F:F + 68]
    fw = float(face[:17, 0].max() - face[:17, 0].min())
    cx = float(face[30, 0])
    sw = float(abs(points[2, 0] - points[5, 0]))
    width = float(np.clip(max(2.1 * sw, 4.2 * fw), 360, W))
    height = width * CH / CW
    if height > H:                                     # 세로가 짧은 그림
        height, width = float(H), float(H) * CW / CH

    brow_y = float(face[17:27, 1].min())
    cols = alpha_full[:max(1, int(brow_y)), int(max(0, cx - 0.8 * fw)):int(min(W, cx + 0.8 * fw))] > 0.5
    rows = np.nonzero(cols.any(1))[0]
    head_top = float(rows.min()) if len(rows) else brow_y - 1.0 * fw
    top = head_top - 0.05 * height
    left = float(np.clip(cx - width / 2, 0, W - width))
    top = float(np.clip(top, 0, H - height))
    return (left, top, width, height)


def to_canvas(points, crop, canvas_width=CW):
    left, top, width, _ = crop
    return (np.asarray(points, np.float32) - [left, top]) * (canvas_width / width)


def full_frame_layout(size):
    """원본 전체를 같은 비율로 축소한다. 긴 세로 입력도 작업 면적을 제한한다."""
    from genai_lab.app.live_illustration.constants import OUT_W
    width, height = size
    if min(width, height) < 2:
        raise LiveIllustrationError("이미지가 너무 작습니다.")

    scale = min(1.0, CW / width, 960 / height)
    canvas = [max(2, round(width * scale)), max(2, round(height * scale))]
    scale = min(1.0, OUT_W / width, 960 / height)
    output = [max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)]
    return dict(crop=[0, 0, width, height], canvas_size=canvas, output_size=output,
                framing="source_full", source_size=list(size), camera_motion=False)


def output_scale(crop_width_px):
    """영상 화면에 담기는 원본 픽셀이 출력 폭보다 10% 넘게 많을 때만 키운다(최대 1024, 폭 16의 배수)."""
    from genai_lab.app.live_illustration.constants import MAX_OUT_W, OUT_W, ZOOM
    src_px = crop_width_px * (OUT_W / CW) / ZOOM[0]
    if src_px <= OUT_W * 1.1:
        return 1.0

    s = min(MAX_OUT_W / OUT_W, src_px / OUT_W)
    return round(s * OUT_W / 16) * 16 / OUT_W


def eye_from_parts(guess, eye_mask, fw, face_cx):
    """부위 분할의 '눈' 덩어리 중 관절 모델 눈 위치 근처의 가장 큰 것(작은 그림자 조각을 고르지 않게)."""
    gx = (guess["outer"][0] + guess["inner"][0]) / 2
    gy = (guess["top"] + guess["bottom"]) / 2
    n, labels, stats, cents = cv2.connectedComponentsWithStats(eye_mask.astype(np.uint8))
    best, best_area = None, 0
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if area < (0.04 * fw) ** 2 or np.hypot(cents[j, 0] - gx, cents[j, 1] - gy) > 0.35 * fw:
            continue
        if area > best_area:
            best, best_area = j, area

    if best is None:
        return None

    ys_, xs_ = np.nonzero(labels == best)
    if not (0.15 * fw < xs_.max() - xs_.min() < 0.55 * fw):
        return None

    pad = 0.02 * fw
    left_x, right_x = float(xs_.min() - pad), float(xs_.max() + pad)
    left_y = float(ys_[xs_ <= xs_.min() + 2].mean())
    right_y = float(ys_[xs_ >= xs_.max() - 2].mean())
    if abs(left_x - face_cx) > abs(right_x - face_cx):
        outer, inner = (left_x, left_y), (right_x, right_y)
    else:
        outer, inner = (right_x, right_y), (left_x, left_y)

    return dict(outer=outer, inner=inner, top=int(ys_.min() - 0.035 * fw), bottom=int(ys_.max() + 0.01 * fw))


def refine_eye(guess, fg, skin, fw, face_cx, face_mask):
    """부위 분할이 눈을 못 잡았을 때: 얼굴 윤곽 안에서 '피부가 아닌 덩어리'(흰자·눈동자·속눈썹)를 찾는다."""
    gx = (guess["outer"][0] + guess["inner"][0]) / 2
    gy = (guess["top"] + guess["bottom"]) / 2
    x0, x1 = max(0, int(gx - 0.36 * fw)), int(gx + 0.36 * fw)
    y0, y1 = max(0, int(gy - 0.20 * fw)), int(gy + 0.16 * fw)
    raw = (~skin[y0:y1, x0:x1] & fg[y0:y1, x0:x1]).astype(np.uint8)
    grown = cv2.dilate(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.12 * fw) | 1,) * 2))
    raw &= grown[y0:y1, x0:x1]
    for frac in (0.035, 0.05, 0.065, 0.08, 0.095):
        k = max(3, int(round(frac * fw)))
        win = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(win)
        best, best_d = None, 1e9
        for j in range(1, n):
            if stats[j, cv2.CC_STAT_AREA] < (0.06 * fw) ** 2:
                continue

            d = np.hypot(cents[j, 0] + x0 - gx, cents[j, 1] + y0 - gy)
            if d < best_d:
                best, best_d = j, d

        if best is None or best_d > 0.22 * fw:
            continue

        w, h = stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT]
        if 0.22 * fw < w < 0.52 * fw and 0.4 < h / w < 1.1:
            mask = cv2.dilate((labels == best).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & raw
            ys_, xs_ = np.nonzero(mask)
            xs_, ys_ = xs_ + x0, ys_ + y0
            lx, rx = int(xs_.min()), int(xs_.max())
            ly, ry = float(ys_[xs_ <= lx + 2].mean()), float(ys_[xs_ >= rx - 2].mean())
            if abs(lx - face_cx) > abs(rx - face_cx):
                outer, inner = (lx, ly), (rx, ry)
            else:
                outer, inner = (rx, ry), (lx, ly)

            return dict(outer=outer, inner=inner, top=int(ys_.min()), bottom=int(ys_.max()))

    return None


# ---------------- 모델 호출 ----------------

def detect_pose(image_path, work, req):
    """관절 환경 Python(CPU)으로 DWPose. 얼굴 점이 가장 확실한 사람 1명."""
    request = work / "pose-request.json"
    request.write_text(json.dumps(dict(models=str(req["pose_models"]), images=[str(Path(image_path).resolve())])),
                       encoding="utf-8")
    result = work / "pose-result.json"
    script = Path(__file__).resolve().parents[1] / "workers" / "style_redraw_pose_evidence.py"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    subprocess.run([str(req["pose_python"]), "-B", "-X", "utf8", str(script), str(request.resolve()), str(result.resolve())],
                   check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    rec = json.loads(result.read_text(encoding="utf-8"))["records"][0]
    if rec.get("state") != "observed" or not len(rec.get("points", [])):
        raise LiveIllustrationError("그림에서 얼굴을 찾지 못했습니다.")

    points, scores = np.array(rec["points"], np.float32), np.array(rec["scores"], np.float32)
    best = int(np.argmax(scores[:, F:F + 68].mean(1)))
    if scores[best, F:F + 68].mean() < 0.3:
        raise LiveIllustrationError("얼굴이 또렷하지 않아 움직일 수 없습니다.")

    return points[best]


def foreground(img, req):
    from genai_lab.core.proportion_foreground import AnimeForeground
    model = Path(req["model_cache"]) / ANIME_SEG
    fg = AnimeForeground(
        SimpleNamespace(foreground_model=model, foreground_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    )
    try:
        return np.asarray(fg.alpha(img)).astype(np.float32) / 255
    finally:
        fg.close()


def parts_cpu(rgb_uint8, req):
    """See-through 부위 분할을 CPU로(앱의 HeadSegmenter는 GPU로 올린다). 부위 이름 → bool 마스크."""
    import torch
    from genai_lab.core.head_paste_rules import TAGS
    from genai_lab.core.head_paste_semantics import CHECKPOINT_SHA, semantic_source_file
    from genai_lab.core.proportion_inputs import sha
    repo, ckpt = Path(req["head_semantic_repo"]), Path(req["head_semantic_checkpoint"])
    if sha(ckpt) != CHECKPOINT_SHA:
        raise LiveIllustrationError("부위 분할 모델 파일이 다릅니다.")

    semantic_source_file(repo)
    sys.path.insert(0, str(repo / "common"))
    sys.path.insert(0, str(repo))
    from modules.semanticsam import SemanticSam
    model = SemanticSam(class_num=19)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.eval()
    h, w = rgb_uint8.shape[:2]
    side = max(h, w)
    x0, y0 = (side - w) // 2, (side - h) // 2
    square = np.full((side, side, 3), 255, np.uint8)
    square[y0:y0 + h, x0:x0 + w] = rgb_uint8
    inp = np.asarray(Image.fromarray(square).resize((1024, 1024), Image.Resampling.LANCZOS))
    with torch.inference_mode():
        parts = model.inference(inp)[0]

    parts = parts.cpu().numpy() if hasattr(parts, "cpu") else np.asarray(parts)
    out = {}
    for i, name in enumerate(TAGS):
        m = np.asarray(Image.fromarray((parts[i] > 0).astype(np.uint8) * 255).resize((side, side), Image.Resampling.NEAREST)) > 127
        out[name] = m[y0:y0 + h, x0:x0 + w]

    return out


# ---------------- 단계 본체 ----------------

def prepare(directory):
    d = Path(directory)
    req = json.loads((d / "request.json").read_text(encoding="utf-8"))
    src = Image.open(req["image"]).convert("RGB")
    points = detect_pose(req["image"], d, req)
    alpha_full = foreground(src, req)
    from genai_lab.app.live_illustration.constants import CLOSED_EYES
    layout = {} if CLOSED_EYES else full_frame_layout(src.size)
    crop = plan_crop(points, src.size, alpha_full) if CLOSED_EYES else (0, 0, *src.size)
    canvas_size = tuple(layout.get("canvas_size", (CW, CH)))
    left, top, width, height = crop
    box = tuple(int(round(v)) for v in (left, top, left + width, top + height))
    canvas = src.crop(box).resize(canvas_size, Image.LANCZOS)
    alpha = cv2.resize(alpha_full[box[1]:box[3], box[0]:box[2]], canvas_size, interpolation=cv2.INTER_LINEAR)
    canvas.save(d / "crop.png")
    np.save(d / "alpha.npy", alpha.astype(np.float32))
    rgb = np.asarray(canvas).astype(np.float32) / 255
    face = to_canvas(points[F:F + 68], crop, canvas_size[0])
    sh = to_canvas(points[[2, 5]], crop, canvas_size[0])
    fw = float(face[:17, 0].max() - face[:17, 0].min())
    cx = float(face[30, 0])
    chin_y = float(face[8, 1])
    eye_y = float(face[36:48, 1].mean())
    brow_y = float(face[17:27, 1].min())
    shoulder_y = float(sh[:, 1].mean())
    W, H = canvas_size
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    fg = alpha > 0.5
    body = alpha > 0.02

    hsv = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hue, sat, val = hsv[..., 0] * 2, hsv[..., 1] / 255, hsv[..., 2] / 255
    skin = (hue < 40) & (sat > 0.08) & (sat < 0.65) & (val > 0.45)
    hull = cv2.convexHull(np.vstack([face[:17], face[17:27] - [0, 0.12 * fw]]).astype(np.int32))
    face_hull = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(face_hull, hull, 1)

    parts = parts_cpu((rgb * 255).astype(np.uint8), req)
    np.save(d / "eyes-mask.npy", parts["eyes"])
    np.save(d / "hair-mask.npy", parts["hair"])
    np.save(d / "face-mask.npy", parts["face"] | parts["eyes"] | parts["nose"] | parts["mouth"])

    # 머리카락(뿌리 0 → 끝 1)
    hair = cv2.morphologyEx((parts["hair"] & body).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    head_parts = np.zeros((H, W), bool)
    for name in ("hair", "headwear", "face", "eyes", "eyewear", "ears", "earwear", "nose", "mouth"):
        head_parts |= parts[name]

    pivot = np.array([cx, eye_y - 0.35 * fw])
    n_c, lab, _, cen = cv2.connectedComponentsWithStats(hair.astype(np.uint8))
    far = [j for j in range(1, n_c) if np.hypot(*(cen[j] - pivot)) > 2.3 * fw]       # 옷 위 오검출 조각
    hair &= ~np.isin(lab, far)
    head_parts &= ~np.isin(lab, far)
    ramp = np.clip((np.hypot(xs - pivot[0], ys - pivot[1]) - 0.75 * fw) / (1.5 * fw), 0, 1) ** 1.3
    hair_w = np.clip(cv2.GaussianBlur(hair.astype(np.float32) * ramp, (0, 0), 0.07 * fw) * 1.4, 0, 1) * body

    # 장신구: 머리 장식은 주변 머리카락과 같이, 귀걸이는 진자
    clip_w = np.zeros((H, W), np.float32)
    ear_w = np.zeros((H, W), np.float32)
    ear_pivots = []
    near_head = np.hypot(xs - cx, ys - eye_y) < 2.2 * fw
    for kind in ("headwear", "earwear"):
        n_a, lab_a, st_a, _ = cv2.connectedComponentsWithStats((parts[kind] & near_head).astype(np.uint8))
        for j in range(1, n_a):
            area = st_a[j, cv2.CC_STAT_AREA]
            if area < 30 or area > (0.6 * fw) ** 2:
                continue

            comp = lab_a == j
            if kind == "headwear":
                ring = (cv2.dilate(comp.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~comp
                clip_w[comp] = float(np.percentile(hair_w[ring], 75)) if ring.any() else 0.0
            else:
                top_y, hgt = st_a[j, cv2.CC_STAT_TOP], max(st_a[j, cv2.CC_STAT_HEIGHT], 4)
                grow = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                ear_w = np.maximum(
                    ear_w, cv2.GaussianBlur((grow * np.clip((ys - top_y) / hgt, 0, 1)).astype(np.float32), (0, 0), 1.0)
                )
                ear_pivots.append([float(xs[comp].mean()), float(top_y)])

    if clip_w.any():
        near_clip = cv2.dilate((clip_w > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        hair_w = np.maximum(hair_w, np.where(near_clip, np.maximum(clip_w, cv2.GaussianBlur(clip_w, (0, 0), 2.0)), 0)) * body

    # 고개·숨
    neck = np.array([cx, chin_y + 0.12 * fw], np.float32)
    head_w = np.clip(cv2.GaussianBlur(np.maximum(head_parts.astype(np.float32), np.clip(hair_w * 3, 0, 1)), (0, 0), 0.06 * fw), 0, 1) * body
    breath_w = (np.clip((H - ys) / max(H - shoulder_y, 1), 0, 1) ** 1.2).astype(np.float32)

    # 옷자락: 윗옷 중 어깨 아래·몸 중심에서 먼 쪽(팔 제외)
    arms = cv2.dilate(parts["handwear"].astype(np.uint8), np.ones((int(0.15 * fw) | 1,) * 2, np.uint8)) > 0
    down = np.clip((ys - (shoulder_y + 0.3 * fw)) / max(H - shoulder_y, 1), 0, 1) ** 1.5
    side = np.clip((np.abs(xs - cx) - 0.9 * fw) / fw, 0, 1)
    cloth_w = cv2.GaussianBlur((parts["topwear"] & ~arms).astype(np.float32) * down * side, (0, 0), 0.08 * fw)
    cloth_w = np.clip(cloth_w * body * (~arms) * 1.5, 0, 1)

    # 눈(부위 분할 → 실패하면 얼굴 안 덩어리 → 그래도 실패하면 관절 점)
    eye_list = []
    for outer_i, inner_i, ups, downs in ((36, 39, (37, 38), (40, 41)), (45, 42, (44, 43), (47, 46))):
        o, i = face[outer_i], face[inner_i]
        ew = float(np.hypot(*(o - i)))
        cy = float(face[list(ups) + list(downs), 1].mean())
        guess = dict(outer=(float(o[0]), float(o[1])), inner=(float(i[0]), float(i[1])),
                     top=int(round(min(float(face[list(ups), 1].min()), cy - 0.42 * ew))),
                     bottom=int(round(max(float(face[list(downs), 1].max()), cy + 0.36 * ew))))
        e = eye_from_parts(guess, parts["eyes"], fw, cx) or refine_eye(guess, fg, skin, fw, cx, face_hull) or guess
        e["outer"] = [int(round(v)) for v in e["outer"]]
        e["inner"] = [int(round(v)) for v in e["inner"]]
        eye_list.append(e)

    # 앞머리: 이마 쪽만 아주 작게, 눈·눈썹 바로 위는 0
    bangs = parts["hair"] & (ys > brow_y - 0.9 * fw) & (ys < eye_y + 0.2 * fw) & (np.abs(xs - cx) < 0.75 * fw)
    guard = np.zeros((H, W), np.uint8)
    for e in eye_list:
        ex0, ex1 = sorted((e["outer"][0], e["inner"][0]))
        eh = e["bottom"] - e["top"]
        cv2.rectangle(
            guard,
            (ex0 - int(0.15 * fw), int(brow_y - 0.08 * fw)),
            (ex1 + int(0.15 * fw), int(e["bottom"] + 0.3 * eh)),
            1,
            -1
        )

    guard = cv2.GaussianBlur(guard.astype(np.float32), (0, 0), 0.06 * fw)
    bang_ramp = np.clip((ys - (brow_y - 0.75 * fw)) / (0.6 * fw), 0, 1)
    bang_w = cv2.GaussianBlur((bangs * bang_ramp).astype(np.float32), (0, 0), 0.05 * fw)
    bang_w = np.clip(bang_w * (1 - np.clip(guard * 1.5, 0, 1)), 0, 1) * body

    np.savez_compressed(d / "weights.npz", hair=hair_w.astype(np.float32), head=head_w.astype(np.float32), breath=breath_w,
                        cloth=cloth_w.astype(np.float32), bangs=bang_w.astype(np.float32), ear=ear_w,
                        ear_pivots=np.array(ear_pivots, np.float32).reshape(-1, 2), neck=neck)
    plan = dict(crop=list(box), face_width=fw, face_cx=cx, eye_y=eye_y, shoulder_y=shoulder_y, eyes=eye_list,
                neck=neck.tolist(), output_scale=output_scale(box[2] - box[0]))
    if layout:
        plan.update(layout, output_scale=1.0)

    (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    check = (rgb * 255).astype(np.uint8).copy()
    check[hair] = (check[hair] * 0.4 + np.array([0, 255, 0]) * 0.6).astype(np.uint8)
    for e in eye_list:
        cv2.rectangle(
            check,
            (min(e["outer"][0], e["inner"][0]), e["top"]),
            (max(e["outer"][0], e["inner"][0]), e["bottom"]),
            (255, 0, 0),
            1
        )

    heat = cv2.applyColorMap((np.maximum(np.maximum(hair_w, cloth_w), bang_w) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    Image.fromarray(np.hstack([check, heat])).save(d / "masks-check.png")
    return plan
