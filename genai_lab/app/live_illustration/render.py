"""그리기 단계(CPU): 준비 결과 + 감은 눈 → 반복 영상(live.mp4, live.gif).

움직임은 720 캔버스에서 계산하고, 원본 픽셀이 충분하면(plan.output_scale > 1) 원본 해상도 그림을 옮긴다.
영상 묶기는 ffmpeg가 있으면 H.264, 없으면 OpenCV(mp4v)로 하고 GIF는 Pillow로 만든다(설치본 대비).
"""
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from genai_lab.app.live_illustration import constants as C


def loop_seconds(requested):
    """5초 단위로 맞춘다(이음매 없는 반복)."""
    return max(C.BASE_SECONDS, round(float(requested) / C.BASE_SECONDS) * C.BASE_SECONDS)


def blink_starts(seconds):
    base = C.BASE_SECONDS
    return tuple(base * k + t for k in range(int(seconds / base)) for t in C.BLINK_PATTERNS[k % len(C.BLINK_PATTERNS)])


def is_closed(t, starts, fps=C.FPS):
    """t초에 눈을 감고 있는가(깜빡임 시작부터 감은 프레임 수만큼)."""
    return any(0 <= int(round((t - s) * fps)) < C.BLINK_HOLD_FRAMES for s in starts)


def render(directory, seconds=C.BASE_SECONDS, cancelled=lambda: False):
    d = Path(directory)
    req = json.loads((d / "request.json").read_text(encoding="utf-8"))
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    wts = np.load(d / "weights.npz")
    hair_w, head_w, breath_w = wts["hair"], wts["head"], wts["breath"]
    cloth_w, bang_w, ear_w, ear_pivots, neck = wts["cloth"], wts["bangs"], wts["ear"], wts["ear_pivots"], wts["neck"]
    rgb = np.asarray(Image.open(d / "crop.png").convert("RGB")).astype(np.float32) / 255
    alpha = np.load(d / "alpha.npy")
    H, W = alpha.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    fw, cx = plan["face_width"], plan["face_cx"]
    s = fw / C.FACE_SCALE_REF
    S = float(plan.get("output_scale", 1.0))
    ow, oh = int(round(C.OUT_W * S)), int(round(C.OUT_H * S)) // 2 * 2
    box = plan["crop"]
    full_frame = plan.get("framing") == "source_full"
    if full_frame:
        ow, oh = plan["output_size"]

    edge_weight = np.clip(np.minimum.reduce([xs, ys, W - 1 - xs, H - 1 - ys]) / max(8.0, fw * 0.25), 0, 1)

    hole = cv2.dilate((alpha > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8))
    background = cv2.inpaint((rgb * 255).astype(np.uint8), hole * 255, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255
    premul = np.dstack([rgb * alpha[..., None], alpha]).astype(np.float32)
    closed_path = d / "closed.png"
    use_closed = C.CLOSED_EYES and closed_path.exists()      # 깜빡임이 꺼져 있으면 예전 작업 폴더에 closed.png가 있어도 쓰지 않는다
    closed_img = np.asarray(Image.open(closed_path).convert("RGB")).astype(np.float32) / 255 if use_closed else None
    closed = np.dstack([closed_img * alpha[..., None], alpha]).astype(np.float32) if closed_img is not None else None
    if S > 1:
        src = Image.open(req["image"]).convert("RGB")
        Wh, Hh = int(round(W * S)), int(round(H * S))
        rgb_hi = np.asarray(src.crop(tuple(box)).resize((Wh, Hh), Image.LANCZOS)).astype(np.float32) / 255
        alpha_hi = cv2.resize(alpha, (Wh, Hh), interpolation=cv2.INTER_LINEAR)
        hole_hi = cv2.dilate((alpha_hi > 0.02).astype(np.uint8), np.ones((int(15 * S) | 1,) * 2, np.uint8))
        background = cv2.inpaint((rgb_hi * 255).astype(np.uint8), hole_hi * 255, int(9 * S), cv2.INPAINT_TELEA).astype(np.float32) / 255
        premul = np.dstack([rgb_hi * alpha_hi[..., None], alpha_hi]).astype(np.float32)
        if closed_img is not None:                          # 원본 고해상도 + 바뀐 눈 부분만 키워 더함
            hi = np.clip(rgb_hi + cv2.resize(closed_img - rgb, (Wh, Hh), interpolation=cv2.INTER_CUBIC), 0, 1)
            closed = np.dstack([hi * alpha_hi[..., None], alpha_hi]).astype(np.float32)

        ysh, xsh = np.mgrid[0:Hh, 0:Wh].astype(np.float32)

    seconds = loop_seconds(seconds)
    starts = blink_starts(seconds)
    centre = np.array([W / 2, H / 2 - 8])

    def cam(ccx, ccy, z):
        if full_frame:
            # 전체 원본을 담는다. 얼굴 중심 이동이나 확대를 적용하지 않는다.
            return np.array([[ow / (W * S), 0, 0], [0, oh / (H * S), 0]], np.float32)

        return np.array([[z, 0, ow / 2 - z * S * ccx], [0, z, oh / 2 - z * S * ccy]], np.float32)

    def frame(t):
        ph = 2 * np.pi * t / C.BASE_SECONDS
        dy = -C.BREATH_PX * s * np.sin(2 * ph) * breath_w
        sway = np.sin(ph + ys / (1.1 * fw)) + 0.35 * np.sin(2 * ph + 1.3 + ys / (0.72 * fw))
        dx = C.HAIR_PX * s * hair_w * sway
        dy = dy + C.HAIR_LIFT_PX * s * hair_w * np.sin(ph + 0.8)
        dx = dx + C.BANGS_PX * s * bang_w * np.sin(ph + 1.2)
        dx = dx + C.CLOTH_PX * s * cloth_w * np.sin(ph + 0.5 + ys / (1.6 * fw)) * np.sign(xs - cx)
        if len(ear_pivots):
            ea = np.deg2rad(C.EARRING_DEG[0]) * np.sin(ph + 0.2) + np.deg2rad(C.EARRING_DEG[1]) * np.sin(2 * ph + 1.0)
            for pv in ear_pivots:
                rxe, rye = xs - pv[0], ys - pv[1]
                near = np.hypot(rxe, rye) < 0.6 * fw
                dx = dx + ear_w * near * (rxe * np.cos(ea) - rye * np.sin(ea) - rxe)
                dy = dy + ear_w * near * (rxe * np.sin(ea) + rye * np.cos(ea) - rye)

        ang = np.deg2rad(C.HEAD_TILT_DEG) * np.sin(ph + 0.9)
        rx, ry = xs - neck[0], ys - neck[1]
        dx = dx + head_w * (rx * np.cos(ang) - ry * np.sin(ang) - rx)
        dy = dy + head_w * (rx * np.sin(ang) + ry * np.cos(ang) - ry)
        if full_frame:
            dx, dy = dx * edge_weight, dy * edge_weight

            # 원본 가장자리에서 바깥 픽셀을 읽어 생기는 손발 잘림을 막는다.
            dx = np.clip(dx, xs - (W - 1), xs)
            dy = np.clip(dy, ys - (H - 1), ys)

        layer = closed if (closed is not None and is_closed(t, starts)) else premul
        if S > 1:
            dxh = cv2.resize(dx.astype(np.float32), (Wh, Hh)) * S
            dyh = cv2.resize(dy.astype(np.float32), (Wh, Hh)) * S
            moved = cv2.remap(
                layer, xsh - dxh, ysh - dyh, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
        else:
            moved = cv2.remap(layer, (xs - dx).astype(np.float32), (ys - dy).astype(np.float32), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        zoom = C.ZOOM[0] + C.ZOOM[1] * np.sin(ph - np.pi / 2)
        ccx = centre[0] + C.CAMERA_DRIFT[0] * np.sin(ph)
        ccy = centre[1] - C.CAMERA_DRIFT[1] * np.sin(ph + 0.6)
        bz = 1.0 + (zoom - 1.0) * C.BACKGROUND_FOLLOW + 0.01
        bcx, bcy = centre + C.BACKGROUND_FOLLOW * (np.array([ccx, ccy]) - centre)
        fgv = cv2.warpAffine(moved, cam(ccx, ccy, zoom), (ow, oh), flags=cv2.INTER_LINEAR, borderValue=0)
        bgv = cv2.warpAffine(
            background, cam(bcx, bcy, bz), (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        a = fgv[..., 3:4]
        return (np.clip(fgv[..., :3] + bgv * (1 - a), 0, 1) * 255 + 0.5).astype(np.uint8)

    suffix = "" if seconds == C.BASE_SECONDS else f"-{int(seconds)}s"
    frames_dir = d / f"frames{suffix}"
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir()
    n = int(C.FPS * seconds)
    for k in range(n):
        if cancelled():
            raise RuntimeError("cancelled")

        Image.fromarray(frame(k / C.FPS)).save(frames_dir / f"{k:04d}.png")

    mp4, gif = d / f"live{suffix}.mp4", d / f"live{suffix}.gif"
    encode(frames_dir, n, mp4, gif, (ow, oh))
    return dict(mp4=mp4.name, gif=gif.name, seconds=seconds, size=[ow, oh], frames=n, closed_eyes=closed is not None,
                framing=plan.get("framing", "legacy_portrait"), source_size=plan.get("source_size"),
                camera_motion=not full_frame)


def encode(frames_dir, n, mp4, gif, size):
    ff = shutil.which("ffmpeg")
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(C.FPS), "-i", str(frames_dir / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(mp4)], check=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(C.FPS), "-i", str(frames_dir / "%04d.png"), "-vf",
                        "fps=12,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=sierra2_4a",
                        "-loop", "0", str(gif)], check=True)
        return "ffmpeg"

    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), C.FPS, tuple(size))
    frames = []
    for k in range(n):
        img = Image.open(frames_dir / f"{k:04d}.png").convert("RGB")
        writer.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        if k % 2 == 0:
            frames.append(img.resize((480, int(480 * img.height / img.width)), Image.LANCZOS).quantize(colors=192))

    writer.release()
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=int(2000 / C.FPS), loop=0)
    return "opencv"
