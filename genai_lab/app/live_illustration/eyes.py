"""감은 눈: FLUX로 그리기(GPU) + 자동 검사·다시 뽑기, 그리고 눈 주변에만 붙이기(CPU).

검사(태그 모델, 원본 대비): 덜 감김·윙크·눈물·손·웃는 눈(얼굴만 잘라 ^_^). 통과 2장 중 볼에 새 무늬가 적은 쪽.
옅은 줄은 기준값으로 판정할 수 없어(실험 11/08) 지시문으로 막고 같은 캐릭터 후보끼리 비교한다.
붙이기: 원본에 맞춰 정렬(전체 변환 + 광학 흐름) → 눈썹 아래 타원(머리카락 제외, 다시 그린 속눈썹·원래 눈 자리는 포함,
얼굴 윤곽 안) → 둘레 피부로 색 보정 → 다중 대역 합성 → 눈꺼풀 피부 톤을 바깥 피부에 맞춤.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from genai_lab.app.live_illustration.constants import CH, CW, MEMORY_CAP_GIB

W3 = np.array([0.299, 0.587, 0.114], np.float32)
SEEDS = (42, 43, 44, 45, 46, 47, 48)
WANT_PASSES = 2
KEEP = ("Keep everything else exactly the same: the same face shape, eyebrows, hair and bangs, mouth and expression, "
        "clothes, pose, background, colours, line art and lighting.")
TEAR_TAGS = ("tears", "crying", "happy_tears", "streaming_tears")
HAND_TAGS = (
    "hand_up", "hands_up", "hand_on_own_face", "hand_on_own_head", "hand_in_own_hair", "covering_eyes", "covering_face"
)
FACE_HAPPY_LIMIT = 0.10


def closed_prompt(trigger):
    return (f"{trigger} The character gently closes both eyes as in a natural blink: each closed eye is drawn as a "
            f"downward-curving eyelid line (a soft U shape) with dark eyelashes hanging down from it, not upward happy arcs. "
            f"No tears, no lines or streaks under the eyes, clean cheeks, no hands near the face. {KEEP}").strip()


# ---------------- 검사(순수 계산) ----------------

def evaluate(orig_scores, new_scores, face_scores=None):
    """태그 점수(상반신 원본·다시 그림, 얼굴만 자른 다시 그림) → 실패 이유 목록. 빈 목록이면 통과."""
    o, n, f = orig_scores, new_scores, face_scores or {}
    rise = lambda tags: max(n.get(t, 0.0) - o.get(t, 0.0) for t in tags)
    reasons = []
    if n.get("closed_eyes", 0.0) < 0.6:
        reasons.append(f"덜 감김(closed_eyes {n.get('closed_eyes', 0.0):.2f})")
    if n.get("one_eye_closed", 0.0) > 0.3:
        reasons.append(f"윙크({n['one_eye_closed']:.2f})")
    if rise(TEAR_TAGS) > 0.3:
        reasons.append(f"눈물(+{rise(TEAR_TAGS):.2f})")
    if rise(HAND_TAGS) > 0.35:
        reasons.append(f"손(+{rise(HAND_TAGS):.2f})")
    if f.get("^_^", 0.0) > FACE_HAPPY_LIMIT or n.get("^_^", 0.0) > 0.3:
        reasons.append(f"웃는 눈(^_^ {max(f.get('^_^', 0.0), n.get('^_^', 0.0)):.2f})")

    return reasons


def face_box(plan):
    """원본 좌표의 얼굴 상자(눈 위치 기준)."""
    xs = [x for e in plan["eyes"] for x in (e["outer"][0], e["inner"][0])]
    fw = plan["face_width"]
    cx = (min(xs) + max(xs)) / 2
    cy = sum(e["top"] + e["bottom"] for e in plan["eyes"]) / 4
    l, t, r, _ = plan["crop"]
    s = (r - l) / CW
    return tuple(
        int(v)
        for v in (l + (cx - 0.9 * fw) * s, t + (cy - 0.7 * fw) * s, l + (cx + 0.9 * fw) * s, t + (cy + 1.1 * fw) * s)
    )


def to_canvas(img, crop):
    l, t, r, b = crop
    return np.asarray(img.convert("RGB").crop((l, t, r, b)).resize((CW, CH), Image.LANCZOS)).astype(np.float32) / 255


def eye_zone(plan, shape):
    zone = np.zeros(shape, np.uint8)
    for e in plan["eyes"]:
        x0, x1 = sorted((e["outer"][0], e["inner"][0]))
        ew, hh = x1 - x0, e["bottom"] - e["top"]
        cv2.ellipse(
            zone,
            (int((x0 + x1) / 2), int((e["top"] + e["bottom"]) / 2)),
            (int(0.62 * ew), int(0.8 * hh)),
            0,
            0,
            360,
            1,
            -1
        )

    return zone


def cheek_lines(plan, orig, red, hair=None):
    """볼(아래 눈꺼풀 아래)에 새로 생긴 가는 무늬 양(두 눈 중 큰 값). 같은 그림 후보끼리 비교할 때만 쓴다."""
    lo, lr = orig @ W3, red @ W3
    H, W = lo.shape
    vals = []
    for e in plan["eyes"]:
        x0, x1 = sorted((e["outer"][0], e["inner"][0]))
        ew, h = x1 - x0, e["bottom"] - e["top"]
        sig = max(1.5, 0.04 * h)
        hp = lambda L: cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), sig)), (0, 0), 2.0)
        reg = np.zeros((H, W), bool)
        reg[min(H, int(e["bottom"] + 0.2 * h)):min(H, int(e["bottom"] + 1.1 * h)), max(0, int(x0 - 0.1 * ew)):min(W, int(x1 + 0.1 * ew))] = True
        if hair is not None:
            reg &= cv2.dilate(hair.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0

        reg &= lo > 0.25
        vals.append(float(((hp(lr) - hp(lo)) > 0.012)[reg].mean()) if reg.sum() >= 50 else 0.0)

    return max(vals)


# ---------------- 정렬·붙이기(CPU) ----------------

def align_to(orig, edited, zone):
    """다시 그린 그림을 원본 모양에 맞춰 휜다: 전체 변환(눈 자리 제외) → 광학 흐름(눈 자리는 주변에서 메움)."""
    g0 = cv2.cvtColor((orig * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor((edited * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        a0 = cv2.resize(g0, None, fx=0.5, fy=0.5).astype(np.float32)
        a1 = cv2.resize(g1, None, fx=0.5, fy=0.5).astype(np.float32)
        m = cv2.resize((zone == 0).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
        _, warp = cv2.findTransformECC(
            a0, a1, warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), m, 5
        )
        warp[:, 2] /= 0.5
        edited = cv2.warpAffine(edited, warp, (g0.shape[1], g0.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
        g1 = cv2.cvtColor((edited * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    except cv2.error:
        pass

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g0, g1, None)
    known = (zone == 0).astype(np.float32)
    f, w = flow * known[..., None], known.copy()
    fill = flow
    for _ in range(60):
        f = cv2.GaussianBlur(f, (0, 0), 3.0)
        w = cv2.GaussianBlur(w, (0, 0), 3.0)
        fill = f / np.maximum(w[..., None], 1e-4)
        f = np.where(known[..., None] > 0, flow, fill)
        w = np.maximum(known, (w > 1e-3).astype(np.float32))
        f = f * w[..., None]

    flow = cv2.GaussianBlur(np.where(known[..., None] > 0, flow, fill), (0, 0), 2.0)
    H, W = g0.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    return cv2.remap(edited, xs + flow[..., 0], ys + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def paste_mask_and_fix(plan, orig, edited, hair, face, eye_mask):
    """붙일 자리(눈마다)와 색 보정한 다시 그린 그림."""
    H, W = orig.shape[:2]
    lum_e, lum_o = edited @ W3, orig @ W3
    out, total = orig.copy(), np.zeros((H, W), np.float32)
    for e in plan["eyes"]:
        x0, x1 = sorted((e["outer"][0], e["inner"][0]))
        ew, h = x1 - x0, e["bottom"] - e["top"]
        ell = np.zeros((H, W), np.uint8)
        cv2.ellipse(ell, (int((x0 + x1) / 2), int((e["top"] + e["bottom"]) / 2 + 0.05 * h)),
                    (int(0.84 * ew), int(0.74 * h)), 0, 0, 360, 1, -1)
        ell[:max(0, int(e["top"] - 0.08 * h))] = 0                  # 눈썹에 닿지 않게
        mask = ell.copy()
        if hair is not None:
            mask[cv2.erode(hair.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0

        near = np.zeros((H, W), bool)
        near[int(e["top"]):int(e["bottom"] + 0.25 * h), max(0, int(x0 - 0.12 * ew)):int(x1 + 0.12 * ew)] = True
        lash = ((lum_e < 0.33) & (ell > 0) & near).astype(np.uint8)
        mask = np.maximum(mask, cv2.dilate(lash, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) & ell)
        if eye_mask is not None:                                    # 원래 눈 자리는 반드시 덮는다(뜬 눈이 비치지 않게)
            mask = np.maximum(
                mask, cv2.dilate(eye_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) & ell
            )

        if face is not None:                                        # 얼굴 윤곽 밖은 붙이지 않음
            mask &= cv2.erode(face.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
        if n > 2:
            mask = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)

        ring = (cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) - mask).astype(np.float32)
        ring_l = lum_o[ring > 0]
        thr = min(0.45, 0.7 * float(np.median(ring_l))) if ring_l.size else 0.45
        skinny = (lum_o > thr) & (lum_e > thr)
        if hair is not None:
            skinny &= ~(cv2.dilate(hair.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)

        ring *= skinny
        sig = max(4.0, 0.25 * ew)
        corr = np.clip(cv2.GaussianBlur((orig - edited) * ring[..., None], (0, 0), sig) /
                       np.maximum(cv2.GaussianBlur(ring, (0, 0), sig)[..., None], 1e-4), -0.08, 0.08)
        a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.6)[..., None]
        out = out * (1 - a) + np.clip(edited + corr, 0, 1) * a
        total = np.maximum(total, a[..., 0])

    return out, total


def _pyramid(img, n):
    g = [img]
    for _ in range(n):
        g.append(cv2.pyrDown(g[-1]))

    lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(n)]
    return lap + [g[n]]


def seam_blend(orig, pasted, mask, levels=5):
    """다중 대역 합성: 큰 색 변화는 넓게, 가는 선은 경계에서만 바뀐다(테두리·색 계단 제거)."""
    m = np.clip(mask.astype(np.float32), 0, 1)
    la, lb = _pyramid(orig, levels), _pyramid(pasted, levels)
    gm = [m]
    for _ in range(levels):
        gm.append(cv2.pyrDown(gm[-1]))

    out = None
    for i in range(levels, -1, -1):
        layer = la[i] * (1 - gm[i][..., None]) + lb[i] * gm[i][..., None]
        out = layer if out is None else cv2.pyrUp(out, dstsize=(layer.shape[1], layer.shape[0])) + layer

    return np.clip(out, 0, 1)


def match_lid_tone(orig, out, mask, plan, hair=None):
    """눈마다 붙인 자리 피부의 Lab 평균을 바로 바깥 원본 피부 평균에 맞춘다(어두운 선은 그대로)."""
    lo = cv2.cvtColor((np.clip(orig, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lu = cv2.cvtColor((np.clip(out, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    H, W = mask.shape
    hair = np.zeros((H, W), bool) if hair is None else hair.astype(bool)
    pasted, res = mask > 0.5, lu.copy()
    for e in plan["eyes"]:
        x0, x1 = sorted((e["outer"][0], e["inner"][0]))
        h = e["bottom"] - e["top"]
        box = np.zeros((H, W), bool)
        box[max(0, int(e["top"] - 0.4 * h)):min(H, int(e["bottom"] + 0.4 * h)), max(0, x0 - 15):min(W, x1 + 16)] = True
        inner = pasted & box
        if inner.sum() < 50:
            continue

        ring = (cv2.dilate(inner.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~pasted & ~hair
        thr = 0.75 * float(np.median(lo[..., 0][ring])) if ring.any() else 150
        in_skin, out_skin = inner & ~hair & (lu[..., 0] > thr), ring & (lo[..., 0] > thr)
        if in_skin.sum() < 50 or out_skin.sum() < 50:
            continue

        delta = lo[out_skin].mean(0) - lu[in_skin].mean(0)
        w = np.clip((lu[..., 0] - (thr - 25)) / 25, 0, 1)
        soft = cv2.GaussianBlur((inner & ~hair).astype(np.float32), (0, 0), 3) * box
        res += (w * soft)[..., None] * delta

    return cv2.cvtColor(np.clip(res, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255


def compose_closed(d, full_img):
    """다시 그린 전체 그림 → 캔버스의 감은 눈 그림(closed.png)."""
    d = Path(d)
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    orig = np.asarray(Image.open(d / "crop.png").convert("RGB")).astype(np.float32) / 255
    load = lambda n: np.load(d / n) if (d / n).exists() else None
    hair, face, eye_mask = load("hair-mask.npy"), load("face-mask.npy"), load("eyes-mask.npy")
    ed = align_to(orig, to_canvas(full_img, plan["crop"]), eye_zone(plan, orig.shape[:2]))
    out, m = paste_mask_and_fix(plan, orig, ed, hair, face, eye_mask)
    out = seam_blend(orig, out, (m > 0.02).astype(np.float32))
    out = match_lid_tone(orig, out, m, plan, hair)
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(d / "closed.png")
    return float((m > 0.5).mean())


# ---------------- 그리기(GPU) ----------------

def load_pipe(req):
    import torch
    from diffusers import Flux2KleinPipeline
    from diffusers.quantizers import PipelineQuantizationConfig
    torch.cuda.set_per_process_memory_fraction(
        MEMORY_CAP_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )

    # 본체 형식은 앱의 생성 작업과 같은 규칙(genai_lab/infra/flux_model_format.py): 미리 4비트로 줄인 저장본이면 그대로 읽고,
    # 원본이면 읽으면서 줄인다. 폴더가 형식에 맞지 않으면 멈춘다(다른 방식으로 넘어가지 않는다).
    from genai_lab.infra.flux_model_format import detect_mode, require_mode
    model_format = req.get("flux_model_format") or detect_mode(req["flux_model"])
    require_mode(req["flux_model"], model_format)
    if model_format == "prequantized":
        pipe = Flux2KleinPipeline.from_pretrained(str(req["flux_model"]), torch_dtype=torch.bfloat16,
                                                  low_cpu_mem_usage=True, local_files_only=True)
    else:
        quant = PipelineQuantizationConfig(quant_backend="bitsandbytes_4bit", quant_kwargs={
            "load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16,
            "bnb_4bit_use_double_quant": True}, components_to_quantize=["transformer", "text_encoder"])
        pipe = Flux2KleinPipeline.from_pretrained(str(req["flux_model"]), torch_dtype=torch.bfloat16, quantization_config=quant,
                                                  low_cpu_mem_usage=True, local_files_only=True)

    lora = Path(req["flux_style_lora"])
    pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="style")
    pipe.set_adapters(["style"], adapter_weights=[float(req.get("style_lora_weight", 1.0))])
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    torch.cuda.reset_peak_memory_stats()
    return pipe


def draw_closed(directory, cancelled=lambda: False):
    """감은 눈을 seed 42부터 그리고 그릴 때마다 검사, 통과 2장이 모이면 멈춘다. 기록 eyes-check.json, 결과 closed-full.png."""
    import torch
    from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
    from genai_lab.core.style_redraw_flux import STYLE_LORA_TRIGGER
    d = Path(directory)
    req = json.loads((d / "request.json").read_text(encoding="utf-8"))
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    src = Image.open(req["image"]).convert("RGB")
    hair = np.load(d / "hair-mask.npy") if (d / "hair-mask.npy").exists() else None
    orig_canvas = to_canvas(src, plan["crop"])
    tagger = WdTagSession(ClothingDesignAnalysisSettings(cache_dir=Path(req["model_cache"]), local_files_only=True))
    tag = lambda img, box: dict(tagger.analyze(img.convert("RGB").crop(box)).raw_general_scores)
    orig_tags = tag(src, tuple(plan["crop"]))
    pipe = load_pipe(req)
    prompt = closed_prompt(STYLE_LORA_TRIGGER if float(req.get("style_lora_weight", 1.0)) > 0 else "")
    tried = []
    try:
        for seed in SEEDS:
            if cancelled():
                break

            img = pipe(image=[src], prompt=prompt, width=src.width, height=src.height, num_inference_steps=4, guidance_scale=1.0,
                       max_sequence_length=256, generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
            img.save(d / f"closed-s{seed}-full.png")
            reasons = evaluate(orig_tags, tag(img, tuple(plan["crop"])), tag(img, face_box(plan)))
            row = dict(seed=seed, ok=not reasons, reasons=reasons)
            if not reasons:
                red = align_to(orig_canvas, to_canvas(img, plan["crop"]), eye_zone(plan, orig_canvas.shape[:2]))
                row["cheek"] = round(cheek_lines(plan, orig_canvas, red, hair), 4)

            tried.append(row)
            if sum(r["ok"] for r in tried) >= WANT_PASSES:
                break

        peak = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    finally:
        pipe = None
        torch.cuda.empty_cache()
        if hasattr(tagger, "close"):
            tagger.close()

    if not tried:
        raise RuntimeError("cancelled")

    passes = [r for r in tried if r["ok"]]
    chosen = min(passes, key=lambda r: r["cheek"])["seed"] if passes else min(tried, key=lambda r: len(r["reasons"]))["seed"]
    Image.open(d / f"closed-s{chosen}-full.png").save(d / "closed-full.png")
    info = dict(tried=tried, chosen=chosen, needs_review=not passes, peak_reserved_gib=peak)
    (d / "eyes-check.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info
