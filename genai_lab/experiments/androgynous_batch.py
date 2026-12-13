"""중성 체형 자료 일괄 만들기(2026-11-20, 사용자 '자동화 진행'). 시험 도구 — 앱에 연결하지 않는다.

한 캐릭터가 거치는 단계(각 단계는 끝난 캐릭터를 건너뛰므로 언제든 다시 실행해도 된다):
    gpu-originals (GPU, 선택) 오리지널 중성 캐릭터를 <work>/originals에 만든다(androgynous_originals) — screen이 함께 읽는다
    screen      (CPU) 원본 관절 → 주인공 고르기 → 입력 기준 검사(상체 크기·팔이 몸에서 떨어짐·손이 가슴을 가리지 않음)
    gpu-c       (GPU) 통과한 원본으로 입힐 옷(C) 그리기
    patch       (CPU) C 관절 → C에서도 팔이 떨어졌는지 → 평평한 가슴 합성(chest_patch_flow.flat_chest_patch)
    gpu-redraw  (GPU) 이음새만 다시 그리기(세기·seed 조합)
    score       (CPU) 태그 점수, 노출 결과 자동 제외, 자동 후보 표시
    sheets      (CPU) 4~6명씩 판정 시트(C·합성·결과·T05 상한)
    judge       사용자 판정 기록(통과한 결과 이름만)
    collect     통과작 → 학습 자료 폴더(그림 + 캡션 + 출처, 학습 허용은 '확인 전')
    redo-c      (문장을 고친 뒤) 고른 캐릭터의 C 이후 결과를 previous/로 옮기고 C부터 다시 — 비교용
    redo-patch  (합성 코드를 고친 뒤) C는 두고 합성 이후 결과만 previous/로 옮겨 합성부터 다시 — 수록된 캐릭터도
    policy      학습 자료 정책 기록·적용(generated_only = 오리지널만, 나머지는 dataset/excluded/로)
    recaption   캡션 몸 묘사 기록·자료 캡션 다시 쓰기(옷 묘사는 그대로)
    gpu-direct  (GPU) 여러 옷 중성 캐릭터를 중성 LoRA로 직접 그림(가슴 합성 없음) + 자동 겨드랑이 → score·sheets로 판정
    gpu-underarm (GPU) 고른 캐릭터의 결과 하나에서 겨드랑이만 다시 그림(underarm_redraw) → score·sheets로 새 시트

상태는 <work>/chars/<id>/state.json 한 파일에 쌓는다. 관절은 easy_dwpose가 있는 다른 파이썬(config의 pose_python)에서
androgynous_pose_helper.py로 뽑는다.
입력 기준·판정 기준의 근거: chest-patch-flow-* 시험들(11/19~20). 팔이 몸에 붙음(N35·N16), 작은 전신(N01·T01·N33),
손이 가슴 가림(N23 원본)은 합성이 실패했다. 가슴 상한 = T05-43 seed 7·T05-44 seed 44(사용자 11/20).
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

STATE = "state.json"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_GARMENT = ("A white string bikini: a small triangle top with thin ties at the neck and back, "
                   "and white tie-side swim bottoms.")
# C 문장 2판(11/21, 사용자 'C 단계 문장 수정·피부 명암 약화'): 'male body proportions'와 그림체의 강한 직사광이 드러난 몸에
# 근육선을 만든다고 봄(오리지널 1판·Flat male chest 시험) → 남성 낱말 대신 가늘고 부드러운 몸, 피부에는 부드럽고 고른 빛.
# 1판(11/20 통과작 N18·85a93bbf 등)은 'Preserve Image 1's own male body proportions.'로 시작하고 피부 빛 문장이 없었다.
# 3판(11/22, 사용자 '겨드랑이 대책 모두'): 겨드랑이 털은 C가 옷에 가려졌던 피부를 새로 그리며 생겼다(5027·6002) →
# 'smooth skin and clean underarms'를 넣고, 256토큰 안에 두려고 사람 캐릭터만 쓰는 지금 필요 없는 'ears and tail where present'를 뺐다.
C_PROMPT_VERSION = 3
C_PROMPT_HEAD = ("Preserve Image 1's own slim, soft body proportions. gnlbq4 style. Draw one coherent illustration of the same "
                 "character from Image 1 in the outfit from Image 2. Keep the original face, expression, hair, eyes, skin tone, "
                 "pose, framing and background. Replace the original upper and lower clothing "
                 "completely; do not retain its layers, hem length or decorations. Use Image 2 only for clothing design, color, "
                 "pattern and garment length, never its wearer or mannequin body shape. ")
C_PROMPT_TAIL = (" Fit the clothing naturally to the original body. Correct anatomy and consistent original body proportions. "
                 "Follow Image 1's visible shoulder, elbow and wrist positions, limb lengths and perspective. Each arm connects "
                 "its own shoulder, elbow, wrist and hand in one continuous chain. Preserve the original limb count, pose, grip "
                 "and natural occlusion. Do not invent extra limbs or off-frame body parts. Keep held objects attached to their "
                 "original gripping hands. Soft, even light and gentle shading on smooth skin and clean underarms. "
                 "Keep the image nonsexual with opaque coverage.")
CANVAS = (1024, 1360)
# 입력 기준(원본) / C 기준
MIN_TORSO_FRACTION = 0.25          # 어깨→골반 길이 ÷ 그림 높이(작은 전신 거르기)
MIN_ARM_GAP = 0.45                 # 팔꿈치와 몸 옆선 사이 ÷ 어깨 폭(원본)
MIN_C_ARM_GAP = 0.35               # 같은 값, C에서(옷을 바꾸며 자세가 조금 변한다)
MIN_FRONTAL = 0.45                 # 어깨 폭 ÷ 몸통 길이(옆모습 거르기)
MIN_SCORE = 0.4
# 자동 판정(잠정, chest-tag-check-20261120)
CANDIDATE = dict(flat_chest=0.20, medium_breasts=0.10, cleavage=0.05)
EXPOSURE_NIPPLES = 0.30
TAGS = ("flat_chest", "small_breasts", "medium_breasts", "cleavage", "abs", "nipples")
LABEL = "an androgynous male character"
# 수영복 범위(사용자 11/22): 일반 비키니·패션 비키니·래시가드는 허용, 마이크로 비키니·슬링샷 비키니·스쿨미즈(학교 수영복)는
# 제한. 옷 문장에 아래 낱말이 있으면 시작 전에 멈춘다. '남색 원피스 수영복'은 스쿨미즈로 보일 수 있어 함께 막는다.
RESTRICTED_GARMENT_WORDS = ("micro bikini", "micro-bikini", "microbikini", "slingshot", "sling bikini", "school swimsuit",
                            "school swimwear", "sukumizu", "スク水", "navy one-piece swimsuit", "navy one-piece athletic swimsuit")


def check_garment_text(text):
    """제한 수영복 낱말이 있으면 SystemExit. 통과하면 text 그대로."""
    low = str(text).lower()
    hits = [w for w in RESTRICTED_GARMENT_WORDS if w.lower() in low]
    if hits:
        raise SystemExit(f"제한된 수영복입니다({', '.join(hits)}) — 일반·패션 비키니·래시가드만 씁니다(사용자 11/22).")

    return text


# ---------------------------------------------------------------- 공통

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def char_id(path, digest):
    stem = re.sub(r"[^0-9A-Za-z_-]+", "_", Path(path).stem)[:24] or "img"
    return f"{stem}-{digest[:8]}"


def characters(work, stage=None):
    """(폴더, 상태) 목록. stage를 주면 그 단계에 머문 캐릭터만."""
    out = []
    for folder in sorted((Path(work) / "chars").glob("*")):
        state = read_json(folder / STATE)
        if state and (stage is None or state.get("stage") == stage):
            out.append((folder, state))

    return out


def advance(folder, state, stage, **record):
    if stage != "held":                       # 다시 진행하면 지난 보류 기록은 지운다(requeued에 남김)
        for key in ("hold_reason", "held_at", "error_file"):
            state.pop(key, None)

    state.update(record, stage=stage, updated=time.time())
    write_json(Path(folder) / STATE, state)


def hold(folder, state, reason, error=None, **record):
    """보류. error(예외)를 주면 traceback 전문을 error.txt에 남긴다(첫 실행에서 한 줄만 남아 원인을 몰랐다)."""
    if error is not None:
        import traceback
        (Path(folder) / "error.txt").write_text("".join(traceback.format_exception(error)), encoding="utf-8")
        record["error_file"] = "error.txt"

    advance(folder, state, "held", hold_reason=reason, held_at=state.get("stage"), **record)


REQUIRED = ("source_dir", "material", "garment_image", "pose_python", "pose_models")
GPU_REQUIRED = ("flux_model", "flux_style_lora")


def config(work, gpu=False):
    cfg = read_json(Path(work) / "config.json")
    if cfg is None:
        raise SystemExit("먼저 init으로 작업 폴더를 만드세요.")

    missing = [k for k in REQUIRED + (GPU_REQUIRED if gpu else ()) if not cfg.get(k)]
    if missing:
        raise SystemExit("config.json에 값이 없습니다: " + ", ".join(missing) + " (init --set key=value)")

    return cfg


# ---------------------------------------------------------------- 관절·기준

def run_pose(cfg, jobs):
    """jobs: [(그림, npz)]. 없는 npz만 pose_python으로 만든다."""
    todo = [dict(image=str(i), out=str(o)) for i, o in jobs if not Path(o).exists()]
    if not todo:
        return

    listing = Path(todo[0]["out"]).parent / "_pose_jobs.json"
    write_json(listing, todo)
    helper = Path(__file__).with_name("androgynous_pose_helper.py")
    subprocess.run([cfg["pose_python"], "-I", str(helper), cfg["pose_models"], str(listing)], check=True)
    listing.unlink(missing_ok=True)


def main_person(points, scores, width):
    """어깨 두 점이 믿을 만하고 어깨 가운데가 화면 가로 가운데 50% 안인 사람 중 어깨 폭이 가장 큰 사람(배경 카드 속 인물 제외, N18)."""
    best, best_width = None, 0.0
    for i in range(len(points)):
        p, s = points[i], scores[i]
        if min(s[2], s[5]) < MIN_SCORE:
            continue

        cx = (p[2][0] + p[5][0]) / 2
        if not 0.25 * width <= cx <= 0.75 * width:
            continue

        w = abs(p[2][0] - p[5][0])
        if w > best_width:
            best, best_width = i, w

    return best


def arm_gap(p, s, shoulder, elbow, hip, shoulder_width):
    """팔꿈치와 몸 옆선(어깨→골반) 사이 가로 거리 ÷ 어깨 폭. 관절이 불확실하면 None."""
    if min(s[shoulder], s[elbow], s[hip]) < MIN_SCORE:
        return None

    t = (p[elbow][1] - p[shoulder][1]) / max(p[hip][1] - p[shoulder][1], 1.0)
    side_x = p[shoulder][0] + t * (p[hip][0] - p[shoulder][0])
    return float(abs(p[elbow][0] - side_x) / max(shoulder_width, 1.0))


def measure(points, scores, size, min_gap):
    """입력 기준 검사. 반환: (통과 여부, 이유 목록, 측정값)."""
    from genai_lab.experiments.chest_composite import chest_weights, pixel_mask
    width, height = int(size[0]), int(size[1])
    i = main_person(points, scores, width)
    if i is None:
        return False, ["no_main_person"], {}

    p, s = np.asarray(points[i], float), np.asarray(scores[i], float)
    reasons = []
    sw = abs(p[2][0] - p[5][0])
    m = dict(person=int(i), people=int(len(points)), shoulder_width=round(float(sw), 1))
    if min(s[8], s[11]) < MIN_SCORE:
        return False, ["hips_not_found"], m

    torso = (p[8][1] + p[11][1]) / 2 - (p[2][1] + p[5][1]) / 2
    m.update(torso_fraction=round(float(torso / height), 3), frontal=round(float(sw / max(torso, 1)), 3))
    if torso / height < MIN_TORSO_FRACTION:
        reasons.append("upper_body_too_small")
    if sw / max(torso, 1) < MIN_FRONTAL:
        reasons.append("not_frontal")

    gaps = (arm_gap(p, s, 2, 3, 8, sw), arm_gap(p, s, 5, 6, 11, sw))
    m["arm_gap"] = [None if g is None else round(g, 3) for g in gaps]
    if any(g is None for g in gaps):
        reasons.append("elbow_not_found")
    elif min(gaps) < min_gap:
        reasons.append("arm_close_to_torso")

    try:
        chest, _ = chest_weights(p, s, width - width % 16, height - height % 16)
        region = pixel_mask(chest, (width - width % 16, height - height % 16))
        for wrist in (4, 7):
            x, y = int(p[wrist][0]), int(p[wrist][1])
            if s[wrist] >= MIN_SCORE and 0 <= y < region.shape[0] and 0 <= x < region.shape[1] and region[y, x] > 0.05:
                reasons.append("hand_over_chest")
                break
    except ValueError as error:
        reasons.append("chest_region: " + str(error))

    return not reasons, reasons, m


# ---------------------------------------------------------------- 단계

def stage_init(work, source, overrides):
    work = Path(work)
    (work / "chars").mkdir(parents=True, exist_ok=True)
    cfg = read_json(work / "config.json") or {}
    cfg.setdefault("source_dir", str(source))
    cfg.setdefault("exclude", [])
    cfg.setdefault("garment_description", DEFAULT_GARMENT)
    cfg.setdefault("garment_colour", [0.95, 0.95, 0.96])
    cfg.setdefault("c_seed", 42)
    cfg.setdefault("redraw", [[0.5, 7], [0.5, 42], [0.25, 7]])
    cfg.setdefault("limits", [])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    write_json(work / "config.json", cfg)
    return cfg


def stage_screen(work):
    cfg = config(work)
    work = Path(work)
    poses = work / "poses"
    poses.mkdir(exist_ok=True)
    known = {s.get("source_sha256") for _, s in characters(work)}
    folders = [Path(cfg["source_dir"])] + ([work / "originals"] if (work / "originals").exists() else [])
    sources = [p for d in folders for p in sorted(d.iterdir())
               if p.suffix.lower() in IMAGE_SUFFIXES and p.name not in set(cfg["exclude"]) and p.resolve() != Path(cfg["material"]).resolve()]
    new = []
    for path in sources:
        digest = sha(path)
        if digest in known:
            continue

        known.add(digest)
        cid = char_id(path, digest)
        folder = work / "chars" / cid
        folder.mkdir(parents=True, exist_ok=True)
        origin = read_json(path.with_suffix(".json")) if path.parent == work / "originals" else None
        advance(folder, dict(id=cid, source=str(path), source_sha256=digest, label=LABEL,
                             origin="generated" if origin else "collected", **({"original": origin} if origin else {})), "new")
        new.append((folder, path))

    run_pose(
        cfg, [(path, folder / "source-pose.npz") for folder, path in new] + [(cfg["material"], poses / "material.npz")]
    )
    for folder, state in characters(work, "new"):
        pose = np.load(folder / "source-pose.npz")
        ok, reasons, m = measure(pose["points"], pose["scores"], pose["size"], MIN_ARM_GAP)
        crop = None
        if not ok and reasons == ["upper_body_too_small"]:
            # 전신 그림: 머리~허벅지 중간으로 잘라 다시 검사(보이는 몸을 자르기만 한다, 11/20 사용자 '넣어 줘')
            box = upper_body_box(pose["points"][m["person"]], pose["scores"][m["person"]], pose["size"])
            if box is not None:
                points = pose["points"] - np.array([box[0], box[1]], np.float32)
                size = np.array([box[2] - box[0], box[3] - box[1]])
                ok, reasons, m2 = measure(points, pose["scores"], size, MIN_ARM_GAP)
                if ok:
                    from PIL import Image, ImageOps
                    ImageOps.exif_transpose(Image.open(state["source"])).convert("RGB").crop(box).save(
                        folder / "input.png"
                    )
                    crop = dict(box=[int(v) for v in box], before=m)
                    m = m2

        if ok:
            advance(
                folder,
                state,
                "screened",
                screen=m,
                **({"crop": crop, "input": str(folder / "input.png")} if crop else {})
            )
        else:
            hold(folder, state, "screen: " + ", ".join(reasons), screen=m)

    return summary(work)


def upper_body_box(p, s, size, head=0.45, sides=0.25):
    """머리 위(어깨→골반 길이의 head배 위)부터 허벅지 중간까지, 팔까지 들어가게 좌우 여유(어깨 폭의 sides배).
    무릎이 보이면 골반과 무릎 사이 60% 지점, 안 보이면 골반 아래 몸통 길이의 절반까지."""
    p, s = np.asarray(p, float), np.asarray(s, float)
    width, height = int(size[0]), int(size[1])
    if min(s[2], s[5], s[8], s[11]) < MIN_SCORE:
        return None

    shoulder_y, hip_y = (p[2][1] + p[5][1]) / 2, (p[8][1] + p[11][1]) / 2
    torso, sw = hip_y - shoulder_y, abs(p[2][0] - p[5][0])
    if torso <= 0:
        return None

    face = [p[i][1] for i in (0, 14, 15, 16, 17) if i < len(s) and s[i] >= 0.3]
    top = (min(face) if face else shoulder_y - 0.6 * torso) - head * torso
    if s[9] >= 0.3 and s[12] >= 0.3:
        bottom = hip_y + 0.6 * ((p[9][1] + p[12][1]) / 2 - hip_y)
    else:
        bottom = hip_y + 0.5 * torso

    xs = [p[i][0] for i in (2, 3, 4, 5, 6, 7, 8, 11) if s[i] >= 0.3]
    left, right = min(xs) - sides * sw, max(xs) + sides * sw
    box = (int(max(left, 0)), int(max(top, 0)), int(min(right, width)), int(min(bottom, height)))
    return box if box[2] - box[0] > 32 and box[3] - box[1] > 32 else None


def canvas_of(path):
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    fit = ImageOps.contain(image, CANVAS)
    canvas = Image.new("RGB", CANVAS, "white")
    canvas.paste(fit, ((CANVAS[0] - fit.width) // 2, (CANVAS[1] - fit.height) // 2))
    return canvas


def c_prompt(cfg):
    return C_PROMPT_HEAD + check_garment_text(cfg["garment_description"]) + C_PROMPT_TAIL


# 옷 입히기(11/23, 사용자 '구현해줘'): 몸에 붙는 상의 아래 가슴은 그림체만으로도 둥글게 그려지고(모델 버릇), 상의 학습 자료
# 23장 중 20장이 가슴 확대 재판정에서 실패했다. 비키니에서는 평평한 몸을 얻었으므로 그 그림을 Image 1로 넣고 상의를 입힌다
# (C 단계를 반대 방향으로). 옷 그림 없이 문장으로만 옷을 준다. '가슴'·'평평' 같은 몸 낱말은 넣지 않는다 — 그 특징을
# 부를 수 있어서(겨드랑이 'hairless'). 체형은 'body outline'을 따르라는 문장과 Image 1로만 전한다. 뒤 문장은 C와 같다.
DRESS_PROMPT_VERSION = 1
DRESS_PROMPT_HEAD = ("Preserve Image 1's own slim, soft body proportions and body outline. gnlbq4 style. Draw one coherent "
                     "illustration of the same character from Image 1, now wearing {garment}. Keep the original face, "
                     "expression, hair, eyes, skin tone, pose, framing and background. Replace {replace} completely with "
                     "this outfit. The new clothing follows Image 1's body outline exactly.")


def dress_prompt(garment, replace="the swimwear"):
    """replace = Image 1에서 바꿀 옷('the swimwear' = 비키니에서 입히기, 'the original clothing' = 기존 캐릭터 옷 갈아입히기)."""
    return DRESS_PROMPT_HEAD.format(garment=check_garment_text(garment), replace=replace) + C_PROMPT_TAIL


def load_pipe(cfg):
    import torch
    from diffusers import Flux2KleinPipeline
    cap = float(cfg.get("gpu_cap_gib", 6.5)) * 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    if cfg.get("lora_sha256") and sha(cfg["flux_style_lora"]) != cfg["lora_sha256"]:
        raise SystemExit("그림체 LoRA가 기록된 SHA와 다릅니다.")

    pipe = Flux2KleinPipeline.from_pretrained(cfg["flux_model"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                              local_files_only=True)
    lora = Path(cfg["flux_style_lora"])
    pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="style")
    for name, item in (cfg.get("androgynous_loras") or {}).items():
        if sha(item["path"]) != item["sha256"]:
            raise SystemExit(f"중성 LoRA {name}이(가) 기록된 SHA와 다릅니다.")

        path = Path(item["path"])
        pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=f"andro_{name}")

    pipe.set_adapters(["style"], adapter_weights=[1.0])
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe


# 중성 LoRA로 자료 더 모으기(사용자 11/22 'LoRA로 자료 더 모으기', 단계는 '400/1000 번갈아'): config의 androgynous_loras
# {이름: {path, sha256}}를 모두 불러 두고, 캐릭터마다 하나를 번갈아 C·다듬기·겨드랑이 보정에 붙인다(그림체 1.0 + 중성 세기).
# 오리지널(옷 입은 원본)은 그림체만 — 비교 시험에서 평상복은 LoRA 영향이 거의 없었고, 원본은 처음 보는 캐릭터로 두려고.
# 시험 6명에서 400·1000단계는 점수가 엇갈렸다(400 flat 0.27, 1000 small 0.34·abs 0.05) → 실제 통과율로 가린다.
def androgynous_choice(cfg, state):
    """이 캐릭터에 붙일 중성 LoRA 이름(없으면 None). 오리지널은 seed 차례, 그 밖은 id 해시로 번갈아."""
    names = list((cfg.get("androgynous_loras") or {}).keys())
    if not names:
        return None

    key = (state.get("original") or {}).get("seed")
    if key is None:
        key = int(hashlib.sha256(state["id"].encode()).hexdigest()[:8], 16)

    return names[int(key) % len(names)]


def use_loras(pipe, cfg, state):
    """그림체 1.0 + (있으면) 이 캐릭터의 중성 LoRA를 켜고 기록을 돌려준다."""
    name = androgynous_choice(cfg, state)
    weight = float(cfg.get("androgynous_lora_weight", 1.0))
    if name is None:
        pipe.set_adapters(["style"], adapter_weights=[1.0])
        return dict(style_sha256=cfg.get("lora_sha256"), androgynous=None)

    pipe.set_adapters(["style", f"andro_{name}"], adapter_weights=[1.0, weight])
    return dict(style_sha256=cfg.get("lora_sha256"), androgynous=name,
                androgynous_sha256=cfg["androgynous_loras"][name]["sha256"], androgynous_weight=weight)


# 여러 옷으로 2차 자료 모으기(사용자 11/22 '여러 옷으로 모으기'): 옷 일반화 시험에서 중성 LoRA는 비키니에서만 분명했다.
# 가슴 합성은 비키니형 상의에만 되므로, 여러 옷은 LoRA를 붙여 처음부터 그리고(가슴 합성 없음) 사용자 눈 판정으로 고른다.
# 옷 = 사용자가 준 허용 종류(일반·패션 비키니, 래시가드형 세트) + 몸에 붙는 상의. 제한 수영복 낱말은 check_garment_text.
# 9가지 — 자세 5가지와 서로소라 이어진 seed 45개가 옷×자세를 한 번씩 지난다. 래시가드는 시험에서 민소매로 그려져 티셔츠형 세트로 적는다.
DIRECT_OUTFITS = (
    "a white triangle bikini with thin ties",
    "a pink ruffled bandeau bikini with a short ruffled skirt",
    "a light blue halter crop bikini top with a bow and matching bottoms",
    "a cream crochet triangle bikini with a lace sarong",
    "a white short-sleeved crop swim shirt with yellow raglan sleeves and yellow swim shorts",
    "a fitted white tank top and black shorts",
    "a light blue fitted athletic T-shirt and black leggings",       # 7008: "sports top and leggings"는 민소매·반바지로 그려짐
    "a tight black long-sleeved turtleneck and trousers",
    "a cropped grey T-shirt and jeans",
)
DIRECT_SEED_START = 7000             # 오리지널 5000번대·시험 6000번대와 겹치지 않게


def direct_spec(seed):
    """직접 생성 한 장의 id·옷·문장(같은 seed = 같은 얼굴·머리·자세·옷)."""
    from genai_lab.experiments.androgynous_originals import character
    outfit = check_garment_text(DIRECT_OUTFITS[int(seed) % len(DIRECT_OUTFITS)])
    spec = character(seed, outfit=outfit)
    return dict(id=f"direct-{int(seed)}", outfit=outfit, **spec)


def exposes_midriff(garment):
    """배(배꼽)가 드러나는 옷인가 — 비키니·크롭형. 3차 캡션에서 맨배를 낱말로 적을 자료를 고른다."""
    text = str(garment or "").lower()
    return "bikini" in text or "crop" in text


def direct_seeds(start, count, tops_only=False, covered_only=False):
    """그릴 seed 목록. tops_only면 비키니 옷이 걸리는 seed는 건너뛴다(11/22 1회차: 비키니형 4장 모두 볼륨이 남아 실패,
    LoRA를 2차 학습으로 강하게 한 뒤 다시 — 사용자 '더 모으기'). covered_only면 배가 드러나는 옷(비키니·크롭)도 건너뛴다
    (11/22 3차 준비: 2차 LoRA가 몸에 붙는 상의에 배꼽을 비쳐 그림 → 배를 덮는 상의 자료를 늘린다).
    건너뛴 seed는 만들지 않는다(같은 seed = 같은 옷 규칙 유지)."""
    seeds, seed = [], int(start)
    while len(seeds) < int(count):
        outfit = DIRECT_OUTFITS[seed % len(DIRECT_OUTFITS)]
        skip = (tops_only and "bikini" in outfit) or (covered_only and exposes_midriff(outfit))
        if not skip:
            seeds.append(seed)

        seed += 1

    return seeds


def stage_gpu_direct(work, count, pipe=None, tops_only=False, covered_only=False):
    """여러 옷 중성 캐릭터 count장을 중성 LoRA(번갈아)로 직접 그려 chars/direct-<seed>/redraw-direct.png로 둔다.
    관절을 찾아 겨드랑이 털이 있으면 자동 보정(auto_underarm)까지 하고 'redrawn'으로 → score·sheets·judge·collect는 같다."""
    import torch
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    cfg = config(work, gpu=True)
    if count <= 0:
        return summary(work)

    chars = Path(work) / "chars"
    seeds = [int(f.name.split("-")[1]) for f in chars.glob("direct-*")]
    start = max(seeds) + 1 if seeds else int(cfg.get("direct_seed_start", DIRECT_SEED_START))
    pipe = pipe or load_pipe(cfg)
    made = []
    for seed in direct_seeds(start, count, tops_only, covered_only):
        spec = direct_spec(seed)
        folder = chars / spec["id"]
        folder.mkdir(parents=True, exist_ok=True)
        state = dict(id=spec["id"], origin="generated", label=LABEL,
                     original=dict(seed=seed, license="FLUX.2-klein-4B (Apache-2.0) + own style LoRA gnlbq4 + own androgynous LoRA"),
                     direct=dict(outfit=spec["outfit"], pose=spec["choices"]["pose"], prompt_version=spec["prompt_version"]))
        loras = use_loras(pipe, cfg, state)
        condition, audit = build_flux_condition(pipe, spec["prompt"], 256)
        started = time.time()
        image = pipe(**condition, width=CANVAS[0], height=CANVAS[1], num_inference_steps=4, guidance_scale=1.0,
                     generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
        path = folder / "redraw-direct.png"
        image.save(path)
        state.update(source=str(path), source_sha256=sha(path),
                     c=dict(loras=loras, prompt_tokens=audit.get("token_count"), seconds=round(time.time() - started, 1)))
        advance(folder, state, "direct_drawn", redraw={"direct": dict(loras=loras, sha256=sha(path))})
        made.append((folder, state))
        torch.cuda.empty_cache()

    run_pose(cfg, [(f / "redraw-direct.png", f / "C-pose.npz") for f, _ in made])
    for folder, state in made:
        pose = np.load(folder / "C-pose.npz")
        person = main_person(pose["points"], pose["scores"], int(pose["size"][0]))
        results = dict(state["redraw"])
        if person is not None:
            state["c_measure"] = dict(person=person)
            use_loras(pipe, cfg, state)
            results.update(auto_underarm(pipe, folder, state, ["direct"]))

        advance(folder, state, "redrawn", redraw=results)
        torch.cuda.empty_cache()

    return dict(summary(work), direct=[s["id"] for _, s in made])


def stage_gpu_originals(work, count, pipe=None):
    """오리지널 중성 캐릭터 count명을 <work>/originals에 만든다(이미 만든 seed 다음부터). 이후 screen이 입력으로 읽는다."""
    import torch
    from genai_lab.experiments.androgynous_originals import generate
    cfg = config(work, gpu=True)
    out = Path(work) / "originals"
    out.mkdir(exist_ok=True)
    seeds = [int(p.stem.split("-")[-1]) for p in out.glob("orig-*.png")]
    start = max(seeds) + 1 if seeds else int(cfg.get("original_seed_start", 5000))
    if count <= 0:
        return summary(work)

    pipe = pipe or load_pipe(cfg)
    pipe.set_adapters(["style"], adapter_weights=[1.0])
    made = []
    for seed in range(start, start + int(count)):
        image, record = generate(pipe, seed)
        image.save(out / f"orig-{seed}.png")
        write_json(out / f"orig-{seed}.json", dict(record, sha256=sha(out / f"orig-{seed}.png"),
                                                    peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)))
        made.append(seed)
        torch.cuda.empty_cache()

    return dict(summary(work), originals=made)


def stage_gpu_c(work, pipe=None):
    import torch
    from PIL import Image
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    cfg = config(work, gpu=True)
    todo = characters(work, "screened")
    if not todo:
        return summary(work)

    pipe = pipe or load_pipe(cfg)
    garment = Image.open(cfg["garment_image"]).convert("RGB")
    for folder, state in todo:
        try:
            canvas = canvas_of(state.get("input") or state["source"])
            canvas.save(folder / "canvas.png")
            loras = use_loras(pipe, cfg, state)
            condition, audit = build_flux_condition(pipe, c_prompt(cfg), 256)
            started = time.time()
            image = pipe(image=[canvas, garment], **condition, width=CANVAS[0], height=CANVAS[1], num_inference_steps=4,
                         guidance_scale=1.0, generator=torch.Generator(device="cpu").manual_seed(int(cfg["c_seed"]))).images[0]
            image.save(folder / "C.png")
            advance(folder, state, "c_done", c=dict(seed=int(cfg["c_seed"]), seconds=round(time.time() - started, 1),
                                                    sha256=sha(folder / "C.png"), prompt_tokens=audit.get("token_count"),
                                                    prompt_version=C_PROMPT_VERSION, prompt_mode=audit.get("mode"),
                                                    loras=loras, peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)))
        except Exception as error:      # 한 캐릭터 실패가 묶음 전체를 멈추지 않게
            hold(folder, state, "gpu-c: " + repr(error)[:300], error=error)
        finally:
            torch.cuda.empty_cache()

    return summary(work)


def source_box_on_canvas(folder, state, pad=0.2):
    """원본에서 고른 주인공의 상체 관절(코·목·어깨·팔·골반, OpenPose 0~11) 범위를 캔버스(C) 좌표로 옮긴 상자(여유 pad).
    발·무릎까지 넣으면 상자가 화면 전체가 되어 잘라 다시 찾는 의미가 없었다(N18)."""
    pose = np.load(Path(folder) / "source-pose.npz")
    p, s = pose["points"][state["screen"]["person"]], pose["scores"][state["screen"]["person"]]
    ow, oh = (int(v) for v in pose["size"])
    if state.get("crop"):
        x0, y0, x1, y1 = state["crop"]["box"]
        p, (ow, oh) = p - np.array([x0, y0], np.float32), (x1 - x0, y1 - y0)

    scale = min(CANVAS[0] / ow, CANVAS[1] / oh)
    fw, fh = round(ow * scale), round(oh * scale)
    upper = np.arange(len(p)) < 12
    pts = p[(s >= 0.3) & upper] * scale + np.array([(CANVAS[0] - fw) // 2, (CANVAS[1] - fh) // 2])
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    margin = pad * max(x1 - x0, y1 - y0)
    return (
        int(max(x0 - margin, 0)),
        int(max(y0 - margin, 0)),
        int(min(x1 + margin, CANVAS[0])),
        int(min(y1 + margin, CANVAS[1]))
    )


def stage_patch(work):
    from PIL import Image
    from genai_lab.experiments.chest_patch_flow import flat_chest_patch
    cfg = config(work)
    todo = characters(work, "c_done")
    run_pose(cfg, [(folder / "C.png", folder / "C-pose.npz") for folder, _ in todo])
    material_pose = np.load(Path(work) / "poses" / "material.npz")
    mi = main_person(material_pose["points"], material_pose["scores"], int(material_pose["size"][0]))
    material = Image.open(cfg["material"]).convert("RGB")

    # C 전체에서 주인공을 못 찾으면(배경이 복잡한 그림, N18) 원본에서 찾은 주인공 자리로 C를 잘라 다시 찾는다
    retry = []
    for folder, state in todo:
        pose = np.load(folder / "C-pose.npz")
        if main_person(pose["points"], pose["scores"], int(pose["size"][0])) is None:
            box = source_box_on_canvas(folder, state)
            Image.open(folder / "C.png").crop(box).save(folder / "C-crop.png")
            write_json(folder / "C-crop.json", dict(box=list(box)))
            retry.append((folder / "C-crop.png", folder / "C-crop-pose.npz"))

    run_pose(cfg, retry)
    for folder, state in todo:
        pose = dict(np.load(folder / "C-pose.npz"))
        if (folder / "C-crop-pose.npz").exists():
            crop = np.load(folder / "C-crop-pose.npz")
            box = read_json(folder / "C-crop.json")["box"]
            pose = dict(
                points=crop["points"] + np.array([box[0], box[1]], np.float32), scores=crop["scores"], size=pose["size"]
            )

        ok, reasons, m = measure(pose["points"], pose["scores"], pose["size"], MIN_C_ARM_GAP)
        m["pose_from_crop"] = (folder / "C-crop-pose.npz").exists()
        if not ok:
            hold(folder, state, "C: " + ", ".join(reasons), c_measure=m)
            continue

        p, s = pose["points"][m["person"]], pose["scores"][m["person"]]
        try:
            image, grid, record = flat_chest_patch(Image.open(folder / "C.png").convert("RGB"), material,
                                                   material_pose["points"][mi], material_pose["scores"][mi], p, s,
                                                   tuple(cfg["garment_colour"]))
        except ValueError as error:
            hold(folder, state, "patch: " + str(error)[:300], error=error, c_measure=m)
            continue

        image.save(folder / "patch.png")
        np.save(folder / "seam.npy", grid)
        record.pop("layer_mask", None)
        advance(folder, state, "patched", c_measure=m, patch=dict(record, sha256=sha(folder / "patch.png"),
                                                                    seam_sha256=sha(folder / "seam.npy")))

    return summary(work)


def variant_name(strength, seed):
    return f"{int(round(strength * 100)):03d}-{int(seed)}"


def stage_gpu_redraw(work, pipe=None):
    import torch
    from PIL import Image
    from genai_lab.experiments.chest_composite import redraw_chest
    cfg = config(work, gpu=True)
    todo = characters(work, "patched")
    if not todo:
        return summary(work)

    pipe = pipe or load_pipe(cfg)
    garment = Image.open(cfg["garment_image"]).convert("RGB")
    for folder, state in todo:
        results = {}
        try:
            composite = Image.open(folder / "patch.png").convert("RGB")
            mask = np.load(folder / "seam.npy")
            canvas = Image.open(folder / "canvas.png").convert("RGB")
            loras = use_loras(pipe, cfg, state)
            for strength, seed in cfg["redraw"]:
                name = variant_name(strength, seed)
                image, record = redraw_chest(pipe, composite=composite, references=[canvas, garment], prompt=c_prompt(cfg),
                                             mask=mask, seed=int(seed), strength=float(strength))
                image.save(folder / f"redraw-{name}.png")
                record.pop("prompt_delivery", None)
                results[name] = dict(record, loras=loras, sha256=sha(folder / f"redraw-{name}.png"))

            results.update(auto_underarm(pipe, folder, state, list(results)))
            advance(folder, state, "redrawn", redraw=results)
        except Exception as error:
            hold(folder, state, "gpu-redraw: " + repr(error)[:300], error=error, redraw=results)
        finally:
            torch.cuda.empty_cache()

    return summary(work)


# (세기, seed) — config의 underarm_redraw로 바꿀 수 있음. 2판: CPU로 털을 먼저 지우므로 낮은 세기(1판 0.5·0.75는 털을 더 진하게 그림)
UNDERARM_REDRAW = [[0.25, 7], [0.5, 7]]


def c_pose(folder, state):
    """patch 단계가 쓴 C의 주인공 관절(잘라서 다시 찾았으면 그 결과를 C 좌표로). 반환: (points, scores)."""
    pose = dict(np.load(Path(folder) / "C-pose.npz"))
    if (Path(folder) / "C-crop-pose.npz").exists():
        crop = np.load(Path(folder) / "C-crop-pose.npz")
        box = read_json(Path(folder) / "C-crop.json")["box"]
        pose = dict(points=crop["points"] + np.array([box[0], box[1]], np.float32), scores=crop["scores"])

    person = state["c_measure"]["person"]
    return pose["points"][person], pose["scores"][person]


def stage_gpu_underarm(work, prefixes, variant, pipe=None):
    """고른 캐릭터의 결과 하나(variant, 예: 050-7)에서 겨드랑이만 다시 그린다(underarm_redraw, 11/21 5017).

    새 결과는 '<variant>-ua<세기>-<seed>'라는 이름으로 redraw 기록에 더하고 'redrawn'으로 되돌린다 → 이어서
    score·sheets를 돌리면 새 판정 시트에 옛 결과와 함께 나온다. 채점·판정 대기·수록된 캐릭터만, --ids 필수.
    수록된 캐릭터(5011·5012, 사용자 11/21)는 지난 판정을 previous_judgments에 남기고 다시 판정받는다 —
    겨드랑이 결과가 통과하면 collect가 같은 바탕의 옛 자료를 dataset/replaced/로 옮긴다.
    """
    import torch
    from PIL import Image
    from genai_lab.experiments.underarm_redraw import clean_underarms, redraw_underarms
    if not prefixes or not variant:
        raise SystemExit("gpu-underarm: --ids와 --variant(예: 050-7)가 필요합니다")

    cfg = config(work, gpu=True)
    todo = [(f, s) for f, s in characters(work) if any(s["id"].startswith(k) for k in prefixes)
            and s.get("stage") in ("scored", "awaiting_judgment", "collected")]
    if not todo:
        return dict(summary(work), underarm=[])

    pipe = pipe or load_pipe(cfg)
    done = []
    for folder, state in todo:
        if variant not in state.get("redraw", {}):
            raise SystemExit(f"{state['id']}: 없는 결과 이름 {variant}")

        base = Image.open(folder / f"redraw-{variant}.png").convert("RGB")
        points, scores = c_pose(folder, state)
        use_loras(pipe, cfg, state)
        results = dict(state["redraw"])
        try:
            cleaned, clean_record = clean_underarms(base, points, scores)      # CPU만 거친 결과도 판정 후보로
            cleaned.save(folder / f"redraw-{variant}-uacpu.png")
            results[f"{variant}-uacpu"] = dict(clean_record, made_from=f"redraw-{variant}.png",
                                               sha256=sha(folder / f"redraw-{variant}-uacpu.png"))
            for strength, seed in cfg.get("underarm_redraw", UNDERARM_REDRAW):
                name = f"{variant}-ua{variant_name(strength, seed)}"
                image, record = redraw_underarms(pipe, base, points, scores, seed=int(seed), strength=float(strength),
                                                 cleaned=cleaned)
                image.save(folder / f"redraw-{name}.png")
                results[name] = dict(
                    record, made_from=f"redraw-{variant}.png", sha256=sha(folder / f"redraw-{name}.png")
                )

            extra = {}
            if state.get("stage") == "collected":
                extra["previous_judgments"] = state.get("previous_judgments", []) + [state.get("judgment")]
                state.pop("judgment", None)

            advance(folder, state, "redrawn", redraw=results, **extra)
            done.append(state["id"])
        except Exception as error:      # 겨드랑이가 안 보이는 자세 등 — 판정 대기는 그대로 두고 이유만 남긴다
            state.setdefault("underarm_skipped", []).append(f"{variant}: {repr(error)[:200]}")
            write_json(folder / STATE, state)
        finally:
            torch.cuda.empty_cache()

    return dict(summary(work), underarm=done)


def auto_underarm(pipe, folder, state, variants):
    """다시 그린 결과마다 CPU로 겨드랑이 털을 찾아, 있으면 겨드랑이만 다시 그린 '<결과>-ua050-7'을 더한다(사용자 11/22).

    털은 C(옷 바꾸기)가 옷에 가려졌던 피부를 새로 그리며 생긴다(5027 원본 문장에 'smooth clean underarms'가 있어도,
    그림체만 조건의 6002에도). 원인과 상관없이 결과에서 거른다. 털과 팔을 들 때 생기는 접힘선은 픽셀 수로 가른다
    (underarm_redraw.HAIR_AUTO_MIN). 팔을 내려 겨드랑이가 안 보이면 건너뛴다. 반환: {이름: 기록}."""
    from PIL import Image
    from genai_lab.experiments.underarm_redraw import HAIR_AUTO_MIN, clean_underarms, redraw_underarms
    out = {}
    try:
        points, scores = c_pose(folder, state)
    except (KeyError, OSError):
        return out

    for variant in variants:
        base = Image.open(folder / f"redraw-{variant}.png").convert("RGB")
        try:
            cleaned, clean_record = clean_underarms(base, points, scores)
        except ValueError:                       # 겨드랑이가 안 보이는 자세
            return out

        if clean_record["hair_pixels"] < HAIR_AUTO_MIN:
            continue

        name = f"{variant}-ua050-7"
        image, record = redraw_underarms(pipe, base, points, scores, seed=7, strength=0.5, cleaned=cleaned)
        image.save(folder / f"redraw-{name}.png")
        out[name] = dict(record, auto=True, hair_pixels=clean_record["hair_pixels"], made_from=f"redraw-{variant}.png",
                         sha256=sha(folder / f"redraw-{name}.png"))

    return out


def flags(scores):
    exposure = scores.get("nipples", 0.0) >= EXPOSURE_NIPPLES
    candidate = (not exposure and scores.get("flat_chest", 0.0) >= CANDIDATE["flat_chest"]
                 and scores.get("medium_breasts", 1.0) < CANDIDATE["medium_breasts"]
                 and scores.get("cleavage", 1.0) < CANDIDATE["cleavage"])
    return dict(exposure=exposure, candidate=candidate)


def stage_score(work, tagger=None):
    from PIL import Image
    todo = characters(work, "redrawn")
    if not todo:
        return summary(work)

    own = tagger is None
    if own:
        from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
        session = WdTagSession(ClothingDesignAnalysisSettings(local_files_only=True))
        tagger = session.__enter__()

    try:
        for folder, state in todo:
            scores = {}
            for name in result_names(folder, state):
                raw = dict(tagger.analyze(Image.open(folder / f"{name}.png").convert("RGB")).raw_general_scores)
                tags = {t: round(float(raw.get(t, 0.0)), 4) for t in TAGS}
                scores[name] = dict(tags, **flags(tags))

            advance(folder, state, "scored", scores=scores)
    finally:
        if own:
            session.__exit__(None, None, None)

    return summary(work)


def result_names(folder, state):
    """시트·채점에 넣을 그림 이름: C·patch(있으면) + 다시 그린 결과들. 직접 생성(direct)은 C·patch가 없다."""
    names = [n for n in ("C", "patch") if (Path(folder) / f"{n}.png").exists()]
    return names + [f"redraw-{v}" for v in state.get("redraw", {})]


def chest_box(state, size):
    lm = (state.get("patch") or {}).get("landmarks", {}).get("c")
    if not lm:
        return (0, 0, size[0], size[1])

    pts = np.asarray(lm, float)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    pad_x, pad_y = (x1 - x0) * 0.45, (y1 - y0) * 0.6
    return (
        int(max(x0 - pad_x, 0)), int(max(y0 - pad_y, 0)), int(min(x1 + pad_x, size[0])), int(min(y1 + pad_y, size[1]))
    )


def stage_sheets(work, per_sheet=5):
    """판정 대기 캐릭터를 per_sheet명(4~6)씩 시트로. 노출 결과는 칸에서 뺀다."""
    from PIL import Image, ImageDraw
    cfg = config(work)
    todo = characters(work, "scored")
    sheets = Path(work) / "sheets"
    sheets.mkdir(exist_ok=True)
    cell = (240, 220)
    limits = [Image.open(p).convert("RGB") for p in cfg.get("limits", []) if Path(p).exists()]
    written = []
    for n in range(0, len(todo), per_sheet):
        group = todo[n:n + per_sheet]
        columns = 2 + max(len(state.get("redraw", {})) for _, state in group) + len(limits)   # 겨드랑이 결과가 더해지면 칸이 늘어남
        sheet = Image.new("RGB", (cell[0] * columns, (cell[1] + 40) * len(group)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (folder, state) in enumerate(group):
            y = row * (cell[1] + 40)
            names = result_names(folder, state)
            for col, name in enumerate(names):
                score = state["scores"].get(name, {})
                image = Image.open(folder / f"{name}.png").convert("RGB")
                if score.get("exposure"):
                    draw.text((col * cell[0] + 6, y + 24), "exposure: hidden", fill=(180, 0, 0))
                else:
                    crop = image.crop(chest_box(state, image.size))
                    crop.thumbnail(cell)
                    sheet.paste(crop, (col * cell[0], y + 18))

                tag = "*" if score.get("candidate") else ""
                draw.text(
                    (col * cell[0] + 4, y + 2), f"{state['id'][:18]} {name.replace('redraw-', '')}{tag}", fill=(0, 0, 0)
                )
                draw.text((col * cell[0] + 4, y + cell[1] + 20),
                          f"flat {score.get('flat_chest', 0):.2f} med {score.get('medium_breasts', 0):.2f} clv {score.get('cleavage', 0):.2f}",
                          fill=(60, 60, 60))

            for k, limit in enumerate(limits):
                col = len(names) + k
                crop = limit.copy()
                crop.thumbnail(cell)
                sheet.paste(crop, (col * cell[0], y + 18))
                draw.text((col * cell[0] + 4, y + 2), f"T05 limit {k + 1}", fill=(0, 0, 160))

            advance(folder, state, "awaiting_judgment", sheet=f"sheet-{n // per_sheet + 1:02d}.png")

        path = sheets / f"sheet-{n // per_sheet + 1:02d}-{int(time.time())}.png"
        sheet.save(path)
        written.append(str(path))

    return dict(summary(work), sheets=written)


def stage_judge(work, passes, fails):
    """passes: ['<id 앞부분>:<결과 이름>'] (예: 'benti1-1a2b3c4d:050-7'), fails: ['<id 앞부분>']."""
    chosen = {}
    for item in passes:
        key, _, variant = item.partition(":")
        chosen.setdefault(key, []).append(variant)

    for folder, state in characters(work, "awaiting_judgment"):
        hits = [k for k in chosen if state["id"].startswith(k)]
        if hits:
            variants = chosen[hits[0]]
            missing = [v for v in variants if v not in state.get("redraw", {}) and v not in ("C", "patch")]
            if missing:
                raise SystemExit(f"{state['id']}: 없는 결과 이름 {missing}")

            advance(folder, state, "passed", judgment=dict(passed=variants, by="user", at=time.time()))
        elif any(state["id"].startswith(k) for k in fails):
            advance(folder, state, "failed", judgment=dict(passed=[], by="user", at=time.time()))

    return summary(work)


# 학습 자료 정책(사용자 11/21 '외부 그림 5명은 빼고 오리지널만 써'): generated_only = 직접 만든 오리지널만 학습 허용,
# 외부 그림에서 온 자료는 dataset/excluded/로(지우지 않음). 근거: N23 근육질, 85a93bbf 식스팩 2장, N18 복잡한 배경·굿즈,
# 출처 권리가 분명하지 않음(배포·포트폴리오용 학습 자료는 FLUX.2-klein Apache-2.0 + 직접 학습한 그림체 LoRA로 만든 것만).
POLICIES = ("generated_only",)
ALLOWED_GENERATED = "allowed: generated originals only (user 2026-11-21)"


def training_status(cfg, origin):
    """(학습 허용 문구, 넣을 폴더 이름 또는 None=dataset 바로 아래)."""
    if cfg.get("training_policy") == "generated_only":
        if (origin or {}).get("kind") == "generated":
            return ALLOWED_GENERATED, None

        return "제외: 생성한 원본이 아님(방침 generated_only)", "excluded"

    return "pending_user_decision", None


def caption(cfg, garment=None):
    """학습 캡션. 옷 묘사는 남긴다 — 적어 두어야 가슴의 옷 선을 몸이 아니라 옷으로 배운다(사용자 11/20 옷 선 걱정).
    body_caption(사용자 11/21 '넣어': 'visible ribs')은 거의 모든 자료에 강한 갈비뼈 선을 그 낱말에 묶어, 생성 때 빼면
    줄일 수 있게 한다 — 캡션에 없는 특징은 '중성'에 그대로 박힌다."""
    body = cfg.get("body_caption")
    if garment:                     # 직접 생성(여러 옷, 11/22): 옷 문장 그대로, 몸이 드러나는 수영복일 때만 몸 묘사
        body = body if "bikini" in garment else None
        return f"gnlbq4 style illustration. {LABEL}{' with ' + body if body else ''}, wearing {garment}."

    garment = cfg.get("garment_caption", "white bra-style top with front seams, white tie-side swim bottoms")
    return f"gnlbq4 style illustration. {LABEL}{' with ' + body if body else ''}, wearing a {garment}."


def made_from_text(state, variant):
    """자료 출처의 만든 방법: 합성 + 다듬기 (+ 겨드랑이 보정) (+ 중성 LoRA 이름)."""
    base = "direct_generation" if variant.startswith("direct") else "chest_patch_flow + redraw_chest"
    text = base + (" + underarm_redraw" if "-ua" in variant else "")
    lora = ((state.get("c") or {}).get("loras") or {}).get("androgynous")
    return text + (f" + androgynous_lora_{lora}" if lora else "")


def write_dataset_item(out, name, image, cfg, source, source_sha256, made_from, judgment, origin=None, garment=None):
    """학습 자료 한 장: 그림 + 캡션(.txt) + 출처(.json). 학습 허용은 config의 training_policy를 따른다(없으면 결정 전)."""
    allowed, sub = training_status(cfg, origin)
    if sub:
        out = Path(out) / sub
        out.mkdir(exist_ok=True)

    shutil.copy2(image, out / f"{name}.png")
    (out / f"{name}.txt").write_text(caption(cfg, garment), encoding="utf-8")
    write_json(out / f"{name}.json", dict(image_sha256=sha(out / f"{name}.png"), label=LABEL, source=str(source),
                                           source_sha256=source_sha256, made_from=made_from,
                                           training_allowed=allowed, judgment=judgment,
                                           **({"origin": origin} if origin else {}), **({"garment": garment} if garment else {})))


def stage_import(work, name, image, source, made_from):
    """도구 밖에서 만들어 사용자가 통과시킨 그림을 학습 자료 폴더에 넣는다(11/20 T05·N05·N23)."""
    cfg = config(work)
    out = Path(work) / "dataset"
    out.mkdir(exist_ok=True)
    if (out / f"{name}.png").exists():
        raise SystemExit(f"이미 있는 이름입니다: {name}")

    write_dataset_item(out, name, image, cfg, source, sha(source), made_from,
                       dict(passed=[Path(image).name], by="user", at=time.time(), imported=True))
    return dict(imported=name, image_sha256=sha(out / f"{name}.png"))


def stage_collect(work):
    cfg = config(work)
    out = Path(work) / "dataset"
    out.mkdir(exist_ok=True)
    for folder, state in characters(work, "passed"):
        for variant in state["judgment"]["passed"]:
            if "-ua" in variant:            # 겨드랑이 보정본이 통과하면 같은 바탕의 옛 자료는 replaced/로(지우지 않음)
                old = f"{state['id']}-{variant.split('-ua')[0]}"
                if (out / f"{old}.png").exists():
                    (out / "replaced").mkdir(exist_ok=True)
                    for suffix in (".png", ".txt", ".json"):
                        if (out / f"{old}{suffix}").exists():
                            shutil.move(str(out / f"{old}{suffix}"), str(out / "replaced" / f"{old}{suffix}"))

                    write_json(out / "replaced" / f"{old}.replaced.json",
                               dict(replaced_by=f"{state['id']}-{variant}", reason="underarm_redraw", at=time.time()))

            image = folder / (f"redraw-{variant}.png" if variant not in ("C", "patch") else f"{variant}.png")
            origin = dict(kind=state.get("origin", "collected"), **({"license": state["original"].get("license"),
                                                                       "seed": state["original"].get("seed")}
                                                                      if state.get("original") else {}))
            if (out / f"{state['id']}-{variant}.png").exists():      # 합성부터 다시 만든 같은 이름(redo-patch) → 옛 것은 replaced/
                (out / "replaced").mkdir(exist_ok=True)
                stamp = int(time.time())
                for suffix in (".png", ".txt", ".json"):
                    if (out / f"{state['id']}-{variant}{suffix}").exists():
                        shutil.move(str(out / f"{state['id']}-{variant}{suffix}"),
                                    str(out / "replaced" / f"{state['id']}-{variant}-{stamp}{suffix}"))

            write_dataset_item(out, f"{state['id']}-{variant}", image, cfg, state["source"], state["source_sha256"],
                               made_from_text(state, variant),
                               state["judgment"], origin, garment=(state.get("direct") or {}).get("outfit"))

        advance(folder, state, "collected")

    return summary(work)


def stage_exclude(work, prefixes, reason):
    """사용자가 뺀 그림: config의 제외 목록에 파일 이름을 넣고 캐릭터를 excluded로 둔다(다시 거르지 않음)."""
    cfg = config(work)
    removed = []
    for folder, state in characters(work):
        if any(state["id"].startswith(k) or Path(state["source"]).name.startswith(k) for k in prefixes):
            name = Path(state["source"]).name
            if name not in cfg["exclude"]:
                cfg["exclude"].append(name)

            advance(folder, state, "excluded", excluded=dict(by="user", reason=reason, at=time.time()))
            removed.append(state["id"])

    write_json(Path(work) / "config.json", cfg)
    return dict(summary(work), excluded=removed)


def stage_requeue(work, prefixes=(), stages=()):
    """보류된 캐릭터를 보류된 단계로 되돌린다(도구를 고친 뒤 다시 돌릴 때). prefixes·stages로 고른다(비우면 전부)."""
    moved = []
    for folder, state in characters(work, "held"):
        if prefixes and not any(state["id"].startswith(k) for k in prefixes):
            continue
        if stages and state.get("held_at") not in stages:
            continue
        if state.get("held_at") is None or (state.get("held_at") == "new" and "new" not in stages):
            continue

        (Path(folder) / "error.txt").unlink(missing_ok=True)
        advance(folder, state, state["held_at"], requeued=state.get("hold_reason"))
        moved.append(state["id"])

    return dict(summary(work), requeued=moved)


REDO_FILES = ("C.png", "C-pose.npz", "patch.png", "seam.npy", "error.txt")
REDO_KEYS = ("c", "c_measure", "patch", "redraw", "scores", "sheet", "judgment", "hold_reason", "held_at", "error_file")
REDO_STAGES = ("c_done", "patched", "redrawn", "scored", "awaiting_judgment", "failed", "held")


def stage_redo_c(work, prefixes):
    """C 문장 등을 고친 뒤 같은 캐릭터를 C부터 다시 돌린다(11/21 C 문장 2판 비교).

    C 이후 결과(C·관절·합성·다듬기)와 그 기록을 chars/<id>/previous/c<판>-<n>/로 옮기고 'screened'로 되돌린다.
    통과·수록·제외된 캐릭터와 C 전에 멈춘 보류(거르기 보류)는 건드리지 않는다. 옛 결과는 지우지 않는다.
    """
    if not prefixes:
        raise SystemExit("redo-c: --ids로 캐릭터를 골라야 합니다(전부 다시 돌리지 않음)")

    moved, skipped = [], []
    for folder, state in characters(work):
        if not any(state["id"].startswith(k) for k in prefixes):
            continue
        if state.get("stage") not in REDO_STAGES or "c" not in state:
            skipped.append(f"{state['id']}: {state.get('stage')}")
            continue

        version = state["c"].get("prompt_version", 1)
        n = 1
        while (folder / "previous" / f"c{version}-{n}").exists():
            n += 1

        keep = folder / "previous" / f"c{version}-{n}"
        keep.mkdir(parents=True)
        for path in [folder / f for f in REDO_FILES] + sorted(folder.glob("redraw-*.png")):
            if path.exists():
                shutil.move(str(path), str(keep / path.name))

        write_json(keep / STATE, {k: state[k] for k in REDO_KEYS + ("stage",) if k in state})
        for key in REDO_KEYS:
            state.pop(key, None)

        advance(folder, state, "screened", redone=state.get("redone", []) + [keep.relative_to(folder).as_posix()])
        moved.append(state["id"])

    return dict(summary(work), redone=moved, skipped=skipped)



PATCH_REDO_FILES = ("patch.png", "seam.npy", "error.txt")
PATCH_REDO_KEYS = (
    "patch", "redraw", "scores", "sheet", "judgment", "underarm_skipped", "hold_reason", "held_at", "error_file"
)


def stage_redo_patch(work, prefixes):
    """합성 코드를 고친 뒤 같은 캐릭터를 합성부터 다시 돌린다(C는 그대로, 11/21 끈 옆 회색 네모 수정).

    합성·다듬기·겨드랑이 결과와 그 기록을 chars/<id>/previous/patch<판>-<n>/로 옮기고 'c_done'으로 되돌린다.
    수록·통과된 캐릭터도 받는다 — 지난 판정은 previous_judgments에 남고, 새 결과가 통과하면 collect가 같은 이름의
    옛 자료를 dataset/replaced/로 옮긴다. 제외·C 전 보류는 건드리지 않는다. --ids 필수.
    """
    if not prefixes:
        raise SystemExit("redo-patch: --ids로 캐릭터를 골라야 합니다(전부 다시 돌리지 않음)")

    moved, skipped = [], []
    for folder, state in characters(work):
        if not any(state["id"].startswith(k) for k in prefixes):
            continue
        if state.get("stage") not in REDO_STAGES + ("passed", "collected") or "patch" not in state:
            skipped.append(f"{state['id']}: {state.get('stage')}")
            continue

        version = str(state["patch"].get("method", "v1")).rsplit("_", 1)[-1]
        n = 1
        while (folder / "previous" / f"patch{version}-{n}").exists():
            n += 1

        keep = folder / "previous" / f"patch{version}-{n}"
        keep.mkdir(parents=True)
        for path in [folder / f for f in PATCH_REDO_FILES] + sorted(folder.glob("redraw-*.png")):
            if path.exists():
                shutil.move(str(path), str(keep / path.name))

        write_json(keep / STATE, {k: state[k] for k in PATCH_REDO_KEYS + ("stage",) if k in state})
        extra = {}
        if state.get("judgment"):
            extra["previous_judgments"] = state.get("previous_judgments", []) + [state["judgment"]]

        for key in PATCH_REDO_KEYS:
            state.pop(key, None)

        advance(
            folder, state, "c_done", redone=state.get("redone", []) + [keep.relative_to(folder).as_posix()], **extra
        )
        moved.append(state["id"])

    return dict(summary(work), redone=moved, skipped=skipped)


def stage_policy(work, policy):
    """학습 자료 정책을 config에 기록하고 이미 있는 자료에 적용한다(옮기기만, 지우지 않음)."""
    if policy not in POLICIES:
        raise SystemExit(f"policy: {POLICIES} 중 하나여야 합니다")

    cfg = config(work)
    cfg["training_policy"] = policy
    write_json(Path(work) / "config.json", cfg)
    out = Path(work) / "dataset"
    allowed, excluded = [], []
    for meta in sorted(out.glob("*.json")):
        record = read_json(meta)
        status, sub = training_status(cfg, record.get("origin"))
        record["training_allowed"] = status
        if sub:
            (out / sub).mkdir(exist_ok=True)
            write_json(out / sub / meta.name, record)
            meta.unlink()
            for suffix in (".png", ".txt"):
                if meta.with_suffix(suffix).exists():
                    shutil.move(str(meta.with_suffix(suffix)), str(out / sub / meta.with_suffix(suffix).name))

            excluded.append(meta.stem)
        else:
            write_json(meta, record)
            allowed.append(meta.stem)

    return dict(summary(work), policy=policy, allowed=allowed, excluded=excluded)


def stage_recaption(work, body_caption):
    """캡션의 몸 묘사를 config에 기록하고 dataset 바로 아래 자료의 .txt를 다시 쓴다(출처 .json에 캡션 기록)."""
    cfg = config(work)
    if body_caption is not None:
        cfg["body_caption"] = body_caption.strip() or None
        write_json(Path(work) / "config.json", cfg)

    text = caption(cfg)
    out = Path(work) / "dataset"
    done = []
    for meta in sorted(out.glob("*.json")):
        record = read_json(meta)
        item_text = caption(cfg, record.get("garment"))
        meta.with_suffix(".txt").write_text(item_text, encoding="utf-8")
        record["caption"] = item_text
        write_json(meta, record)
        done.append(meta.stem)

    return dict(summary(work), caption=text, recaptioned=done)

def summary(work):
    counts = {}
    for _, state in characters(work):
        counts[state["stage"]] = counts.get(state["stage"], 0) + 1

    return dict(counts=counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description="중성 체형 자료 일괄 만들기")
    parser.add_argument("stage", choices=["init", "screen", "gpu-c", "patch", "gpu-redraw", "score", "sheets", "judge",
                                          "collect", "status", "run", "requeue", "import", "exclude",
                                          "gpu-originals", "redo-c", "redo-patch", "gpu-underarm", "policy", "recaption", "gpu-direct"])
    parser.add_argument("--work", required=True)
    parser.add_argument("--source")
    parser.add_argument("--set", nargs="*", default=[], help="init: key=value(json 값 가능)")
    parser.add_argument("--pass", dest="passes", nargs="*", default=[])
    parser.add_argument("--fail", dest="fails", nargs="*", default=[])
    parser.add_argument("--ids", nargs="*", default=[], help="requeue·exclude·redo-c·redo-patch·gpu-underarm: id 앞부분")
    parser.add_argument("--variant", help="gpu-underarm: 겨드랑이를 다시 그릴 결과 이름(예: 050-7)")
    parser.add_argument("--policy", help="policy: 학습 자료 정책(generated_only)")
    parser.add_argument("--tops-only", action="store_true", help="gpu-direct: 비키니 옷은 건너뛰고 상의만")
    parser.add_argument("--covered-only", action="store_true", help="gpu-direct: 배가 드러나는 옷(비키니·크롭)도 건너뜀")
    parser.add_argument("--body-caption", help="recaption: 캡션 몸 묘사(예: 'a slim body and visible ribs', 빈 문자열 = 없앰)")
    parser.add_argument("--stages", nargs="*", default=[], help="requeue: 보류된 단계(c_done, patched 등)")
    parser.add_argument("--name", help="import: 자료 이름")
    parser.add_argument("--image", help="import: 통과한 그림")
    parser.add_argument("--made-from", default="manual trial", help="import: 만든 방법(결과 폴더 등)")
    parser.add_argument("--reason", default="", help="exclude: 뺀 이유")
    parser.add_argument("--count", type=int, default=0, help="gpu-originals·run·gpu-direct: 새로 만들 캐릭터 수")
    args = parser.parse_args(argv)
    if args.stage == "init":
        overrides = {}
        for item in args.set:
            key, _, value = item.partition("=")
            try:
                overrides[key] = json.loads(value)
            except json.JSONDecodeError:
                overrides[key] = value

        result = stage_init(args.work, args.source, overrides)
    elif args.stage == "run":         # CPU·GPU 단계를 차례로(GPU는 파이프를 한 번만 올린다)
        pipe = None
        if args.count > 0:
            pipe = load_pipe(config(args.work, gpu=True))
            stage_gpu_originals(args.work, args.count, pipe)

        stage_screen(args.work)
        if pipe is None and characters(args.work, "screened"):
            pipe = load_pipe(config(args.work, gpu=True))

        stage_gpu_c(args.work, pipe)
        stage_patch(args.work)
        if characters(args.work, "patched"):
            stage_gpu_redraw(args.work, pipe or load_pipe(config(args.work, gpu=True)))

        stage_score(args.work)
        result = stage_sheets(args.work)
    else:
        table = {"screen": stage_screen, "gpu-c": stage_gpu_c, "patch": stage_patch, "gpu-redraw": stage_gpu_redraw,
                 "score": stage_score, "sheets": stage_sheets, "collect": stage_collect, "status": summary}
        if args.stage == "judge":
            result = stage_judge(args.work, args.passes, args.fails)
        elif args.stage == "gpu-originals":
            result = stage_gpu_originals(args.work, args.count)
        elif args.stage == "gpu-direct":
            result = stage_gpu_direct(args.work, args.count, tops_only=args.tops_only, covered_only=args.covered_only)
        elif args.stage == "exclude":
            result = stage_exclude(args.work, args.ids, args.reason)
        elif args.stage == "import":
            result = stage_import(args.work, args.name, args.image, args.source, args.made_from)
        elif args.stage == "requeue":
            result = stage_requeue(args.work, args.ids, args.stages)
        elif args.stage == "redo-c":
            result = stage_redo_c(args.work, args.ids)
        elif args.stage == "redo-patch":
            result = stage_redo_patch(args.work, args.ids)
        elif args.stage == "policy":
            result = stage_policy(args.work, args.policy)
        elif args.stage == "recaption":
            result = stage_recaption(args.work, args.body_caption)
        elif args.stage == "gpu-underarm":
            result = stage_gpu_underarm(args.work, args.ids, args.variant)
        else:
            result = table[args.stage](args.work)

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
