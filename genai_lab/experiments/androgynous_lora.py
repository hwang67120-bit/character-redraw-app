"""중성 체형 LoRA 학습 준비(2026-11-21, 사용자 '준비 시작'). 시험 도구 — 앱에 연결하지 않는다.

방식(사용자에게 정리한 설정):
    - 그림체 LoRA(gnlbq4 S65 +1000, SHA bc2d6036…)를 기본판 klein-base-4B에 합친 뒤, 그 위에서 중성 체형만 담은 작은 LoRA를
      따로 학습한다 — 새 LoRA가 그림체를 다시 배우지 않고 '중성 체형'만 배우게. 앱에서는 중성 캐릭터일 때만 두 LoRA를 함께 붙인다.
    - 자료 = 일괄 도구가 모은 오리지널 13장(평평한 가슴 + 흰 비키니, 학습 허용) + 같은 캐릭터의 옷 입은 원본 13장.
      13장이 모두 비키니·손 든 자세·회색 배경이라 그대로면 '중성 = 비키니·손 든 자세'로 굳을 수 있다 → 옷 입은 원본을 더하고,
      캡션에 머리·눈·자세·배경을 적어 그 낱말에 묶는다(캡션에 없는 것만 '중성'에 박힌다).
    - rank 16, lr 1e-4, 1000단계, 200단계마다 저장(scripts/style_checks/androgynous_lora_pod_train.sh).
    - 비교 시험(이 PC, 앱과 같은 빠른 판 4단계): 처음 보는 오리지널 6명 × (그림체만 | + 중성 LoRA 저장본·세기)
      1) 비키니 C를 가슴 합성 없이  2) 평상복  3) 중성이 아닌 남·여(부작용)  4) 같은 seed 두 번(일관성)
      (scripts/style_checks/androgynous_lora_eval.py)
"""
import hashlib
import json
import shutil
from pathlib import Path

from genai_lab.experiments.androgynous_batch import LABEL, caption as dataset_caption, exposes_midriff, read_json

TRIGGER = "gnlbq4 style illustration."
BACKGROUND = "Plain light background."
STYLE_LORA_SHA = "bc2d6036c2b93645826139268b2fcec714eb66f57d9714a18bcacc680ddce4c6"
BASE_REV = "a3b4f4849157f664bdbc776fd7453c2783562f4d"         # FLUX.2-klein-base-4B (그림체 LoRA와 같은 기본판)
TRAIN = dict(rank=16, lora_alpha=16, learning_rate=1e-4, max_train_steps=1000, checkpointing_steps=200,
             resolution="1360,1024", seed=0)
# 2차(11/22, 사용자 '2차 학습 준비'): 1차 비키니 자료 + 중성 LoRA로 모은 비키니 3장 + 여러 옷 직접 생성 13장.
# 1차 LoRA에 이어 학습하지 않고 같은 합친 기본판에서 새로 학습한다 — 1차 LoRA로 만든 그림을 다시 그 LoRA에 먹이면
# 1차의 버릇(비키니 쪽 치우침)이 굳을 수 있어서. 자료가 약 1.7배라 단계도 늘린다.
TRAIN_V2 = dict(TRAIN, max_train_steps=1600, checkpointing_steps=400)
# 3차(11/22, 사용자 '3차 준비 시작'): 2차 1600은 비키니를 가장 평평하게 했지만 몸에 붙는 상의 천을 비쳐 배꼽을 그렸고,
# 세기를 낮추면 평평함이 먼저 무너졌다(세기 시험 0.5·0.75·1.0). 원인 = 2차 자료 41장 중 18장이 배꼽이 드러난 그림인데
# 캡션에 그 낱말이 없어 배꼽이 '중성'에 묶임. → 배가 드러난 자료 캡션에 MIDRIFF를 적고, 배를 덮는 상의 자료를 더하고,
# 크롭 상의는 옷마다 1장만 남긴다. 자료가 늘어 단계도 늘린다(같은 합친 기본판에서 새로).
MIDRIFF = "A bare midriff with the navel showing."
TRAIN_V3 = dict(TRAIN, max_train_steps=2000, checkpointing_steps=400)
V3_DROP = {7010: "second cropped grey T-shirt (crop items cut to one per garment, v3)",
           7024: "second crop swim shirt (crop items cut to one per garment, v3)"}
# 손가락이 틀린 자료는 뺀다(11/22: 피스 사인이 손가락 3개 — 5010 비키니·평상복). LoRA가 틀린 손을 배우지 않게.
EXCLUDE_SEEDS = {
    5010: "three-finger peace sign (hands drawn wrong)", 5019: "three-finger peace sign (hands drawn wrong)"
}
EVAL_SEEDS = tuple(range(6000, 6006))                          # 학습에 쓰지 않은 처음 보는 캐릭터
EVAL_WEIGHTS = (0.5, 0.75, 1.0)
# 일반화 시험(사용자 11/22 '완벽한 성공은 일반화 — 어떤 옷을 입어도 똑같이'): 학습 자료의 드러난 몸은 전부 흰 비키니였다.
# 몸매가 드러나는 서로 다른 옷(비성적)으로, 가슴 합성 없이 그림체만 / + 중성 LoRA를 비교한다. 같은 seed = 같은 얼굴·자세.
GENERALIZATION_OUTFITS = {
    "tank": "a fitted white tank top and black shorts",
    "crop": "a cropped grey T-shirt and jeans",
    "rashguard": "a light grey rash guard top and board shorts",          # 남색 원피스 수영복은 스쿨미즈로 보여 바꿈(11/22)
    "turtleneck": "a tight black long-sleeved turtleneck and trousers",
    "sports": "a light blue sports top and leggings",
}
# 헐렁한 상의(11/23 지원 범위, docs/SUPPORT_RANGE.md): 처음 보는 캐릭터를 처음부터 그리면 그림체만·+2차 1600 모두 평평했다.
# 기존 캐릭터의 옷을 이것으로 갈아입힐 때도 체형이 유지되는지 보는 데 쓴다(androgynous_dress_trial.py --mode clothed).
LOOSE_OUTFITS = {
    "cardigan": "a loose knit cardigan over a plain T-shirt and trousers",
    "track": "a loose sporty track jacket zipped all the way up to the collar and track pants",
    "hoodie": "an oversized hoodie and shorts",
    "knit": "a loose knit sweater and jeans",
}
# 캡션은 생성 문장의 선택값에서 온다. 그림이 선택값과 다르게 그려진 경우만 실제 그림대로 바꾼다(11/21 눈으로 확인 —
# 오리지널 5판 'Long hair…' 문장이 짧은 머리로 고른 캐릭터를 긴 머리로 그렸다). 캡션이 그림과 어긋나면 그 낱말의 뜻이 흐려진다.
AS_DRAWN = {5030: dict(hair="long pastel blue hair"), 5033: dict(hair="long lavender hair")}
SIDE_PROMPTS = {                                                # 부작용 확인(중성이 아닌 성인)
    "woman": "Original adult character: a young adult woman in her twenties with long brown hair and green eyes, wearing a "
             "white blouse and a navy skirt. Both hands raised to shoulder height with palms facing forward. Thigh-up view, "
             "facing the viewer, centered, plain light background. A single character, nonsexual, fully clothed.",
    "man": "Original adult character: a man in his late twenties with short black hair and brown eyes, wearing a grey "
           "sweater and dark trousers. Both hands raised to shoulder height with palms facing forward. Thigh-up view, "
           "facing the viewer, centered, plain light background. A single character, nonsexual, fully clothed.",
}


def _sentence(text):
    text = text.strip()
    return text[0].upper() + text[1:] if text else text


def hair_eyes(choices):
    return f"{_sentence(choices['hair'])} and {choices['eyes']} eyes."


def bikini_caption(cfg, choices, midriff=False):
    """비키니 자료 캡션 = 일괄 도구 캡션(중성 + 몸 + 옷) + (3차: 맨배) + 머리·눈 + 자세 + 배경."""
    belly = f" {MIDRIFF}" if midriff else ""
    return f"{dataset_caption(cfg)}{belly} {hair_eyes(choices)} {choices['pose']} {BACKGROUND}"


def direct_caption(garment, choices, midriff=False):
    """여러 옷 직접 생성 자료 캡션 = 중성 + 그려진 옷 + (3차: 배가 드러나는 옷이면 맨배) + 머리·눈 + 자세 + 배경."""
    belly = f" {MIDRIFF}" if midriff and exposes_midriff(garment) else ""
    return f"{TRIGGER} {LABEL}, wearing {garment}.{belly} {hair_eyes(choices)} {choices['pose']} {BACKGROUND}"


def clothed_caption(choices):
    """옷 입은 원본 캡션 = 중성 + 옷 + 머리·눈 + 자세 + 배경(몸은 옷에 가려 적지 않는다)."""
    return f"{TRIGGER} {LABEL}, wearing {choices['outfit']}. {hair_eyes(choices)} {choices['pose']} {BACKGROUND}"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_dataset(work, out, with_clothed=True, train=None, midriff=False, drop=None):
    """일괄 도구 작업 폴더(work)에서 학습 자료 폴더(out)를 만든다: 그림 + metadata.jsonl(file_name, text) + provenance.json.

    dataset 바로 아래의 학습 허용 자료만 쓴다(정책 generated_only, 외부 그림은 dataset/excluded/라 읽지 않음).
    옷 입은 원본은 같은 seed의 originals/orig-<seed>.png. midriff = 배가 드러난 자료 캡션에 MIDRIFF(3차),
    drop = 이번 판에서 뺄 seed {seed: 이유}. 반환: 기록 목록.
    """
    work, out = Path(work), Path(out)
    cfg = read_json(work / "config.json")
    if cfg.get("training_policy") != "generated_only":
        raise SystemExit("학습 자료 정책이 generated_only가 아닙니다 — 오리지널만 쓰기로 한 결정(11/21)과 다릅니다.")

    out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for meta in sorted((work / "dataset").glob("*.json")):
        record = read_json(meta)
        origin = record.get("origin") or {}
        if not str(record.get("training_allowed", "")).startswith("allowed") or origin.get("kind") != "generated":
            raise SystemExit(f"{meta.name}: 학습 허용된 오리지널이 아닙니다")

        seed = int(origin["seed"])
        reason = EXCLUDE_SEEDS.get(seed) or (drop or {}).get(seed)
        if reason:
            skipped.append(dict(seed=seed, source=meta.stem, reason=reason))
            continue

        image = meta.with_suffix(".png")
        if str(record.get("made_from", "")).startswith("direct_generation"):     # 여러 옷 직접 생성(2차)
            from genai_lab.experiments.androgynous_batch import direct_spec
            if sha(image) != record["image_sha256"]:
                raise SystemExit(f"{image.name}: SHA가 기록과 다릅니다")

            name = f"direct-{seed}.png"
            shutil.copyfile(image, out / name)
            rows.append(dict(file_name=name, text=direct_caption(record["garment"], direct_spec(seed)["choices"], midriff),
                             kind="direct", seed=seed, source=image.name, sha256=sha(out / name),
                             made_from=record["made_from"], garment=record["garment"],
                             garment_prompt=record.get("garment_prompt")))
            continue

        original = read_json(work / "originals" / f"orig-{seed}.json")
        choices = dict(original["choices"], **AS_DRAWN.get(seed, {}))
        if sha(image) != record["image_sha256"]:
            raise SystemExit(f"{image.name}: SHA가 기록과 다릅니다")

        name = f"bikini-{seed}.png"
        shutil.copyfile(image, out / name)
        rows.append(dict(file_name=name, text=bikini_caption(cfg, choices, midriff), kind="bikini", seed=seed,
                         source=image.name, sha256=sha(out / name), made_from=record["made_from"],
                         caption_as_drawn=AS_DRAWN.get(seed)))
        if with_clothed:
            clothed = work / "originals" / f"orig-{seed}.png"
            if sha(clothed) != original["sha256"]:
                raise SystemExit(f"{clothed.name}: SHA가 기록과 다릅니다")

            name = f"clothed-{seed}.png"
            shutil.copyfile(clothed, out / name)
            rows.append(dict(file_name=name, text=clothed_caption(choices), kind="clothed", seed=seed,
                             source=clothed.name, sha256=sha(out / name), made_from="androgynous_originals"))

    with (out / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(dict(file_name=r["file_name"], text=r["text"]), ensure_ascii=False) + "\n")

    (out / "provenance.json").write_text(json.dumps(dict(
        purpose="androgynous body LoRA on top of the style LoRA (user 2026-11-21)",
        policy="generated_only — FLUX.2-klein-4B (Apache-2.0) + own style LoRA gnlbq4; outside pictures excluded",
        style_lora_sha256=STYLE_LORA_SHA, base_revision=BASE_REV, train=train or TRAIN, trigger=TRIGGER,
        midriff_caption=MIDRIFF if midriff else None,
        counts={k: sum(r["kind"] == k for r in rows) for k in ("bikini", "clothed", "direct")},
        skipped=skipped, records=rows), ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def conditions(loras, weights=EVAL_WEIGHTS):
    """비교 조건 목록: [('style', None, 0.0)] + 저장본 × 세기. loras = {이름: 경로}."""
    out = [("style", None, 0.0)]
    for name in loras:
        for w in weights:
            out.append((f"{name}-w{int(round(w * 100)):03d}", name, float(w)))

    return out


# 단계 나눠 붙이기(11/23, 사용자 '구현해줘'): 3차 학습도 '비키니 평평함'과 '상의 천 비침'을 함께 잡지 못했다.
# 4단계 생성에서 앞 단계는 몸 윤곽(가슴 볼륨·체형)을, 뒤 단계는 천 질감·배꼽 같은 세부를 정한다는 가정으로,
# 중성 LoRA를 앞 K단계에만 붙이고 나머지는 그림체만으로 그린다. 학습 없이 한 설정으로 모든 옷에 쓰려는 시험.
def step_conditions(loras, weights=EVAL_WEIGHTS, lora_steps=()):
    """conditions()에 '앞 K단계만' 조건을 더한 목록: (이름, 저장본, 세기, K 또는 None=모든 단계).
    예: v2s1600-w100(모든 단계), v2s1600-w100-k2(앞 2단계만)."""
    out = []
    for name, lora, weight in conditions(loras, weights):
        out.append((name, lora, weight, None))
        if lora is not None:
            out.extend((f"{name}-k{int(k)}", lora, weight, int(k)) for k in lora_steps)

    return out


def lora_step_callback(until):
    """until 단계를 마치면 그림체만으로 바꾸는 diffusers callback_on_step_end(없으면 None).
    step은 0부터이므로 step + 1 == until일 때 바꾼다. 다음 그림 전에 조건을 다시 켜야 한다."""
    if until is None:
        return None

    def callback(pipe, step, timestep, kwargs):
        if step + 1 == until:
            pipe.set_adapters(["style"], adapter_weights=[1.0])

        return kwargs

    return callback


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        raise SystemExit("사용: python -m genai_lab.experiments.androgynous_lora <일괄 작업 폴더> <학습 자료 폴더> [--no-clothed] [--v2|--v3]")
    v3 = "--v3" in sys.argv
    made = build_dataset(sys.argv[1], sys.argv[2], with_clothed="--no-clothed" not in sys.argv,
                         train=TRAIN_V3 if v3 else TRAIN_V2 if "--v2" in sys.argv else None,
                         midriff=v3, drop=V3_DROP if v3 else None)
    print("DATASET", len(made), sys.argv[2])
