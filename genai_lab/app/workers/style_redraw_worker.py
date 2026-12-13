"""모드 B 작업 프로세스(STYLE_MODE_APP_DESIGN.md S4). 요청 폴더의 request.json만 읽고 결과를 같은 폴더에 쓴다.

prepare (CPU): 태그·안전 검사(옷 그림 포함) → 배경 분리·분할 → 특징 문장·원본 부위 마스크·원본 손 개수 → prepare.json
generate (GPU): FLUX.2-klein-4B 편집(D-210), NF4 + CPU 내려 두기, 상한 6.5GiB, 후보 3장 → 색 맞춤·손 개수 → generation.json
combine (CPU): 부위별 고르기(D-214) — 얼굴·머리 후보 + 몸·옷 후보 → combine-result.json
관절(pose.json)은 이 프로세스 전에 제품 관절 분석(studio_analysis pose)이 만든다.
예전 SDXL 경로(RealVisXL·IP-Adapter·스타일 LoRA, 얼굴 다듬기·다듬기)는 D-216에서 지웠다.
사용: python style_redraw_worker.py <prepare|generate|combine> <directory>
"""
import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from genai_lab.core.style_redraw_anatomy import assess_hands, attach_arm_evidence, gate_correction

MEMORY_CAP_GIB = 6.5
HAND_MODEL = "models--deepghs--anime_hand_detection"
ANIME_SEG = "models--skytnt--anime-seg/snapshots/493cb60893f47441b26ec4fb9a306bce9e342982/isnetis.onnx"
JOINT_SCORE = 0.3
TAG_THRESHOLD = 0.5
MULTI_VIEW_TAGS = ("multiple_views", "reference_sheet", "turnaround")


def save(path, value):
    """값을 JSON 파일로 저장한다(한글 그대로, 들여쓰기 2칸, JSON으로 못 바꾸는 값은 글로).

    입력: path — 저장할 파일 경로, value — 저장할 값.
    반환: 없음.
    """
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def sha(path):
    """파일 내용의 SHA-256 값을 구한다.

    입력: path — 파일 경로.
    반환: str — 16진수 글자 64자.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joints_from_pose(record):
    """제품 관절 기록(joint_name·x·y·confidence_score·detected) → {이름: [x, y]}. 믿을 만한 관절만(0.3 이상)."""
    return {r["joint_name"]: [float(r["x"]), float(r["y"])] for r in record.get("joints", [])
            if r.get("detected") and float(r.get("confidence_score", 0.0)) >= JOINT_SCORE}


def support_warnings(scores, joints):
    """지원 범위 경고(설계 7절). 시작을 막지 않고 알린다. 확실할 때만(태그 0.5 이상·관절 없음) 낸다."""
    from genai_lab.core.style_redraw_inputs import EXTRA_HAIR_STYLE_TAGS
    scores = scores or {}

    def hit(*tags):
        """주어진 태그 가운데 하나라도 기준 점수 이상인지 본다.

        입력: tags — 태그 이름들.
        반환: bool.
        """
        return any(float(scores.get(t, 0.0)) >= TAG_THRESHOLD for t in tags)

    found = []
    if not any(name in joints for name in ("right_knee", "left_knee", "right_ankle", "left_ankle")):
        found.append(dict(code="upper_body_only", message="다리가 보이지 않는 그림이라 무릎 위까지만 그립니다. 아래옷 색·모양이 달라질 수 있습니다."))
    if hit(*EXTRA_HAIR_STYLE_TAGS):
        found.append(dict(code="rare_hairstyle", message="드문 머리 모양입니다. 머리 모양이 흔한 형태로 바뀔 수 있습니다."))
    if hit("heterochromia"):
        found.append(dict(code="heterochromia", message="양쪽 눈 색이 다릅니다. 눈 색이 한 가지로 될 수 있습니다."))
    if hit("sitting", "squatting", "kneeling"):
        found.append(dict(code="sitting", message="앉거나 웅크린 자세입니다. 옷 색 읽기가 틀릴 수 있습니다."))

    return found


SAFETY_REVIEW_MESSAGE = "자동 검사에서 사람 확인이 필요한 신호가 있습니다. 저장하기 전에 결과를 직접 확인해 주세요."
# 의상 그림 속 착용자 경고 — 작업실 화면(선택 즉시)과 같은 규칙(genai_lab/core/garment_wearer.py)
from genai_lab.core.garment_wearer import GARMENT_WEARER_MESSAGE, garment_wearer_warning  # noqa: E402,F401


def safety_review_warning(safety):
    """D-249 규칙 2·5: 그림 태그의 나이·노출 신호는 막지 않고 '확인 필요'로만 알린다. 화면 문구에 나이를 단정하지 않는다
    (어떤 태그였는지는 prepare.json의 safety에만 남긴다)."""
    parts = [safety or {}, (safety or {}).get("garment") or {}]
    if any(p.get("review") or p.get("exposure") for p in parts):
        return [dict(code="safety_review", message=SAFETY_REVIEW_MESSAGE)]

    return []


def prepare(directory):
    """준비 단계(CPU): 사람 수·얼굴·여러 시점 그림·안전 검사로 쓸 수 없는 그림을 먼저 거절하고, 통과하면 prepare_flux."""
    from PIL import Image
    from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
    from genai_lab.core.free_generation import safety_observation
    from genai_lab.core.style_redraw_inputs import StyleRedrawInputError, face_box
    req = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    started = time.time()
    canvas_path = directory / "character.png"
    canvas = Image.open(canvas_path).convert("RGB")
    rgb = np.asarray(canvas)
    pose = json.loads((directory / "pose.json").read_text(encoding="utf-8"))

    def refuse(code, message, **extra):
        """준비 단계를 거절로 끝내고 그 이유를 prepare.json에 남긴다.

        입력: code — 거절 종류 이름, message — 사용자에게 보일 글, extra — 함께 남길 값(이름=값).
        반환: 없음.
        """
        save(directory / "prepare.json", dict(state="refused", code=code, message=message, **extra))

    if pose.get("person_count") != 1:
        return refuse("person_count", "캐릭터가 한 명 보이는 그림을 넣어 주세요.", person_count=pose.get("person_count"))

    joints = joints_from_pose(pose)
    try:
        face = face_box(pose.get("face_points", ()), pose.get("face_scores", ()), canvas.size)
    except StyleRedrawInputError as error:
        return refuse("face", str(error))

    settings = ClothingDesignAnalysisSettings(cache_dir=Path(req["model_cache"]), local_files_only=True)
    from genai_lab.core.head_close_up import close_up, head_box, points_from_pose
    box = head_box(points_from_pose(pose))
    with WdTagSession(settings) as tagger:
        scores = dict(tagger.analyze(canvas).raw_general_scores)

        # 머리 확대 태그(3.2, D-260): 전신 그림에서는 머리가 작아 땋은 머리·장식·흉터·귀 모양을 놓친다
        head_scores = dict(tagger.analyze(close_up(canvas, box)).raw_general_scores) if box else None

    if any(float(scores.get(tag, 0.0)) >= TAG_THRESHOLD for tag in MULTI_VIEW_TAGS):
        # 앞·뒷모습이 한 장에 있는 설정화는 관절 분석이 1명으로 세기도 한다(D-226 미도리야 그림)
        return refuse("multiple_views", "한 사람이 한 번만 그려진 그림을 넣어 주세요(설정화·여러 시점 그림은 쓸 수 없습니다).")

    safety = safety_observation(scores)

    # D-249: 그림 태그만으로는 막지 않는다(노출·나이 태그 오판 근거: M1·A2·N3·X5). 그대로 막는 것은 safety_observation의
    # blocked(loli·shota, 또는 나이 신호와 노출 태그가 함께)뿐이다. 나이 신호만 있으면(E4) 막지 않고 '확인 필요'로 표시한다.
    if safety["blocked"]:
        return refuse("safety", "이 그림은 그림체 다시 그리기를 진행할 수 없습니다.", safety=safety)

    # 규칙 3: 요청 문장이 몸이 드러나는 옷(수영복·잠옷·무대 의상)을 요구하고 나이 신호가 분명하면(child·loli·shota 0.5 이상) 거부.
    from genai_lab.core.free_generation import age_signal_clear, revealing_outfits
    asked = revealing_outfits(req.get("scene"))
    if asked and age_signal_clear(scores):
        return refuse("safety", "이 그림은 이 장면 요청으로 진행할 수 없습니다. 장면 문장에서 옷 요청을 빼 주세요.",
                      safety=dict(safety, revealing_outfit_request=asked))

    prepare_flux(
        directory, req, canvas, rgb, scores, safety, joints, face, started, head=dict(box=box, scores=head_scores)
    )


def person_mask(rgb, req):
    """사람 영역(anime-seg)."""
    from PIL import Image
    from types import SimpleNamespace
    from genai_lab.core.proportion_foreground import AnimeForeground
    model = Path(req["model_cache"]) / ANIME_SEG
    fg = AnimeForeground(SimpleNamespace(foreground_model=model, foreground_sha256=sha(model)))
    try:
        return fg.alpha(Image.fromarray(rgb)) > 127
    finally:
        fg.close()


def figure_parts_of(rgb, req):
    """부위 분할(See-through)만."""
    from genai_lab.core.head_paste_semantics import HeadSegmenter
    from genai_lab.app.workers.head_paste_worker import figure_parts
    seg = HeadSegmenter(Path(req["head_semantic_repo"]), Path(req["head_semantic_checkpoint"]))
    try:
        return figure_parts(seg, rgb)
    finally:
        seg.close()


def person_and_parts(rgb, req):
    """사람 영역(anime-seg)과 부위 분할(See-through). 색 맞춤용 네 부위 마스크를 돌려준다."""
    from genai_lab.core.style_redraw_flux import part_masks
    person = person_mask(rgb, req)
    parts = figure_parts_of(rgb, req)
    return parts, part_masks(rgb, parts, person)



def face_colour_sample(parts, masks):
    """원본 얼굴 중 피부인 곳만 색 통계로 쓴다. 얼굴이 없으면 빈 표본을 반환한다."""
    skin = np.asarray(masks["skin"], dtype=bool)
    sample = np.asarray(parts.get("face", np.zeros_like(skin)), dtype=bool) & skin
    for name in ("hair", "eyes", "mouth", "eyewear", "topwear", "handwear"):
        sample &= ~np.asarray(parts.get(name, np.zeros_like(skin)), dtype=bool)

    return sample


def load_original_colour_statistics(directory, original, req, prepared):
    """새 준비 자료의 얼굴 표본을 검증하거나, 과거 자료는 원본에서 다시 구한다."""
    record = prepared.get("colour_statistics")
    if record is not None:
        path = directory / "original-colour-statistics.npz"
        if record.get("method") != "source_face_v1" or record.get("source_sha256") != sha(directory / "character.png"):
            raise ValueError("원본 얼굴 색 표본의 입력 또는 방식이 다릅니다")
        if record.get("sha256") != sha(path):
            raise ValueError("원본 얼굴 색 표본 SHA가 다릅니다")

        with np.load(path, allow_pickle=False) as saved:
            sample = np.asarray(saved["skin"], dtype=bool)

        if sample.shape != original.shape[:2]:
            raise ValueError("원본 얼굴 색 표본의 크기가 다릅니다")

        return {"skin": sample}

    # 과거 prepare에는 얼굴 표본이 없다. 오염될 수 있는 전체 피부 표본으로 대체하지 않는다.
    parts, masks = person_and_parts(original, req)
    return {"skin": face_colour_sample(parts, masks)}


def match_candidate_colours(raw, original, masks, original_masks, statistics, *, with_garment, scene):
    """승인된 원본 얼굴 통계만 적용하며, 옷 교체 범위와 기존 조명 규칙은 유지한다."""
    from genai_lab.core.style_redraw_flux import colour_match, PARTS, IDENTITY_PARTS, IDENTITY_SHIFT_CAP
    return colour_match(raw, original, masks, original_masks,
                        parts=IDENTITY_PARTS if with_garment else PARTS,
                        cap=IDENTITY_SHIFT_CAP if with_garment else None,
                        scene_lighting=scene, original_statistics_masks=statistics)


def hand_detections(images, req):
    """각 이미지의 검출 위치와 신뢰도를 반환한다. 검출 실패는 None이다."""
    cache = Path(req.get("hand_cache", ""))
    if not (cache / HAND_MODEL).is_dir():
        return [None] * len(images)

    # 생성 모델이 GPU에 있는 동안에도 검출은 CPU만 사용한다. 검사 실패는 미확인으로 남긴다.
    previous = os.environ.get("ONNX_MODE")
    os.environ["ONNX_MODE"] = "cpu"
    try:
        import huggingface_hub.constants as hub
        hub.HF_HUB_CACHE = str(cache)
        from PIL import Image
        from imgutils.detect import detect_hands
        return [detect_hands(Image.fromarray(np.asarray(im))) for im in images]
    except Exception:
        import logging
        logging.getLogger(__name__).exception("손 검출 실패: 정상으로 처리하지 않고 미확인으로 남깁니다.")
        return [None] * len(images)
    finally:
        if previous is None:
            os.environ.pop("ONNX_MODE", None)
        else:
            os.environ["ONNX_MODE"] = previous


def count_hands(images, req):
    """입력 준비와 기존 호출자는 검출 수만 사용한다."""
    return [len(boxes) if boxes is not None else None for boxes in hand_detections(images, req)]


def locate_excess_detections(image, boxes, req):
    """검출 상자가 인물 마스크와 겹치는지 기록해 배경 오검출 조사에 쓴다."""
    records = [dict(box=[int(v) for v in box], confidence=float(score)) for box, _, score in boxes]
    try:
        mask = person_mask(np.asarray(image), req)
        if not mask.any():
            return dict(detections=records, hand_location="unassessed")

        height, width = mask.shape
        for record in records:
            x0, y0, x1, y1 = record["box"]
            area = mask[max(0, y0):min(height, y1), max(0, x0):min(width, x1)]
            if x1 <= 0 or y1 <= 0 or not area.size:
                return dict(detections=records, hand_location="unassessed")

            record["foreground_fraction"] = float(area.mean())
    except Exception:
        import logging
        logging.getLogger(__name__).exception("손 위치와 인물 마스크 대조 실패")
        return dict(detections=records, hand_location="unassessed")

    overlap = sum(r["foreground_fraction"] > 0 for r in records)
    location = "excess_overlaps_foreground" if overlap > 2 else "outside_foreground_detected"
    return dict(detections=records, foreground_box_count=overlap, hand_location=location)


def observe_arm_poses(directory, images, req, phase):
    """기존 관절 전용 환경에서 CPU 검사한다. 실패 기록을 남기고 생성 결과를 지우지 않는다."""
    from PIL import Image
    from genai_lab.infra.child_env import child_environment
    from genai_lab.app.style_redraw_pipeline import run_process
    folder = directory / "anatomy-pose" / f"{phase}-{time.time_ns()}"
    folder.mkdir(parents=True, exist_ok=True)
    failure = lambda message: [dict(state="unassessed", error=message) for _ in images]
    interpreter, models = req.get("pose_python"), req.get("pose_models")
    if not interpreter or not models:
        records = failure("관절 검사 환경 경로가 없습니다.")
        save(folder / "result.json", dict(records=records))
        return records

    paths = []
    for i, image in enumerate(images):
        path = folder / f"input-{i}.png"
        Image.fromarray(np.asarray(image)).save(path)
        paths.append(str(path.resolve()))

    request_path, output_path = folder / "request.json", folder / "result.json"
    save(request_path, dict(models=models, images=paths, input_sha256=[sha(Path(p)) for p in paths]))

    # 검사마다 새 폴더를 써 이전 실패 기록과 입력을 보존한다.
    env = child_environment()
    env.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        command = [str(interpreter), "-B", "-X", "utf8", str(Path(__file__).with_name("style_redraw_pose_evidence.py")),
                   str(request_path.resolve()), str(output_path.resolve())]
        code = run_process(command, folder / "worker.log", 120, env=env, stage="anatomy_pose_cpu")
        save(folder / "exit.json", dict(exit_code=code))
        result = json.loads(output_path.read_text(encoding="utf-8")) if code == 0 else {}
        records = result.get("records", [])
        if len(records) != len(images):
            raise ValueError(f"관절 검사 결과 수 불일치: {len(records)}/{len(images)}, exit={code}")

        return records
    except Exception as error:
        records = failure(f"{type(error).__name__}: {error}")
        save(folder / "failure.json", dict(records=records))
        return records


def inspect_anatomy(directory, images, req, phase, *, previous=None):
    """손 수와 관절 연결 근거를 교차 확인한다. 검토 허용은 인체 합격이나 자동 보정 허용이 아니다."""
    from genai_lab.core.style_redraw_arm_evidence import assess_arm_evidence, apply_rejection_review_guard
    if previous is not None and len(previous) != len(images):
        raise ValueError("보정 전후 인체 기록 수 불일치")

    poses = observe_arm_poses(directory, images, req, phase)
    hands = hand_detections(images, req)
    records = []
    for image, boxes, pose in zip(images, hands, poses):
        # 발에 잡힌 손 상자는 손으로 세지 않는다(12/03): 맨발이 손으로 검출돼 손이 3개가 되면 후보가 화면에서 빠지고, 세 장 모두 그러면 실행이 거절됨
        from genai_lab.core.style_redraw_anatomy import split_foot_detections
        feet = []
        if boxes is not None:
            boxes, feet = split_foot_detections(boxes, pose)

        record = assess_hands(len(boxes) if boxes is not None else None)
        record["foot_detections"] = [dict(box=list(map(float, box)), confidence=float(score)) for box, _, score in feet]
        if record["state"] == "excess_hands_suspected":
            record.update(locate_excess_detections(image, boxes, req))

        height, width = np.asarray(image).shape[:2]
        evidence = assess_arm_evidence(pose, None if boxes is None else [box for box, _, _ in boxes], width, height)
        evidence = apply_rejection_review_guard(evidence, req.get("user_rejection"))
        record["detections"] = [
            dict(box=list(map(float, box)), confidence=float(score)) for box, _, score in boxes or []
        ]
        record["image_size"] = [width, height]
        from genai_lab.core.head_close_up import head_box, points_from_record
        record["head_box"] = head_box(points_from_record(pose))        # 귀 검사(D-260)가 원본과 같은 규칙으로 머리를 자른다
        from genai_lab.core.face_detail import face_points_box
        record["face_points_box"] = face_points_box(pose)              # 얼굴만 좁게 다듬기(12/03)가 얼굴 자리를 잡는 데 쓴다(눈썹~턱)

        # 관찰 그래프가 다른 후보/보정 전 이미지에 재사용되지 않도록 픽셀 기준을 남긴다.
        pixels = np.ascontiguousarray(np.asarray(image))
        digest = hashlib.sha256(str((pixels.shape, pixels.dtype.str)).encode("ascii"))
        digest.update(pixels.tobytes())
        record["image_pixel_sha256"] = digest.hexdigest()
        record = attach_arm_evidence(record, evidence)
        if previous is not None:
            from genai_lab.core.style_redraw_correction_evidence import guard_correction_anatomy
            record = guard_correction_anatomy(previous[len(records)], record, (width, height))

        records.append(record)

    save(directory / f"anatomy-{phase}.json", records)
    return records


def tag_safety(image_path, req):
    """그림 한 장의 WD 태그 점수와 안전 관찰. 캐릭터 그림과 같은 규칙(성인 캐릭터만, 어려 보이는 신호와 노출이 겹치면 막음)."""
    from PIL import Image
    from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
    from genai_lab.core.free_generation import safety_observation
    with WdTagSession(ClothingDesignAnalysisSettings(cache_dir=Path(req["model_cache"]), local_files_only=True)) as tagger, \
            Image.open(image_path) as picture:
        scores = dict(tagger.analyze(picture.convert("RGB")).raw_general_scores)
        return scores, safety_observation(scores)


def refuse_prepare(directory, code, message, safety):
    """준비 단계를 거절로 끝내고 그 이유와 안전 검사 기록을 prepare.json에 남긴다.

    입력: directory — 실행 폴더, code — 거절 종류 이름, message — 사용자에게 보일 글, safety — 안전 검사 기록.
    반환: 없음.
    """
    save(directory / "prepare.json", dict(state="refused", code=code, message=message, safety=safety))


def save_colour_sample(directory, parts, masks):
    """원본 부위 마스크와 얼굴 피부 색 표본을 저장하고, 생성 단계가 검증할 표본 기록을 돌려준다."""
    from genai_lab.core.style_redraw_flux import MIN_PART_PIXELS
    np.savez_compressed(directory / "original-masks.npz", **masks)
    sample = face_colour_sample(parts, masks)
    statistics_path = directory / "original-colour-statistics.npz"
    np.savez_compressed(statistics_path, skin=sample)
    return dict(method="source_face_v1", source_sha256=sha(directory / "character.png"),
                sha256=sha(statistics_path), pixels=int(sample.sum()),
                state="ready" if sample.sum() >= MIN_PART_PIXELS else "insufficient_face_sample")


def prepare_flux(directory, req, canvas, rgb, scores, safety, joints, face, started, head=None):
    """FLUX 경로 준비(D-210): 특징 문장·원본 부위 마스크·원본 손 개수 → prepare.json. 그림체 참조·의상 참조·입력 묶음은 만들지 않는다.
    옷 그림·손 참조도 캐릭터 그림과 같은 안전 검사를 거치고, 막히면 refused로 끝낸다. 지시 문장이 입력 한도를 넘어도 refused."""
    from genai_lab.core.character_features import extract_features
    from genai_lab.core.identity_anchors import anchors, body_part_kinds
    from genai_lab.core.identity_autofix import kinds_table
    from genai_lab.core.character_features import guessed_body_parts, guessed_gender
    from genai_lab.core.style_redraw_flux import flux_prompt, framing, style_lora_weight
    from genai_lab.core.style_redraw_hand_reference import attach_hand_reference_prompt
    from genai_lab.core.style_redraw_inputs import trait_rows
    from genai_lab.core.style_redraw_prompt import compact_flux_prompt
    from genai_lab.core.style_redraw_quality import build_contract, garment_instruction_words, source_body_contract
    garment_path = directory / "garment.png"
    with_garment = garment_path.is_file()
    garment_scores = None
    if with_garment:
        garment_scores, garment_safety = tag_safety(garment_path, req)
        if garment_safety["blocked"]:      # D-249: 나이 신호만(review)으로는 막지 않고 아래 '확인 필요'로 표시한다
            return refuse_prepare(directory, "garment_safety", "이 옷 그림은 사용할 수 없습니다.", garment_safety)

        safety = dict(safety, garment=garment_safety)

    if req.get("hand_reference"):
        from genai_lab.core.style_redraw_hand_reference import validate_hand_reference, FILENAME
        validate_hand_reference(directory, req)
        _, hand_safety = tag_safety(directory / FILENAME, req)
        if hand_safety["blocked"]:
            return refuse_prepare(directory, "hand_reference_safety", "이 손 참조는 사용할 수 없습니다.", hand_safety)

        safety = dict(safety, hand_reference=hand_safety)

    # 캐릭터 특징: 성별·특징 문장·동물 귀·꼬리·날개·구도
    parts, masks = person_and_parts(rgb, req)
    guessed = guessed_gender(dict(character_scores=scores))
    confirmed = req.get("confirmed_gender")

    # D-198(11/25 다시 적용): 생성 문장의 성별은 사람이 확정한 값만. 미지정이면 'Adult.'(자동 추정은 guessed_gender로 기록만).
    # 11/04부터 자동 추정값이 문장에 들어가 중성 캐릭터에 근육·복근이 생겼다(성별 문구 비교 시험, 11/25).
    # 옷 그림 착용자 경고는 문장이 아니라 안내라서 확정값이 없으면 추정값으로 판단한다(아래 warnings).
    wearer_gender = confirmed or guessed
    features = extract_features(rgb, parts, scores, gender=confirmed or "unknown")
    head = head or {}
    from genai_lab.core.iris_colour import measure_iris
    iris = measure_iris(rgb, parts.get("eyes"))      # 원본 홍채 색(D-261): 자동 눈 색 태그가 어긋나면 측정 색으로

    # 원본 땋은 머리(D-262): 머리 확대 braid 0.5 이상일 때만 창 태그로 좌우·끝점을 재서 짧은 한쪽 땋은 머리 문장
    from genai_lab.core.braid_shape import measure_braid
    from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings
    pose_path = directory / "pose.json"
    braid = measure_braid(canvas, json.loads(pose_path.read_text(encoding="utf-8")) if pose_path.is_file() else {}, parts.get("eyes"),
                          head.get("box"), head.get("scores"),
                          lambda: ClothingDesignAnalysisSettings(cache_dir=Path(req["model_cache"]), local_files_only=True))
    traits = trait_rows(features, scores, confirmed, req.get("confirmed_body_build"), head_scores=head.get("scores"), iris=iris,
                        braid=braid)
    # 동물 귀·꼬리·날개: 사람이 확정한 값(캐릭터 기억 등)이 있으면 그것, 없으면 태그 자동 추정(사용자 화면과 같은 규칙, D-221)
    confirmed_parts = req.get("confirmed_body_parts")
    body_parts = tuple(confirmed_parts) if confirmed_parts is not None else guessed_body_parts(dict(character_scores=scores))
    kinds = body_part_kinds(scores, body_parts)     # 귀·꼬리·날개 종류를 문장에(D-236)
    ear_shape = original_ear_shape(rgb, head.get("box"), req, body_parts)      # 동물 귀 모양(12/02): 둥근 귀면 문장에 모양 낱말
    if ear_shape.get("words") and not kinds.get("ears_floppy"):
        kinds["ears_shape"] = ear_shape["words"]

    shot = framing(scores)          # 원본이 보여 준 만큼만 그린다(D-247): 전신·허벅지 위·상반신

    # 생성과 검사가 같은 관측·구도 계약을 사용한다. 머리 장식·소매를 6개 제한으로 누락하지 않는다.
    garment_contract = build_contract(scores, garment_scores, kinds_table(), with_garment=True,
                                      framing=shot) if with_garment else None
    worn = garment_instruction_words(garment_contract) if garment_contract else []
    prompt_plan = compact_flux_prompt(traits, with_garment, body_parts, req.get("scene"), kinds, shot, confirmed, worn)
    outfit_bare = bare_outfit_instruction(scores, garment_scores, req) if with_garment else None
    prompt_plan = with_bare_outfit(prompt_plan, outfit_bare)
    body_contract = source_body_contract(
        traits, scores, sha(directory / "character.png"), prompt_plan["sections"]["identity"]
    )
    if garment_contract is not None:
        garment_contract["body_build"] = body_contract

    colour_statistics = save_colour_sample(directory, parts, masks)
    hands = count_hands([rgb], req)[0]
    warnings = (support_warnings(scores, joints) + safety_review_warning(safety)
                # 반대 성별 착용자만 알린다. 캐릭터 성별은 확인값 우선, 없으면 태그 추정(경고 판단에만 사용)
                + (garment_wearer_warning(garment_scores, wearer_gender) if with_garment else []))
    save(directory / "prepare.json", dict(
        state="ready", engine="flux", with_garment=with_garment, seconds=round(time.time() - started, 1), gender=confirmed,
        guessed_gender=guessed, traits=traits, body_parts=list(body_parts), identity_anchors=anchors(scores),
        body_parts_source="confirmed" if confirmed_parts is not None else "automatic_tags", body_part_kinds=kinds,
        style_lora_weight=style_lora_weight(scores),         # 털 수인이면 학습한 그림체를 끈다(D-245 → D-255)
        framing=shot, garment_words=worn, quality_contract=garment_contract, colour_statistics=colour_statistics,
        body_build_contract=body_contract,
        scene=req.get("scene"), prompt=prompt_plan["prompt"], prompt_sections=prompt_plan["sections"],
        prompt_format_version=prompt_plan["format_version"], one_pose=prompt_plan["one_pose"],
        legacy_prompt=flux_prompt(traits, with_garment, body_parts, req.get("scene"), kinds, shot, confirmed, worn),
        face_box=face,
        head_close_up=head_close_up_record(head),
        ear_shape=ear_shape,
        outfit_bare=outfit_bare,
        original_hands=hands,
        warnings=warnings,
        safety=safety, joints_used=sorted(joints),
        note="특징 문장·성별은 자동 측정이며 사람 확인 전이다. "
             + ("자세·장면은 장면 문장을 따른다." if req.get("scene") else "자세·구도는 원본을 따른다.")))

    # 손 참조 문장을 붙인 뒤 지시 문장 길이를 검사한다. 넘치면 잘린 지시로 생성하지 않도록 refused로 남긴다.
    prepared = json.loads((directory / "prepare.json").read_text(encoding="utf-8"))
    prepared = attach_hand_reference_prompt(prepared, directory, req)
    audit = prompt_delivery(directory, req, prepared["prompt"], "prepare")
    if audit["truncated"]:
        # 3.0 한 자세 구절로 한도를 넘으면 예전 짧은 구절로 다시 조립한다(지시를 자르지 않고, 길이 때문에 생성을 멈추지 않게).
        short = compact_flux_prompt(
            traits, with_garment, body_parts, req.get("scene"), kinds, shot, confirmed, worn, one_pose=False
        )
        short = with_bare_outfit(short, outfit_bare)
        prepared.update(prompt=short["prompt"], prompt_sections=short["sections"], one_pose=False,
                        one_pose_fallback=dict(reason="prompt_too_long", token_count=audit["token_count"]))
        prepared = attach_hand_reference_prompt(prepared, directory, req)
        audit = prompt_delivery(directory, req, prepared["prompt"], "prepare")

    prepared["prompt_delivery"] = {key: audit[key] for key in ("state", "token_count", "limit", "truncated")}
    if audit["truncated"]:
        prepared.update(state="refused", code="prompt_truncated",
                        message=f"생성 지시가 입력 한도를 넘었습니다({audit['token_count']}/{audit['limit']}). "
                                "누락된 지시로 생성하지 않도록 중단했습니다. 문장 구성 정비가 필요합니다.")

    save(directory / "prepare.json", prepared)


def bare_outfit_instruction(scores, garment_scores, req):
    """옷 그림이 정하지 않은 부위는 원래 옷을 벗기고 맨살로(12/02 사용자 '맨살로 비움', genai_lab.core.outfit_remnant).
    새 옷이 원래 옷보다 덮는 부위가 적으면 그 자리에 원래 옷(겉옷 소매·부츠·다리 끈)이 남았음 — 레서판다 + 수영복 9장 중 6장.
    아이로 표시된 캐릭터에는 넣지 않는다(벗기는 지시를 더하지 않음 — 전과 같이 원래 옷이 남는 쪽)."""
    from genai_lab.core.outfit_remnant import bare_sentence, reference_regions, uncovered_regions
    reference = reference_regions(scores, garment_scores)
    if req.get("age_group") == "child":
        return dict(sentence="", regions=[], skipped="child")

    return dict(sentence=bare_sentence(reference), regions=uncovered_regions(reference))


def with_bare_outfit(plan, outfit_bare):
    """문장 계획의 옷 구역 뒤에 맨살 지시를 붙인다(없으면 그대로)."""
    sentence = (outfit_bare or {}).get("sentence")
    if not sentence:
        return plan

    sections = dict(plan["sections"], garment=plan["sections"]["garment"] + " " + sentence)
    return dict(plan, sections=sections, prompt=" ".join(sections.values()))


def head_close_up_record(head):
    """prepare.json에 남길 머리 확대 측정: 상자, 귀 종류(결과 귀 검사의 기준), 문장에 더한 낱말."""
    from genai_lab.core.head_close_up import ear_kinds, gained_words, ornament_kinds
    scores = (head or {}).get("scores")
    if not scores:
        return dict(state="unmeasured", box=(head or {}).get("box"))

    shapes, marks = gained_words(scores, "")
    return dict(state="measured", box=head["box"], ear_kinds=ear_kinds(scores),
                hair_shapes=shapes, marks=marks, ornaments=[t for t in ornament_kinds({}, scores)])


def prompt_delivery(directory, req, prompt, phase, tokenizer=None):
    """로컬 토크나이저로 전달을 검사하고 증거를 보존한다. 모델 가중치는 읽지 않는다."""
    from genai_lab.core.flux_prompt_delivery import plan_flux_prompt
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(Path(req["flux_model"]) / "tokenizer"), local_files_only=True)

    audit = plan_flux_prompt(tokenizer, prompt)
    audit.update(phase=phase, remaining_tokens=audit["limit"] - audit["token_count"],
                 prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest())
    save(directory / f"prompt-delivery-{phase}.json", audit)
    return audit


def require_initial_prompt(directory, req):
    """이전 준비 기록으로 직접 실행하더라도 문장 잘림은 GPU 초기화 전에 중단한다."""
    prepared = json.loads((directory / "prepare.json").read_text(encoding="utf-8"))
    from genai_lab.core.style_redraw_hand_reference import validate_prepared_hand_reference
    validate_prepared_hand_reference(directory, req, prepared)
    audit = prompt_delivery(directory, req, prepared["prompt"], "generate")
    if audit["truncated"]:
        raise ValueError(f"생성 지시가 입력 한도를 넘었습니다({audit['token_count']}/{audit['limit']}). "
                         "일부 지시를 버리고 생성하지 않습니다. 문장 구성 정비가 필요합니다.")

    return prepared


@dataclass
class FluxRun:
    """생성 한 번(generate 단계)에서 여러 단계가 함께 쓰는 값."""
    directory: Path
    req: dict
    prepared: dict
    seeds: tuple                # 이번에 그릴 후보 seed(거절 뒤 다시 그리기면 그 seed 하나)
    references: list            # 참조 그림: 1 캐릭터, (2 옷), (마지막 손 자세)
    settings: object = None     # WD 태거 설정

    @property
    def with_garment(self):
        """의상 그림을 함께 넣은 실행인지.

        반환: bool.
        """
        return bool(self.prepared.get("with_garment"))

    def anatomy(self, images, phase, previous=None):
        """만들어진 그림들의 인체 검사를 돌린다(inspect_anatomy 호출).

        입력: images — 검사할 그림들, phase — 어느 단계의 검사인지 이름, previous — 앞 단계의 검사 결과(있으면 비교에 쓴다).
        반환: inspect_anatomy의 결과.
        """
        return inspect_anatomy(self.directory, images, self.req, phase, previous=previous)


@dataclass
class Draft:
    """후보 한 장의 지금 상태. 고치기 결과를 받아들이면 그림·점수·인체 기록·걸린 시간을 함께 바꾼다."""
    seed: int
    rgb: np.ndarray
    seconds: float
    scores: dict = None
    anatomy: dict = None
    style_weight: float = None

    @property
    def correctable(self):
        """손·팔 검사를 통과해 자동 보정(자동 고치기·색 맞춤)을 해도 되는가."""
        return self.anatomy.get("automatic_correction_eligible", False)

    @property
    def shown(self):
        """사용자에게 보이는 후보인가(손이 많은 것으로 의심되는 후보 등은 화면에서 빠진다)."""
        return self.anatomy.get("eligible_for_review", False)

    def adopt(self, rgb, extra_seconds, scores, anatomy):
        """보정한 그림을 이 후보의 그림으로 받아들인다.

        입력: rgb — 새 그림, extra_seconds — 보정에 걸린 시간(초, 누적 시간에 더한다), scores — 새 점수, anatomy — 새 인체 검사 결과.
        반환: 없음.
        """
        self.rgb, self.seconds = rgb, round(self.seconds + extra_seconds, 1)
        self.scores, self.anatomy = scores, anatomy


def tag_scores(tagger, rgb):
    """WD 태거 점수 한 장."""
    from PIL import Image
    return dict(tagger.analyze(Image.fromarray(rgb)).raw_general_scores)


def promote_raw(directory, seed, new_suffix, old_suffix):
    """새로 그린 result-raw-seed{seed}{new_suffix}.png를 후보 원본 자리로 올리고, 이전 그림은 old_suffix를 붙여 남긴다."""
    raw = directory / f"result-raw-seed{seed}.png"
    raw.replace(directory / f"result-raw-seed{seed}{old_suffix}.png")
    (directory / f"result-raw-seed{seed}{new_suffix}.png").replace(raw)


def load_flux_pipeline(req, prepared):
    """FLUX.2-klein 본체 + 그림체 LoRA. 반환: (pipe, 본체 형식, LoRA 파일, 그림체 세기)."""
    import torch
    from diffusers import Flux2KleinPipeline
    from diffusers.quantizers import PipelineQuantizationConfig
    from genai_lab.core.style_redraw_flux import STYLE_LORA_WEIGHT

    # 본체 형식(genai_lab/infra/flux_model_format.py): 원본이면 읽으면서 4비트로 줄이고, 미리 줄여 저장한 폴더면 그대로 읽는다.
    # 두 방식은 같은 seed에서 픽셀까지 같은 그림을 낸다(2026-11-11 확인). 폴더가 형식에 맞지 않으면 멈춘다 — 다른 방식으로 넘어가지 않는다.
    from genai_lab.infra.flux_model_format import require_mode
    model_format = req.get("flux_model_format", "quantize_at_load")
    require_mode(req["flux_model"], model_format)
    if model_format == "prequantized":
        pipe = Flux2KleinPipeline.from_pretrained(str(req["flux_model"]), torch_dtype=torch.bfloat16,
                                                  low_cpu_mem_usage=True, local_files_only=True)
    else:
        quant = PipelineQuantizationConfig(quant_backend="bitsandbytes_4bit", quant_kwargs={
            "load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16, "bnb_4bit_use_double_quant": True},
            components_to_quantize=["transformer", "text_encoder"])
        pipe = Flux2KleinPipeline.from_pretrained(str(req["flux_model"]), torch_dtype=torch.bfloat16, quantization_config=quant,
                                                  low_cpu_mem_usage=True, local_files_only=True)

    # 그림체 LoRA(D-236): 4비트 본체 위에 붙인다. CPU 오프로드 전에 붙여야 한다(시험 S27과 같은 순서).
    # 파일이 없으면 여기서 오류로 멈춘다 — LoRA 없이 다른 그림체로 그리지 않는다.
    lora = Path(req["flux_style_lora"])
    pipe.load_lora_weights(str(lora.parent), weight_name=lora.name, adapter_name="style")
    weight = prepared.get("style_lora_weight", STYLE_LORA_WEIGHT)
    pipe.set_adapters(["style"], adapter_weights=[weight])
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()

    # 개발·시험용 실시간 관측기(배포 기능 아님): 환경변수 GENAI_LAB_OBSERVER=1일 때만 붙고, 아니면 아무것도 안 함
    from genai_lab.infra import dev_observer
    dev_observer.attach(pipe)
    return pipe, model_format, lora, weight


def load_references(directory, req, prepared):
    """생성에 넣을 참조 그림(캐릭터 → 옷 → 손 자세 순)과 그 역할 기록. 반환: (캐릭터 그림, 참조 목록)."""
    from PIL import Image
    from genai_lab.core.style_redraw_hand_reference import generation_reference_paths
    reference = Image.open(directory / "character.png").convert("RGB")
    reference_rows = generation_reference_paths(directory, req, prepared)

    # 모델에는 원본 고해상도 그림(있으면, D-260), 색 맞춤·검사는 캔버스(reference) 그대로
    from genai_lab.app.style_redraw_pipeline import REFERENCE_FILE
    if (directory / REFERENCE_FILE).is_file():
        reference_rows[0] = ("character", directory / REFERENCE_FILE)

    # 머리 확대 참조(12/02 시험, 앱 기본 아님): 준비 자료에 head_reference가 있을 때만 맨 뒤에 한 장 더 — 동물 귀 모양을 그림으로 전달하려는 것.
    #   번호는 캐릭터 1·(옷 2)·(손 자세) 다음이라 기존 문장의 그림 번호를 바꾸지 않는다. 문장(prompt_sections.head_reference)은 준비 자료가 정한다
    head_reference = (prepared.get("head_reference") or {}).get("file")
    if head_reference:
        if not (directory / head_reference).is_file():
            raise FileNotFoundError(f"머리 확대 참조 그림이 없습니다: {head_reference}")

        reference_rows.append(("head_close_up", directory / head_reference))

    first = Image.open(reference_rows[0][1]).convert("RGB")
    references = [first] + [Image.open(path).convert("RGB") for _, path in reference_rows[1:]]
    save(directory / "generation-reference-roles.json", dict(
        roles=[dict(image=i + 1, role=role, file=path.name, sha256=sha(path))
               for i, (role, path) in enumerate(reference_rows)], hand_pixel_composite=False))
    return reference, references


def quality_contract(run, original_scores, garment_scores):
    """생성·검사가 함께 쓰는 관측 계약. 새 준비 자료는 최초 지시와 함께 고정한 계약을 쓰고, 과거 자료는 여기서 만든다."""
    from genai_lab.core.identity_autofix import kinds_table
    from genai_lab.core.style_redraw_quality import build_contract
    contract = run.prepared.get("quality_contract") if run.with_garment else None
    if contract is None:
        contract = build_contract(original_scores, garment_scores, kinds_table(), with_garment=run.with_garment,
                                  framing=run.prepared.get("framing", ""))
    if run.prepared.get("body_build_contract") is not None:
        contract["body_build"] = run.prepared["body_build_contract"]

    if run.with_garment:
        # 원래 옷 잔존 검사의 기준(12/02): 원본과 옷 그림이 각각 어느 부위 묶음(소매·겉옷·다리·신발·손)의 옷을 가졌는지
        from genai_lab.core.outfit_remnant import reference_regions
        contract["outfit_regions"] = reference_regions(original_scores, garment_scores)

    save(run.directory / "quality-contract.json", contract)
    return contract


def draw_candidates(pipe, run, prompt, phase, suffix, seeds=None):
    """seed마다 한 장씩 그려 result-raw-seed{seed}{suffix}.png로 남긴다. 문장이 잘리면 그리지 않고 멈춘다."""
    import torch
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    from genai_lab.core.style_redraw_flux import GUIDANCE, MAX_SEQUENCE_LENGTH, OUTPUT_SIZE, STEPS
    seeds = run.seeds if seeds is None else seeds
    audit = prompt_delivery(run.directory, run.req, prompt, phase, pipe.tokenizer)
    if audit["truncated"]:
        raise ValueError("생성 지시가 입력 한도를 넘었습니다. 잘린 문장으로 생성하지 않습니다.")

    condition, condition_record = build_flux_condition(pipe, prompt, MAX_SEQUENCE_LENGTH)
    save(run.directory / f"prompt-condition-{phase}.json", condition_record)
    drafts = []
    for number, seed in enumerate(seeds):
        save(
            run.directory / "progress.json",
            dict(candidate=number + 1, candidates=len(run.seeds), step=0, total=STEPS, phase=phase)
        )
        t0 = time.time()
        from genai_lab.infra import dev_observer
        dev_observer.note(pipe, label=f"{phase} · seed {seed}", prompt=prompt, seed=seed)
        image = pipe(image=run.references, width=OUTPUT_SIZE[0], height=OUTPUT_SIZE[1],
                     num_inference_steps=STEPS, guidance_scale=GUIDANCE, **condition,
                     generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
        image.save(run.directory / f"result-raw-seed{seed}{suffix}.png")
        drafts.append(Draft(seed, np.asarray(image), round(time.time() - t0, 1)))

    return drafts


def autofix_missing_features(pipe, run, drafts, contract):
    """자동 고치기(D-241): 후보 과반이 잃은 원본 특징·옷 태그가 있으면 '빠진 특징' 문장을 붙여 같은 seed로 한 번 더 그리고,
    seed마다 덜 잃은 쪽을 후보로 쓴다. 바뀐 후보의 첫 그림은 result-raw-seed*-r0.png로 남긴다. 반환: (기록, 지켜볼 태그)."""
    from genai_lab.core.clothing_analysis import WdTagSession
    from genai_lab.core.identity_autofix import lost_tags
    from genai_lab.core.style_redraw_quality import choose_correction
    target = contract["target_scores"]
    lost = lost_tags(target, [d.scores for d in drafts])
    asked = [tag for tag in lost if tag in contract["identity"] or not run.with_garment]
    worn_missing = [tag for tag in lost if run.with_garment and tag in contract["garment"]]
    watch = list(dict.fromkeys(asked + worn_missing))
    record = dict(lost=lost, asked=asked, garment_missing=worn_missing, rounds=0, picks=[0] * len(run.seeds))
    if not watch:
        return record, watch

    from genai_lab.core.style_redraw_prompt import automatic_correction_prompt
    prompt = automatic_correction_prompt(run.prepared, asked, worn_missing)
    audit = prompt_delivery(run.directory, run.req, prompt, "autofix", pipe.tokenizer)
    if audit["truncated"]:
        record.update(blocked_reason="prompt_truncated", attempted_prompt=prompt)
        return record, watch

    again = draw_candidates(pipe, run, prompt, "autofix", "-fix")
    with WdTagSession(run.settings) as tagger:
        again_scores = [tag_scores(tagger, d.rgb) for d in again]

    save(run.directory / "quality-scores-autofix.json", again_scores)
    decisions = [choose_correction(contract, draft.scores, after, watch) for draft, after in zip(drafts, again_scores)]
    proposed = run.anatomy([d.rgb for d in again], "autofix", previous=[d.anatomy for d in drafts])
    decisions = [gate_correction(d, a) for d, a in zip(decisions, proposed)]
    picks = [int(decision["use_correction"]) for decision in decisions]
    for draft, retry, scores, anatomy, pick in zip(drafts, again, again_scores, proposed, picks):
        if pick == 1:
            promote_raw(run.directory, draft.seed, "-fix", "-r0")
            draft.adopt(retry.rgb, retry.seconds, scores, anatomy)

    record.update(prompt=prompt, picks=picks, rounds=1, decisions=decisions)
    return record, watch


def retry_furry_without_style(pipe, run, drafts, contract, autofix, original_scores, weight):
    """털 수인 마지막 장치(D-246): 낮은 그림체 세기 + 자동 고치기 뒤에도 털 수인 태그를 잃은 후보는 그림체 LoRA를 끄고 같은 seed로
    한 번 더 그려, 털 수인이 돌아오면 그것을 쓴다(그 후보는 그림체가 빠진다). 흑백 선화 털 토끼(F1)가 장면에 따라 사람 얼굴이 됨.
    D-255부터 털 수인은 처음부터 세기 0이라 이 장치는 0보다 큰 낮은 세기일 때만 돈다(같은 그림을 한 번 더 그리지 않게)."""
    from genai_lab.core.clothing_analysis import WdTagSession
    from genai_lab.core.identity_autofix import PRESENT, remaining
    from genai_lab.core.style_redraw_flux import FURRY_TAGS, STYLE_LORA_WEIGHT
    from genai_lab.core.style_redraw_quality import correction_regressions
    furry_watch = [t for t in FURRY_TAGS if original_scores.get(t, 0.0) >= PRESENT]
    if not (0.0 < weight < STYLE_LORA_WEIGHT and furry_watch):
        return

    lost_furry = [d for d in drafts if remaining(original_scores, d.scores, furry_watch)]
    if not lost_furry:
        return

    pipe.set_adapters(["style"], adapter_weights=[0.0])
    plain = draw_candidates(
        pipe, run, autofix.get("prompt", run.prepared["prompt"]), "furry", "-nostyle", [d.seed for d in lost_furry]
    )
    pipe.set_adapters(["style"], adapter_weights=[weight])
    with WdTagSession(run.settings) as tagger:
        plain_scores = [tag_scores(tagger, d.rgb) for d in plain]

    kept, decisions = [], []
    save(run.directory / "quality-scores-furry.json", plain_scores)
    for draft, retry, scores in zip(lost_furry, plain, plain_scores):
        changed = correction_regressions(contract, draft.scores, scores)
        restored = not remaining(original_scores, scores, furry_watch)
        decisions.append(dict(seed=retry.seed, furry_restored=restored, regressions=changed))
        proposed = run.anatomy([retry.rgb], f"furry-seed{retry.seed}", previous=[draft.anatomy])[0]
        decisions[-1]["anatomy"] = proposed
        if not restored or any(changed.values()) or not proposed.get("automatic_correction_eligible", False):
            continue

        promote_raw(run.directory, draft.seed, "-nostyle", "-styled")
        draft.adopt(retry.rgb, retry.seconds, scores, proposed)
        draft.style_weight = 0.0
        kept.append(draft.seed)

    autofix.update(furry_retry=dict(seeds=[d.seed for d in lost_furry], used=kept, decisions=decisions))


def face_detail_anatomy_kept(before, proposed):
    """얼굴 다듬기 뒤에도 인체 기록이 나빠지지 않았는가. 손·팔 검사를 통과했던 후보는 계속 통과해야 하고,
    '인체 검토 필요'였던 후보는 화면에서 빠지는 상태(손 많음 의심 등)로 바뀌지만 않으면 된다."""
    if before.get("automatic_correction_eligible", False):
        return bool(proposed.get("automatic_correction_eligible", False))

    return bool(proposed.get("eligible_for_review", False))


REVIEW_FACE_BLOCK = dict(not_enlarged="검토 필요 후보: 얼굴이 이미 커서 다듬어도 확대되지 않음",
                         hands_in_region="검토 필요 후보: 다듬는 자리에 손이 걸침")


def review_face_detail_block(draft, head_cache):
    """'인체 검토 필요' 후보를 다듬기 전에 다듬는 자리를 미리 재서(다시 그리지 않음), 손을 건드리거나 확대가 없으면 막는다.
    → 막을 때 dict(reason, blocked, crop), 다듬어도 되면 None. 머리를 못 찾는 경우는 detail_face가 스스로 건너뛰므로 여기서 막지 않는다."""
    from genai_lab.core.face_detail import detail_region, review_block
    region = detail_region(draft.rgb, head_cache, draft.anatomy.get("face_points_box"))
    if region is None:
        return None

    blocked = review_block(region["crop"], [row["box"] for row in draft.anatomy.get("detections") or []])
    if blocked is None:
        return None

    return dict(region, reason=REVIEW_FACE_BLOCK[blocked], blocked=blocked)


def detail_faces(pipe, run, reference, drafts, contract):
    """얼굴 다듬기(D-243): 후보마다 머리를 잘라 원래 얼굴에서 출발해 뒤쪽 단계만 다시 그려 붙인다(face_detail).
    다듬기가 원본 특징(눈 색 등)·의상을 잃게 하거나 인체 기록을 나쁘게 하면 되돌린다. 다듬기 전 그림은 result-raw-seed*-preface.png.
    12/03 사용자 '선명도용으로 풀기': 사용자에게 보이는 후보는 '인체 검토 필요'여도 다듬는다 — 전에는 손·팔 검사를 통과한 후보만 다듬어
      후보 약 3분의 2가 건너뛰어졌다(15장 중 13장 기록도 있음). 다듬기는 머리 둘레만 바꾸고 손·팔과 무관하다.
      34장 측정에서 다듬기는 선명도만 올리고 동일성(원본 머리와의 차이)은 바꾸지 않았다 — 동일성 장치가 아니라 선명도 장치로 쓴다.
      화면에서 빠지는 후보(손 많음 의심 등)는 여전히 하지 않는다. 색 맞춤·자동 고치기의 관문은 그대로다.
    같은 날 실제 생성 뒤 바로잡음: '머리 둘레만 바꾼다'는 상반신 그림에서 틀렸다(붙이는 타원이 손을 덮음). 검토 필요 후보는
      다듬는 자리에 손이 걸치거나 확대가 없으면 다듬지 않는다(face_detail.review_block). 손·팔 검사를 통과한 후보의 동작은 그대로다.
    같은 날 사용자 '네, 연결': 얼굴이 커서 머리 둘레로는 확대가 없는 그림은 얼굴만 좁게 잘라 다듬는다(face_detail.face_square).
      얼굴 자리는 그 후보의 인체 기록에 남긴 얼굴 점 상자(face_points_box)로 잡는다. 붙이기는 픽셀 단위로만 맞춘다(face_detail.paste)."""
    from PIL import Image
    from genai_lab.core.clothing_analysis import WdTagSession
    from genai_lab.core.face_detail import detail_face, PROMPT as FACE_PROMPT
    from genai_lab.core.style_redraw_flux import GUIDANCE, MAX_SEQUENCE_LENGTH, STEPS, STYLE_LORA_TRIGGER
    from genai_lab.core.style_redraw_quality import correction_regressions
    face_audit = prompt_delivery(
        run.directory, run.req, f"{STYLE_LORA_TRIGGER} {FACE_PROMPT}".strip(), "face", pipe.tokenizer
    )
    faces = []
    for i, draft in enumerate(drafts):
        save(
            run.directory / "progress.json",
            dict(candidate=i + 1, candidates=len(run.seeds), step=0, total=STEPS, phase="face")
        )
        t0 = time.time()
        if not draft.shown:
            detailed, info = draft.rgb, dict(pasted=False, reason=draft.anatomy["state"])
        elif face_audit["truncated"]:
            detailed, info = draft.rgb, dict(pasted=False, reason="prompt_truncated")
        elif not draft.correctable and (blocked := review_face_detail_block(draft, run.req["head_cache"])):
            detailed, info = draft.rgb, dict(blocked, pasted=False, anatomy_state=draft.anatomy["state"])
        else:
            detailed, info = detail_face(pipe, draft.rgb, reference, run.req["head_cache"], STYLE_LORA_TRIGGER, steps=STEPS,
                                         guidance=GUIDANCE, max_sequence_length=MAX_SEQUENCE_LENGTH,
                                         face_points=draft.anatomy.get("face_points_box"))
            if not draft.correctable:
                info["anatomy_state"] = draft.anatomy["state"]         # 손·팔 검사에 걸린 채로 다듬은 후보임을 남긴다

        info["seconds"] = round(time.time() - t0, 1)
        faces.append((info, detailed))

    with WdTagSession(run.settings) as tagger:
        for draft, (info, detailed) in zip(drafts, faces):
            if not info.get("pasted"):
                continue

            after = tag_scores(tagger, detailed)
            changed = correction_regressions(contract, draft.scores, after)
            info["revalidation"] = changed
            info["proposed_scores"] = after
            proposed = run.anatomy([detailed], f"face-seed{draft.seed}", previous=[draft.anatomy])[0]
            info["anatomy"] = proposed
            if any(changed.values()) or not face_detail_anatomy_kept(draft.anatomy, proposed):
                Image.fromarray(detailed).save(run.directory / f"result-seed{draft.seed}-face-rejected.png")
                info.update(pasted=False, reason="다듬기 후 특징·의상·오염 또는 손 과다 검사에서 거절됨", changed=changed)
                continue

            (run.directory / f"result-raw-seed{draft.seed}.png").replace(
                run.directory / f"result-raw-seed{draft.seed}-preface.png"
            )
            Image.fromarray(detailed).save(run.directory / f"result-raw-seed{draft.seed}.png")
            draft.adopt(detailed, info["seconds"], after, proposed)

    return [info for info, _ in faces]


class OriginalColour:
    """색 맞춤의 기준이 되는 원본 그림·부위 마스크. 얼굴 색 표본은 처음 필요할 때 한 번만 읽는다."""

    def __init__(self, run, reference):
        """원본 그림의 색 정보를 다루는 도우미를 만든다. 실행 폴더의 original-masks.npz(부위 마스크)를 읽는다.

        입력: run — 실행 정보(directory·req·prepared가 있다), reference — 원본 그림.
        반환: 없음.
        """
        self.run = run
        self.rgb = np.asarray(reference)
        self.masks = dict(np.load(run.directory / "original-masks.npz"))
        self.statistics = None
        self.parts = None

    def load_parts(self):
        """원본 부위 분할(속눈썹 보정 후보용). 처음 필요할 때 한 번만."""
        if self.parts is None:
            self.parts = figure_parts_of(self.rgb, self.run.req)

        return self.parts

    def load_statistics(self):
        """원본 그림의 부위별 색 통계를 준다. 처음 부를 때만 계산하고 그 뒤로는 간직한 값을 준다.

        입력: 없음.
        반환: 색 통계(load_original_colour_statistics의 결과).
        """
        if self.statistics is None:
            self.statistics = load_original_colour_statistics(
                self.run.directory, self.rgb, self.run.req, self.run.prepared
            )

        return self.statistics


def skin_statistics_state(colour_attempted, shifts):
    """피부색 보정에 원본 통계를 썼는지 기록용 이름으로 알려 준다.

    입력: colour_attempted — 색 보정을 시도했는지, shifts — 부위별 색 이동 값(dict).
    반환: str — "not_attempted"(시도 안 함), "insufficient_sample_or_mask"(표본·마스크 부족), "used"(사용) 중 하나.
    """
    if not colour_attempted:
        return "not_attempted"

    return "insufficient_sample_or_mask" if shifts.get("skin") is None else "used"


def candidate_ear_check(run, rgb, anatomy):
    """귀 검사(3.2, D-260, 계산 층): 원본과 같은 머리 확대 규칙으로 결과 귀 종류를 재서 원본에 없던 종류가 강하게 나오거나
    원본의 강한 종류가 약해지면 changed. 화면은 후보에 '귀 확인 필요'로 표시만 한다(숨기거나 막지 않음)."""
    from genai_lab.core.clothing_analysis import WdTagSession
    from genai_lab.core.head_close_up import close_up, ear_check, ear_kinds
    head = run.prepared.get("head_close_up") or {}
    if head.get("state") != "measured" or "ears" not in (run.prepared.get("body_parts") or []):
        return dict(state="not_checked")

    box = (anatomy or {}).get("head_box")
    if not box:
        return dict(state="unassessed", message="")

    with WdTagSession(run.settings) as tagger:
        result = ear_kinds(dict(tagger.analyze(close_up(rgb, box)).raw_general_scores))

    record = dict(ear_check(head.get("ear_kinds") or {}, result), original_ear_kinds=head.get("ear_kinds") or {},
                  result_ear_kinds=result, box=box)
    return combine_ear_checks(record, candidate_ear_shape(run, rgb, box))


def original_ear_shape(rgb, box, req, body_parts):
    """준비 단계: 원본의 동물 귀 모양을 재고 문장 낱말을 붙인 기록(prepare.json ear_shape). 동물 귀가 없거나 머리 상자가 없으면 재지 않는다.
    실패해도 준비는 멈추지 않는다(낱말 없이 진행)."""
    if "ears" not in (body_parts or ()) or not box:
        return dict(state="not_measured")

    from genai_lab.core.ear_shape import measure, shape_words
    try:
        record, _, _ = measure(rgb, box, lambda head: person_mask(head, req), lambda head: figure_parts_of(head, req))
    except Exception as error:
        return dict(state="error", error=f"{type(error).__name__}: {error}")

    return dict(record, words=shape_words(record))


def ear_shape_original(run):
    """원본의 동물 귀 모양(genai_lab.core.ear_shape). 준비 단계가 잰 것(prepare.json ear_shape)이 있으면 그것, 없으면(예전 준비 자료) 실행당 한 번만 재고
    ear-shape-original.json에 남긴다. 머리 상자는 prepare가 character.png에서 잰 것."""
    from PIL import Image
    from genai_lab.core.ear_shape import measure
    prepared = run.prepared.get("ear_shape") or {}
    if prepared.get("state") in ("measured", "no_upright_ears", "face_not_found"):
        return prepared

    path = run.directory / "ear-shape-original.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    rgb = np.asarray(Image.open(run.directory / "character.png").convert("RGB"))
    record, _, _ = measure(
        rgb,
        run.prepared["head_close_up"]["box"],
        lambda head: person_mask(head, run.req),
        lambda head: figure_parts_of(head, run.req)
    )
    save(path, record)
    return record


def candidate_ear_shape(run, rgb, box):
    """후보의 귀 모양을 재서 원본과 비교(12/02 사용자 '귀 검사 보강'). 실패해도 생성은 멈추지 않고 기록만 남긴다."""
    from genai_lab.core.ear_shape import check_candidate
    try:
        return check_candidate(
            ear_shape_original(run),
            rgb,
            box,
            lambda head: person_mask(head, run.req),
            lambda head: figure_parts_of(head, run.req)
        )
    except Exception as error:      # 검사 하나 때문에 후보 그림 전체를 잃지 않게
        return dict(state="error", error=f"{type(error).__name__}: {error}")


def combine_ear_checks(record, shape):
    """귀 종류 태그 검사 기록에 모양 검사를 합친다(12/02). 화면은 state == changed인 후보에 '귀 확인 필요'를 붙인다.
    - 모양이 바뀜 → changed(태그 검사가 놓친 것을 잡음: 레서판다 둥근 귀 → 뾰족한 귀는 결과 귀 종류 점수가 낮아 6장 중 3장이 '유지'였음).
    - 태그 검사가 '원본 종류 점수가 약해짐'만으로 changed인데 선 귀의 모양은 원본과 같음 → kept(같은 귀의 점수가 0.35 위아래로 흔들려
      G43 6장 중 3장을 잘못 경고했음). 원본에 없던 종류가 새로 강하게 나온 경고(gained)는 모양이 비슷해도 그대로 둔다.
    - 모양을 못 쟀거나(얼굴 못 찾음·귀 잘림·오류) 양쪽 다 선 귀가 없으면 태그 검사 판정을 바꾸지 않는다."""
    from genai_lab.core.head_close_up import EAR_MESSAGE
    record["shape"] = shape
    if shape.get("state") == "changed":
        if record.get("state") != "changed":
            record.update(state="changed", message=shape.get("message") or EAR_MESSAGE, raised_by="shape")
    elif (
        shape.get("state") == "kept"
        and shape.get("reason") == "similar"
        and record.get("state") == "changed"
        and not record.get("gained")
    ):
        record.update(state="kept", message="", overruled="kind_score_dropped_but_same_shape")

    return record


LASH_PARTS = ("face", "eyes", "hair")


def lash_candidate(run, seed, rgb, parts, colour):
    """속눈썹 색 보정 후보(11/29 사용자 블라인드 통과, genai_lab.core.lash_correction). 결과 그림(result-seed*.png)은 그대로 두고
    lash-candidate-seed{seed}.png로 따로 저장한다 — 자동 교체 안 함, 화면 연결은 아직 없음. 실패해도 생성은 멈추지 않고 기록만 남긴다."""
    from PIL import Image
    from genai_lab.core.lash_correction import correct_lashes
    if not all(name in parts for name in LASH_PARTS):
        return dict(state="not_attempted", reason="parts_missing")

    try:
        fixed, record = correct_lashes(rgb, parts, colour.rgb, colour.load_parts())
    except Exception as error:      # 보정 후보 하나 때문에 후보 그림 전체를 잃지 않게
        return dict(state="error", error=f"{type(error).__name__}: {error}")

    if fixed is not None:
        path = run.directory / f"lash-candidate-seed{seed}.png"
        Image.fromarray(fixed).save(path)
        record.update(file=path.name, sha256=sha(path))

    return record


def outfit_extra(contract, scores):
    """옷 그림에 없는 옷이 결과에 그려졌는지(genai_lab.core.outfit_remnant, 12/02 사용자 '원래 옷 잔존부터'). 옷 그림이 없는 실행은 not_checked.
    이미 뽑아 둔 태그 점수만 쓴다(모델 실행 없음). 화면은 후보에 '옷 확인 필요'로 표시만 한다."""
    from genai_lab.core.outfit_remnant import check
    return check(contract.get("outfit_regions"), scores)


def lash_tint(run, rgb, parts, colour):
    """속눈썹 색 기운(12/02 사용자 통과, genai_lab.core.lash_tint): 결과 그림이 그린 속눈썹 선은 그대로 두고 원본 속눈썹 색의 색 기운만 입힌다.
    → (바뀐 그림 또는 None, 기록). 하지 못하는 그림(두 눈을 못 찾음 등)은 None과 이유 — 실패해도 생성은 멈추지 않고 후보 그림은 그대로 남는다.
    parts가 None이면 여기서 결과 그림을 부위 분할한다(손·팔 검사를 통과하지 못해 색 맞춤을 건너뛴 후보는 분할이 없음)."""
    from genai_lab.core.lash_tint import tint_lashes
    try:
        if parts is None:
            parts = figure_parts_of(rgb, run.req)

        return tint_lashes(rgb, parts, colour.rgb, colour.load_parts(), lambda crop: figure_parts_of(crop, run.req))
    except Exception as error:      # 속눈썹 하나 때문에 후보 그림 전체를 잃지 않게
        return None, dict(state="error", error=f"{type(error).__name__}: {error}")


def candidate_lash_tint(run, draft, rgb, parts, colour, anatomy):
    """후보 한 장에 속눈썹 색 기운을 입힐지 정하고 입힌다 → (바뀐 그림 또는 None, 기록).
    손·팔 검사에 걸려 다듬기·색 맞춤을 건너뛴 후보에도 입힌다(12/02 사용자 '네, 입힘': 속눈썹은 눈 둘레만 바꾸고 손·팔과 무관, 못 재면 스스로 건너뜀
    — 실제 생성에서 캣보이·간호사 6장이 모두 '인체 검토 필요'라 한 장도 입혀지지 않았음). 그런 후보는 부위 분할이 없어 여기서 한 번 더 한다.
    사용자에게 보이지 않는 후보(손이 많은 것으로 의심 등, eligible_for_review 거짓)는 하지 않는다."""
    if draft.correctable:
        return lash_tint(run, rgb, parts, colour)

    if anatomy.get("eligible_for_review"):
        tinted, lash = lash_tint(run, rgb, None, colour)
        lash.update(anatomy_state=anatomy.get("state"))
        return tinted, lash

    return None, dict(state="not_attempted", reason=anatomy.get("state"))


def finish_candidate(run, draft, contract, colour, *, pick, face, watch, autofix):
    """후보 한 장 마무리: 부위별 색 맞춤(옷을 바꿨으면 피부·머리만) → 다시 태그·인체 검사, 나빠지면 색 맞춤 전으로 되돌림 →
    품질 진단 기록 → result-seed{seed}.png. 반환: generation.json의 후보 한 줄."""
    from PIL import Image
    from genai_lab.core.clothing_analysis import WdTagSession
    from genai_lab.core.identity_anchors import compare as compare_anchors
    from genai_lab.core.identity_autofix import remaining
    from genai_lab.core.style_redraw_flux import body_part_tags, missing_body_parts
    from genai_lab.core.style_redraw_quality import correction_regressions, diagnose_candidate
    seed, raw, scores, raw_anatomy = draft.seed, draft.rgb, draft.scores, draft.anatomy
    parts, masks = person_and_parts(raw, run.req) if draft.correctable else ({}, {})
    scene = bool(run.prepared.get("scene"))         # 새 장면이면 밝기는 조명 몫(D-225)
    fixed, shifts = raw, {}
    colour_attempted = draft.correctable
    if colour_attempted:
        fixed, shifts = match_candidate_colours(raw, colour.rgb, masks, colour.masks, colour.load_statistics(),
                                                with_garment=run.with_garment, scene=scene)

    with WdTagSession(run.settings) as tagger:
        final_scores = tag_scores(tagger, fixed)

    colour_check = correction_regressions(contract, scores, final_scores)
    final_anatomy = run.anatomy([fixed], f"colour-seed{seed}", previous=[raw_anatomy])[0] if draft.correctable else raw_anatomy
    colour_check["anatomy_rejected"] = colour_attempted and not final_anatomy.get("automatic_correction_eligible", False)
    colour_applied = colour_attempted and not any(colour_check.values())
    proposed_scores = final_scores
    if colour_attempted and not colour_applied:
        Image.fromarray(fixed).save(run.directory / f"result-seed{seed}-colour-rejected.png")
        fixed, final_scores = raw, scores
        final_anatomy = raw_anatomy

    scores = final_scores
    diagnostic = diagnose_candidate(contract, scores, style_weight=draft.style_weight)
    statistics = colour.statistics          # 앞 후보에서 이미 읽었으면 그 표본 크기를 기록한다(이 후보가 색 맞춤을 안 했어도)
    save(run.directory / f"quality-seed{seed}.json", dict(scores=scores, diagnostic=diagnostic,
                                                         colour_revalidation=colour_check, colour_applied=colour_applied,
                                                         colour_attempted=colour_attempted,
                                                         skin_colour_statistics=dict(method="source_face_v1",
                                                             pixels=int(statistics["skin"].sum()) if statistics else None,
                                                             state=skin_statistics_state(colour_attempted, shifts)),
                                                         colour_skip_reason=None if colour_attempted else raw_anatomy["state"],
                                                         proposed_scores=proposed_scores))
    path = run.directory / f"result-seed{seed}.png"

    # 속눈썹 색 기운(12/02 사용자 '앱에 연결해줘'): 입혀지면 후보 그림을 바꾸고, 입히기 전 그림은 result-seed{seed}-prelash.png로 남긴다.
    #   예전 보정 후보(lash_candidate, 11/29 곡선 방식)는 이 방식으로 바뀌어 더 만들지 않는다
    tinted, lash = candidate_lash_tint(run, draft, fixed, parts, colour, final_anatomy)
    if tinted is not None:
        before = run.directory / f"result-seed{seed}-prelash.png"
        Image.fromarray(fixed).save(before)
        lash.update(before_file=before.name)
        fixed = tinted

    Image.fromarray(fixed).save(path)
    return dict(seed=seed, file=path.name, raw_file=f"result-raw-seed{seed}.png", sha256=sha(path), seconds=draft.seconds,
                lash_tint=lash,
                outfit_extra=outfit_extra(contract, scores),
                ear_check=candidate_ear_check(run, fixed, final_anatomy),
                colour_shift=shifts, colour_applied=colour_applied, quality_diagnostic=diagnostic, hands=final_anatomy["hands"], anatomy=final_anatomy,
                extra_hands=final_anatomy["state"] == "excess_hands_suspected",
                missing_body_parts=missing_body_parts(run.prepared.get("body_parts"), scores),
                body_part_tags=body_part_tags(scores),
                identity_anchors=compare_anchors(run.prepared.get("identity_anchors") or [], scores),
                autofix=dict(round=pick, asked=watch if pick else [], blocked_reason=autofix.get("blocked_reason"),
                             still_lost=remaining(contract["target_scores"], scores, watch)),
                face_detail=face, style_lora_weight=draft.style_weight,
                furry_retried=seed in autofix.get("furry_retry", {}).get("used", []))


def generate_flux(directory, req):
    """FLUX.2-klein 편집으로 후보(기본 3장 D-210, 사용자가 3~6장 선택)를 그리고 다듬어 generation.json에 남긴다. 단계:
    1 모델·그림체 LoRA 불러오기 → 2 후보 그리기 → 3 자동 고치기(D-241) → 4 털 수인 다시 그리기(D-246) → 5 얼굴 다듬기(D-243)
    → (GPU 정리) → 6 후보 마무리(부위별 색 맞춤·품질 진단). 원래 생성 그림(raw)도 남긴다."""
    prepared = require_initial_prompt(directory, req)
    import gc
    import torch
    from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
    from genai_lab.core.identity_autofix import remaining
    from genai_lab.core.style_redraw_flux import candidate_seeds
    torch.cuda.set_per_process_memory_fraction(
        MEMORY_CAP_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    started = time.time()
    pipe, model_format, lora, weight = load_flux_pipeline(req, prepared)
    loaded = round(time.time() - started, 1)
    reference, references = load_references(directory, req, prepared)
    torch.cuda.reset_peak_memory_stats()

    feedback = req.get("user_rejection")
    run = FluxRun(directory, req, prepared, seeds=(feedback["seed"],) if feedback else candidate_seeds(req.get("candidate_count")),
                  references=references,
                  settings=ClothingDesignAnalysisSettings(cache_dir=Path(req["model_cache"]), local_files_only=True))
    with WdTagSession(run.settings) as tagger:
        original_scores = dict(tagger.analyze(reference).raw_general_scores)
        garment_scores = dict(tagger.analyze(references[1]).raw_general_scores) if run.with_garment else None

    contract = quality_contract(run, original_scores, garment_scores)

    drafts = draw_candidates(pipe, run, prepared["prompt"], "generate", "")
    for draft, anatomy in zip(drafts, run.anatomy([d.rgb for d in drafts], "initial")):
        draft.anatomy, draft.style_weight = anatomy, weight

    with WdTagSession(run.settings) as tagger:
        for draft in drafts:
            draft.scores = tag_scores(tagger, draft.rgb)

    save(directory / "quality-scores-initial.json", [d.scores for d in drafts])

    autofix, watch = autofix_missing_features(pipe, run, drafts, contract)
    autofix["still_lost"] = [remaining(contract["target_scores"], d.scores, watch) for d in drafts]
    retry_furry_without_style(pipe, run, drafts, contract, autofix, original_scores, weight)
    faces = detail_faces(pipe, run, reference, drafts, contract) if req.get("head_cache") else [None] * len(drafts)

    peak = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    pipe = None                 # 마무리 단계(CPU 분할·색 맞춤) 전에 GPU를 비운다
    gc.collect()
    torch.cuda.empty_cache()
    colour = OriginalColour(run, reference)
    candidates = [finish_candidate(run, draft, contract, colour, pick=pick, face=face, watch=watch, autofix=autofix)
                  for draft, pick, face in zip(drafts, autofix["picks"], faces)]
    save(directory / "generation.json", dict(
        state="generated_unreviewed", engine="flux", style_lora=dict(file=str(lora), weight=weight),
        with_garment=run.with_garment, load_seconds=loaded, candidates=candidates, review="사용자가 후보 중 1장을 고른다", autofix=autofix,
        peak_reserved_gib=peak, memory_cap_gib=MEMORY_CAP_GIB, prompt=prepared["prompt"],
        model=dict(name="black-forest-labs/FLUX.2-klein-4B", path=str(req["flux_model"]), license="Apache-2.0", format=model_format)))


def generate(directory):
    """실행 폴더의 request.json을 읽어 그림 생성을 돌린다(작업 프로세스의 시작점).

    입력: directory — 실행 폴더(Path).
    반환: 없음. 결과는 실행 폴더에 파일로 남는다.
    """
    generate_flux(directory, json.loads((directory / "request.json").read_text(encoding="utf-8")))


def combine(directory):
    """부위별 고르기(D-214, CPU). combine-request.json의 두 후보 → 얼굴·머리 후보 + 몸·옷 후보 → combine-result.json."""
    from PIL import Image
    from genai_lab.core.head_paste_semantics import HeadSegmenter
    from genai_lab.app.workers.head_paste_worker import figure_parts
    from genai_lab.core.style_part_combine import combine_parts, head_mask
    req = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    ask = json.loads((directory / "combine-request.json").read_text(encoding="utf-8"))
    from genai_lab.core.style_redraw_anatomy import require_reviewable
    generation = json.loads((directory / "generation.json").read_text(encoding="utf-8"))
    by_file = {c["file"]: c for c in generation.get("candidates", [])}
    pictures = {}
    for role in ("face", "body"):
        path = directory / ask[f"{role}_candidate"]
        if path.parent != directory or not path.name.startswith("result-seed"):
            raise ValueError("고를 그림은 이 실행 폴더의 후보 그림이어야 합니다.")
        if sha(path) != ask[f"{role}_sha256"]:
            raise ValueError("고른 후보 그림이 바뀌었습니다.")

        require_reviewable(by_file.get(path.name, {}))
        pictures[role] = np.asarray(Image.open(path).convert("RGB"))

    started = time.time()
    seg = HeadSegmenter(Path(req["head_semantic_repo"]), Path(req["head_semantic_checkpoint"]))
    try:
        heads = {role: head_mask(figure_parts(seg, rgb), rgb.shape[:2]) for role, rgb in pictures.items()}
    finally:
        seg.close()

    out, info = combine_parts(pictures["face"], pictures["body"], heads["face"], heads["body"],
                              face_person=person_mask(pictures["face"], req))
    name = f"combined-face{ask['face_seed']}-body{ask['body_seed']}.png"
    Image.fromarray(out).save(directory / name)
    anatomy = inspect_anatomy(directory, [out], req, "combine")[0]
    save(directory / "combine-result.json", dict(
        hands=anatomy["hands"], anatomy=anatomy,
        state="combined_unreviewed", face_candidate=ask["face_candidate"], body_candidate=ask["body_candidate"], file=name,
        sha256=sha(directory / name), seconds=round(time.time() - started, 1), **info))


if __name__ == "__main__":
    stage, folder = sys.argv[1], Path(sys.argv[2])
    try:
        {"prepare": prepare, "generate": generate, "combine": combine}[stage](folder)
    except Exception as error:
        save(
            folder / f"{stage}-error.json", dict(stage=stage, error_type=type(error).__name__, message=str(error)[:500])
        )
        raise
