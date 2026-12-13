"""오프라인 CPU 준비 실행기다. 모델 설치나 전역 작업 폴더 변경은 없다. DWPose는 설치된 Wholebody와 로컬 ONNX 경로를 쓰며 C6·WD
분류·isnet은 시험과 같은 제품 함수를 사용한다.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import json
from dataclasses import asdict
import hashlib
from PIL import Image


def save(path, value):
    """값을 JSON 파일로 저장한다(한글 그대로, 들여쓰기 2칸).

    입력: path — 저장할 파일(Path), value — 저장할 값.
    반환: 없음.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def pose(directory, models):
    """폴더의 캐릭터 그림에서 자세(골격)를 분석해 그 폴더에 기록한다(GPU 없이).

    입력: directory — 분석 폴더, models — 자세 분석 모델 폴더.
    반환: 없음. 모델 파일이 없으면 FileNotFoundError.
    """
    from easy_dwpose.body_estimation import Wholebody
    from genai_lab.core.onepass_input_backends import DwPoseInputBackend
    for name in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        if not (models / name).is_file():
            raise FileNotFoundError(f"설치된 자세 분석 모델이 없습니다: {models / name}")

    class Detector:
        pose_estimation = Wholebody(str(models / "yolox_l.onnx"),
                                    str(models / "dw-ll_ucoco_384.onnx"), device="cpu")

    from genai_lab.core.style_redraw_pose_input import analyze_pose_with_face_recovery
    layout_path = directory / "pose-input-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8")) if layout_path.is_file() else None
    with Image.open(directory / "character.png") as image:
        record = analyze_pose_with_face_recovery(image, DwPoseInputBackend(Detector()), layout)

    save(directory / "pose.json", record)


BODY = frozenset(("small_breasts", "medium_breasts", "large_breasts", "flat_chest",
    "muscular", "muscular_male", "muscular_female", "abs", "tall", "thick_thighs",
    "pectorals", "broad_shoulders"))


def classify_character(tags):
    """캐릭터 태그를 종류별로 나눈다.

    입력: tags — (태그, 점수) 목록.
    반환: dict — "appearance"(외형), "body"(몸), "fixed"(귀·꼬리처럼 고정된 부위)마다 태그 목록.
    """
    groups = {"appearance": [], "body": [], "fixed": []}
    for tag, _score in tags:
        key = "body" if tag in BODY else ("fixed" if tag == "tail" or tag.endswith(("_ears", "_tail")) else "appearance")
        groups[key].append(tag)

    return groups


def features(directory, cache):
    """폴더의 캐릭터·의상 그림에서 태그·머리 위치·전경 등 특징을 분석해 그 폴더에 기록한다.

    입력: directory — 분석 폴더, cache — 모델 보관 폴더.
    반환: 없음. 캐릭터가 한 명으로 보이지 않으면 ValueError.
    """
    # onnxruntime을 먼저 가져와 imgutils가 선택적 자동 설치를 시도하지 않게 한다.
    import onnxruntime
    from imgutils.detect import detect_heads
    from genai_lab.core.onepass_input_backends import HeadInputBackend, ForegroundInputBackend
    from genai_lab.core.onepass_character import prepare_c6_crop, select_character_tags, measure_slimness
    from genai_lab.core.onepass_pose import joints_from_records
    from scripts.body_comparison_runner import extract_anime_character_foreground_mask
    from genai_lab.core.clothing_analysis import WdTagSession, ClothingDesignAnalysisSettings
    from genai_lab.core.garment_detail_analysis import detail_group
    from genai_lab.core.onepass_garment_vocabulary import garment_nouns
    from genai_lab.core.reference_tag_policy import normalize_tag, excluded_garment_tag
    observed = json.loads((directory / "pose.json").read_text(encoding="utf-8"))
    if observed["person_count"] != 1:
        raise ValueError("캐릭터가 한 명 보이는 이미지를 선택해 주세요.")

    joints = joints_from_records(observed["joints"])
    with Image.open(directory / "character.png") as source:
        heads = HeadInputBackend(detect_heads)(source)
        foreground = ForegroundInputBackend(extract_anime_character_foreground_mask, cache)(source)
        try:
            crop = prepare_c6_crop(source, heads, joints, foreground_mask=foreground,
                face_points=observed["face_points"], face_scores=observed["face_scores"])
        finally:
            foreground.close()

        # 얼굴 크롭(C6)은 예전 4장 생성(SDXL)·마무리만 쓴다. 거부돼도 여기서 멈추지 않고 기록한다 —
        # 필요한 경로는 analyze_inputs(require_face=True)가 같은 문장으로 거부한다(원본 편집은 쓰지 않음, 2026-10-22).
        face_crop = dict(status=crop.status, reason=None if crop.reason is None else str(crop.reason))
        try:
            if crop.status == "review":
                crop.image.save(directory / "face.png")
                crop.mask.save(directory / "face-mask.png")

            crop_details = crop.details
        finally:
            crop.close()

        settings = ClothingDesignAnalysisSettings(cache_dir=cache, local_files_only=True)
        with WdTagSession(settings) as tagger:
            character_scores = dict(tagger.analyze(source).raw_general_scores)
            with Image.open(directory / "garment.png") as garment:
                garment_scores = dict(tagger.analyze(garment).raw_general_scores)

    selected = select_character_tags(character_scores)
    groups = classify_character(selected.appearance)
    garments = [normalize_tag(tag) for tag, score in sorted(garment_scores.items(), key=lambda x: -x[1])
        if score >= settings.score_threshold and not excluded_garment_tag(tag)
        and (garment_nouns((tag,)) or detail_group(tag) in
             ("component_candidate", "construction", "shape", "surface", "style_context"))]
    if not any(groups.values()):
        raise ValueError("캐릭터 외형을 읽지 못했습니다. 얼굴과 머리가 선명한 다른 이미지를 선택해 주세요.")
    if not garments:
        raise ValueError("옷을 인식하지 못했습니다. 옷이 잘 보이는 다른 이미지를 선택해 주세요.")

    save(directory / "analysis.json", {"groups": groups, "garment_tags": garments,
        "slim": measure_slimness(joints)["slim"], "crop_details": crop_details,
        "face_sha256": hashlib.sha256((directory / "face.png").read_bytes()).hexdigest() if (directory / "face.png").is_file() else None,
        "face_crop": face_crop,
        "character_scores": character_scores, "garment_scores": garment_scores,
        "analysis_device": "cpu", "models_downloaded": False})


if __name__ == "__main__":
    mode, directory, models, cache, head_cache = sys.argv[1:]
    import os
    os.environ["HF_HUB_CACHE"] = head_cache
    try:
        if mode == "pose":
            pose(Path(directory), Path(models))
        elif mode == "features":
            features(Path(directory), Path(cache))
        else:
            raise ValueError("알 수 없는 분석 단계")
    except Exception as error:
        save(Path(directory) / "analysis-error.json", {"stage": mode,
             "message": str(error), "error_type": type(error).__name__})
        raise
