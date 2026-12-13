"""모델 폴더 한 곳(설치형 앱의 '최초 모델 준비' 결과, INSTALLER_PACKAGING_PREP.md).

GENAI_MODEL_HOME을 정하면 제품 경로의 모델 파일을 그 아래 정해진 배치에서 찾는다. 정하지 않으면 지금까지의 경로를 그대로 쓴다
(개발 PC 동작은 바뀌지 않는다). 실행 환경(Python) 경로는 여기서 다루지 않는다.
배치는 2026-10-23 CPU 실행 관찰로 제품 단계가 연 파일과, 코드에서 경로가 정해지는 Qwen 파일을 기준으로 한다. 완전한 목록이라고 확정하지 않는다.
"""
import os
from pathlib import Path

from genai_lab.infra.local_paths import dev_str

ENV = "GENAI_MODEL_HOME"
L2D_SAM_SNAPSHOT = "models--24yearsold--l2d_sam_iter2/snapshots/0b0608310fb7a89e32ecd7397147a249540cf1e7/checkpoint-18000.pt"

# 모델 폴더 안의 상대 위치
LAYOUT = {
    "qwen_model_root": "qwen/Qwen-Image-Edit-2511",
    "qwen_gguf": "qwen/Qwen-Image-Edit-2511-GGUF/qwen-image-edit-2511-Q4_K_M.gguf",
    "model_cache": "hf",                                   # WD 태거·anime-seg·l2d_sam(허깅페이스 캐시 구조 그대로)
    "pose_models": "dwpose/checkpoints",                    # dw-ll_ucoco_384.onnx, yolox_l.onnx
    "head_cache": "head-detection/hub",                     # deepghs/anime_head_detection(허깅페이스 캐시 구조)
    "head_semantic_repo": "tools/see-through",
    "head_semantic_checkpoint": "hf/" + L2D_SAM_SNAPSHOT,
    # 모드 B(그림체로 다시 그리기). 모드 A만 쓰면 없어도 된다. 예전 SDXL 묶음·참조 그림·스타일 LoRA 자리는 D-216에서 뺐다.
    "flux_model": "flux/FLUX.2-klein-4B",                     # D-210 모드 B 본체(Apache-2.0)
    # 미리 4비트로 줄여 저장한 본체(2026-11-11, genai_lab/infra/flux_model_format.py). 이 폴더가 있으면 이것을 쓴다(약 4.5GB, 원본은 약 15GB).
    "flux_model_nf4": "flux/FLUX.2-klein-4B-nf4",
    "flux_style_lora": "flux/style-lora-gnlbq4-s65-c1000/pytorch_lora_weights.safetensors",   # D-250 그림체 LoRA(S65 +1000, 500단계에서 이어 학습)
    "hand_cache": "head-detection/hub",                      # deepghs anime_hand_detection(머리 검출과 같은 캐시 구조)
}



def style_redraw_dev_paths():
    """모드 B 모델의 개발 PC 경로 — 모델 폴더(GENAI_MODEL_HOME)가 없을 때 model_path에 넘기는 기존 경로.
    작업 스크립트에 넘기는 경로(style_redraw_pipeline.request_paths)와 필수 모델 검사(model_check)가 같은 값을 쓴다.
    입력: 없음(부를 때 개발용 지역 설정 local.dev.json을 읽는다). 반환: {LAYOUT 키: Path}."""
    return {"flux_model": Path(dev_str("genai_cache", "models/FLUX.2-klein-4B-e7b7dc27")),
            "flux_model_nf4": Path(dev_str("genai_cache", "models/FLUX.2-klein-4B-nf4")),     # 미리 줄여 저장한 본체(있으면 이것을 쓴다)
            "flux_style_lora": Path(dev_str("genai_cache", "models/flux-style-lora-gnlbq4-s65-c1000/pytorch_lora_weights.safetensors")),
            "hand_cache": Path(dev_str("genai_cache", "huggingface"))}


def model_home():
    """GENAI_MODEL_HOME → 절대 경로 폴더. 없으면 None(기존 경로 사용)."""
    value = os.environ.get(ENV, "").strip()
    if not value:
        return None

    home = Path(value)
    if not home.is_absolute() or not home.is_dir():
        raise ValueError(f"모델 폴더({ENV})는 이미 있는 절대 경로 폴더여야 합니다: {value}")

    return home


def model_path(key, legacy):
    """모델 폴더가 정해졌으면 배치 경로, 아니면 기존 경로. 배포판(GENAI_APP_HOME)은 기존(개발) 경로로 넘어가지 않는다(D-174):
    모델 폴더가 없으면 설치 폴더 안의 없는 자리를 가리켜 검사가 '없음'으로 막게 한다."""
    home = model_home()
    if home is not None:
        return home / LAYOUT[key]

    from genai_lab.infra.app_home import app_home
    packaged = app_home()
    if packaged is not None:
        return packaged / "모델 폴더 미설정" / LAYOUT[key]

    return Path(legacy)


def resolve_in_home(value):
    """설정 파일의 상대 경로를 모델 폴더 기준으로 푼다. 절대 경로는 그대로."""
    path = Path(value)
    if path.is_absolute():
        return path

    home = model_home()
    if home is None:
        raise ValueError(f"상대 모델 경로를 쓰려면 {ENV}가 필요합니다: {value}")

    return home / path
