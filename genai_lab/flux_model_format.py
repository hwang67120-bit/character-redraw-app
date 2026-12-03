"""FLUX 모델 폴더의 두 형식과 고르는 규칙(메모리 단계, 2026-11-11).

- 원본(quantize_at_load): 원래 크기 가중치. 읽을 때마다 4비트(NF4)로 줄인다. 약 15GB.
- 저장본(prequantized): 같은 설정으로 미리 줄여 저장한 것. 그대로 읽는다. 약 4.5GB.
  같은 seed에서 원본 방식과 픽셀까지 같은 그림이 나오는 것을 확인했다(outputs/…/flux-prequantize-check-20261111, 올리기 13.5초 → 5.2초).

규칙: 어중간한 폴더는 어느 형식으로도 읽지 않는다. 저장본이 깨졌다고 원본 방식으로 넘어가지 않는다(조용한 대체 없음).
저장본 만들기와 비교는 scripts/flux_prequantize.py.
"""
import json
from pathlib import Path

MARKER = "prequantized.json"
QUANTIZED = ("transformer", "text_encoder")
MODES = ("quantize_at_load", "prequantized")


class ModelFolderError(ValueError):
    """폴더가 기대한 형식(원본/저장본)이 아니다. 다른 형식으로 넘어가지 않고 멈춘다."""


def folder_state(model_dir):
    """표시 파일 유무와 부품별 양자화 설정 유무를 그대로 돌려준다(판단은 아래 함수들이 한다)."""
    model_dir = Path(model_dir)
    quantized = {}
    for name in QUANTIZED:
        try:
            config = json.loads((model_dir / name / "config.json").read_text(encoding="utf-8"))
            quantized[name] = isinstance(config.get("quantization_config"), dict)
        except (OSError, ValueError):
            quantized[name] = None          # config를 읽지 못함

    return dict(marker=(model_dir / MARKER).is_file(), quantized=quantized)


def is_prequantized(model_dir):
    """온전한 저장본이면 True: 표시 파일이 있고 두 부품의 config에 양자화 설정이 들어 있다."""
    state = folder_state(model_dir)
    return state["marker"] and all(value is True for value in state["quantized"].values())


def is_original(model_dir):
    """온전한 원본이면 True: 표시 파일이 없고 두 부품의 config에 양자화 설정이 없다."""
    state = folder_state(model_dir)
    return not state["marker"] and all(value is False for value in state["quantized"].values())


def looks_prequantized(model_dir):
    """저장본의 흔적이 하나라도 있으면 True(표시 파일, 또는 한 부품이라도 줄어 있음). 이런 폴더는 원본 방식으로 읽지 않는다."""
    state = folder_state(model_dir)
    return state["marker"] or any(value is True for value in state["quantized"].values())


def file_sizes(root):
    """폴더 안 파일의 상대 경로 → 크기. 표시 파일 자신은 뺀다."""
    root = Path(root)
    return {path.relative_to(root).as_posix(): path.stat().st_size
            for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != MARKER)}


def require_mode(model_dir, mode):
    """폴더가 mode에 맞는지 확인한다. 맞지 않으면 ModelFolderError.
    prequantized: 표시 파일 + 두 config의 양자화 설정 + 기록된 파일이 모두 같은 크기로 있고 기록에 없는 파일이 없어야 한다.
    quantize_at_load: 저장본의 흔적이 없어야 한다(없는 폴더·빠진 파일은 모델 검사와 읽기 단계가 따로 알린다)."""
    if mode not in MODES:
        raise ModelFolderError(f"알 수 없는 형식입니다: {mode}")

    state = folder_state(model_dir)
    if mode == "prequantized":
        if not is_prequantized(model_dir):
            raise ModelFolderError(f"온전한 저장본이 아닙니다(다시 줄여 읽지 않습니다): {state}")

        try:
            expected = json.loads((Path(model_dir) / MARKER).read_text(encoding="utf-8")).get("files")
        except (OSError, ValueError, AttributeError) as error:
            raise ModelFolderError(f"저장본 기록을 읽지 못했습니다: {error}") from error

        if not isinstance(expected, dict) or not expected:
            raise ModelFolderError("저장본 기록에 파일 목록이 없습니다.")

        actual = file_sizes(model_dir)
        wrong = sorted(name for name, row in expected.items() if actual.get(name) != (row or {}).get("size"))
        extra = sorted(set(actual) - set(expected))
        if wrong or extra:
            raise ModelFolderError(f"저장본 파일이 기록과 다릅니다. 크기 다름·없음: {wrong[:5]}, 기록에 없는 파일: {extra[:5]}")
    elif looks_prequantized(model_dir):
        raise ModelFolderError(f"원본 폴더가 아닙니다(저장본이거나 섞여 있음): {state}")

    return state


def detect_mode(model_dir):
    """폴더의 형식. 저장본의 흔적이 있으면 온전한 저장본이어야 하고(아니면 ModelFolderError), 흔적이 없으면 원본 방식."""
    if looks_prequantized(model_dir):
        require_mode(model_dir, "prequantized")
        return "prequantized"

    return "quantize_at_load"


def choose_flux_model(original, prequantized):
    """앱이 쓸 FLUX 폴더와 형식: 저장본 폴더가 있으면 저장본(온전해야 함 — 깨졌으면 원본으로 넘어가지 않고 멈춘다), 없으면 원본.
    반환: (경로, 형식)."""
    prequantized = Path(prequantized) if prequantized else None
    if prequantized is not None and prequantized.exists():
        require_mode(prequantized, "prequantized")
        return prequantized, "prequantized"

    return Path(original), detect_mode(original)
