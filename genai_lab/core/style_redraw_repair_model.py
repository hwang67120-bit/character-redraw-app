"""D-256으로 고정한 그림체를 인체 복구에 연결한다. GPU 추론은 실행하지 않는다."""
import hashlib
import math
from pathlib import Path

CURRENT_STYLE_SHA256 = "bc2d6036c2b93645826139268b2fcec714eb66f57d9714a18bcacc680ddce4c6"
CURRENT_STYLE_BYTES = 66866416
CURRENT_STYLE_WEIGHT = 1.0


def validate_repair_style_settings(candidate_style_sha256, style_weight):
    """후보의 기록이 현재 고정 그림체와 일치하는지 검사한다. 옛 후보를 새 모델로 재표시하지 않는다."""
    if candidate_style_sha256 != CURRENT_STYLE_SHA256:
        raise ValueError("복구 후보의 그림체 SHA가 현재 S65 +1000 기준과 다릅니다.")
    if (type(style_weight) not in (int, float) or not math.isfinite(style_weight)
            or style_weight != CURRENT_STYLE_WEIGHT):
        raise ValueError("인체 복구 기준의 그림체 세기는 1.0입니다.")


def verify_repair_style_file(path, *, candidate_style_sha256, style_weight):
    """실제 LoRA 파일을 읽어 확인하고 기록을 반환한다. 경로 이름이나 전달된 SHA만 신뢰하지 않는다."""
    validate_repair_style_settings(candidate_style_sha256, style_weight)
    if path is None:
        raise ValueError("실제 그림체 LoRA 파일 경로가 필요합니다.")

    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        size = 0
        for block in iter(lambda: source.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)

    actual = digest.hexdigest()
    if size != CURRENT_STYLE_BYTES or actual != CURRENT_STYLE_SHA256:
        raise ValueError("실제 LoRA 파일 크기/SHA가 S65 +1000 기준과 다릅니다.")

    return dict(path=str(path), sha256=actual, size_bytes=size, weight=style_weight,
                style_name="S65 +1000", file_verified=True, runtime_loaded=False)


def load_verified_repair_style(pipe, path, *, candidate_style_sha256, style_weight):
    """검증한 파일을 공유 파이프라인에 로드하고 같은 파일·활성 어댑터를 재확인한다.

    새 보정 실행기는 이 함수의 성공 뒤에만 추론한다. 외부에서 어댑터를 바꾸거나
    같은 파이프라인을 동시에 사용하는 것은 허용하지 않는다.
    """
    evidence = verify_repair_style_file(path, candidate_style_sha256=candidate_style_sha256,
                                        style_weight=style_weight)
    if pipe.get_active_adapters():
        raise ValueError("다른 어댑터가 활성화된 파이프라인에는 복구 모델을 덧붙이지 않습니다.")

    path = Path(evidence["path"])
    pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name="anatomy_style")
    pipe.set_adapters(["anatomy_style"], adapter_weights=[style_weight])
    if pipe.get_active_adapters() != ["anatomy_style"]:
        raise ValueError("복구 그림체 어댑터 활성화 확인 실패")

    after = verify_repair_style_file(path, candidate_style_sha256=candidate_style_sha256,
                                    style_weight=style_weight)
    return dict(after, runtime_loaded=True, adapter="anatomy_style")
