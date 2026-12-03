"""검토한 손 참조를 최초 생성에 전달한다. 픽셀 합성이나 품질 자동 승인은 하지 않는다."""
import hashlib
import io
from pathlib import Path

from PIL import Image

FILENAME = "hand-reference.png"


def reviewed_hand_reference(path, scene, *, approved=False):
    """사용자가 확인한 그림과 이번 장면을 묶는다. 아직 생성 입력은 저장하지 않는다."""
    if approved is not True or not isinstance(scene, str) or not scene.strip():
        raise ValueError("손 참조의 모양 확인과 적용할 장면 설명이 필요합니다.")

    path = Path(path)
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        image.verify()

    return dict(source=str(path), source_sha256=hashlib.sha256(data).hexdigest(),
                scene=scene.strip(), approved=True)


def freeze_hand_reference(spec, directory, scene):
    """확인했던 바이트만 실행 폴더에 고정한다. 다른 장면이나 바뀐 파일은 거절한다."""
    if spec is None:
        return None

    if (
        not isinstance(spec, dict)
        or not spec.get("source")
        or spec.get("approved") is not True
        or not scene
        or spec.get("scene") != scene.strip()
    ):
        raise ValueError("손 참조를 확인한 장면과 이번 장면이 다릅니다.")

    data = Path(spec["source"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec.get("source_sha256"):
        raise ValueError("확인 후 손 참조 파일이 바뀌었습니다. 다시 확인해 주세요.")

    target = Path(directory) / FILENAME
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        rgb.save(target)
        size = list(rgb.size)
        rgb.close()

    return dict(spec, filename=FILENAME, sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                size=size, version=1, use="first_generation_hand_pose_only")


def validate_hand_reference(directory, request):
    """실행 사본을 검사한다. 거절 후 재생성도 변경되지 않은 사본을 사용한다."""
    record = request.get("hand_reference")
    if record is None:
        return None

    if (not isinstance(record, dict) or record.get("approved") is not True or record.get("version") != 1
            or record.get("filename") != FILENAME or not request.get("scene")
            or record.get("scene") != request["scene"].strip()):
        raise ValueError("손 참조 기록 또는 적용 장면이 일치하지 않습니다.")

    path = Path(directory) / FILENAME
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.get("sha256"):
        raise ValueError("고정한 손 참조 SHA가 다릅니다. 생성하지 않습니다.")

    with Image.open(io.BytesIO(data)) as image:
        if list(image.size) != record.get("size"):
            raise ValueError("손 참조 크기가 기록과 다릅니다.")

        image.verify()

    return record


def hand_reference_instruction(with_garment):
    """손 참조 그림이 손·손목 자세만 안내한다고 알리는 문장을 만든다.

    입력: with_garment — 옷 참조 그림이 있는지(있으면 손 참조가 3번, 없으면 2번 그림).
    반환: str — 영어 문장.
    """
    number = 3 if with_garment else 2
    return (f"Image {number} guides hand/wrist pose only; not identity, outfit or framing. "
            "Keep image 1 character. Generate one coherent person.")


def attach_hand_reference_prompt(prepared, directory, request):
    """캐릭터 1번·의상 2번을 보존하고 손 참조를 마지막 번호로 추가한다."""
    record = validate_hand_reference(directory, request)
    if record is None:
        return prepared

    result = dict(prepared)
    instruction = hand_reference_instruction(bool(prepared.get("with_garment")))
    sections = dict(prepared.get("prompt_sections") or {})
    if sections and " ".join(sections.values()) == prepared["prompt"]:
        sections["hand_reference"] = instruction
        result.update(prompt_sections=sections, prompt=" ".join(sections.values()))
    else:
        result["prompt"] = prepared["prompt"] + " " + instruction

    result["hand_reference_sha256"] = record["sha256"]
    result.pop("prompt_delivery", None)
    return result


def require_hand_reference_safety(prepared):
    """실제 차단 목록 또는 과거 False를 확인한다. 누락·알 수 없는 형식은 거절한다."""
    safety = prepared.get("safety")
    observation = safety.get("hand_reference") if isinstance(safety, dict) else None
    if not isinstance(observation, dict) or "blocked" not in observation:
        raise ValueError("손 참조 안전 검사 결과가 누락됐습니다.")

    blocked = observation["blocked"]
    if blocked is False or (type(blocked) is list and not blocked):
        return

    raise ValueError("손 참조 안전 검사에서 차단되었거나 결과 형식을 확인할 수 없습니다.")


def validate_prepared_hand_reference(directory, request, prepared):
    """GPU 초기화 전에 참조 사본·준비 문장·역할 번호의 일치를 확인한다."""
    record = validate_hand_reference(directory, request)
    if record is None:
        if prepared.get("hand_reference_sha256"):
            raise ValueError("준비된 손 참조가 요청에서 누락됐습니다.")

        return

    require_hand_reference_safety(prepared)
    if (prepared.get("hand_reference_sha256") != record["sha256"]
            or bool(prepared.get("with_garment")) != bool(request.get("garment"))
            or hand_reference_instruction(bool(prepared.get("with_garment"))) not in prepared["prompt"]):
        raise ValueError("손 참조와 생성 지시의 연결이 일치하지 않습니다.")


def generation_reference_paths(directory, request, prepared):
    """모델에 넣을 순서와 역할을 명시한다. 실패한 생성 결과는 입력에 포함하지 않는다."""
    validate_prepared_hand_reference(directory, request, prepared)
    directory = Path(directory)
    rows = [("character", directory / "character.png")]
    if prepared.get("with_garment"):
        rows.append(("garment", directory / "garment.png"))
    if request.get("hand_reference"):
        rows.append(("hand_pose", directory / FILENAME))

    return rows
