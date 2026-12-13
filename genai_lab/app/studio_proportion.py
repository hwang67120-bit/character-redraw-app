"""데스크톱 비율 준비 단계다. CPU 입력은 고정하고 머리를 명시적으로 승인받는다."""
from dataclasses import asdict, replace
from pathlib import Path
import json
from genai_lab.core.onepass_pose import InputDecision
from genai_lab.core.proportion_inputs import (HeadOutline, ProportionOptions, FOREGROUND_SHA,
    json_value, sha, require, validate_head, neck_gap_only)
from genai_lab.core.qwen_record_io import write_json


def verify_pose(pose):
    """원본 자세 정보의 파일들이 그대로이고 비율 생성에 쓸 수 있는 골격인지 확인한다.

    입력: pose — 원본 자세 정보(dict).
    반환: InputDecision — 골격 사용 판정. 파일이 바뀌었거나 골격을 쓸 수 없으면 오류.
    """
    for field in ("source", "normalized", "control"):
        require(sha(pose[field + "_file"]) == pose[field + "_sha256"], "비율 입력이 변경됐습니다: " + field)

    decision = InputDecision(**{k: tuple(v) if isinstance(v, list) else v for k, v in pose["decision"].items()})
    require("proceed_with_pose" in decision.choices and decision.status != "reject",
            "원본 골격을 사용할 수 없습니다. 비율 참고를 끄거나 다른 이미지를 선택해 주세요.")
    require(pose["ip_early"] == .5, "비율 GUI는 시험에서 검증한 초기 얼굴 참조 강도 0.5를 사용합니다.")
    return decision


def run_cpu_preparation(mode, request, runtime, directory, *, cancelled):
    """비율 준비의 한 단계를 GPU 없이 따로 실행한다.

    입력: mode — "pose"(자세) 또는 "head"(머리 윤곽), request — 단계에 넘길 요청, runtime — 실행 설정, directory — 새로 만들 결과 폴더, cancelled — 취소 여부를 알려 주는 함수.
    반환: dict — 그 단계의 result.json 내용.
    """
    from genai_lab.app.studio_generation import cpu_process
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "request.json", json_value(request))
    interpreter = runtime.pose_python if mode == "pose" else runtime.analysis_python
    require(Path(interpreter).is_file(), "CPU 분석 실행 환경이 없습니다.")
    worker = Path(__file__).parent / "workers" / "studio_proportion_worker.py"
    cpu_process([str(interpreter), str(worker), mode, str(directory / "request.json")],
                directory / "cpu.log", cancelled, runtime.analysis_timeout)
    return json.loads((directory / "result.json").read_text(encoding="utf-8"))


def prepare_studio_pose(analysis, runtime, directory, *, cancelled=lambda: False):
    """캐릭터 그림에서 원본 자세(골격)를 준비한다.

    입력: analysis — 입력 분석 결과, runtime — 실행 설정, directory — 결과 폴더, cancelled — 취소 여부를 알려 주는 함수.
    반환: dict — 원본 자세 정보(검증을 통과한 것).
    """
    source = Path(analysis["directory"]) / "character.png"
    result = run_cpu_preparation("pose", {"source_file": source, "source_sha256": sha(source),
        "tag_scores": analysis["character_scores"], "pose_models": runtime.pose_models},
        runtime, directory, cancelled=cancelled)
    verify_pose(result)
    return result


def prepare_studio_head(pose, selection, runtime, directory, *, cancelled=lambda: False):
    """사용자가 정한 머리 범위로 머리 윤곽을 준비한다.

    입력: pose — 원본 자세 정보, selection — {"box", "face_point"}, runtime — 실행 설정, directory — 결과 폴더, cancelled — 취소 여부를 알려 주는 함수.
    반환: dict — 머리 윤곽 준비 결과.
    """
    verify_pose(pose)
    return run_cpu_preparation("head", {"pose": pose, "box": selection["box"],
        "face_point": selection["face_point"], "model_cache": runtime.model_cache},
        runtime, directory, cancelled=cancelled)


def restore_head(record):
    """기록(dict)에 저장된 머리 윤곽을 HeadOutline 객체로 되돌린다.

    입력: record — 머리 윤곽 준비 결과("head" 항목이 있다).
    반환: HeadOutline.
    """
    fields = dict(record["head"])
    for key in ("normalized_file", "mask_file", "contour_file"):
        fields[key] = Path(fields[key])

    for key in ("nose", "neck"):
        fields[key] = tuple(fields[key])

    return HeadOutline(**fields)


def confirmed_options(pose, draft, runtime):
    """머리 확인 창이 승인된 뒤에만 호출한다. 다른 자세를 대신 승인할 수 없다."""
    from types import SimpleNamespace
    from genai_lab.app.studio_background import MODEL_RELATIVE
    verify_pose(pose)
    head = restore_head(draft)
    require(head.confirmed is False, "머리 초안의 확인 상태가 잘못됐습니다.")
    require(head.normalized_sha256 == pose["normalized_sha256"], "다른 정규화 이미지의 머리 윤곽입니다.")
    require(list(head.nose) == pose["nose"] and list(head.neck) == pose["neck"], "코·목 좌표가 변경됐습니다.")
    error = draft.get("geometry_error")
    override = "user_confirmed" if error and neck_gap_only(error) else None
    head = replace(head, confirmed=True, geometry_override=override)
    validate_head(head, SimpleNamespace(control_sha256=pose["control_sha256"]), (736, 1232))
    options = ProportionOptions(True, head, runtime.proportion_sketch_root,
        runtime.model_cache / MODEL_RELATIVE, FOREGROUND_SHA)
    write_json(Path(head.contour_file).parent / "user-confirmation.json", json_value({
        "head": asdict(head), "pose": pose, "box": draft["box"], "face_point": draft["face_point"],
        "reviewer": "user", "automatic_approval": False,
        "geometry_override": override, "geometry_error_confirmed_past": error if override else None}))
    return options
