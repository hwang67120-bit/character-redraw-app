"""모드 B 공통 진입점(STYLE_MODE_APP_DESIGN.md S4): 캐릭터 그림 1장(+ 옷 그림) → 목표 그림체로 다시 그린 후보 3장 → 검토 대기.

작업실 화면과 외부 API가 같이 쓴다. 확인 창을 띄우지 않고 결과(outcome.json)를 돌려준다.
단계: 캔버스(768x1024) → 관절(제품 관절 분석, 별도 Python) → 준비(CPU 작업 프로세스) → 생성(GPU, FLUX.2-klein-4B).
후보를 받은 뒤: 부위별 고르기(run_style_part_combine, CPU).
"""
from genai_lab.infra.local_paths import dev_str
import json
import subprocess
import time
from pathlib import Path

from PIL import Image
from genai_lab.core.style_redraw_anatomy import candidate_anatomy, require_reviewable

# 모델 폴더(GENAI_MODEL_HOME)가 없을 때의 개발 PC 경로.
LEGACY = {"flux_model": Path(dev_str("genai_cache", "models/FLUX.2-klein-4B-e7b7dc27")),
          "flux_model_nf4": Path(dev_str("genai_cache", "models/FLUX.2-klein-4B-nf4")),          # 미리 줄여 저장한 본체(있으면 이것을 쓴다)
          "flux_style_lora": Path(dev_str("genai_cache", "models/flux-style-lora-gnlbq4-s65-c1000/pytorch_lora_weights.safetensors")),
          "hand_cache": Path(dev_str("genai_cache", "huggingface"))}
TIMEOUTS = {"pose": 600.0, "prepare": 900.0, "generate": 1800.0, "combine": 600.0}


class StyleRedrawFailed(RuntimeError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


class StyleRedrawCancelled(StyleRedrawFailed):
    """사용자 취소: 실행 중인 작업 프로세스를 끝냈다(GPU 메모리는 프로세스와 함께 돌아간다)."""


POLL_SECONDS = 0.5


def _stop(process):
    """프로세스와 그 자식까지 끝낸다. Windows 가상환경의 python.exe는 실제 Python을 자식으로 띄우는 실행기라,
    바깥만 끝내면 안쪽 작업(GPU 사용)이 계속 돈다(D-224 시험에서 발견) → 트리째(taskkill /T /F)."""
    import os
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    else:
        process.terminate()

    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def run_process(command, log_path, timeout, cancelled=None, stage="", env=None):
    """하위 프로세스를 띄우고 끝날 때까지 기다리되, POLL_SECONDS마다 취소를 확인한다(D-224).
    취소면 프로세스를 끝내고 StyleRedrawCancelled, 시간 초과면 끝내고 subprocess.TimeoutExpired. 반환: 종료 코드."""
    deadline = time.monotonic() + timeout
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        while True:
            try:
                return process.wait(timeout=POLL_SECONDS)
            except subprocess.TimeoutExpired:
                if cancelled is not None and cancelled():
                    _stop(process)
                    raise StyleRedrawCancelled(stage, "취소했습니다.")
                if time.monotonic() > deadline:
                    _stop(process)
                    raise subprocess.TimeoutExpired(command, timeout)


def _save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def request_paths(runtime, overrides=None):
    """작업 프로세스에 넘길 모델·참조 경로. 모델 폴더가 정해졌으면 그 배치, 아니면 개발 PC 경로."""
    from genai_lab.infra.model_home import model_path
    paths = {key: str(model_path(key, legacy)) for key, legacy in LEGACY.items()}
    saved_copy = paths.pop("flux_model_nf4")
    paths.update(model_cache=str(runtime.model_cache), head_semantic_repo=str(runtime.head_semantic_repo),
                 head_semantic_checkpoint=str(runtime.head_semantic_checkpoint))
    if getattr(runtime, "head_cache", None):            # 얼굴 다듬기(D-243) — 머리 검출 캐시가 없으면 작업 프로세스가 다듬기를 건너뛴다
        paths["head_cache"] = str(runtime.head_cache)

    for key in ("pose_python", "pose_models"):
        if getattr(runtime, key, None):
            paths[key] = str(getattr(runtime, key))

    paths.update({k: str(v) for k, v in (overrides or {}).items()})

    # FLUX 본체의 형식을 여기서 정해 작업 프로세스에 넘긴다. 저장본 폴더가 있으면 저장본(깨졌으면 멈춤 — 원본으로 넘어가지 않는다).
    from genai_lab.infra.flux_model_format import choose_flux_model, detect_mode
    if overrides and "flux_model" in overrides:
        paths["flux_model_format"] = detect_mode(paths["flux_model"])
    else:
        chosen, mode = choose_flux_model(paths["flux_model"], saved_copy)
        paths.update(flux_model=str(chosen), flux_model_format=mode)

    return paths


def default_run(runtime, cancelled=None):
    """단계별 하위 프로세스. 필요한 환경 변수만 넘긴다(D-170). cancelled: 취소 확인 함수(작업실 '취소', D-224)."""
    from genai_lab.infra.child_env import child_environment
    worker = Path(__file__).resolve().parent / "workers" / "style_redraw_worker.py"
    analysis = Path(__file__).resolve().parent / "workers" / "studio_analysis.py"

    def run(stage, directory):
        if stage == "pose":
            command = [str(runtime.pose_python), str(analysis), "pose", str(directory), str(runtime.pose_models),
                       str(runtime.model_cache), str(runtime.head_cache)]
        else:
            command = [str(runtime.analysis_python), "-X", "utf8", str(worker), stage, str(directory)]

        return run_process(command, directory / f"{stage}.log", TIMEOUTS[stage], cancelled, stage, child_environment())

    return run


def _stage(run, stage, directory, expected, cancelled=None):
    if cancelled is not None and cancelled():          # 단계 사이에서도 취소를 본다
        raise StyleRedrawCancelled(stage, "취소했습니다.")

    t0 = time.time()
    try:
        code = run(stage, directory)
    except subprocess.TimeoutExpired:
        raise StyleRedrawFailed(stage, f"{stage} 단계가 시간 안에 끝나지 않았습니다.")

    if code != 0 or not (directory / expected).is_file():
        error = directory / f"{stage}-error.json"
        detail = json.loads(error.read_text(encoding="utf-8")).get("message", "") if error.is_file() else ""
        raise StyleRedrawFailed(stage, f"{stage} 단계 실패(코드 {code}). {detail}".strip())

    return round(time.time() - t0, 1)


def check_redraw_request(scene, confirmed_body_parts, confirmed_body_build, confirmed_gender):
    """실행 전에 거절할 입력: 외형·의상을 바꾸는 장면 문장, 잘못된 확정 부위·체형·성별. 반환: 정리한 (장면, 확정 부위)."""
    if scene is not None:
        from genai_lab.core.free_generation import check_request
        checked = check_request(scene)
        if not checked["ok"]:
            if checked["code"] == "outfit_place":    # D-249 옷 × 장소(자동으로 붙은 장소까지 포함한 최종 문장으로 다시 본다)
                raise ValueError(checked["reason"] + " (" + ", ".join(checked["matched"]) + ")")

            raise ValueError("장면에는 자세·배경·상황만 적어 주세요(외형·의상을 바꾸는 말은 쓸 수 없습니다): " + ", ".join(checked["matched"]))

        scene = scene.strip() or None

    if confirmed_body_parts is not None:
        confirmed_body_parts = list(confirmed_body_parts)
        if (
            not set(confirmed_body_parts) <= {"ears", "tail", "wings"}
            or len(set(confirmed_body_parts)) != len(confirmed_body_parts)
        ):
            raise ValueError("확정 부위는 ears·tail·wings 중에서 겹치지 않게 골라야 합니다.")

    from genai_lab.core.style_redraw_inputs import confirmed_build_row
    confirmed_build_row(confirmed_body_build)  # 잘못된 체형 값은 실행 전에 거절한다.
    if confirmed_gender not in (None, "male", "female"):
        raise ValueError("확정 성별은 male·female 또는 None이어야 합니다.")

    return scene, confirmed_body_parts


REFERENCE_AREA = 1024 * 1024      # FLUX.2-klein이 참조 그림을 줄이지 않고 받는 최대 넓이
REFERENCE_FILE = "character-reference.png"


def reference_picture(image, canvas_content_size):
    """모델에 넣을 캐릭터 그림(3.2, D-260): 캔버스가 원본을 줄였을 때만 원본을 비율 그대로 1MP 이하·16의 배수로(흰 여백 없음).
    레서판다 원본 936×2048은 캔버스 안에서 468×1024(화소 약 22%)였고, 원본 1MP 참조가 얼굴을 가장 원본에 가깝게 했다
    (outputs/face-eye-trial-20261127 hires). 원본이 캔버스 내용보다 작거나 같으면 None — 캔버스를 그대로 쓴다(키우지 않음)."""
    w, h = image.size
    if w * h <= canvas_content_size[0] * canvas_content_size[1]:
        return None

    scale = min(1.0, (REFERENCE_AREA / (w * h)) ** 0.5)
    size = (int(w * scale) // 16 * 16, int(h * scale) // 16 * 16)
    return image.convert("RGB").resize(size, Image.LANCZOS)


def write_input_pictures(directory, source_path, garment_path):
    """캐릭터 그림 → character.png(캔버스: 관절·마스크·색 맞춤·검사 기준) + character-reference.png(모델 참조, 원본을 줄였을 때만)
    + 관절 입력 배치 기록, 옷 그림 → garment.png(비율 그대로 흰 여백으로 캔버스에 맞춤)."""
    from genai_lab.core.outfit_edit import canvas
    from genai_lab.core.style_redraw_pose_input import canvas_layout
    with Image.open(source_path) as image:
        prepared_canvas = canvas(image)
        try:
            prepared_canvas.save(directory / "character.png")
            layout = canvas_layout(image.size, prepared_canvas)
            _save(directory / "pose-input-layout.json", layout)
            box = layout["content_box"]
            reference = reference_picture(image, (box[2] - box[0], box[3] - box[1]))
            if reference is not None:
                reference.save(directory / REFERENCE_FILE)
        finally:
            prepared_canvas.close()

    if garment_path is not None:
        with Image.open(garment_path) as garment:
            canvas(garment).save(directory / "garment.png")


def run_style_redraw(source_path, directory, runtime=None, *, confirmed_gender=None, confirmed_body_parts=None, paths=None, run=None,
                     garment_path=None, scene=None, cancelled=None, adult_confirmed=False, hand_reference=None, confirmed_body_build=None,
                     candidate_count=None):
    """캐릭터 그림 1장 → 후보 3장. 반환: outcome(state = review_pending | refused | failed | cancelled). 결과를 자동 승인하지 않는다.
    cancelled: 취소 확인 함수(작업실 '취소'). 참이면 실행 중인 작업 프로세스를 끝내고 state=cancelled(D-224).
    adult_confirmed: 사용자가 "이 캐릭터는 성인"이라고 확인했는지(D-227). True가 아니면 아무것도 하지 않고 refused —
    태그 분석기는 노출 없는 미성년·아이 캐릭터를 걸러내지 못한다(D-226).
    confirmed_gender: 사람이 확정한 성별(male·female, 캐릭터 기억 등). 없으면 성별 낱말 없이 그린다(D-198).
    confirmed_body_build: 사용자 확인 체형(slender·feminine_slender). None이면 원본 참조에 맡긴다.
    confirmed_body_parts: 사람이 확정한 동물 귀·꼬리·날개(ears·tail·wings 목록, 없으면 빈 목록). None이면 태그로 추정(D-221).
    garment_path: 옷 그림(선택, D-212). 있으면 그 옷으로 갈아입히면서 목표 그림체로 그린다(모드 A·B 통합).
    scene: 새 자세·장면 문장(선택, D-222 FLUX 한 경로). scene_composer 문장 또는 사용자 문장 — 외형·의상을 바꾸는 말은 거절한다.
    없으면 원본 자세 그대로 다시 그린다.
    candidate_count: 후보 수(3·4·5·6, 사용자 선택). None이면 기본 3장(seed 42·43·44).
    단계: 입력 그림 쓰기 → 관절(pose) → 준비(prepare, 거절이면 여기서 끝) → 생성(generate) → 검토 대기."""
    scene, confirmed_body_parts = check_redraw_request(
        scene, confirmed_body_parts, confirmed_body_build, confirmed_gender
    )
    from genai_lab.core.style_redraw_flux import candidate_seeds
    candidate_seeds(candidate_count)                  # 잘못된 후보 수는 실행 전에 거절한다
    if runtime is None:
        from genai_lab.app.studio_generation import StudioRuntime
        runtime = StudioRuntime.from_environment()

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    run = run or default_run(runtime, cancelled)
    outcome = dict(mode="style_redraw", source=str(source_path), started=time.time(), seconds={})
    if adult_confirmed is not True:
        outcome.update(state="refused", code="adult_unconfirmed", finished=time.time(),
                       message="성인 캐릭터만 만들 수 있습니다. '이 캐릭터는 성인입니다'를 확인해 주세요.")
        _save(directory / "outcome.json", outcome)
        return outcome

    try:
        write_input_pictures(directory, source_path, garment_path)
        if garment_path is not None:
            outcome["garment"] = str(garment_path)

        from genai_lab.core.style_redraw_hand_reference import freeze_hand_reference
        hand_record = freeze_hand_reference(hand_reference, directory, scene)
        outcome["hand_reference"] = hand_record
        _save(directory / "request.json", dict(
            request_paths(runtime, paths), hand_reference=hand_record, confirmed_body_build=confirmed_body_build,
            confirmed_gender=confirmed_gender, confirmed_body_parts=confirmed_body_parts, scene=scene, adult_confirmed=True,
            engine="flux", garment=str(garment_path) if garment_path is not None else None, candidate_count=candidate_count))
        outcome["seconds"]["pose"] = _stage(run, "pose", directory, "pose.json", cancelled)
        outcome["seconds"]["prepare"] = _stage(run, "prepare", directory, "prepare.json", cancelled)
        prepared = json.loads((directory / "prepare.json").read_text(encoding="utf-8"))
        outcome.update(warnings=prepared.get("warnings", []), traits=prepared.get("traits"), gender=prepared.get("gender"),
                       guessed_gender=prepared.get("guessed_gender"))
        if prepared["state"] == "refused":
            outcome.update(state="refused", code=prepared["code"], message=prepared["message"])
            return outcome

        return _generate_review_candidates(directory, outcome, run, cancelled)
    except StyleRedrawCancelled as error:
        outcome.update(state="cancelled", stage=error.stage, message=str(error))
        return outcome
    except StyleRedrawFailed as error:
        outcome.update(state="failed", stage=error.stage, message=str(error))
        return outcome
    except (OSError, ValueError) as error:          # 그림을 열지 못함 등 — 원인과 함께 실패로 돌려준다
        outcome.update(state="failed", stage="input", message=f"{type(error).__name__}: {error}")
        return outcome
    finally:
        outcome["finished"] = time.time()
        _save(directory / "outcome.json", outcome)


def _generate_review_candidates(directory, outcome, run, cancelled):
    """생성 단계 → 손·팔 검사로 고를 수 있는 후보만 검토 대기로. 거절 뒤 다시 그리기면 같은 seed 한 장이 실제로 바뀌었는지도 본다."""
    outcome["seconds"]["generate"] = _stage(run, "generate", directory, "generation.json", cancelled)
    generated = json.loads((directory / "generation.json").read_text(encoding="utf-8"))
    present = [c for c in generated.get("candidates", []) if (directory / c["file"]).is_file()]
    if outcome.get("feedback"):
        import hashlib
        feedback = outcome["feedback"]
        if len(present) != 1 or present[0].get("seed") != feedback["seed"]:
            raise StyleRedrawFailed("generate", "수정 후보의 수 또는 시드가 원래 선택과 다릅니다.")
        if hashlib.sha256((directory / present[0]["file"]).read_bytes()).hexdigest() == feedback["sha256"]:
            outcome.update(state="refused", code="unchanged_rejected_image", message="거절한 그림과 수정 결과가 동일합니다.")
            return outcome

    checked = [(c, candidate_anatomy(c)) for c in present]
    candidates = [str(directory / c["file"]) for c, anatomy in checked if anatomy["eligible_for_review"]]
    outcome["excluded_candidates"] = [dict(path=str(directory / c["file"]), anatomy=anatomy)
                                      for c, anatomy in checked if not anatomy["eligible_for_review"]]
    if present and not candidates:
        outcome.update(state="refused", code="anatomy_review_required",
                       message="손 과다 의심 또는 검사 미확인으로 선택 가능한 후보가 없습니다. 원본 결과와 검사 기록은 보존했습니다.")
        return outcome

    if not candidates:
        raise StyleRedrawFailed("generate", "생성 결과 그림이 없습니다.")

    outcome.update(state="review_pending", candidates=candidates, review="사용자가 후보 중 1장을 고른다(동일성·그림체 확인 전)",
                   peak_reserved_gib=generated.get("peak_reserved_gib"))
    return outcome


REJECTION_INSTRUCTIONS = {
    "팔·손 잘림": "Keep the requested action and torso crop, but reposition the arms so the visible hands and elbows fit inside the canvas with margin; do not extend the unseen lower body.",
    "팔·손 중복과 잘림": "Replace the duplicated arms with one coherent pose of the original arms. Keep visible hands and elbows inside the canvas without extending the unseen lower body.",
    "팔·손 중복 또는 연결 오류": "Correct the visible anatomy: each visible arm follows one continuous shoulder-elbow-wrist chain, with one hand at its end. Preserve occlusion and the original framing.",
    "손가락 과다·융합·연결 오류": "Separate visible fingers with coherent palm connections. Five digits per hand anatomically; do not expose hidden fingers or enlarge the hands. Keep wrists continuous.",
    "자세 또는 구도 오류": "Follow the requested action with a balanced pose, keeping the requested framing and naturally cropped or hidden limbs.",
    "캐릭터 특징 불일치": "Preserve the character reference's visible facial features, hair and body proportions in the requested scene.",
    "의상 불일치": "Match the designated outfit's visible garments, layering, materials and colours.",
    "그림체 불일치": "Render the subject consistently in the requested illustration style, including the face, fabric shading and hair.",
}


def retry_rejected_candidate(results, reason, directory, runtime, *, run=None, cancelled=None):
    """거절된 그림은 판정 증거로만 남기고, 같은 실행의 준비된 입력으로 한 후보를 다시 그린다."""
    import shutil
    parent = results.directory
    digest = results.verify_current()
    seed = results.candidate["seed"]
    if type(seed) is not int or reason not in REJECTION_INSTRUCTIONS:
        raise ValueError("시드가 있는 후보와 거절 사유를 선택해 주세요.")

    request = json.loads((parent / "request.json").read_text(encoding="utf-8"))
    prepared = json.loads((parent / "prepare.json").read_text(encoding="utf-8"))
    if request.get("adult_confirmed") is not True or prepared.get("state") != "ready":
        raise ValueError("성인 확인 및 참조 준비를 마친 실행만 다시 그릴 수 있습니다.")

    instruction = REJECTION_INSTRUCTIONS[reason]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    feedback = dict(decision="user_rejected", reason=reason, seed=seed, candidate=str(results.current_path),
                    sha256=digest, parent=str(parent), retry=str(directory), instruction=instruction)
    _save(parent / f"rejected-{digest}-{directory.parent.name}.json", feedback)
    outcome = dict(
        mode="style_redraw", source=results.outcome["source"], feedback=feedback, started=time.time(), seconds={}
    )
    try:
        if instruction in prepared["prompt"]:
            raise ValueError("같은 수정 지시로 이미 그린 후보입니다. 다른 사유를 선택해 주세요.")

        for name in ["character.png", "original-masks.npz"] + (["garment.png"] if prepared["with_garment"] else []):
            shutil.copyfile(parent / name, directory / name)

        from genai_lab.core.style_redraw_hand_reference import validate_prepared_hand_reference, FILENAME
        validate_prepared_hand_reference(parent, request, prepared)
        if request.get("hand_reference"):
            shutil.copyfile(parent / FILENAME, directory / FILENAME)

        from genai_lab.core.style_redraw_prompt import corrected_rejection_prompt
        prepared = corrected_rejection_prompt(prepared, instruction, anatomy=reason in (
            "팔·손 잘림", "팔·손 중복과 잘림", "팔·손 중복 또는 연결 오류", "손가락 과다·융합·연결 오류"))
        for key in ("pose_python", "pose_models"):
            if key not in request and getattr(runtime, key, None):
                request[key] = str(getattr(runtime, key))

        prepared.pop("prompt_delivery", None)  # 새 문장은 생성 직전에 실제 토크나이저로 다시 검사한다.
        _save(directory / "request.json", dict(request, user_rejection=feedback))
        _save(directory / "prepare.json", prepared)
        return _generate_review_candidates(directory, outcome, run or default_run(runtime, cancelled), cancelled)
    except StyleRedrawCancelled as error:
        outcome.update(state="cancelled", stage=error.stage, message=str(error))
    except StyleRedrawFailed as error:
        outcome.update(state="failed", stage=error.stage, message=str(error))
    except (OSError, ValueError) as error:
        outcome.update(state="failed", stage="feedback", message=str(error))
    finally:
        outcome["finished"] = time.time()
        _save(directory / "outcome.json", outcome)

    return outcome


def run_style_part_combine(directory, face_candidate, body_candidate, runtime=None, *, run=None):
    """부위별 고르기(D-214): 후보 하나의 얼굴·머리 + 다른 후보의 몸·옷 → 1장(CPU). 반환: state = review_pending | failed.
    두 후보는 이 실행의 서로 다른 후보여야 하고 SHA로 확인한다. 원래 후보 그림은 바꾸지 않는다."""
    import hashlib
    directory = Path(directory)
    outcome = json.loads((directory / "outcome.json").read_text(encoding="utf-8"))
    if outcome.get("state") != "review_pending":
        raise ValueError("후보가 준비된 실행만 부위를 고를 수 있습니다.")

    face, body = Path(face_candidate), Path(body_candidate)
    generated = json.loads((directory / "generation.json").read_text(encoding="utf-8"))
    by_file = {c["file"]: c for c in generated.get("candidates", [])}
    for chosen in (face, body):
        if str(chosen) not in outcome.get("candidates", []) or not chosen.is_file():
            raise ValueError("고를 그림은 이 실행의 후보 중 하나여야 합니다.")

        require_reviewable(by_file.get(chosen.name, {}))

    if face == body:
        raise ValueError("얼굴·머리와 몸·옷은 서로 다른 후보에서 골라야 합니다.")
    if runtime is None and run is None:
        from genai_lab.app.studio_generation import StudioRuntime
        runtime = StudioRuntime.from_environment()

    run = run or default_run(runtime)
    seeds = [int(p.stem.replace("result-seed", "")) for p in (face, body)]
    _save(directory / "combine-request.json", dict(
        face_candidate=face.name, body_candidate=body.name, face_seed=seeds[0], body_seed=seeds[1],
        face_sha256=hashlib.sha256(face.read_bytes()).hexdigest(), body_sha256=hashlib.sha256(body.read_bytes()).hexdigest()))
    result = dict(mode="style_part_combine", face_candidate=str(face), body_candidate=str(body), started=time.time())
    try:
        result["seconds"] = _stage(run, "combine", directory, "combine-result.json")
        done = json.loads((directory / "combine-result.json").read_text(encoding="utf-8"))
        require_reviewable(done)
        result.update(state="review_pending", hands=done.get("hands"), anatomy=candidate_anatomy(done), result=str(directory / done["file"]), shift=done.get("shift"),
                      review="사람 확인 전(부위별 고르기 결과)")
    except ValueError as error:
        result.update(state="refused", code="anatomy_review_required", message=str(error))
    except StyleRedrawFailed as error:
        result.update(state="failed", stage=error.stage, message=str(error))

    result["finished"] = time.time()
    _save(directory / f"combine-outcome-face{seeds[0]}-body{seeds[1]}.json", result)
    return result
