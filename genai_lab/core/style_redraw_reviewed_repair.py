"""검토한 영역 묶음을 기존 복구기에 연결한다. 파일 변경/예외는 생성 전에 차단한다."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from genai_lab.core.style_redraw_local_repair import (
    build_repair_mask, propose_local_repair, draw_shared_inpaint, validate_initialization_policy,
)
from genai_lab.core.style_redraw_hand_overlap import recheck_hand_overlap
from genai_lab.core.style_redraw_framing_review import recheck_framing_repair


def file_sha(path):
    """파일의 SHA-256을 구한다.

    입력: path — 파일 경로.
    반환: str — 16진수 64자.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    """JSON 파일을 읽는다(앞머리 표시가 있어도 읽는다).

    입력: path — 파일 경로.
    반환: JSON 내용.
    """
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_reviewed_region(path):
    """후보/참조/검사/마스크/지시를 SHA로 묶고 같은 캔버스의 보존 계약을 확인한다."""
    path = Path(path)
    manifest = read_json(path)
    if manifest.get("schema") != 1 or manifest.get("region_status") != "assistant_reviewed":
        raise ValueError("수정 영역 검토 기록이 없습니다.")
    if manifest.get("kind") not in ("overlap", "framing"):
        raise ValueError("복구 종류가 유효하지 않습니다.")

    resolved = {}
    for name, entry in manifest["files"].items():
        item = Path(entry["path"])
        item = item if item.is_absolute() else path.parent / item
        if file_sha(item) != entry["sha256"]:
            raise ValueError("고정 자료 SHA 불일치: " + name)

        resolved[name] = item

    for name in ("candidate", "character", "before", "plan", "edit", "protected", "settings", "request"):
        if name not in resolved:
            raise ValueError("필수 자료 누락: " + name)

    candidate = Image.open(resolved["candidate"]).convert("RGB")
    edit = Image.open(resolved["edit"])
    protected = Image.open(resolved["protected"])
    before = read_json(resolved["before"])
    plan = read_json(resolved["plan"])
    if before.get("image_size") != list(candidate.size) or plan.get("canvas_size") != list(candidate.size):
        raise ValueError("근거와 후보 캔버스 불일치")
    if plan.get("source_sha256") != file_sha(resolved["candidate"]):
        raise ValueError("계획과 후보 SHA 불일치")

    expected = "region_review_required" if manifest["kind"] == "overlap" else "layout_review_required"
    if plan.get("state") != expected:
        raise ValueError("수정 제외/차단 계획에는 실행 영역을 적용하지 않습니다.")

    hard, soft, check = build_repair_mask(candidate.size, before, user_mask=edit,
                                          user_rejected=True, protected_mask=protected)
    if hard is None:
        raise ValueError("수정/보호 영역 충돌: " + check.get("reason", "unknown"))
    # 전체 영역을 분할한다. 얼굴뿐 아니라 수정 밖 의상/배경도 정확히 보존한다.
    if not np.array_equal(np.asarray(protected) > 0, np.asarray(hard) == 0):
        raise ValueError("보호 영역이 수정 영역의 전체 바깥과 일치하지 않습니다.")

    settings = read_json(resolved["settings"])
    validate_initialization_policy(settings.get("initialization_policy", "original"))
    if settings["with_garment"] and "garment" not in resolved:
        raise ValueError("의상 참조가 없습니다.")

    return dict(manifest=manifest, paths=resolved, candidate=candidate, edit=hard, blend=soft,
                protected=protected, before=before, plan=plan, settings=settings, mask_check=check)


def spatial_recheck(bundle, raw, composite):
    """raw/합성본의 검사 순서를 고정한다. 통과는 형태의 사용자 승인을 대체하지 않는다."""
    if bundle["manifest"]["kind"] == "framing":
        result = recheck_framing_repair(bundle["plan"], raw, composite)
        clear = result["state"] == "boundary_clear_shape_review_required"
    else:
        results = {name: recheck_hand_overlap(bundle["plan"], value)
                   for name, value in (("raw", raw), ("composite", composite))}
        result = dict(results)
        clear = all(v["state"] == "connections_observed_shape_review_required" for v in results.values())

    return dict(state="spatial_checks_clear_visual_review_required" if clear else "blocked",
                checks=result, use_correction=False, user_quality_approved=False)


def execute_reviewed_repair(manifest_path, output_directory, *, draw, inspect, score,
                            original_scores, kinds, quality_contract, strength=0.6):
    """준비된 한 후보를 한 번만 실행한다. 생성기는 주입하며 원래 후보를 자동 교체하지 않는다."""
    out = Path(output_directory)
    if out.exists():
        raise FileExistsError("기존 시도 폴더는 덮어쓰거나 재시도하지 않습니다.")

    try:
        bundle = load_reviewed_region(manifest_path)
        validate_initialization_policy(bundle["settings"].get("initialization_policy", "original"), strength)
    except Exception as error:
        out.mkdir(parents=True)
        result = dict(state="preflight_blocked", generated=False, use_correction=False,
                      user_quality_approved=False, error=type(error).__name__ + ": " + str(error))
        (out / "repair-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    settings = bundle["settings"]
    paths = bundle["paths"]

    def checked_draw(**kwargs):
        """그리기 함수를 부른 뒤, 실패 영역 참조가 분리됐고 시작값 설정이 지켜졌다는 증거를 확인한다.

        입력: kwargs — 그리기 함수에 넘길 값.
        반환: 그려진 그림. 증거가 없으면 확인 안 된 그림을 따로 저장하고 ValueError.
        """
        raw = draw(**kwargs)
        audit = raw.info.get("repair_reference_audit", {})
        if (
            audit.get("policy") != "sanitize_before_vae_and_drop_masked_reference_tokens_v1"
            or audit.get("excluded_tokens", 0) <= 0
        ):
            raw.save(out / "proposal-raw-unverified.png")
            raise ValueError("실패 영역 참조 분리 증거가 없습니다.")

        policy = settings.get("initialization_policy", "original")
        if policy != "original":
            initialization = raw.info.get("repair_initialization_audit", {})
            (out / "initialization-delivery.json").write_text(
                json.dumps(initialization, ensure_ascii=False, indent=2), encoding="utf-8")
            if (initialization.get("policy") != policy
                or initialization.get("restoration_source") != "original_canvas"
                or initialization.get("mask_policy") != "any_edit_pixel_per_latent_cell"
                or initialization.get("same_noise") is not True
                or initialization.get("same_timestep") is not True
                or initialization.get("excluded_tokens", 0) <= 0):
                raw.save(out / "proposal-raw-unverified.png")
                raise ValueError("공동 영역의 시작값 분리 증거가 없습니다.")

            if policy == "pure_noise_joint_region_v1" and (
                initialization.get("initial_sigma") != 1.0
                or initialization.get("source_coefficient") != 0.0
                or initialization.get("initial_equals_noise") is not True
                or initialization.get("full_schedule") is not True):
                raw.save(out / "proposal-raw-unverified.png")
                raise ValueError("순수 잡음 시작과 전체 단계의 증거가 없습니다.")

        return raw

    result = propose_local_repair(bundle["candidate"], Image.open(paths["character"]).convert("RGB"),
        bundle["before"], out, prompt=settings["original_prompt"], repair_prompt=settings["repair_prompt"],
        seed=settings["seed"], strength=strength, style_sha256=settings["style_sha256"],
        style_weight=settings["style_weight"], style_lora_path=settings["style_lora_path"],
        original_scores=original_scores, kinds=kinds, quality_contract=quality_contract,
        draw=checked_draw, inspect=inspect, score=score, user_mask=bundle["edit"],
        protected_mask=bundle["protected"], user_rejected=True, with_garment=settings["with_garment"],
        garment_reference=Image.open(paths["garment"]).convert("RGB") if settings["with_garment"] else None,
        spatial_recheck=lambda raw, composite: spatial_recheck(bundle, raw, composite))
    (out / "region-manifest.json").write_text(
        json.dumps(bundle["manifest"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def run_with_loaded_pipe(manifest_path, output_directory, *, pipe, style_runtime,
                         inspect, score, original_scores, kinds, quality_contract, strength=0.6):
    """승인된 GPU 실행기가 로드한 파이프라인만 연결한다. 모델 생성/추가 실행/재시도는 하지 않는다."""
    from genai_lab.core.style_redraw_repair_model import verify_repair_style_file
    from genai_lab.core.flux_prompt_delivery import plan_flux_prompt
    bundle = load_reviewed_region(manifest_path)
    settings = bundle["settings"]
    validate_initialization_policy(settings.get("initialization_policy", "original"), strength)
    proof = verify_repair_style_file(settings["style_lora_path"],
        candidate_style_sha256=settings["style_sha256"], style_weight=settings["style_weight"])
    if (not style_runtime.get("runtime_loaded") or style_runtime.get("sha256") != proof["sha256"]
        or style_runtime.get("weight") != proof["weight"]
        or pipe.get_active_adapters() != [style_runtime.get("adapter")]):
        raise ValueError("현재 그림체의 실제 로드 증거가 맞지 않습니다.")

    audit = plan_flux_prompt(pipe.tokenizer, settings["repair_prompt"])
    if audit["truncated"]:
        raise ValueError("수정 지시가 토큰 한도를 넘었습니다.")

    return execute_reviewed_repair(manifest_path, output_directory,
        draw=lambda **kwargs: draw_shared_inpaint(pipe, initialization_policy=settings.get("initialization_policy", "original"),
                                                **kwargs), inspect=inspect, score=score,
        original_scores=original_scores, kinds=kinds, quality_contract=quality_contract, strength=strength)
