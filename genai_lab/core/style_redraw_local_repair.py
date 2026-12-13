"""손·팔 국소 복구 제안. 기존 후보를 자동 교체하지 않고 모든 실패 근거를 남긴다."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from genai_lab.core.identity_autofix import newly_lost
from genai_lab.core.style_redraw_hand_space import (
    inspect_hand_space, inspect_generated_hand_space, build_hand_repair_instruction,
)
from genai_lab.core.style_redraw_quality import checked_scores, correction_regressions
from genai_lab.core.style_redraw_correction_evidence import compare_correction_anatomy
from genai_lab.core.style_redraw_repair_model import validate_repair_style_settings, verify_repair_style_file

STYLE_A_SHA256 = "2403f169d5629b580070012a5c9b8bafba8bc8aaaef8c912dff749eed336a523"
MAX_MASK_FRACTION = 0.35


def _json(path, value):
    """값을 JSON 파일로 저장한다(한글 그대로, 들여쓰기 2칸, NaN·무한대는 허용하지 않음).

    입력: path — 저장할 파일(Path), value — 저장할 값.
    반환: 없음.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _rgb(image):
    """그림이 RGB 원본인지 확인하고 복사본을 준다.

    입력: image — PIL 그림.
    반환: PIL 그림(복사본). RGB가 아니면 ValueError.
    """
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("후보와 캐릭터 참조는 RGB 원본이어야 합니다.")

    return image.copy()


def _mask_array(mask, size):
    """마스크 그림을 참/거짓 배열로 바꾼다.

    입력: mask — PIL 그림(L 모드), size — 기대하는 크기 (가로, 세로).
    반환: numpy bool 배열 — 0보다 큰 칸이 True. L 모드가 아니거나 크기가 다르면 ValueError(자동 확대하지 않는다).
    """
    if not isinstance(mask, Image.Image) or mask.mode != "L" or mask.size != size:
        raise ValueError("마스크는 후보와 크기가 같은 L 이미지여야 합니다. 자동 확대하지 않습니다.")

    return np.asarray(mask) > 0


def _observed_mask(size, record, radius):
    """손 상자와 신뢰할 수 있는 팔꿈치~손목만 사용하며 보이지 않는 관절을 추정하지 않는다."""
    width, height = size
    if "image_size" not in record:
        raise ValueError("검출 기록에 캔버스 크기가 없습니다. 후보와의 대응 확인이 필요합니다.")
    if record.get("image_size") != [width, height]:
        raise ValueError("검출 근거와 후보 크기가 다릅니다.")

    image = Image.new("L", size)
    painter = ImageDraw.Draw(image)
    for detection in record.get("detections", []):
        box = list(map(float, detection["box"]))
        confidence = float(detection.get("confidence", 0))
        if len(box) != 4 or not all(math.isfinite(v) for v in box + [confidence]):
            raise ValueError("손 상자에 유효하지 않은 값이 있습니다.")

        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("손 상자가 후보 범위를 벗어났습니다.")
        if confidence >= 0.35:
            painter.rectangle((x0 - radius, y0 - radius, x1 + radius, y1 + radius), fill=255)

    for arm in record.get("arm_evidence", {}).get("arms", []):
        joints = [arm["joints"][name] for name in ("elbow", "wrist")]
        if not all(j.get("reliable") and j.get("in_frame") for j in joints):
            continue

        points = [(float(j["x"]), float(j["y"])) for j in joints]
        if not all(math.isfinite(x + y) and 0 <= x < width and 0 <= y < height for x, y in points):
            raise ValueError("팔 관절 좌표가 후보 범위를 벗어났습니다.")

        painter.line(points, fill=255, width=2 * radius + 1)
        for x, y in points:
            painter.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

    return np.asarray(image) > 0


def build_repair_mask(size, record, *, user_mask=None, user_rejected=False, protected_mask=None,
                      hand_space_plan=None, require_hand_space=False):
    """사용자 지정 영역 우선. 거절 후보에 지정 영역이 없으면 검출로 대신 추측하지 않는다."""
    report = dict(state="blocked", source="user" if user_mask is not None else "detected",
                  user_quality_approved=False)
    try:
        width, height = size
        if any(type(v) is not int or v <= 0 for v in size):
            raise ValueError("후보 크기가 유효하지 않습니다.")
        if user_rejected and user_mask is None:
            raise ValueError("사용자가 지적한 팔·손의 수정 영역을 지정해야 합니다.")

        support = (_mask_array(user_mask, size) if user_mask is not None else
                   _observed_mask(size, record, max(2, round(min(size) * 0.012))))
        if protected_mask is not None:
            protected = _mask_array(protected_mask, size)
            if np.any(support & protected):
                raise ValueError("수정 영역이 얼굴 등 보호 영역과 겹칩니다.")

        fraction = float(support.mean())
        report["mask_fraction"] = fraction
        if not 0 < fraction <= MAX_MASK_FRACTION:
            raise ValueError("수정 영역이 없거나 화면의 35%를 넘습니다. 국소 영역을 다시 지정해야 합니다.")

        hard = Image.fromarray((support * 255).astype(np.uint8))
        soft = np.asarray(hard.filter(ImageFilter.GaussianBlur(max(1, min(size) * 0.004)))).copy()
        soft[~support] = 0  # 부드러운 경계도 승인된 영역 밖으로 번지지 않는다.
        soft_image = Image.fromarray(soft)
        report["hand_space"] = dict(state="not_assessed", reason="legacy_request_without_hand_plan")
        if require_hand_space or hand_space_plan is not None:
            space = inspect_hand_space(size, hard, soft_image, hand_space_plan, protected_mask=protected_mask)
            report["hand_space"] = space
            if space["state"] == "blocked" or (require_hand_space and space["state"] != "ready"):
                report["reason"] = "손 전체 공간이 확인되지 않아 생성을 보류합니다."
                return None, None, report

        report.update(state="ready", bounds=list(hard.getbbox()), canvas_size=list(size))
        return hard, soft_image, report
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        report["reason"] = str(error)
        return None, None, report


def restore_outside_mask(candidate, raw, blend_mask):
    """같은 캔버스에서만 합성하고 alpha=0인 모든 픽셀이 원본과 같음을 검증한다."""
    if raw.mode != "RGB" or raw.size != candidate.size:
        raise ValueError("복구본 크기/색상 모드 불일치: 크롭이나 자동 리사이즈로 숨기지 않습니다.")

    _mask_array(blend_mask, candidate.size)
    result = Image.composite(raw, candidate, blend_mask)
    outside = np.asarray(blend_mask) == 0
    changed = int(np.count_nonzero(np.any(np.asarray(result) != np.asarray(candidate), axis=2) & outside))
    if changed:
        raise ValueError("마스크 밖 픽셀이 바뀌었습니다.")

    return result, changed


def _validate_settings(prompt, seed, strength, style_sha256, style_weight):
    """부분 복구에 쓸 값들이 허용 범위인지 확인한다.

    입력: prompt — 기존 후보의 생성 문장, seed — 기존 후보의 시드(정수), strength — 복구 세기(0.6 또는 0.8), style_sha256·style_weight — 그림체 파일의 SHA-256과 세기.
    반환: 없음. 하나라도 맞지 않으면 ValueError.
    """
    validate_repair_style_settings(style_sha256, style_weight)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("기존 후보의 생성 문장이 필요합니다.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("기존 후보의 정수 시드가 필요합니다.")
    if strength not in (0.6, 0.8) or isinstance(strength, bool):
        raise ValueError("CPU 준비 계약은 복구 세기 0.6/0.8입니다.")
    if not isinstance(style_weight, (int, float)) or isinstance(style_weight, bool) or not math.isfinite(style_weight):
        raise ValueError("기존 후보의 그림체 세기가 필요합니다.")


def propose_local_repair(candidate, character_reference, before, output_directory, *,
                         prompt, seed, strength, style_sha256, style_weight,
                         original_scores, kinds, quality_contract, draw, inspect, score,
                         user_mask=None, user_rejected=False, protected_mask=None, with_garment=False, garment_reference=None, repair_prompt=None, style_lora_path=None,
                         hand_space_plan=None, require_hand_space=False, spatial_recheck=None):
    """주입한 생성/검사로 제안 하나를 보존한다. returned selected_file은 항상 원래 후보다.

    draw는 GPU 실행일 수 있으므로 승인된 시험 호출자만 연결한다. 이 함수 자체는 재시도하지 않는다.
    손 계획이 있으면 inspect로 raw부터 확인해 합성을 차단할 수 있다.
    inspect/score는 최종 합성본도 검사하며 예외·미확인은 실패로 남긴다.
    """
    candidate, character_reference = _rgb(candidate), _rgb(character_reference)
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=False)
    candidate.save(directory / "candidate-before.png")
    character_reference.save(directory / "character-reference.png")
    result = dict(state="repair_attempt_failed", selected_file="candidate-before.png",
                  use_correction=False, user_quality_approved=False, generated=False, reasons=[],
                  source_sha256={name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                 for name in ("candidate-before.png", "character-reference.png")})
    try:
        _validate_settings(prompt, seed, strength, style_sha256, style_weight)
        result["style_model"] = verify_repair_style_file(style_lora_path,
            candidate_style_sha256=style_sha256, style_weight=style_weight)
        effective_prompt = prompt if repair_prompt is None else repair_prompt
        if not isinstance(effective_prompt, str) or not effective_prompt.strip():
            raise ValueError("국소 수정 지시는 비어 있을 수 없습니다.")

        hand_instruction = ""
        if hand_space_plan is not None:
            hand_instruction = build_hand_repair_instruction(hand_space_plan)
            if hand_instruction:
                effective_prompt = effective_prompt.rstrip() + "\n" + hand_instruction

        references = [character_reference]
        if with_garment:
            garment = _rgb(garment_reference)
            garment.save(directory / "garment-reference.png")
            result["source_sha256"]["garment-reference.png"] = hashlib.sha256(
                (directory / "garment-reference.png").read_bytes()).hexdigest()
            references.append(garment)
        elif garment_reference is not None:
            raise ValueError("기존 의상 유무와 전달 참조가 다릅니다.")

        _json(directory / "request.json", dict(prompt=effective_prompt, original_prompt=prompt, localized_edit=repair_prompt is not None or bool(hand_instruction), hand_repair_instruction=hand_instruction, seed=seed, strength=strength,
              style_sha256=style_sha256, style_weight=style_weight, size=list(candidate.size),
              user_rejected=user_rejected, with_garment=with_garment,
              hand_space_plan=hand_space_plan, require_hand_space=require_hand_space,
              num_inference_steps=4, effective_steps=4 - int(4 - 4 * strength), guidance_scale=1.0,
              candidate_role="masked_edit_canvas_not_ground_truth",
              character_reference_role="original_identity_reference",
              reference_order=["original_character"] + (["garment"] if with_garment else []) + ["repair_canvas"]))
        hard, soft, mask_record = build_repair_mask(candidate.size, before, user_mask=user_mask,
                    user_rejected=user_rejected, protected_mask=protected_mask,
                    hand_space_plan=hand_space_plan, require_hand_space=require_hand_space)
        result["mask"] = mask_record
        if hard is None:
            result["reasons"].append("mask_unavailable")
            return result

        hard.save(directory / "mask-hard.png")
        soft.save(directory / "mask-blend.png")
        if protected_mask is not None:
            protected_mask.save(directory / "protected-mask.png")

        _json(directory / "anatomy-before.json", before)
        checked_scores(original_scores)
        if quality_contract.get("with_garment") != with_garment or not quality_contract.get("identity"):
            raise ValueError("기존 후보의 동일성·의상 검사 계약이 필요합니다.")

        checked_scores(quality_contract["target_scores"])
        if with_garment and not quality_contract.get("garment"):
            raise ValueError("의상 적용 후보의 의상 검사 항목이 없습니다.")

        before_scores = checked_scores(score(candidate.copy()))

        # 원래 캐릭터는 별도 참조. 실패 후보는 지울 영역이 명시된 작업 캔버스일 뿐이다.
        raw = draw(image=candidate.copy(), mask_image=hard.copy(), image_reference=[im.copy() for im in references],
                   prompt=effective_prompt, seed=seed, strength=strength, width=candidate.width, height=candidate.height,
                   num_inference_steps=4, guidance_scale=1.0, padding_mask_crop=None)
        if not isinstance(raw, Image.Image):
            raise ValueError("생성기가 이미지 한 장을 반환하지 않았습니다.")
        if raw.info.get("repair_reference_audit"):
            _json(directory / "repair-reference-audit.json", raw.info["repair_reference_audit"])

        raw.save(directory / "proposal-raw.png")
        result.update(generated=True, raw_file="proposal-raw.png")
        if raw.mode != "RGB" or raw.size != candidate.size:
            raise ValueError("복구본 크기/색상 모드가 다릅니다. 자동으로 맞추지 않습니다.")

        raw_record = None
        if hand_space_plan is not None or require_hand_space or spatial_recheck is not None:
            raw_record = inspect(raw.copy())
            _json(directory / "anatomy-raw.json", raw_record)

        if hand_space_plan is not None or require_hand_space:
            raw_space = inspect_generated_hand_space(candidate.size, hard, soft,
                hand_space_plan, raw_record, protected_mask=protected_mask)
            _json(directory / "generated-hand-space.json", raw_space)
            result["generated_hand_space"] = raw_space
            if raw_space["state"] != "space_ready_shape_review_required":
                result["state"] = "raw_generated_composite_blocked"
                result["reasons"].append("generated_hand_space_unconfirmed")
                return result

        proposal, changed = restore_outside_mask(candidate, raw, soft)
        proposal.save(directory / "proposal-composited.png")
        result.update(proposal_file="proposal-composited.png", outside_changed_pixels=changed)
        if protected_mask is not None:
            protected = _mask_array(protected_mask, candidate.size)
            protected_changed = int(
                np.count_nonzero(np.any(np.asarray(candidate) != np.asarray(proposal), axis=2) & protected)
            )
            result["protected_changed_pixels"] = protected_changed
            if protected_changed:
                raise ValueError("정상 손 등 보호 영역이 변경됐습니다.")

        if np.array_equal(np.asarray(candidate), np.asarray(proposal)):
            result["reasons"].append("unchanged_proposal")

        after_scores = checked_scores(score(proposal.copy()))
        regressions = correction_regressions(quality_contract, before_scores, after_scores)
        result["quality_regressions"] = regressions
        if any(regressions.values()):
            result["reasons"].append("required_feature_lost_or_contamination")

        lost = newly_lost(original_scores, before_scores, after_scores, kinds, with_garment)
        _json(directory / "feature-scores.json", dict(original=original_scores, before=before_scores,
                                                     proposed=after_scores, newly_lost=lost))
        if lost:
            result["reasons"].append("identity_or_garment_lost")

        after = inspect(proposal.copy())
        if not isinstance(after, dict):
            raise ValueError("복구 후 인체 검사 근거가 없습니다.")

        if spatial_recheck is not None:
            spatial = spatial_recheck(raw_record, after)
            _json(directory / "spatial-recheck.json", spatial)
            result["spatial_recheck"] = spatial
            if not isinstance(spatial, dict) or spatial.get("state") != "spatial_checks_clear_visual_review_required":
                result["reasons"].append("spatial_recheck_unresolved")

        comparison = compare_correction_anatomy(before, after, candidate.size)
        _json(directory / "anatomy-proposed.json", after)
        result["anatomy_comparison"] = comparison
        if comparison["issues"] or not after.get("automatic_correction_eligible"):
            result["reasons"].append("anatomy_unassessed_or_changed")
        if user_rejected:
            result["reasons"].append("user_rejection_not_cleared")
        if not result["reasons"]:
            result["state"] = "proposal_review_pending"

        return result
    except Exception as error:
        result["reasons"].append("repair_execution_or_validation_failed")
        result["error"] = dict(type=type(error).__name__, message=str(error))
        import traceback
        (directory / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return result
    finally:
        _json(directory / "repair-result.json", result)


def encode_masked_canvas_reference(inpaint, image, mask_image, generator):
    """오류 픽셀은 VAE 전에 비우고 겹치는 격자는 참조에서 제외한다. 출력 복원용 원본은 수정하지 않는다."""
    import torch
    support = _mask_array(mask_image, image.size)
    if not support.any():
        raise ValueError("참조에서 제외할 수정 영역이 없습니다.")

    sanitized = np.array(_rgb(image))
    sanitized[support] = 128
    cleaned = Image.fromarray(sanitized)
    unnormalized = encode_repair_canvas(inpaint, cleaned, mask_image, generator)
    mean = inpaint.vae.bn.running_mean.view(1, -1, 1, 1).to(unnormalized)
    std = torch.sqrt(inpaint.vae.bn.running_var.view(1, -1, 1, 1) + inpaint.vae.config.batch_norm_eps).to(unnormalized)
    latent = (unnormalized - mean) / std
    multiple = inpaint.vae_scale_factor * 2
    h, w = support.shape

    # 한 픽셀이라도 수정 영역과 겹치는 격자는 제외한다. 보간으로 작은 결함을 지우지 않는다.
    excluded = support.reshape(h // multiple, multiple, w // multiple, multiple).any(axis=(1, 3))
    keep = torch.as_tensor(~excluded.reshape(-1), device=latent.device)
    if not bool(keep.any()) or not torch.isfinite(latent).all().item():
        raise ValueError("유효한 캔버스 참조 영역이 남지 않았습니다.")

    audit = dict(policy="sanitize_before_vae_and_drop_masked_reference_tokens_v1",
                 canvas_tokens=int(keep.numel()), excluded_tokens=int((~keep).sum().item()),
                 retained_canvas_tokens=int(keep.sum().item()),
                 sanitized_rgb_sha256=hashlib.sha256(sanitized.tobytes()).hexdigest(),
                 canvas_size=list(image.size), reference_only=True)
    return latent, keep, audit


def filter_canvas_reference_tokens(latents, ids, keep_canvas, *, allow_canvas_only=False):
    """캐릭터·의상 토큰과 원래 공간 좌표는 유지하고 마지막 캔버스의 오류 영역만 제외한다."""
    import torch
    prefix = latents.shape[1] - keep_canvas.numel()
    if prefix < 0 or (prefix == 0 and not allow_canvas_only) or ids.shape[1] != latents.shape[1]:
        raise ValueError("참조 토큰과 좌표 길이가 맞지 않습니다.")

    keep = torch.cat([torch.ones(prefix, dtype=torch.bool, device=latents.device), keep_canvas.to(latents.device)])
    return latents[:, keep], ids[:, keep.to(ids.device)]


def validate_initialization_policy(policy, strength=None):
    """순수 잡음은 검증된 4단계 전체 시작점에서만 허용한다. 기존 기본값은 유지한다."""
    if policy not in ("original", "neutral_joint_region_v1", "pure_noise_joint_region_v1"):
        raise ValueError("지원하지 않는 생성 시작값 정책입니다.")
    if policy == "pure_noise_joint_region_v1" and strength is not None and strength != 0.8:
        raise ValueError("순수 잡음 시작은 strength 0.8 전체 4단계가 필요합니다.")


def create_shared_inpaint(pipe, *, reference_image=None, reference_mask=None,
                          structure_reference=None, structure_mask=None, initialization_policy="original",
                          reference_policy="character_and_canvas"):
    """모델은 공유하고 scheduler 상태는 분리한다. 기존 파이프라인과 동시 실행하면 안 된다."""
    from diffusers import Flux2KleinInpaintPipeline
    if reference_policy not in ("character_and_canvas", "masked_canvas_only_v1"):
        raise ValueError("지원하지 않는 참조 전달 정책입니다.")
    if reference_policy == "masked_canvas_only_v1" and (reference_image is None or structure_reference is not None):
        raise ValueError("손 주변 전용 참조에는 작업 캔버스가 필요하며 추가 구조 참조는 아직 지원하지 않습니다.")

    validate_initialization_policy(initialization_policy)
    if initialization_policy != "original" and (reference_image is None or reference_mask is None):
        raise ValueError("분리 시작값에는 원본과 공동 수정 마스크가 필요합니다.")
    if getattr(pipe.config, "is_distilled", None) is not True:
        raise ValueError("현재 시험은 증류 FLUX.2-klein 파이프라인만 지원합니다.")
    if (reference_image is None) != (reference_mask is None):
        raise ValueError("참조 캔버스와 제외 마스크를 함께 지정해야 합니다.")

    if reference_image is not None:
        reference_image = _rgb(reference_image)
        _mask_array(reference_mask, reference_image.size)
        reference_mask = reference_mask.copy()
        if initialization_policy != "original":
            values = np.asarray(reference_mask)
            if not np.isin(values, [0, 255]).all() or not 0 < (values > 0).mean() <= MAX_MASK_FRACTION:
                raise ValueError("분리 시작값에는 35% 이하의 비어 있지 않은 이진 수정 영역이 필요합니다.")

    from genai_lab.core.style_redraw_structure_reference import validate_structure_reference
    if structure_reference is not None or structure_mask is not None:
        if reference_image is None:
            raise ValueError("윤곽 안내에는 작업 참조 캔버스가 필요합니다.")

        structure_reference, structure_mask = validate_structure_reference(
            structure_reference, structure_mask, reference_image.size)

    components = dict(pipe.components)
    components.pop("is_distilled", None)
    scheduler = components["scheduler"]
    components["scheduler"] = type(scheduler).from_config(scheduler.config)

    class ReferenceOrderedInpaint(Flux2KleinInpaintPipeline):
        def get_timesteps(self, num_inference_steps, strength, device):
            """잡음 제거 시간표를 정한다. 순수 잡음 시작 방식이면 시간표가 전체 시작 시점과 맞는지 함께 확인한다.

            입력: num_inference_steps — 단계 수, strength — 복구 세기, device — 계산 장치.
            반환: (timesteps, count) — 시간표와 단계 수. 시작 방식과 시간표가 맞지 않으면 ValueError.
            """
            validate_initialization_policy(initialization_policy, strength)
            timesteps, count = super().get_timesteps(num_inference_steps, strength, device)
            if initialization_policy == "pure_noise_joint_region_v1":
                # 시간표와 시작값을 함께 검사한다. 낮은 sigma 시점에 순수 잡음을 끼워 넣지 않는다.
                begin = self.scheduler.begin_index
                if (num_inference_steps != 4 or count != 4 or begin != 0
                    or float(self.scheduler.sigmas[begin]) != 1.0):
                    raise ValueError("순수 잡음과 스케줄러의 전체 시작 시점이 일치하지 않습니다.")

            return timesteps, count

        def prepare_latents(self, image, timestep, batch_size, num_latents_channels,
                            height, width, dtype, device, generator=None, latents=None):
            """잡음 제거의 시작값을 만든다. 시작 방식이 "original"이면 원래 계산 그대로, 아니면 오류 영역을 분리한 참조로 시작값만 다시 계산한다.

            입력: image·timestep·batch_size·num_latents_channels·height·width·dtype·device·generator·latents — 부모 파이프라인과 같은 값.
            반환: 부모와 같은 꼴의 값 묶음(시작값, 잡음, 복원용 원본 등). 한 장·시드 기반 잡음이 아니거나 격자가 다르면 ValueError.
            """
            if initialization_policy != "original" and (batch_size != 1 or latents is not None):
                raise ValueError("분리 시작값은 후보 한 장과 시드 기반 잡음만 지원합니다.")

            prepared = super().prepare_latents(image, timestep, batch_size, num_latents_channels,
                                               height, width, dtype, device, generator, latents)
            if initialization_policy == "original":
                return prepared

            # 동일 잡음/시점으로 시작값만 다시 계산한다. 복원용 원본 두 값은 그대로 반환한다.
            clean, keep, audit = encode_masked_canvas_reference(
                self, reference_image, reference_mask, generator)
            clean = self._pack_latents(clean.to(device=device, dtype=dtype))
            initial, noise, restore, original_encoded, ids = prepared
            if clean.shape != initial.shape:
                raise ValueError("분리 시작값과 원본의 잠재 격자가 다릅니다.")

            if initialization_policy == "pure_noise_joint_region_v1":
                begin = self.scheduler.begin_index
                if begin != 0 or float(self.scheduler.sigmas[begin]) != 1.0:
                    raise ValueError("순수 잡음 시작 시점 검증이 필요합니다.")

                initial = noise.clone()  # 회색 채움과 원본 잠재값은 시작값에 사용하지 않는다.
            else:
                initial = self.scheduler.scale_noise(clean, timestep, noise)

            import torch
            if not torch.isfinite(initial).all().item():
                raise ValueError("분리 시작값에 비유한 값이 있습니다.")

            self.repair_initialization_audit = dict(
                policy=initialization_policy, restoration_source="original_canvas",
                same_noise=True, same_timestep=True, normalized_once=True,
                sanitized_rgb_sha256=audit["sanitized_rgb_sha256"],
                excluded_tokens=int((~keep).sum().item()),
                mask_policy="any_edit_pixel_per_latent_cell", quality_verified=False)
            if initialization_policy == "pure_noise_joint_region_v1":
                self.repair_initialization_audit.update(
                    initial_sigma=1.0, source_coefficient=0.0,
                    initial_equals_noise=bool(torch.equal(initial, noise)), full_schedule=True)

            return initial, noise, restore, original_encoded, ids

        def prepare_mask_latents(self, mask, batch_size, num_images_per_prompt,
                                 height, width, dtype, device):
            """수정 영역 마스크를 잠재 격자 크기로 바꾼다. 경계에서 원본의 오류가 다시 섞이지 않게 한다.

            입력: mask·batch_size·num_images_per_prompt·height·width·dtype·device — 부모 파이프라인과 같은 값.
            반환: 잠재 격자 크기의 마스크. 시작값과 복원 마스크의 수정 영역이 다르면 ValueError.
            """
            if initialization_policy == "original":
                return super().prepare_mask_latents(mask, batch_size, num_images_per_prompt,
                                                    height, width, dtype, device)

            import torch

            # 보간된 경계 비율로 원본의 오류 토큰이 다시 섞이지 않게 한다.
            # 넓어진 격자 가장자리의 최종 픽셀은 원래 픽셀 마스크로 복원한다.
            expected = torch.as_tensor(_mask_array(reference_mask, reference_image.size),
                                       device=mask.device)[None, None]
            if (batch_size * num_images_per_prompt != 1 or tuple(mask.shape) != tuple(expected.shape)
                or (width, height) != reference_image.size or not torch.equal(mask > 0, expected)):
                raise ValueError("시작값과 복원 마스크의 수정 영역이 다릅니다.")

            pooled = torch.nn.functional.max_pool2d(expected.to(dtype=torch.float32),
                                                     kernel_size=self.vae_scale_factor * 2)
            return self._pack_latents(pooled.to(device=device, dtype=dtype))

        def prepare_image_latents(self, images, batch_size, generator, device, dtype):
            """참조 그림들을 잠재 값으로 바꾼다. 캐릭터 전체 대신 오류 부분을 뺀 주변 캔버스를 참조로 넘긴다.

            입력: images — [작업 캔버스, 참조 배치], batch_size·generator·device·dtype — 부모 파이프라인과 같은 값.
            반환: 참조 잠재 값. 한 장이 아니거나 참조 수·격자가 맞지 않으면 ValueError.
            """
            # 설치판은 [작업 캔버스, 참조 배치]를 넘긴다. 기존 image 1/2 문장의 대상을 유지한다.
            if batch_size != 1 or len(images) != 2 or images[0].shape[0] != 1:
                raise ValueError("복구는 후보 한 장과 원본 참조 배치만 지원합니다.")

            references = images[1]
            if not 1 <= references.shape[0] <= 2:
                raise ValueError("원본 캐릭터와 선택 의상만 참조할 수 있습니다.")
            if reference_image is None:
                raise ValueError("오류 영역이 분리된 참조 캔버스가 필요합니다.")

            clean, keep, audit = encode_masked_canvas_reference(self, reference_image, reference_mask, generator)
            if clean.shape != images[0].shape:
                raise ValueError("참조와 작업 캔버스 격자가 다릅니다. 자동 크기 변경은 허용하지 않습니다.")

            # 손 국소 보정은 캐릭터 전체 대신 오류 부분을 제외한 주변 캔버스만 전달한다.
            canvas_only = reference_policy == "masked_canvas_only_v1"
            ordered = [clean] if canvas_only else [references[i:i + 1] for i in range(references.shape[0])] + [clean]
            structure_audit = None
            if structure_reference is not None:
                from genai_lab.core.style_redraw_structure_reference import (
                    encode_structure_reference, filter_structure_and_canvas,
                )
                guide, guide_keep, structure_audit = encode_structure_reference(
                    self, structure_reference, structure_mask, generator, encode_repair_canvas)
                if guide.shape != clean.shape:
                    raise ValueError("윤곽 안내와 캔버스의 잠재 격자가 다릅니다.")

                ordered.append(guide)  # 기존 캐릭터·의상·캔버스의 참조 번호는 바꾸지 않는다.

            latents, ids = super().prepare_image_latents(ordered, batch_size, generator, device, dtype)
            if structure_audit is None:
                result = filter_canvas_reference_tokens(latents, ids, keep, allow_canvas_only=canvas_only)
            else:
                result = filter_structure_and_canvas(latents, ids, keep, guide_keep)
                structure_audit["image_number"] = len(ordered)

            self.repair_reference_audit = dict(audit, reference_policy=reference_policy,
                                               original_reference_count=0 if canvas_only else int(references.shape[0]),
                                               ignored_external_reference_count=int(references.shape[0]) if canvas_only else 0,
                                               delivered_reference_tokens=int(result[0].shape[1]))
            if structure_audit is not None:
                self.repair_reference_audit["structure_reference"] = structure_audit

            return result

    inpaint = ReferenceOrderedInpaint(**components, is_distilled=True)
    for name in ("vae", "transformer", "text_encoder", "tokenizer"):
        if getattr(inpaint, name) is not getattr(pipe, name):
            raise ValueError("복구 파이프라인이 기존 모델 구성요소를 공유하지 않습니다.")

    # 모듈에 달린 기존 offload hook을 사용한다. 여기서 enable_model_cpu_offload를 다시 호출하지 않는다.
    return inpaint


class RepairBudget:
    """단계 경계의 시간/메모리 검사. 멈춘 CUDA 호출의 강제 종료는 별도 프로세스 감시가 필요하다."""
    def __init__(self, reserved_gib, *, clock=time.monotonic):
        """복구 한 번의 시간·GPU 메모리 한도를 지키는 감시자를 만든다. 만든 순간부터 시간을 잰다.

        입력: reserved_gib — 지금 예약된 GPU 메모리(GiB)를 돌려주는 함수, clock — 시간을 돌려주는 함수(기본 time.monotonic).
        반환: 없음.
        """
        self.reserved_gib = reserved_gib
        self.clock = clock
        self.started = clock()

    def check(self):
        """한도를 넘었는지 확인한다.

        입력: 없음.
        반환: 없음. 예약 메모리가 6.5GiB를 넘거나 알 수 없으면 RuntimeError, 120초를 넘으면 TimeoutError.
        """
        elapsed, reserved = self.clock() - self.started, self.reserved_gib()
        if not math.isfinite(reserved) or reserved > 6.5:
            raise RuntimeError(f"복구 GPU reserved 상한 초과/미확인: {reserved}")
        if elapsed > 120:
            raise TimeoutError("복구 시도 120초 초과")

    def callback(self, pipe, step, timestep, values):
        """잡음 제거 단계마다 불려 한도를 확인한다(파이프라인의 단계 콜백 자리에 넣는다).

        입력: pipe·step·timestep — 쓰지 않음, values — 단계 값.
        반환: values 그대로.
        """
        self.check()
        return values


def encode_repair_canvas(inpaint, image, mask_image, generator):
    """원래 격자를 유지하는 비정규화 VAE 잠재값을 반환한다. 정규화는 설치 파이프라인이 한 번 수행한다."""
    import torch
    from diffusers.pipelines.flux2.pipeline_flux2_klein_inpaint import retrieve_latents
    _rgb(image)
    _mask_array(mask_image, image.size)
    multiple = inpaint.vae_scale_factor * 2
    if image.width % multiple or image.height % multiple:
        raise ValueError("복구 캔버스는 VAE 격자 배수여야 합니다. 자동 축소하지 않습니다.")

    with torch.no_grad():
        pixels = inpaint.image_processor.preprocess(image, height=image.height, width=image.width)
        if tuple(pixels.shape) != (1, 3, image.height, image.width):
            raise ValueError("VAE 전처리에서 원본 크기가 변경됐습니다.")

        pixels = pixels.to(device=inpaint._execution_device, dtype=inpaint.vae.dtype)
        encoded = retrieve_latents(inpaint.vae.encode(pixels), generator=generator, sample_mode="argmax")
        packed = inpaint._patchify_latents(encoded)
        expected = (1, inpaint.latent_channels * 4, image.height // multiple, image.width // multiple)
        if tuple(packed.shape) != expected or not torch.isfinite(packed).all().item():
            raise ValueError("복구 잠재값의 격자 또는 유한값 검증 실패")

        return packed


def draw_shared_inpaint(pipe, *, image, mask_image, image_reference, prompt, seed, strength,
                        width, height, num_inference_steps, guidance_scale, padding_mask_crop,
                        structure_reference=None, structure_mask=None, structure_purpose="bent_index",
                        initialization_policy="original", reference_policy="character_and_canvas"):
    """승인된 GPU 시험에서만 호출. 검증된 현재 그림체 로드 확인은 호출자의 책임이며 추가 모델은 로드하지 않는다."""
    import torch
    from genai_lab.core.flux_prompt_delivery import build_flux_condition
    validate_initialization_policy(initialization_policy, strength)
    if num_inference_steps != 4 or guidance_scale != 1.0 or padding_mask_crop is not None:
        raise ValueError("복구 시험의 단계·guidance·크롭 조건이 다릅니다.")
    if image.size != (width, height) or width % 16 or height % 16:
        raise ValueError("캔버스는 16 배수의 원래 크기를 유지해야 합니다.")

    budget = RepairBudget(lambda: torch.cuda.max_memory_reserved() / 2**30)
    budget.check()
    if structure_purpose not in ("bent_index", "paired_hands"):
        raise ValueError("지원하지 않는 구조 안내 목적입니다.")
    if structure_purpose == "paired_hands" and (structure_reference is None or structure_mask is None):
        raise ValueError("양손 안내 이미지와 마스크가 필요합니다.")

    structure_options = {}
    if structure_reference is not None or structure_mask is not None:
        from genai_lab.core.style_redraw_structure_reference import append_structure_instruction
        if not isinstance(image_reference, list):
            raise ValueError("윤곽 시험은 원본 참조를 명시적 목록으로 전달해야 합니다.")

        if structure_purpose == "paired_hands":
            from genai_lab.core.style_redraw_structure_reference import validate_paired_hand_instruction
            prompt = validate_paired_hand_instruction(prompt, len(image_reference))
        else:
            prompt = append_structure_instruction(prompt, len(image_reference))

        structure_options = dict(structure_reference=structure_reference, structure_mask=structure_mask)

    repair_pipe = create_shared_inpaint(pipe, reference_image=image, reference_mask=mask_image,
                                        initialization_policy=initialization_policy, reference_policy=reference_policy, **structure_options)
    try:
        condition, _ = build_flux_condition(repair_pipe, prompt)
        budget.check()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        canvas = encode_repair_canvas(repair_pipe, image, mask_image, generator)
        budget.check()

        # 설치 파이프라인의 참조 슬롯은 유지하되 얼굴 파일을 전처리조차 하지 않는다.
        runtime_references = [image] if reference_policy == "masked_canvas_only_v1" else image_reference
        images = repair_pipe(image=canvas, mask_image=mask_image, image_reference=runtime_references,
                             width=width, height=height, num_inference_steps=4, guidance_scale=1.0,
                             strength=strength, padding_mask_crop=None, **condition,
                             generator=generator,
                             callback_on_step_end=budget.callback).images
        budget.check()
        if len(images) != 1:
            raise ValueError("복구 생성 이미지 수 불일치")

        audit = getattr(repair_pipe, "repair_reference_audit", None)
        if not audit:
            raise ValueError("오류 영역을 제외한 참조 전달 근거가 없습니다.")

        images[0].info["repair_reference_audit"] = audit
        if initialization_policy != "original":
            initialization = getattr(repair_pipe, "repair_initialization_audit", None)
            if not initialization or initialization.get("policy") != initialization_policy:
                raise ValueError("생성 시작값과 원본 복원값의 분리 근거가 없습니다.")

            images[0].info["repair_initialization_audit"] = initialization

        return images[0]
    finally:
        # wrapper는 원본 파이프라인의 _all_hooks 목록을 소유하지 않는다.
        pipe.maybe_free_model_hooks()
