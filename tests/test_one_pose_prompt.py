"""한 자세 문장(3.0, 2026-11-26): 의상 마네킹 자세·다리·발을 따르지 않게 고쳐 쓴 구절, 겹치는 옷 낱말 정리, 길이 넘침 때 예전 구절로."""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from genai_lab.core.style_redraw_flux import COWBOY_FRAMING, FULL_BODY_FRAMING, UPPER_FRAMING
from genai_lab.core.style_redraw_prompt import (
    GARMENT_POSE_FREE, GARMENT_POSE_LEGACY, compact_flux_prompt, scene_arm_instruction
)


def test_garment_words_are_passed_as_is():
    """옷 낱말 정리는 넣지 않는다(11/26 D: 'shirt'·'shoes'·'socks'만 빼도 여분 다리) — 검사 계약의 낱말을 그대로 전달."""
    words = ["collared shirt", "kneehighs", "loafers", "shirt", "shoes", "short sleeves", "shorts", "socks", "vest"]
    garment = compact_flux_prompt([], with_garment=True, garment_words=words)["sections"]["garment"]
    assert garment == "Image 2 clothes only: " + ", ".join(words) + GARMENT_POSE_FREE


def test_full_body_moves_arms_and_legs_crops_only_arms():
    assert scene_arm_instruction(FULL_BODY_FRAMING).startswith(
        "Move original arms and legs into one coherent requested pose;"
    )
    for shot in (UPPER_FRAMING, COWBOY_FRAMING):
        assert scene_arm_instruction(shot).startswith("Move original arms into one coherent requested pose;")

    assert scene_arm_instruction(FULL_BODY_FRAMING, one_pose=False).startswith("Move original arms into")


def test_garment_section_ignores_mannequin_pose_and_legacy_is_kept_for_fallback():
    plan = compact_flux_prompt(
        [], with_garment=True, scene="Leaning on a wall.", garment_words=["shirt", "collared shirt"]
    )
    assert plan["one_pose"] is True
    assert plan["sections"]["garment"] == "Image 2 clothes only: shirt, collared shirt" + GARMENT_POSE_FREE
    assert "Move original arms and legs" in plan["sections"]["integrity"]
    short = compact_flux_prompt(
        [], with_garment=True, scene="Leaning on a wall.", garment_words=["shirt", "collared shirt"], one_pose=False
    )
    assert short["one_pose"] is False and short["sections"]["garment"].endswith(GARMENT_POSE_LEGACY)
    assert "Move original arms into" in short["sections"]["integrity"]

    # 장면이 없으면 자세 문장은 원본 자세 유지 그대로
    assert compact_flux_prompt([], with_garment=False)["sections"]["integrity"].startswith(
        "Keep the original pose and crop"
    )


def prepare_with_delivery(delivery):
    from genai_lab.app.workers import style_redraw_worker as worker
    scores = {t: .9 for t in ("shirt", "collared_shirt", "shorts", "loafers", "shoes")}
    kinds = {t: {"kind": "outfit", "outfit": 1.0} for t in scores}

    class Tagger:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def analyze(self, image):
            return SimpleNamespace(raw_general_scores=scores)

    with TemporaryDirectory() as temp:
        directory = Path(temp)
        image = Image.new("RGB", (32, 32), "white")
        image.save(directory / "garment.png")
        image.save(directory / "character.png")
        masks = {key: np.zeros((32, 32), bool) for key in ("skin", "hair", "upper", "lower")}
        with patch("genai_lab.core.clothing_analysis.WdTagSession", Tagger), \
             patch.object(worker, "person_and_parts", return_value=({}, masks)), \
             patch("genai_lab.core.character_features.extract_features", return_value={}), \
             patch("genai_lab.core.identity_autofix.kinds_table", return_value=kinds), \
             patch.object(worker, "count_hands", return_value=[2]), \
             patch.object(worker, "support_warnings", return_value=[]), \
             patch.object(worker, "prompt_delivery", side_effect=delivery):
            worker.prepare_flux(directory, dict(model_cache=temp, scene="Leaning on a wall."), image,
                                np.asarray(image), {"blue_eyes": .9, "full_body": .9}, {"blocked": []}, {}, [0, 0, 20, 20], time.time())

        return json.loads((directory / "prepare.json").read_text(encoding="utf-8"))


def test_prepare_uses_one_pose_and_falls_back_only_when_too_long():
    ok = prepare_with_delivery(
        lambda directory, req, prompt, phase: dict(state="ready", token_count=480, limit=512, truncated=False)
    )
    assert ok["state"] == "ready" and ok["one_pose"] is True and "ignore the mannequin's build, stance" in ok["prompt"]
    assert "one_pose_fallback" not in ok

    def long_then_fits(directory, req, prompt, phase):
        too_long = "ignore the mannequin's build, stance" in prompt
        return dict(state="ready", token_count=515 if too_long else 504, limit=512, truncated=too_long)

    fallback = prepare_with_delivery(long_then_fits)
    assert fallback["state"] == "ready" and fallback["one_pose"] is False
    assert fallback["prompt"] == " ".join(fallback["prompt_sections"].values())
    assert "not mannequin build" in fallback["prompt"] and fallback["one_pose_fallback"] == dict(reason="prompt_too_long", token_count=515)
    assert fallback["prompt_delivery"]["token_count"] == 504

    still_long = prepare_with_delivery(
        lambda directory, req, prompt, phase: dict(state="ready", token_count=600, limit=512, truncated=True)
    )
    assert still_long["state"] == "refused" and still_long["code"] == "prompt_truncated"     # 짧은 판도 넘으면 예전처럼 멈춤
