"""의상 계약 전달과 색 통계 분리의 CPU 회귀. 모델 생성 없이 검사한다."""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image
from genai_lab.core.style_redraw_quality import build_contract, garment_instruction_words
from genai_lab.core.style_redraw_flux import colour_match
from genai_lab.core.style_redraw_prompt import compact_flux_prompt


def outfit_fixture():
    tags = ["shirt", "white_shirt", "long_sleeves", "collared_shirt", "hat", "watch", "vest", "black_vest",
            "jacket_on_shoulders", "neck_ribbon", "pants", "shoes"]
    return {t: .9 for t in tags}, {t: {"kind": "outfit", "outfit": 1.0} for t in tags}


def test_contract_preserves_all_visible_details_and_excludes_unseen_legs():
    scores, kinds = outfit_fixture()
    for frame in ("Upper-body shot", "Full-body shot"):
        contract = build_contract({"blue_eyes": .9}, scores, kinds, with_garment=True, framing=frame)
        words = garment_instruction_words(contract)
        prompt = compact_flux_prompt([], with_garment=True, garment_words=words, shot=frame)["sections"]["garment"]
        assert len(words) > 6
        for tag in contract["garment"]:
            assert tag.replace("_", " ") in prompt

        if frame.startswith("Upper-body"):
            assert "pants" not in words and "shoes" not in words

        assert "hat" in words and "long sleeves" in words


def test_actual_prepare_writes_same_garment_contract_as_prompt():
    from genai_lab.app.workers import style_redraw_worker as worker
    scores, kinds = outfit_fixture()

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
             patch.object(worker, "prompt_delivery", return_value=dict(state="ready", token_count=400, limit=512, truncated=False)):
            worker.prepare_flux(directory, dict(model_cache=temp, confirmed_gender="male"), image,
                                np.asarray(image), {"blue_eyes": .9}, {"blocked": []}, {}, [0, 0, 20, 20], time.time())

        prepared = json.loads((directory / "prepare.json").read_text(encoding="utf-8"))
        assert prepared["state"] == "ready"
        contract = prepared["quality_contract"]
        assert "hat" in contract["garment"]
        assert "pants" in contract["excluded_out_of_frame"]
        for tag in contract["garment"]:
            assert tag.replace("_", " ") in prepared["prompt_sections"]["garment"]


def colour_fixture():
    source = np.full((40, 40, 3), (175, 30, 45), np.uint8)
    source[:10] = (205, 165, 145)
    result = np.full_like(source, (205, 165, 145))
    mask = np.ones((40, 40), bool)
    sample = np.zeros_like(mask)
    sample[:10] = True
    return source, result, {"skin": mask}, sample


def test_colour_statistics_excludes_tail_without_changing_default_or_brightness_rule():
    source, result, masks, sample = colour_fixture()
    before, old = colour_match(result, source, masks, masks, parts=("skin",), feather=0, scene_lighting=True)
    after, new = colour_match(result, source, masks, masks, parts=("skin",), feather=0, scene_lighting=True,
                              original_statistics_masks={"skin": sample})
    assert old["skin"][0] < -5 and old["skin"][1] > 5
    assert new["skin"] == [0.0, 0.0, 0.0]
    assert np.max(abs(after.astype(int) - result.astype(int))) <= 1
    assert not np.array_equal(before, after)
    default, shifts = colour_match(result, source, masks, masks, parts=("skin",), feather=0, scene_lighting=True,
                                  original_statistics_masks=None, result_statistics_masks=None)
    assert np.array_equal(default, before) and shifts == old


def test_insufficient_statistics_does_not_fall_back_to_contaminated_mask():
    source, result, masks, sample = colour_fixture()
    sample[:] = False
    output, shifts = colour_match(result, source, masks, masks, parts=("skin",), feather=0,
                                  original_statistics_masks={"skin": sample})
    assert shifts["skin"] is None
    assert np.max(abs(output.astype(int) - result.astype(int))) <= 1


def test_face_sample_excludes_tail_hair_and_mouth():
    from genai_lab.app.workers.style_redraw_worker import face_colour_sample
    skin = np.ones((40, 40), bool)
    face = np.zeros_like(skin)
    face[:20] = True
    hair = np.zeros_like(skin)
    hair[:2] = True
    sample = face_colour_sample({"face": face, "hair": hair}, {"skin": skin})
    assert sample.sum() == 18 * 40
    assert not sample[20:].any() and not sample[:2].any()
    assert not face_colour_sample({}, {"skin": skin}).any()


def test_app_colour_route_and_old_prepare_fallback():
    from genai_lab.app.workers import style_redraw_worker as worker
    source, result, masks, sample = colour_fixture()
    masks["hair"] = np.zeros_like(sample)
    with TemporaryDirectory() as temp:
        with patch.object(worker, "person_and_parts", return_value=({"face": sample}, masks)):
            statistics = worker.load_original_colour_statistics(Path(temp), source, {}, {})

    output, shifts = worker.match_candidate_colours(result, source, masks, masks, statistics,
                                                     with_garment=True, scene=True)
    assert shifts["skin"] == [0., 0., 0.]
    assert np.max(abs(output.astype(int) - result.astype(int))) <= 1
    assert "upper" not in shifts and "lower" not in shifts


def test_saved_statistics_rejects_changed_source_and_tampering():
    import pytest
    from genai_lab.app.workers import style_redraw_worker as worker
    source, _, masks, sample = colour_fixture()
    with TemporaryDirectory() as temp:
        d = Path(temp)
        Image.fromarray(source).save(d / "character.png")
        path = d / "original-colour-statistics.npz"
        np.savez_compressed(path, skin=sample)
        record = dict(method="source_face_v1", source_sha256=worker.sha(d / "character.png"), sha256=worker.sha(path))
        with patch.object(worker, "person_and_parts", side_effect=AssertionError("저장된 표본을 다시 써야 함")):
            result = worker.load_original_colour_statistics(d, source, {}, {"colour_statistics": record})

        assert np.array_equal(result["skin"], sample)
        np.savez_compressed(path, skin=~sample)
        with pytest.raises(ValueError, match="SHA"):
            worker.load_original_colour_statistics(d, source, {}, {"colour_statistics": record})

        record["source_sha256"] = "wrong"
        with pytest.raises(ValueError, match="입력"):
            worker.load_original_colour_statistics(d, source, {}, {"colour_statistics": record})
