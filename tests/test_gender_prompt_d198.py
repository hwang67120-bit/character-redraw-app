"""D-198(11/25 다시 적용): 생성 문장의 성별은 사람이 확정한 값만. 미지정이면 'Adult.' — 자동 추정은 기록만 한다."""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

MALE_TAGS = {"1boy": 0.98, "male_focus": 0.9, "short_hair": 0.8, "hoodie": 0.9, "shorts": 0.8}


def prepare(confirmed_gender):
    from genai_lab.app.workers import style_redraw_worker as worker

    class Tagger:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def analyze(self, image):
            return SimpleNamespace(raw_general_scores=MALE_TAGS)

    with TemporaryDirectory() as temp:
        directory = Path(temp)
        image = Image.new("RGB", (32, 32), "white")
        image.save(directory / "character.png")
        masks = {k: np.zeros((32, 32), bool) for k in ("skin", "hair", "upper", "lower")}
        with patch("genai_lab.core.clothing_analysis.WdTagSession", Tagger), \
             patch.object(worker, "person_and_parts", return_value=({}, masks)), \
             patch("genai_lab.core.character_features.extract_features", return_value={}), \
             patch.object(worker, "count_hands", return_value=[2]), \
             patch.object(worker, "prompt_delivery", return_value=dict(state="ready", token_count=300, limit=512, truncated=False)):
            worker.prepare_flux(directory, dict(model_cache=temp, confirmed_gender=confirmed_gender), image, np.asarray(image),
                                MALE_TAGS, {"blocked": []}, {"right_knee": [1, 1]}, [0, 0, 20, 20], time.time())

        return json.loads((directory / "prepare.json").read_text(encoding="utf-8"))


def test_unconfirmed_gender_is_only_recorded_not_written_into_the_prompt():
    prepared = prepare(None)
    assert prepared["guessed_gender"] == "male" and prepared["gender"] is None
    assert prepared["prompt_sections"]["identity"].startswith("Adult. Image 1:")
    for words in ("Adult man", "Adult woman", "no makeup"):
        assert words not in prepared["prompt"] and words not in prepared["legacy_prompt"]


@pytest.mark.parametrize("gender,phrase", [("male", "Adult man, no makeup."), ("female", "Adult woman.")])
def test_a_confirmed_gender_still_uses_its_phrase(gender, phrase):
    prepared = prepare(gender)
    assert prepared["gender"] == gender and prepared["prompt_sections"]["identity"].startswith(phrase)
