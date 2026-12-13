"""3.1 뒤 시험 도구(11/26): 네거티브 전달 기록·귀 종류 낱말 — GPU 없이 흐름만."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import negative_identity_trial as n  # noqa: E402


def test_ear_kind_words_replace_only_the_generic_phrase():
    sections = dict(
        identity="Adult. Image 1: short blue hair.",
        body="Keep original animal ears, tail (shape/count/colour/position). No wings."
    )
    prepared = dict(prompt=" ".join(sections.values()), prompt_sections=sections, prompt_delivery={})
    changed = n.with_ear_kinds(prepared)
    assert "Keep original raccoon ears, raccoon tail (shape/count/colour/position)." in changed["prompt"]
    assert "animal ears" not in changed["prompt"] and changed["prompt"].startswith("Adult. Image 1:")


def test_negative_names_no_gender_to_aim_for():
    words = n.NEGATIVE.lower()
    assert "changed gender presentation" in words and "added muscles that are not in image 1" in words
    for word in ("woman", "girl", "man,", "boy", "female", "male"):
        assert word not in words


class FakeTransformer(torch.nn.Module):
    def forward(self, hidden_states=None, encoder_hidden_states=None):
        return hidden_states


class FakePipe:
    """CFG면 단계마다 조건·네거티브 두 번 생성 모델을 부른다(diffusers Klein과 같은 순서)."""
    def __init__(self):
        self.transformer = FakeTransformer()
        self.config = {"is_distilled": False}
        self.tokenizer = None
        self._execution_device = "cpu"
        self.do_classifier_free_guidance = False

    def encode_prompt(self, prompt, device, num_images_per_prompt, max_sequence_length):
        return torch.full((1, max_sequence_length, 4), float(len(prompt))), None

    def __call__(
        self,
        image,
        width,
        height,
        num_inference_steps,
        guidance_scale,
        generator,
        negative_prompt_embeds=None,
        **condition
    ):
        self.do_classifier_free_guidance = guidance_scale > 1 and not self.config["is_distilled"]
        negative = negative_prompt_embeds if negative_prompt_embeds is not None else torch.zeros((1, 3, 4))
        for _ in range(num_inference_steps):
            self.transformer(hidden_states=torch.zeros(1), encoder_hidden_states=torch.ones((1, 5, 4)))
            if self.do_classifier_free_guidance:
                self.transformer(hidden_states=torch.zeros(1), encoder_hidden_states=negative)

        from PIL import Image
        return type("R", (), {"images": [Image.new("RGB", (4, 4))]})()


def run_worker(tmp_path, monkeypatch, negative, distilled=False):
    from genai_lab.core import flux_prompt_delivery
    from genai_lab.app.workers import style_redraw_worker as w
    (tmp_path / "request.json").write_text(json.dumps(dict(flux_model="x")), encoding="utf-8")
    (tmp_path / "prepare.json").write_text(json.dumps(dict(prompt="p")), encoding="utf-8")
    pipe = FakePipe()
    pipe.config["is_distilled"] = distilled
    seen = {}
    monkeypatch.setattr(
        w,
        "load_flux_pipeline",
        lambda req, prepared: seen.update(req=req) or (pipe, "quantize_at_load", Path("lora.safetensors"), 1.0)
    )
    monkeypatch.setattr(w, "load_references", lambda d, req, prepared: (None, []))
    monkeypatch.setattr(
        flux_prompt_delivery,
        "build_flux_condition",
        lambda p, prompt, length: (dict(prompt=prompt), dict(token_count=470, mode="prompt_embeds"))
    )
    monkeypatch.setattr(
        flux_prompt_delivery, "plan_flux_prompt", lambda tok, text, length: dict(token_count=40, encoding_length=256)
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    assert n.worker_base(str(tmp_path), negative) == 0
    return json.loads((tmp_path / "negative-delivery.json").read_text(encoding="utf-8")), seen


def test_worker_records_that_the_negative_reached_the_generation_model(tmp_path, monkeypatch):
    record, seen = run_worker(tmp_path, monkeypatch, n.NEGATIVE)
    assert seen["req"]["flux_model"] == str(n.BASE_MODEL) and seen["req"]["flux_model_format"] == "quantize_at_load"
    assert record["cfg_active"] and not record["is_distilled"] and record["negative_embedding_shape"] == [1, 256, 4]
    assert record["negative_calls"] == n.BASE_STEPS * len(n.NEG_SEEDS) and record["negative_delivered"]
    assert record["transformer_calls"] == 2 * n.BASE_STEPS * len(n.NEG_SEEDS)
    assert all((tmp_path / f"result-raw-seed{s}.png").is_file() for s in n.NEG_SEEDS)


def test_empty_negative_and_distilled_model_are_not_counted_as_delivered(tmp_path, monkeypatch):
    record, _ = run_worker(tmp_path / "a", monkeypatch, "") if (tmp_path / "a").mkdir() is None else None
    assert record["cfg_active"] and not record["negative_delivered"] and record["negative_calls"] == 0
    record, _ = run_worker(tmp_path / "b", monkeypatch, n.NEGATIVE, distilled=True) if (tmp_path / "b").mkdir() is None else None
    assert not record["cfg_active"] and not record["negative_delivered"] and record["transformer_calls"] == n.BASE_STEPS * len(n.NEG_SEEDS)


def test_cases_are_unspecified_gender_runs_with_a_muscle_control():
    assert [c[0] for c in n.NEG_CASES] == ["P1", "K1", "A8", "P4"] and "대조" in n.NEG_CASES[-1][2]
    with pytest.raises(SystemExit):
        n.run_ears(Path("unused"), Path("no-such-run"))
