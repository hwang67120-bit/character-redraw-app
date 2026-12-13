import json
import time
import urllib.request

import numpy as np
import pytest
import torch
from PIL import Image

from genai_lab.infra import dev_observer as obs


class FakeScheduler:
    def __init__(self, steps):
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1)


class FakePipe:
    """Flux2KleinPipeline처럼: prepare_latents → 단계마다 scheduler 식으로 갱신 → callback."""
    vae_scale_factor = 8
    tokenizer = None
    name_or_path = "nowhere"

    def __init__(self):
        self.vae = object()
        self.scheduler = FakeScheduler(3)

    _unpack_latents_with_ids = staticmethod(lambda *a: None)
    _unpatchify_latents = staticmethod(lambda x: x)

    def prepare_latents(self, gh, gw):
        z = torch.zeros(1, dtype=torch.long)
        ids = torch.stack(torch.meshgrid(z, torch.arange(gh), torch.arange(gw), z, indexing="ij"), -1).reshape(1, -1, 4)
        return torch.randn(1, gh * gw, 4), ids

    def __call__(self, image=None, width=64, height=64, num_inference_steps=3, prompt=None, generator=None,
                 callback_on_step_end=None, callback_on_step_end_tensor_inputs=None):
        gh, gw = height // 16, width // 16
        latents, ids = self.prepare_latents(gh, gw)
        target = torch.zeros_like(latents)
        target[:, :gw] = 5.0                       # 맨 윗줄만 크게 바뀌는 그림
        for i in range(num_inference_steps):
            s, n = float(self.scheduler.sigmas[i]), float(self.scheduler.sigmas[i + 1])
            v = (latents - (1 - s) * target) / max(s, 1e-6) - target   # 흐름: x_t = (1-s)x0 + s·eps
            latents = latents + (n - s) * v
            if callback_on_step_end:
                callback_on_step_end(self, i, i, {"latents": latents})

        return type("Out", (), {"images": [Image.new("RGB", (width, height), "white")]})()


def test_change_map_and_boxes_and_order():
    ids = np.array([[0, r, c, 0] for r in range(4) for c in range(4)])
    prev = np.zeros((16, 2))
    cur = np.zeros((16, 2))
    cur[:4] = 3.0                                    # 첫 줄
    heat = obs.change_map(prev, cur, ids, 4, 4)
    assert np.allclose(heat[0], np.sqrt(18)) and heat[1:].sum() == 0        # 채널 2개가 3씩 → 크기 √18
    boxes = obs.top_boxes(heat, 16)
    assert boxes[0][:4] == [0, 0, 64, 16] and boxes[0][4] == 1.0
    early, late = np.zeros((2, 2)), np.zeros((2, 2))
    early[0, 0], late[1, 1] = 1, 1
    assert obs.first_touch([early, late]).tolist() == [[0, 0], [0, 1]]


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv(obs.ENV, raising=False)
    pipe = FakePipe()
    assert obs.attach(pipe) is pipe and type(pipe) is FakePipe and not hasattr(pipe, "_dev_observer")
    obs.note(pipe, label="x")                       # 붙지 않았으면 아무 일도 안 함
    assert not hasattr(pipe, "_dev_observer_note")


def test_records_prompt_steps_heat_and_serves_page(tmp_path, monkeypatch):
    monkeypatch.setenv(obs.ENV, "1")
    monkeypatch.setattr(obs, "_ACTIVE", None)
    pipe = obs.attach(FakePipe(), root=tmp_path, open_browser=False)
    obs.note(pipe, label="generate · seed 7", prompt="violet eyelash hairs", seed=7)
    out = pipe(image=[Image.new("RGB", (40, 40), "red")], width=64, height=64, num_inference_steps=3,
               generator=torch.Generator().manual_seed(7))
    assert out.images[0].size == (64, 64)
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    run = state["runs"][0]
    assert run["label"] == "generate · seed 7" and run["prompt"] == "violet eyelash hairs" and run["meta"]["seed"] == 7
    assert run["status"] == "끝" and len(run["steps"]) == 3 and run["references"] == ["run000/ref0.jpg"]
    assert (tmp_path / "run000" / "heat0.png").is_file() and (tmp_path / "run000" / "order.png").is_file()

    # 맨 윗줄만 바뀌는 그림 → 첫 단계 '많이 바뀐 곳'이 맨 윗줄(y 0~16)
    assert run["steps"][0]["boxes"][0][1] == 0 and run["steps"][0]["boxes"][0][3] == 16
    url = (tmp_path / "url.txt").read_text(encoding="utf-8").strip()
    assert url.startswith("http://127.0.0.1:")
    page = urllib.request.urlopen(url, timeout=5).read().decode("utf-8")
    assert "생성 관측기" in page

    # 미리보기 풀기는 별도 스레드 — 가짜 VAE라 실패로 기록되고 생성은 영향 없음
    for _ in range(50):
        state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
        if all("preview_error" in s or s.get("preview") for s in state["runs"][0]["steps"]):
            break

        time.sleep(0.1)

    assert all("preview_error" in s for s in state["runs"][0]["steps"])
