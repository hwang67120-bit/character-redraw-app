"""CPU 파일/어댑터 계약 확인. 가짜 어댑터는 CUDA 불러오기를 증명하지 않는다."""
import hashlib
import json
from pathlib import Path
import pytest
import genai_lab.core.style_redraw_repair_model as m


def test_contract_matches_current_app_configuration():
    spec = json.loads((Path(__file__).resolve().parents[1] / "configs/flux_model_files.json").read_text(encoding="utf-8"))[
        "style_lora"
    ]
    assert (m.CURRENT_STYLE_SHA256, m.CURRENT_STYLE_BYTES, m.CURRENT_STYLE_WEIGHT) == (
        spec["sha256"], spec["size"], spec["weight"]
    )
    from genai_lab.core.style_redraw_flux import STYLE_LORA_WEIGHT
    assert m.CURRENT_STYLE_WEIGHT == STYLE_LORA_WEIGHT


@pytest.fixture
def model_file(tmp_path, monkeypatch):
    data = b"small CPU contract fixture"
    p = tmp_path / "style.safetensors"
    p.write_bytes(data)
    monkeypatch.setattr(m, "CURRENT_STYLE_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(m, "CURRENT_STYLE_BYTES", len(data))
    return p


def verify(path, **changes):
    args = dict(candidate_style_sha256=m.CURRENT_STYLE_SHA256, style_weight=1.0)
    args.update(changes)
    return m.verify_repair_style_file(path, **args)


def test_file_verified_without_loading(model_file):
    r = verify(model_file)
    assert r["file_verified"] and not r["runtime_loaded"]
    assert r["sha256"] == hashlib.sha256(model_file.read_bytes()).hexdigest()


@pytest.mark.parametrize("weight", [0, .5, 1.5, True, float("nan"), float("inf"), "1.0"])
def test_bad_weight_blocked(model_file, weight):
    with pytest.raises(ValueError):
        verify(model_file, style_weight=weight)


def test_old_candidate_not_relabelled_as_current(model_file):
    with pytest.raises(ValueError):
        verify(model_file, candidate_style_sha256="2403f169d5629b580070012a5c9b8bafba8bc8aaaef8c912dff749eed336a523")


@pytest.mark.parametrize("kind", ["missing", "same_size_tamper", "size_tamper", "no_path"])
def test_bad_file_blocked(model_file, kind):
    if kind == "missing":
        model_file.unlink()
    if kind == "same_size_tamper":
        model_file.write_bytes(b"x" * model_file.stat().st_size)
    if kind == "size_tamper":
        model_file.write_bytes(b"x")

    with pytest.raises((ValueError, FileNotFoundError)):
        verify(None if kind == "no_path" else model_file)


class FakePipe:
    def __init__(self, active=None):
        self.active = active or []
        self.calls = []

    def get_active_adapters(self):
        return self.active

    def load_lora_weights(self, path, **kw):
        self.calls.append((path, kw))

    def set_adapters(self, names, adapter_weights):
        self.active = names
        self.weights = adapter_weights


def load(pipe, path):
    return m.load_verified_repair_style(pipe, path, candidate_style_sha256=m.CURRENT_STYLE_SHA256, style_weight=1.0)


def test_verified_path_and_weight_delivered_to_loader(model_file):
    p = FakePipe()
    r = load(p, model_file)
    assert p.calls == [(str(model_file.parent), dict(weight_name=model_file.name, adapter_name="anatomy_style"))]
    assert p.weights == [1.] and r["runtime_loaded"]


def test_existing_adapter_blocks_before_load(model_file):
    p = FakePipe(["old_style"])
    with pytest.raises(ValueError):
        load(p, model_file)

    assert not p.calls


def test_changed_file_during_load_is_not_success(model_file):
    class MutatingPipe(FakePipe):
        def load_lora_weights(self, *a, **kw):
            model_file.write_bytes(b"changed")

    with pytest.raises(ValueError):
        load(MutatingPipe(), model_file)


def test_wrong_active_adapter_is_not_success(model_file):
    class WrongPipe(FakePipe):
        def set_adapters(self, *a, **kw):
            self.active = ["wrong"]

    with pytest.raises(ValueError):
        load(WrongPipe(), model_file)


def test_wrong_file_never_calls_loader(model_file):
    model_file.write_bytes(b"wrong")
    p = FakePipe()
    with pytest.raises(ValueError):
        load(p, model_file)

    assert not p.calls
