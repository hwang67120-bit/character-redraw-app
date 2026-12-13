"""3.1 후보 시험 도구(11/26): 성별 보존 구절·추정 성별 낱말·긴 문장(한도 1024는 시험 프로세스에서만) — GPU 없이 흐름만."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import gender_length_trial as g  # noqa: E402


def prepared(gender="female"):
    sections = dict(identity="Adult. Image 1: short black hair. Keep face/colours, neck/shoulder width, torso/limb thickness.",
                    integrity="Move original arms and legs into one coherent requested pose.")
    return dict(prompt=" ".join(sections.values()), prompt_sections=sections, guessed_gender=gender, prompt_delivery={})


def test_presentation_adds_no_gender_word():
    changed = g.with_presentation(prepared())
    assert "Keep image 1's gender presentation, face/colours" in changed["prompt"]
    assert "woman" not in changed["prompt"] and "man," not in changed["prompt"] and changed["prompt"].startswith("Adult. Image 1:")


def test_guessed_word_is_the_pre_d257_wording():
    assert g.with_guessed_word(prepared("female"))["prompt"].startswith("Adult woman. Image 1:")
    assert g.with_guessed_word(prepared("male"))["prompt"].startswith("Adult man, no makeup. Image 1:")
    with pytest.raises(SystemExit):
        g.with_guessed_word(prepared(None))


def test_long_sentence_is_appended_to_integrity():
    changed = g.with_long_sentence(prepared())
    assert changed["prompt_sections"]["integrity"].endswith(g.LONG_SENTENCE) and changed["prompt"].endswith(g.LONG_SENTENCE)


def test_worker_raises_the_limit_only_in_its_own_process(tmp_path, monkeypatch):
    from genai_lab.core import flux_prompt_delivery
    from genai_lab.app.workers import style_redraw_worker as w
    seen = {}
    monkeypatch.setattr(flux_prompt_delivery, "MAX_PROMPT_TOKENS", 512)
    monkeypatch.setattr(
        w, "generate", lambda directory: seen.update(dir=directory, limit=flux_prompt_delivery.MAX_PROMPT_TOKENS)
    )
    assert g.worker(str(tmp_path), 1024) == 0 and seen == dict(dir=tmp_path, limit=1024)

    def boom(directory):
        raise RuntimeError("x")

    monkeypatch.setattr(w, "generate", boom)
    assert g.worker(str(tmp_path), 1024) == 1
    assert json.loads((tmp_path / "generate-error.json").read_text(encoding="utf-8"))["error_type"] == "RuntimeError"


def test_variant_copies_inputs_changes_prompt_and_runs_worker_process(tmp_path, monkeypatch):
    source = tmp_path / "base"
    source.mkdir()
    (source / "prepare.json").write_text(json.dumps(prepared()), encoding="utf-8")
    (source / "request.json").write_text(json.dumps(dict(flux_model=str(tmp_path))), encoding="utf-8")
    (source / "character.png").write_text("x", encoding="utf-8")
    (source / "result-seed42.png").write_text("old", encoding="utf-8")
    from genai_lab.app import studio_generation
    monkeypatch.setattr(g, "tokens", lambda src, prompt, limit: 530)
    monkeypatch.setattr(
        studio_generation.StudioRuntime,
        "from_environment",
        classmethod(lambda cls: type("R", (), {"analysis_python": "py"})())
    )
    calls = []
    monkeypatch.setattr(
        g.subprocess, "run", lambda command, **kw: calls.append(command) or type("P", (), {"returncode": 0})()
    )
    result = g.generate_variant(source, tmp_path / "out", g.with_long_sentence, 1024)
    assert result == dict(exit_code=0, token_count=530)
    assert calls[0][-4:] == ["--dir", str(tmp_path / "out"), "--limit", "1024"] and calls[0][4] == "worker"
    assert not (tmp_path / "out" / "result-seed42.png").exists() and (tmp_path / "out" / "character.png").is_file()
    assert json.loads((tmp_path / "out" / "prepare.json").read_text(encoding="utf-8"))["prompt"].endswith(
        g.LONG_SENTENCE
    )
    monkeypatch.setattr(g, "tokens", lambda src, prompt, limit: 1030)
    with pytest.raises(SystemExit):                                  # 앱 한도(3.1부터 1024)를 넘으면 그리기 전에 멈춤
        g.generate_variant(source, tmp_path / "out2", g.with_long_sentence)


def test_limit_mode_keeps_the_sentence_and_compares_hashes(tmp_path):
    changed = g.unchanged(prepared())
    assert changed["prompt"] == prepared()["prompt"] and "prompt_delivery" not in changed
    (tmp_path / "result-seed42.png").write_bytes(b"png")
    hashes = g.result_hashes(tmp_path)
    assert hashes["42"] is not None and hashes["43"] is None and len(g.LIMIT_CASES) == 4
