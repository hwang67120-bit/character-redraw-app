"""설치 확인(genai_lab/app/install_check.py, 설계 6절) CPU 시험: 판정·기록·보고서·화면 글. 실제 생성(GPU)은 가짜로 바꾼다."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from genai_lab.app import install_check as ic

ROOT = Path(__file__).resolve().parents[1]


def make_config(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    Image.new("RGB", (64, 80), "white").save(config / "character.png")
    case = dict(
        character="character.png",
        character_sha256=ic.sha256(config / "character.png"),
        scene="Standing in a park.",
        garment=None
    )
    (config / "case.json").write_text(json.dumps(case), encoding="utf-8")
    return config


def picture(seed, shift=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (1360, 1024, 3), dtype=np.uint8)
    if shift:
        base = np.clip(base.astype(np.int16) + shift, 0, 255).astype(np.uint8)

    return Image.fromarray(base)


def fake_draw(variants=None, state="review_pending"):
    """seed마다 그림을 쓰는 가짜 생성. variants: {seed: 'same' | 'slight' | 'far' | 'missing'}."""
    variants = variants or {}

    def draw(case, run_dir, runtime, cancelled):
        run_dir.mkdir(parents=True)
        rows = []
        for seed in (42, 43, 44):
            kind = variants.get(seed, "same")
            if kind == "missing":
                continue

            image = picture(seed)
            if kind == "slight":
                array = np.asarray(image).copy()
                array[0, 0, 0] ^= 1                       # 1화소만 다름 → SHA는 다르고 미리보기 차이는 아주 작음
                image = Image.fromarray(array)
            elif kind == "far":
                image = picture(seed + 100)

            image.save(run_dir / f"result-seed{seed}.png")
            image.save(run_dir / f"result-raw-seed{seed}.png")
            rows.append(dict(seed=seed, file=f"result-seed{seed}.png", raw_file=f"result-raw-seed{seed}.png"))

        (run_dir / "generation.json").write_text(json.dumps(dict(candidates=rows)), encoding="utf-8")
        return dict(state=state, message=None if state == "review_pending" else "생성 실패", peak_reserved_gib=6.1)

    return draw


def test_record_then_check_on_the_same_pc_is_identical(tmp_path):
    config = make_config(tmp_path)
    reference = ic.record(tmp_path / "work", config=config, draw=fake_draw())
    assert set(reference["candidates"]) == {"42", "43", "44"}
    assert all((config / f"ref-seed{s}.png").is_file() for s in (42, 43, 44))
    assert Image.open(config / "ref-seed42.png").size == ic.THUMB
    report = ic.run_check(tmp_path / "check", config=config, draw=fake_draw())
    assert report["state"] == "done" and report["overall"] == "identical"
    assert [row["verdict"] for row in report["candidates"]] == ["identical"] * 3
    assert (tmp_path / "check" / "report.json").is_file() and (tmp_path / "check" / "sheet.jpg").is_file()


def test_tiny_differences_are_within_tolerance_and_large_ones_are_not(tmp_path):
    config = make_config(tmp_path)
    ic.record(tmp_path / "work", config=config, draw=fake_draw())
    report = ic.run_check(tmp_path / "check", config=config, draw=fake_draw({42: "slight", 43: "far", 44: "missing"}))
    verdicts = {row["seed"]: row["verdict"] for row in report["candidates"]}
    assert verdicts == {42: "similar", 43: "different", 44: "different"}
    assert report["overall"] == "different"                       # 가장 나쁜 후보가 전체 판정
    slight = next(row for row in report["candidates"] if row["seed"] == 42)
    assert slight["difference"]["mean_abs"] <= ic.SIMILAR_MEAN_ABS
    saved = json.loads((tmp_path / "check" / "report.json").read_text(encoding="utf-8"))
    assert saved["overall"] == "different" and "now_thumb" not in json.dumps(saved)


def test_without_or_with_a_stale_reference_nothing_is_drawn(tmp_path):
    config = make_config(tmp_path)

    def never(*args):
        pytest.fail("기준이 없으면 그리지 않는다")

    assert ic.run_check(tmp_path / "a", config=config, draw=never)["state"] == "no_reference"
    ic.record(tmp_path / "work", config=config, draw=fake_draw())
    case = json.loads((config / "case.json").read_text(encoding="utf-8"))
    (config / "case.json").write_text(json.dumps(dict(case, scene="Sitting on a bench.")), encoding="utf-8")
    report = ic.run_check(tmp_path / "b", config=config, draw=never)
    assert report["state"] == "no_reference" and "다시 기록" in report["message"]


def test_a_failed_generation_is_reported_not_judged(tmp_path):
    config = make_config(tmp_path)
    ic.record(tmp_path / "work", config=config, draw=fake_draw())
    report = ic.run_check(tmp_path / "check", config=config, draw=fake_draw(state="failed"))
    assert report["state"] == "generation_failed" and "overall" not in report


def test_a_changed_case_picture_is_refused(tmp_path):
    config = make_config(tmp_path)
    Image.new("RGB", (64, 80), "black").save(config / "character.png")
    with pytest.raises(ic.InstallCheckError):
        ic.load_case(config)


def test_record_refuses_a_used_work_folder(tmp_path):
    config = make_config(tmp_path)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "old.txt").write_text("x")
    with pytest.raises(ic.InstallCheckError):
        ic.record(tmp_path / "work", config=config, draw=fake_draw())


def test_shipped_case_is_intact_and_its_scene_is_allowed():
    from genai_lab.core.free_generation import check_request
    case = ic.load_case()
    assert case["character_path"].is_file() and case["garment"] is None
    assert check_request(case["scene"])["ok"]
    with Image.open(case["character_path"]) as image:
        assert image.size == (1104, 1472)


def test_summary_text_for_each_state():
    from genai_lab.ui.install_check_ui import summary_text
    assert "기준 결과가 없어" in summary_text(dict(state="no_reference", message="기록 전"))
    assert "그리지 못해" in summary_text(dict(state="generation_failed", message="모델 없음"))
    done = dict(state="done", overall="similar", seconds=301.2, system=dict(gpu="RTX 4060, 551.0, 8188 MiB"),
                reference_recorded_on=dict(gpu="RTX 4090"),
                candidates=[dict(seed=42, verdict="identical", difference=None),
                            dict(seed=43, verdict="similar", difference=dict(mean_abs=0.8, changed_fraction=0.0012))])
    text = summary_text(done)
    assert text.startswith("결과: 허용 범위") and "seed 43: 허용 범위 (평균 차이 0.8, 바뀐 화소 0.12%)" in text
    assert "RTX 4060" in text and "RTX 4090" in text


def test_window_shows_a_finished_report(tmp_path):
    from PySide6.QtWidgets import QApplication
    from genai_lab.ui.install_check_ui import InstallCheckWindow
    app = QApplication.instance() or QApplication([])
    window = InstallCheckWindow(out_root=tmp_path)
    assert window.start_button.isEnabled() and not window.cancel_button.isEnabled()
    window.out, window.run_id = tmp_path / "run1", "abc"
    window.out.mkdir()
    (window.out / "report.json").write_text(json.dumps(dict(state="done", overall="identical", seconds=10, system={},
                                                             candidates=[dict(seed=42, verdict="identical")])), encoding="utf-8")
    window.on_finished("abc", 0)
    assert window.result.text().startswith("결과: 같음") and window.open_button.isEnabled()
    window.close()


def test_app_start_routes_the_install_check_flag():
    source = (ROOT / "gui_main.py").read_text(encoding="utf-8")
    assert 'open_window = open_install_check if "--install-check" in sys.argv else open_studio' in source
    assert "windows.append(open_window(value))" in source and "windows.append(open_window(home))" in source
    script = (ROOT / "packaging" / "installer" / "GenAILab.iss").read_text(encoding="utf-8")
    assert 'Name: "{autoprograms}\\GenAI Lab 설치 확인"' in script and 'Parameters: "--install-check"' in script
