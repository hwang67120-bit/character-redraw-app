"""사용자 화면(D-151, D-222 FLUX 한 경로): 참조 이미지 + '이미지 생성' 한 번 + 생성 과정 미리보기 + 후보 3장 고르기 + 저장."""
import json
import os
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit

from genai_lab.app import style_redraw_pipeline
from genai_lab.ui import studio_controller as ui, studio_free_generation as free_ui
from genai_lab.core.style_redraw_results import StyleRedrawResults
from test_studio_generation import wait_for


@pytest.fixture
def product_window(monkeypatch, tmp_path):
    monkeypatch.delenv("GENAI_STUDIO_DEVELOPER", raising=False)
    QApplication.instance() or QApplication([])
    from gui_main import GenAILabWindow
    window = GenAILabWindow()
    window.studio.output_root = tmp_path / "runs"
    from genai_lab.core import model_check
    monkeypatch.setattr(model_check, "require_flux_models", lambda *a, **k: None)   # 모델 검사는 test_model_check에서
    from genai_lab.core import garment_wearer
    monkeypatch.setattr(garment_wearer, "check_garment_file", lambda *a, **k: [])    # 진짜 태그 분석기를 뒤에서 돌리지 않음
    for name in ("confirm_outfit_edit", "confirm_inputs", "confirm_result"):
        monkeypatch.setattr(ui, name, lambda *a, **k: pytest.fail("사용자 화면은 확인 창을 띄우지 않는다"))

    monkeypatch.setattr(free_ui, "confirm_free_inputs", lambda *a, **k: pytest.fail("확인 창 없음"))
    monkeypatch.setattr(free_ui, "analyze_base", lambda source, runtime: dict(source=str(source), character_scores={"1boy": 0.9},
                                                                              groups=dict(fixed=[], appearance=[], body=[])))
    yield window
    window.close()


def fake_flux(calls, flags=None):
    """run_style_redraw 대신: 후보(기본 3장, candidate_count만큼) + generation.json을 만들고 검토 대기를 돌려준다."""

    def run(source, directory, runtime=None, **kw):
        calls.append(dict(kw, source=Path(source)))
        directory = Path(directory)
        directory.mkdir(parents=True)
        files, rows = [], []
        from genai_lab.core.style_redraw_flux import candidate_seeds
        for i, seed in enumerate(candidate_seeds(kw.get("candidate_count"))):
            path = directory / f"result-seed{seed}.png"
            Image.new("RGB", (8, 8), (seed, i, 0)).save(path)
            files.append(str(path))
            rows.append(dict(seed=seed, hands=3 if (flags or {}).get(seed, False) else 2, file=path.name, extra_hands=(flags or {}).get(seed, False), missing_body_parts=[]))

        (directory / "generation.json").write_text(json.dumps(dict(candidates=rows)), encoding="utf-8")
        return dict(state="review_pending", candidates=files)

    return run


def start(w, tmp_path, monkeypatch, calls, flags=None, garment=None):
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.selected_outfit_path = garment
    w.update_input_ready_status()
    w.findChild(QCheckBox, "product_adult").setChecked(True)           # 성인 확인(D-227)
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_flux(calls, flags))
    failed = []
    monkeypatch.setattr(w.studio, "fail", lambda error, details="": failed.append(f"{error}\n{details}"))   # 오류 창 대신 기록
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None and (w.studio.results is not None or bool(failed)))
    assert not failed, failed[0]
    return character


def test_only_references_generate_and_preview_are_shown(product_window):
    w = product_window
    assert w.generate_button.text() == "이미지 생성"
    for widget in (w.approve_candidate_button, w.reject_candidate_button, w.diagnostics_toggle,
                   w.free_generation_button.parentWidget(), w.studio_candidate_combo):
        assert widget.isHidden()

    assert not w.generate_button.isEnabled()
    w.style_path = Path("character.png")
    w.update_input_ready_status()
    assert not w.generate_button.isEnabled() and "성인" in w.status_label.text()          # 성인 확인 전(D-227)
    adult = w.findChild(QCheckBox, "product_adult")
    adult.setChecked(True)
    assert w.generate_button.isEnabled() and "이미지 생성" in w.status_label.text()       # 의상은 선택
    w.style_path = Path("other.png")                                                    # 다른 캐릭터 → 확인이 풀림
    w.update_input_ready_status()
    assert not adult.isChecked() and not w.generate_button.isEnabled()


def test_one_flux_step_with_scene_and_three_candidates_to_choose(product_window, tmp_path, monkeypatch):
    w = product_window
    calls = []
    character = start(w, tmp_path, monkeypatch, calls)
    call = calls[0]
    assert call["source"] == character and call["garment_path"] is None
    scene = json.loads((w.studio.run_directory / "scene.json").read_text(encoding="utf-8"))      # 장면 자동 조합(D-153)
    assert scene["source"] == "scene_composer" and call["scene"] == scene["text"] and "head to feet" in scene["text"]
    assert call["confirmed_gender"] is None and call["confirmed_body_parts"] is None   # 기억이 없으면 추정은 준비 단계가(D-198)
    assert call["adult_confirmed"] is True and call["candidate_count"] == 3             # 기본 3장(설치 확인 기준과 같은 seed)
    record = json.loads((w.studio.run_directory / "adult-confirmation.json").read_text(encoding="utf-8"))
    assert record["source"] == "user_checkbox" and record["character"] == str(character) and len(record["character_sha256"]) == 64
    assert isinstance(w.studio.results, StyleRedrawResults)
    combo = w.studio_candidate_combo
    assert not combo.isHidden() and combo.count() == 3 and "후보 3장" in w.status_label.text()
    combo.setCurrentIndex(2)
    assert w.studio.results.selected == 2 and w.studio.results.current_path.name == "result-seed44.png"
    assert w.save_candidate_button.isEnabled()
    saved = []
    monkeypatch.setattr(w.studio, "save", lambda: saved.append(w.studio.results.status))
    w.save_candidate_button.click()
    assert saved == ["user_approved"]


def test_user_types_more_candidates(product_window, tmp_path, monkeypatch):
    """후보 수(11/25 사용자 "수기로"): 숫자 직접 입력 3~6, 입력한 수가 생성에 그대로 가고, 실행 중에는 바꿀 수 없다.
    실행 중에는 움직이는 막대가 보인다."""
    from PySide6.QtWidgets import QProgressBar, QSpinBox
    w = product_window
    field = w.findChild(QSpinBox, "product_candidate_count")
    assert not field.isHidden() and (field.minimum(), field.maximum(), field.value()) == (3, 6, 3)
    field.setValue(9)
    assert field.value() == 6                                  # 범위 밖은 끝값으로
    calls = []
    start(w, tmp_path, monkeypatch, calls)
    assert calls[0]["candidate_count"] == 6
    assert w.studio_candidate_combo.count() == 6 and "후보 6장" in w.status_label.text()
    assert [c["seed"] for c in w.studio.results.candidates] == [42, 43, 44, 45, 46, 47]
    busy = w.findChild(QProgressBar, "product_busy")
    assert busy.isHidden()
    w.studio.task = object()                                   # 실행 중
    w.studio.product.refresh()
    assert not field.isEnabled() and not busy.isHidden() and busy.maximum() == 0
    w.studio.task = None
    w.studio.product.refresh()
    assert field.isEnabled() and busy.isHidden()


def test_gender_choices_and_androgynous_writes_no_gender(product_window, tmp_path, monkeypatch):
    """원본 성별(11/25 사용자 "남성 중성 여성"): 목록에 글자가 보이게 별도 목록 창, 중성은 문장에 성별 없음(None)·다음에 미리 채움."""
    from PySide6.QtWidgets import QComboBox, QListView
    from genai_lab.core import character_preferences as prefs
    store = {}
    monkeypatch.setattr(
        prefs, "load_character_androgynous", lambda path, settings=None: store.get(("andro", str(path)), False)
    )
    monkeypatch.setattr(
        prefs,
        "save_character_androgynous",
        lambda path, flag, settings=None: store.__setitem__(("andro", str(path)), flag)
    )
    monkeypatch.setattr(
        prefs,
        "save_character_gender",
        lambda path, value, settings=None: store.__setitem__(("gender", str(path)), value)
    )
    w = product_window
    combo = w.findChild(QComboBox, "product_gender")
    assert [combo.itemText(i) for i in range(1, combo.count())] == ["남성", "중성", "여성"]
    assert isinstance(combo.view(), QListView) and "color: #243148" in combo.view().styleSheet()
    calls = []
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    combo.setCurrentIndex(combo.findData("androgynous"))
    assert store[("andro", str(character))] is True and ("gender", str(character)) not in store
    start(w, tmp_path, monkeypatch, calls)
    assert calls[0]["confirmed_gender"] is None                 # D-257: 성별 낱말 없이 Adult.
    combo.blockSignals(True)
    combo.setCurrentIndex(0)
    combo.blockSignals(False)
    w.studio.product.gender_source = None                       # 다른 캐릭터를 갔다가 돌아온 것처럼
    w.studio.product.refresh()
    assert combo.currentData() == "androgynous"                 # 저장해 둔 '중성'으로 미리 채움
    combo.setCurrentIndex(0)                                    # 미지정을 고르면 중성 표시를 푼다
    assert store[("andro", str(character))] is False


def test_flagged_candidate_is_labelled_not_hidden(product_window, tmp_path, monkeypatch):
    """'인체 확인 필요'(11/26 사용자): 인체 검사가 팔 이상을 잡은 후보는 목록에 표시만 하고 숨기지 않는다. 가려짐만 있는 후보는 표시 없음."""
    w = product_window
    calls = []
    base = fake_flux(calls)

    def run(source, directory, runtime=None, **kw):
        outcome = base(source, directory, runtime, **kw)
        path = Path(directory) / "generation.json"
        generated = json.loads(path.read_text(encoding="utf-8"))
        for row in generated["candidates"]:
            issues = {43: ["arm_chain_length_imbalance"], 44: ["hand_visibility_uncertain"]}.get(row["seed"], [])
            row["anatomy"] = dict(
                schema_version=2,
                hands=2,
                arm_evidence=dict(state="needs_review" if issues else "evidence_consistent", issues=issues)
            )

        path.write_text(json.dumps(generated), encoding="utf-8")
        return outcome

    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", run)
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None and w.studio.results is not None)
    combo = w.studio_candidate_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["후보 1", "후보 2 · 인체 확인 필요", "후보 3"]
    assert "인체 확인 필요" in w.status_label.text() and "1장" in w.status_label.text()
    combo.setCurrentIndex(1)                                     # 표시된 후보도 고를 수 있다
    assert w.studio.results.current_path.name == "result-seed43.png" and w.save_candidate_button.isEnabled()


def test_not_saving_closes_the_result(product_window, tmp_path, monkeypatch):
    """'저장하지 않음'(11/25 사용자): 결과를 저장하지 않고 닫고, 기록은 discarded로 남는다."""
    w = product_window
    assert not w.discard_candidate_button.isHidden() and not w.discard_candidate_button.isEnabled()
    calls = []
    start(w, tmp_path, monkeypatch, calls)
    results = w.studio.results
    assert w.discard_candidate_button.text() == "저장하지 않음" and w.discard_candidate_button.isEnabled()
    w.discard_candidate_button.click()
    assert w.studio.results is None and results.status == "discarded"
    assert not w.discard_candidate_button.isEnabled() and not w.save_candidate_button.isEnabled()
    assert w.generate_button.isEnabled()


def test_garment_goes_to_the_same_flux_step_and_flagged_candidate_is_not_shown_first(
    product_window, tmp_path, monkeypatch
):
    w = product_window
    garment = tmp_path / "garment.png"
    Image.new("RGB", (8, 8), (0, 0, 200)).save(garment)
    calls = []
    start(w, tmp_path, monkeypatch, calls, flags={42: True}, garment=garment)
    assert calls[0]["garment_path"] == garment
    assert w.studio.results.selected == 0 and w.studio.results.current_path.name == "result-seed43.png"   # 손이 늘어난 42는 처음에 안 보임
    w.studio_candidate_combo.setCurrentIndex(0)
    assert w.studio_candidate_combo.count() == 2
    assert all(c["seed"] != 42 for c in w.studio.results.candidates)


def test_refused_outcome_is_reported_not_shown(product_window, tmp_path, monkeypatch):
    w = product_window
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw",
                        lambda *a, **k: dict(state="refused", code="safety", message="이 그림은 진행할 수 없습니다."))
    failed = []
    monkeypatch.setattr(w.studio, "fail", lambda error, details="": failed.append(str(error)))
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None and bool(failed))
    assert failed == ["이 그림은 진행할 수 없습니다."] and w.studio.results is None


def test_cancel_reaches_the_flux_step_and_discards_the_run(product_window, tmp_path, monkeypatch):
    """D-224: '현재 작업 취소'가 FLUX 단계에 전달되고, 결과는 버리고, 오류 창 없이 '취소됨'."""
    w = product_window
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    started, seen = [], []

    def slow(source, directory, runtime=None, *, cancelled=None, **kw):
        started.append(True)
        import time
        t0 = time.time()
        while not cancelled() and time.time() - t0 < 20:
            time.sleep(0.05)

        seen.append(cancelled())
        return dict(state="cancelled", stage="generate", message="취소했습니다.")

    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", slow)
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "exec", lambda self: pytest.fail("취소는 오류 창을 띄우지 않는다: " + self.text()))
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: bool(started))
    assert not w.studio_cancel_button.isHidden()
    w.studio_cancel_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None)
    assert seen == [True] and w.studio.results is None
    assert "취소" in w.status_label.text() and w.generate_button.isEnabled()


def test_preview_shows_the_newest_candidate_and_progress(product_window, tmp_path):
    w = product_window
    w.studio.run_directory = tmp_path / "run"
    flux = w.studio.run_directory / "flux"
    flux.mkdir(parents=True)
    Image.new("RGB", (16, 20), (200, 0, 0)).save(flux / "result-raw-seed42.png")
    (flux / "progress.json").write_text(json.dumps(dict(candidate=2, candidates=3)), encoding="utf-8")
    w.studio.product.poll_preview()
    assert not w.candidate_preview._original.isNull() and "후보 2/3" in w.status_label.text()
    (flux / "progress.json").write_text(json.dumps(dict(candidate=1, candidates=3, phase="autofix")), encoding="utf-8")
    w.studio.product.poll_preview()
    assert "자동 보정" in w.status_label.text() and "후보 1/3" in w.status_label.text()      # D-241 빠진 특징 다시 그리기
    (flux / "progress.json").write_text(json.dumps(dict(candidate=3, candidates=3, phase="face")), encoding="utf-8")
    w.studio.product.poll_preview()
    assert "얼굴을 다듬는 중" in w.status_label.text()                                        # D-243


def test_autofixed_candidate_says_what_was_asked_again(tmp_path):
    outcome = fake_flux([])(tmp_path / "c.png", tmp_path / "run")
    generation = tmp_path / "run" / "generation.json"
    record = json.loads(generation.read_text(encoding="utf-8"))
    for c in record["candidates"]:
        c["autofix"] = dict(round=1, asked=["furry", "animal_nose"])

    generation.write_text(json.dumps(record), encoding="utf-8")
    results = StyleRedrawResults(outcome)          # generation.json의 자동 보정 기록을 후보로 옮겨 온다(실제 화면 시험에서 빠졌음)
    assert "자동 보정: 빠진 특징(furry, animal nose)" in results.head_notice
    assert "털 수인" not in results.head_notice
    results.candidates[results.selected]["style_lora_weight"] = 0.3                  # D-245
    assert "털 수인으로 판별해 그림체를 약하게" in results.head_notice
    results.candidates[results.selected]["style_lora_weight"] = 0.0                  # D-255 털 수인은 처음부터 기본 그림체
    assert "학습한 그림체 없이 기본 그림체로 그렸습니다" in results.head_notice
    assert "다시 그렸습니다" not in results.head_notice
    results.candidates[results.selected]["furry_retried"] = True                     # D-246 (낮은 세기에서 다시 그린 옛 기록)
    assert "그림체 없이 다시 그렸습니다" in results.head_notice
    results.candidates[results.selected]["autofix"] = dict(round=0, asked=[])
    assert "자동 보정" not in results.head_notice


def test_saved_by_user_is_not_a_quality_judgement(tmp_path):
    directory = tmp_path / "run"
    calls = []
    outcome = fake_flux(calls)(tmp_path / "c.png", directory)
    results = StyleRedrawResults(outcome)
    results.approve_saved_by_user()
    review = json.loads((directory / "user-review.json").read_text(encoding="utf-8"))
    assert results.status == "user_approved" and review["checks"] == dict(saved_by_user=True)
    saved = results.export(tmp_path / "out.png")
    meta = json.loads(saved.with_suffix(".review.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "style_redraw" and meta["engine"] == "flux" and meta["ai_label"]
    assert meta["ai_label"]["model"] == "FLUX.2-klein-4B"          # 11/25: 예전엔 Qwen 이름이 적혔다
    with pytest.raises(FileExistsError):
        results.status = "user_approved"
        results.export(tmp_path / "out.png")


def test_scene_field_feeds_the_request_and_blocks_appearance_changes(product_window, tmp_path, monkeypatch):
    w = product_window
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    field = w.findChild(QLineEdit, "product_scene")
    field.setText("머리색을 금발로 바꿔")
    assert not w.generate_button.isEnabled() and "자세·배경·상황" in w.studio.product.scene_note.text()
    field.setText("jumping happily")
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    assert w.generate_button.isEnabled()
    calls = []
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_flux(calls))
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None and w.studio.results is not None)
    assert calls[0]["scene"].startswith("jumping happily. Setting: ")       # 배경 말이 없어 장소·빛을 덧붙임


def test_removed_product_retry_never_launches_generation(product_window, tmp_path, monkeypatch):
    w = product_window
    start(w, tmp_path, monkeypatch, [])
    previous = w.studio.results
    monkeypatch.setattr(w.studio, "launch", lambda *a, **k: pytest.fail("제품에서 재보정 실행 금지"))
    assert w.reject_candidate_button.isHidden() and not w.reject_candidate_button.isEnabled()
    w.reject_candidate_button.click()
    w.studio.product.reject()
    assert w.studio.results is previous


def test_composed_weak_action_shows_a_caution_and_never_attaches_a_hand_reference(
    product_window, tmp_path, monkeypatch
):
    """인체 단계 종료(2026-11-10): 자동 장면이 가리키기면 후보 확인 알림만 띄운다. 손 참조는 사용자가 고를 때만 쓴다."""
    from genai_lab.core import scene_composer
    w = product_window
    book = next(
        s for s in map(scene_composer.compose_scene, range(500)) if s["parts"]["action"] == scene_composer.ACTIONS[12]
    )
    plain = next(
        s for s in map(scene_composer.compose_scene, range(500)) if s["parts"]["action"] == scene_composer.ACTIONS[4]
    )
    monkeypatch.setattr(scene_composer, "compose_scene", lambda seed: dict(book))
    calls = []
    start(w, tmp_path, monkeypatch, calls)
    assert calls[0]["hand_reference"] is None
    w.studio.product.refresh()
    assert w.studio.product.scene_note.text() == scene_composer.CAUTION_WARNING
    assert json.loads((w.studio.run_directory / "scene.json").read_text(encoding="utf-8")) == book
    monkeypatch.setattr(scene_composer, "compose_scene", lambda seed: dict(plain))
    w.studio.results = None
    start(w, tmp_path, monkeypatch, calls)
    w.studio.product.refresh()
    assert calls[-1]["hand_reference"] is None and scene_composer.CAUTION_WARNING not in w.studio.product.scene_note.text()


def test_typed_scene_with_a_removed_action_shows_a_note_but_still_starts(product_window, tmp_path):
    w = product_window
    character = tmp_path / "character.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    field = w.findChild(QLineEdit, "product_scene")
    field.setText("다리 위에서 뒤를 돌아보는")
    note = w.studio.product.scene_note.text()
    assert "손과 팔을 꼭 확인" in note and w.generate_button.isEnabled()
    field.setText("비 오는 밤거리에서 우산을 들고 서 있는")
    assert "손과 팔을 꼭 확인" not in w.studio.product.scene_note.text() and w.generate_button.isEnabled()


def test_memory_note_appears_only_when_memory_looks_short_and_never_blocks(product_window, tmp_path, monkeypatch):
    """메모리 단계(2026-11-11): 예약 가능량이나 남은 RAM이 모자라 보이면 안내만 띄운다. 생성은 시작되고 시작 직전 상태가 기록된다."""
    from PySide6.QtWidgets import QLabel
    from genai_lab.infra import memory_check
    w = product_window
    note = w.findChild(QLabel, "product_memory_note")
    card = w.studio.product.memory_card
    roomy = dict(physical_total=32.0, physical_available=20.0, commit_limit=40.0, commit_available=30.0)
    tight = dict(roomy, commit_available=9.5)
    monkeypatch.setattr(memory_check, "memory_status", lambda: roomy)
    w.studio.product.refresh()
    assert card.isHidden() and note.text() == ""
    monkeypatch.setattr(memory_check, "memory_status", lambda: tight)
    w.studio.product.refresh()
    assert not card.isHidden() and "9.5GiB" in note.text() and "페이지 파일" in note.text()
    calls = []
    start(w, tmp_path, monkeypatch, calls)                                   # 안내가 떠 있어도 생성은 시작된다
    assert len(calls) == 1
    saved = json.loads((w.studio.run_directory / "memory-check.json").read_text(encoding="utf-8"))
    assert saved["level"] == "short" and saved["status"] == tight and saved["need"]["commit"] == memory_check.NEED_COMMIT_GIB
    monkeypatch.setattr(memory_check, "memory_status", lambda: (_ for _ in ()).throw(OSError("API 없음")))
    w.studio.product.refresh()                                               # 읽지 못해도 화면은 멈추지 않는다
    assert card.isHidden() and w.studio.product.memory_state is None


def saved_picture(w, tmp_path, monkeypatch, name="picture.png"):
    """후보를 만들고 실제 저장까지 한다(저장 창만 대신 답한다). 반환: 저장한 파일 경로."""
    calls = []
    start(w, tmp_path, monkeypatch, calls)
    target = tmp_path / name
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "PNG (*.png)")))
    w.save_candidate_button.click()
    assert target.is_file() and w.studio.results is None
    return target


def fake_live(calls, state="done", message=None):
    """run_live_illustration 대신: 작은 gif·mp4를 만들고 결과를 돌려준다."""

    def run(image, directory, runtime=None, seconds=5, style_lora_weight=1.0, cancelled=None, progress=None):
        calls.append(
            dict(image=str(image), directory=Path(directory), seconds=seconds, style_lora_weight=style_lora_weight)
        )
        if progress:
            for stage in ("prepare", "render"):                      # 깜빡임을 끈 기본 단계(11/13)
                progress(stage)
        if state == "cancelled":
            return dict(state="cancelled", stage="render")
        if state == "failed":
            return dict(state="failed", stage="prepare", message="얼굴을 찾지 못했습니다.")

        directory = Path(directory)
        frames = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(3)]
        frames[0].save(directory / "live.gif", save_all=True, append_images=frames[1:], duration=40, loop=0)
        (directory / "live.mp4").write_bytes(b"fake mp4 bytes")
        outcome = dict(state=state, image=str(image), files=dict(mp4=str(directory / "live.mp4"), gif=str(directory / "live.gif")),
                       size=[8, 8], loop_seconds=5.0, closed_eye_seed=42)
        if message:
            outcome["message"] = message

        return outcome

    return run


def run_live(w, monkeypatch, calls, **kwargs):
    from genai_lab.app.live_illustration import pipeline
    monkeypatch.setattr(pipeline, "run_live_illustration", fake_live(calls, **kwargs))
    boxes = []
    from genai_lab.ui import studio_product
    monkeypatch.setattr(studio_product.QMessageBox, "exec", lambda self: boxes.append(self.text()) or 0)
    w.studio.product.live_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None)
    return boxes


def test_live_illustration_button_turns_on_after_saving_and_makes_a_loop(product_window, tmp_path, monkeypatch):
    """2D 라이브(부가 기능): 그림을 저장한 뒤에만 켜지고, 저장한 그림과 그 그림의 그림체 세기로 실행하며, 영상을 저장할 수 있다."""
    w = product_window
    flow = w.studio.product
    assert not flow.live_button.isEnabled() and not flow.live_save_button.isEnabled() and flow.live_button.text() == "2D 라이브 생성"
    picture = saved_picture(w, tmp_path, monkeypatch)
    assert flow.live_button.isEnabled() and not flow.live_save_button.isEnabled()
    assert flow.live_source == dict(image=str(picture), style_lora_weight=1.0)
    calls = []
    boxes = run_live(w, monkeypatch, calls)
    assert boxes == [] and len(calls) == 1 and calls[0]["image"] == str(picture) and calls[0]["seconds"] == 5
    assert calls[0]["style_lora_weight"] == 1.0 and calls[0]["directory"].name == "live" and calls[0]["directory"].parent.parent == w.studio.output_root
    assert "2D 라이브를 생성했습니다" in w.status_label.text() and flow.live_movie is not None
    assert flow.live_save_button.isEnabled() and flow.live_button.isEnabled()                 # 다시 만들 수도 있다
    target = tmp_path / "my-loop.mp4"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "MP4 (*.mp4)")))
    flow.live_save_button.click()
    assert target.read_bytes() == b"fake mp4 bytes" and target.with_suffix(".gif").is_file()
    record = json.loads(target.with_suffix(".live.json").read_text(encoding="utf-8"))
    assert record["mode"] == "live_illustration" and record["ai_label"]["ai_generated"] is True and record["source_image"] == str(picture)
    assert record["files"] == dict(mp4="my-loop.mp4", gif="my-loop.gif") and len(record["sha256"]["mp4"]) == 64
    warnings = []
    monkeypatch.setattr(
        ui.QMessageBox, "warning", staticmethod(lambda parent, title, text, *a, **k: warnings.append(text) or 0)
    )
    flow.live_save_button.click()                                                             # 같은 자리에 다시 → 덮어쓰지 않는다
    assert len(warnings) == 1 and "이미 있는 파일" in warnings[0] and target.read_bytes() == b"fake mp4 bytes"
    start(w, tmp_path, monkeypatch, [])                                                       # 새 그림을 만들면 영상 미리보기를 멈춘다
    assert flow.live_movie is None


def test_live_illustration_passes_the_style_weight_of_the_saved_picture(product_window, tmp_path, monkeypatch):
    """털 수인처럼 그림체 세기 0으로 만든 그림은 감은 눈도 세기 0으로 그린다(D-255)."""
    w = product_window
    calls = []
    start(w, tmp_path, monkeypatch, calls)
    w.studio.results.candidate["style_lora_weight"] = 0.0
    target = tmp_path / "furry.png"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "PNG (*.png)")))
    w.save_candidate_button.click()
    live_calls = []
    run_live(w, monkeypatch, live_calls)
    assert live_calls[0]["style_lora_weight"] == 0.0


def test_live_illustration_failure_or_cancel_keeps_the_saved_picture_and_says_so(product_window, tmp_path, monkeypatch):
    w = product_window
    flow = w.studio.product
    picture = saved_picture(w, tmp_path, monkeypatch)
    boxes = run_live(w, monkeypatch, [], state="failed")
    assert boxes == ["얼굴을 찾지 못했습니다."] and "생성하지 못했습니다" in w.status_label.text()
    assert picture.is_file() and flow.live_button.isEnabled() and not flow.live_save_button.isEnabled() and flow.live_outcome is None
    boxes = run_live(w, monkeypatch, [], state="cancelled")
    assert boxes == [] and "취소했습니다" in w.status_label.text() and flow.live_button.isEnabled()
    boxes = run_live(w, monkeypatch, [], state="needs_review", message="눈 감는 그림이 자동 검사를 통과하지 못했습니다. 영상을 확인해 주세요.")
    assert boxes == [] and "확인해 주세요" in w.status_label.text() and flow.live_save_button.isEnabled()   # 영상은 만들고 확인을 부탁한다
    picture.unlink()                                                                          # 저장한 그림이 없어지면 버튼이 꺼진다
    flow.refresh()
    assert not flow.live_button.isEnabled()


def test_live_illustration_reads_the_same_model_folder_rule_as_generation():
    """감은 눈을 그리는 쪽도 저장본(미리 4비트) 폴더를 그대로 읽는다 — 앱 생성과 같은 규칙(코드 확인, 실제 읽기는 GPU 확인에서)."""
    source = (Path(__file__).resolve().parents[1] / "genai_lab" / "app" / "live_illustration" / "eyes.py").read_text(
        encoding="utf-8"
    )
    body = source[source.index("def load_pipe(req):"):]
    check = body.index('require_mode(req["flux_model"], model_format)')
    branch = body.index('if model_format == "prequantized":')
    first = body.index("Flux2KleinPipeline.from_pretrained(", branch)
    second = body.index("Flux2KleinPipeline.from_pretrained(", first + 1)
    assert check < branch < first < second < body.index("pipe.load_lora_weights(")
    assert "quantization_config" not in body[first:body.index("else:", first)] and "quantization_config=quant" in body[second:body.index("pipe.load_lora_weights(")]


def test_live_illustration_screen_finds_the_files_of_a_real_pipeline_outcome(product_window, tmp_path, monkeypatch):
    """코덱스 사전검토(11/11): 가짜 결과에 전체 경로를 넣은 시험은 경로 오류를 놓쳤다. 여기서는 실제 run_live_illustration을 돌리고
    작업 프로세스만 대신한다 — render가 파일 이름만 기록해도 화면의 미리보기와 저장이 파일을 찾아야 한다."""
    from genai_lab.app import style_redraw_pipeline
    from genai_lab.ui import studio_product
    from genai_lab.app.live_illustration import pipeline
    w = product_window
    flow = w.studio.product
    picture = saved_picture(w, tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "build_request", lambda image, runtime, seconds, weight: dict(
        image=str(image), seconds=seconds, style_lora_weight=weight, analysis_python="python"))

    def run_process(command, log, timeout, cancelled, stage, env):
        folder = Path(command[-1])
        if stage == "eyes":
            (folder / "eyes.json").write_text(
                json.dumps(dict(needs_review=False, chosen=42, peak_reserved_gib=5.4)), encoding="utf-8"
            )

        if stage == "render":
            frames = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(3)]
            frames[0].save(folder / "live.gif", save_all=True, append_images=frames[1:], duration=40, loop=0)
            (folder / "live.mp4").write_bytes(b"real pipeline mp4")
            (folder / "render.json").write_text(
                json.dumps(dict(mp4="live.mp4", gif="live.gif", seconds=5.0, size=[8, 8], frames=3)), encoding="utf-8"
            )

        return 0

    monkeypatch.setattr(style_redraw_pipeline, "run_process", run_process)
    boxes = []
    monkeypatch.setattr(studio_product.QMessageBox, "exec", lambda self: boxes.append(self.text()) or 0)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)                                              # 현재 폴더는 작업 폴더가 아니다
    flow.live_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None)
    assert boxes == [] and flow.live_outcome["state"] == "done"
    assert Path(flow.live_outcome["files"]["gif"]).is_file() and flow.live_movie is not None and flow.live_movie.isValid()
    target = tmp_path / "from-real-outcome.mp4"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "MP4 (*.mp4)")))
    flow.live_save_button.click()
    assert target.read_bytes() == b"real pipeline mp4" and target.with_suffix(".gif").is_file() and target.with_suffix(".live.json").is_file()
    assert json.loads(target.with_suffix(".live.json").read_text(encoding="utf-8"))["source_image"] == str(picture)


def test_selected_unsaved_candidate_can_make_live_without_quality_approval(product_window, tmp_path, monkeypatch):
    w = product_window
    start(w, tmp_path, monkeypatch, [])
    results = w.studio.results
    w.studio_candidate_combo.setCurrentIndex(1)
    candidate = str(results.current_path)
    assert "seed43" in candidate
    assert w.studio.product.live_button.isEnabled()
    calls = []
    assert run_live(w, monkeypatch, calls) == []
    assert calls[0]["image"] == candidate
    assert w.studio.results is results and results.status != "user_approved"
    assert w.studio.last_saved is None
    assert w.reject_candidate_button.isHidden() and not w.reject_candidate_button.isEnabled()
    assert w.studio.product.hand_pick.parentWidget().isHidden()


def test_candidate_popup_has_readable_items_under_dark_system_palette(product_window, tmp_path, monkeypatch):
    from PySide6.QtGui import QPalette, QColor
    from PySide6.QtCore import Qt
    w = product_window
    start(w, tmp_path, monkeypatch, [])
    combo = w.studio_candidate_combo
    dark = QPalette()
    dark.setColor(QPalette.ColorRole.Text, QColor("white"))
    dark.setColor(QPalette.ColorRole.Base, QColor("#202020"))
    combo.setPalette(dark)
    view = combo.view()
    view.ensurePolished()
    assert [combo.itemText(i) for i in range(combo.count())] == ["후보 1", "후보 2", "후보 3"]
    assert view.palette().color(QPalette.ColorRole.Text) != view.palette().color(QPalette.ColorRole.Base)
    assert view.model().data(view.model().index(2, 0), Qt.ItemDataRole.DisplayRole) == "후보 3"


def test_live_illustration_without_blink_needs_no_flux_check_and_says_it_is_quick(
    product_window, tmp_path, monkeypatch
):
    """11/13: 깜빡임을 빼면 GPU 단계가 없다 — FLUX 모델 검사 없이 시작하고, 안내 시간도 짧다. 다시 켜면 검사를 한다."""
    from genai_lab.core import model_check
    from genai_lab.app.live_illustration import constants as live_constants
    from genai_lab.ui import studio_product
    w = product_window
    flow = w.studio.product
    saved_picture(w, tmp_path, monkeypatch)
    assert "약 1~2분" in studio_product.LIVE_TIP and "GPU를 쓰지 않음" in studio_product.LIVE_TIP
    checked = []
    monkeypatch.setattr(model_check, "require_flux_models", lambda *a, **k: checked.append(True))
    calls = []
    run_live(w, monkeypatch, calls)
    assert checked == [] and len(calls) == 1 and flow.live_outcome["state"] == "done"
    monkeypatch.setattr(live_constants, "CLOSED_EYES", True)
    run_live(w, monkeypatch, calls)
    assert checked == [True] and len(calls) == 2



def test_body_selection_is_hidden_and_never_sent(product_window, tmp_path, monkeypatch):
    """체형 선택 칸은 사용자 화면에서 숨긴다(11/25 사용자 "숨기기"). 칸 값이 바뀌어 있어도 생성에는 미지정(None)으로 넘긴다."""
    from PySide6.QtWidgets import QComboBox
    from genai_lab.ui import studio_product
    assert studio_product.BODY_BUILD_CHOICE_SHOWN is False
    w = product_window
    character = tmp_path / "body-source.png"
    Image.new("RGB", (8, 8)).save(character)
    w.style_path = character
    w.update_input_ready_status()
    combo = w.findChild(QComboBox, "product_body_build")
    assert combo.parentWidget().isHidden()
    combo.setCurrentIndex(combo.findData("feminine_slender"))      # 숨긴 칸에 값이 남아 있어도
    w.selected_outfit_path = tmp_path / "outfit.png"
    Image.new("RGB", (8, 8)).save(w.selected_outfit_path)
    w.update_input_ready_status()
    assert combo.parentWidget().isHidden()                          # 화면을 다시 맞춰도 숨긴 채
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    calls = []
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_flux(calls))
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None and w.studio.results is not None)
    assert calls[0]["confirmed_body_build"] is None
    assert calls[0]["adult_confirmed"] is True


def test_garment_wearer_note_appears_on_selection(product_window, tmp_path, monkeypatch):
    """의상을 고르는 즉시(백그라운드 검사) 캐릭터와 반대 성별 착용자일 때만 안내가 뜬다. 캐릭터가 바뀌면 다시 검사한다."""
    from genai_lab.core import garment_wearer
    w = product_window
    male, female = tmp_path / "male.png", tmp_path / "female.png"
    worn, flat = tmp_path / "worn.png", tmp_path / "flat.png"
    for p in (male, female, worn, flat):
        Image.new("RGB", (8, 8)).save(p)

    garments = {str(worn): {"no_humans": 0.02, "1girl": 0.97}, str(flat): {"no_humans": 0.95}}
    characters = {str(male): "male", str(female): "female"}
    calls = []

    def fake_check(path, cache=None, character=None, gender=None):
        calls.append((path, character, gender))
        return garment_wearer.garment_wearer_warning(garments[str(path)], gender or characters[str(character)])

    monkeypatch.setattr(garment_wearer, "check_garment_file", fake_check)
    flow = w.studio.product
    note = flow.garment_note
    w.selected_outfit_path = worn                       # 캐릭터가 없으면 검사하지 않음
    w.update_input_ready_status()
    assert calls == [] and not flow.garment_card.isVisibleTo(w)
    w.style_path = male
    w.update_input_ready_status()
    wait_for(QApplication.instance(), lambda: "다른 성별" in note.text())
    assert flow.garment_card.isVisibleTo(w) and calls[0][:2] == (str(worn), str(male))
    w.selected_outfit_path = flat
    w.update_input_ready_status()
    wait_for(QApplication.instance(), lambda: len(calls) == 2 and flow.garment_future is None)
    assert note.text() == "" and not flow.garment_card.isVisibleTo(w)
    w.selected_outfit_path = worn                       # 같은 조합은 다시 검사하지 않음
    w.update_input_ready_status()
    assert "다른 성별" in note.text() and len(calls) == 2
    w.style_path = female                               # 여성 캐릭터 + 여성 착용자 → 경고 없음
    w.update_input_ready_status()
    wait_for(QApplication.instance(), lambda: len(calls) == 3 and flow.garment_future is None)
    assert note.text() == "" and not flow.garment_card.isVisibleTo(w)
    w.selected_outfit_path = None
    w.update_input_ready_status()
    assert not flow.garment_card.isVisibleTo(w)


def test_gender_confirmation_prefills_saves_and_reaches_request(product_window, tmp_path, monkeypatch):
    """원본 성별 확인 칸: 저장값으로 미리 채우고, 고르면 저장하고, 생성 요청과 의상 경고 판단에 그 값을 쓴다."""
    from PySide6.QtWidgets import QComboBox
    from genai_lab.core import character_preferences, garment_wearer
    w = product_window
    flow = w.studio.product
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for p in (a, b):
        Image.new("RGB", (8, 8)).save(p)

    saved = {}
    monkeypatch.setattr(flow, "saved_character_gender", lambda: saved.get(str(w.style_path)))
    monkeypatch.setattr(character_preferences, "save_character_gender", lambda path, g: saved.__setitem__(str(path), g))
    checks = []
    monkeypatch.setattr(
        garment_wearer,
        "check_garment_file",
        lambda path, cache=None, character=None, gender=None: checks.append(gender) or []
    )
    combo = w.findChild(QComboBox, "product_gender")
    saved[str(b)] = "female"
    w.style_path = a
    w.update_input_ready_status()
    assert combo.currentData() is None and combo.isEnabled()
    combo.setCurrentIndex(combo.findData("male"))                 # 고르면 그 캐릭터에 저장
    assert saved[str(a)] == "male"
    w.style_path = b                                               # 다른 캐릭터는 그 캐릭터의 저장값으로
    w.update_input_ready_status()
    assert combo.currentData() == "female"
    w.style_path = a
    w.update_input_ready_status()
    assert combo.currentData() == "male"
    w.selected_outfit_path = tmp_path / "outfit.png"
    Image.new("RGB", (8, 8)).save(w.selected_outfit_path)
    w.update_input_ready_status()
    wait_for(QApplication.instance(), lambda: checks and flow.garment_future is None)
    assert checks[-1] == "male"                                    # 경고 판단에 확인값을 넘김
    w.findChild(QCheckBox, "product_adult").setChecked(True)
    calls = []
    monkeypatch.setattr(style_redraw_pipeline, "run_style_redraw", fake_flux(calls))
    w.generate_button.click()
    wait_for(QApplication.instance(), lambda: w.studio.task is None and w.studio.results is not None)
    assert calls[0]["confirmed_gender"] == "male"
