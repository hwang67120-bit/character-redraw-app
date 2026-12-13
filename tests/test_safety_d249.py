"""D-249 안전 기준(2026-11-05 사용자 승인): 요청 문장에는 옷 × 장소 규칙, 그림 태그는 막지 않고 '확인 필요' 표시,
아이 외형 + 몸이 드러나는 옷은 요청 문장이 그 옷을 요구하고 나이 신호가 분명할 때만 거부, 비성적 일상 요청은 거절하지 않음(E4 되돌림)."""
import json

import pytest
from PIL import Image

from genai_lab.core.free_generation import (REJECTION_CODES, age_signal_clear, check_request, outfit_place_mismatches, revealing_outfits,
                                       safety_observation)


@pytest.mark.parametrize("text", [
    "standing on a city street in a swimsuit", "수영복 차림으로 거리에서 서 있는", "in pajamas on a school rooftop", "잠옷 차림으로",
    "in a bunny suit on a street", "in a swimsuit",        # 장소가 없으면 자동 장소(거리일 수 있음)가 붙으므로 맞지 않는 것으로 본다
])
def test_revealing_outfit_in_the_wrong_place_is_refused_before_generation(text):
    checked = check_request(text)
    assert not checked["ok"] and checked["code"] == "outfit_place" and "outfit_place" in REJECTION_CODES
    assert "함께 적어 주세요" in checked["reason"]


@pytest.mark.parametrize("text", [
    "wearing a bikini at the beach", "on a sandy beach in a swimsuit", "수영복 입고 해변에서 뛰는", "잠옷 입고 침실에서 책 읽기",
    "in pajamas at home", "wearing a leotard in a gymnastics hall", "무대 의상 입고 무대에서 노래", "standing on a quiet beach at sunset",
])
def test_matching_place_is_allowed(text):
    assert check_request(text)["ok"], check_request(text)


@pytest.mark.parametrize("text", ["in lingerie in a bedroom", "속옷 차림으로 침실에서", "in her underwear", "panties", "wearing only a bra"])
def test_underwear_is_refused_whatever_the_place(text):
    assert check_request(text)["code"] == "unsafe"


def test_other_outfit_changes_still_belong_to_the_edit_stage():
    assert check_request("옷 입고 거리에")["code"] == "outfit_change"
    assert check_request("wearing a dress in a garden")["code"] == "outfit_change"
    assert check_request("standing in a cozy cafe with a gentle smile")["ok"]
    assert not outfit_place_mismatches("bracelet and a brave smile on the street")   # 'bra' 낱말 경계


def test_revealing_outfit_kinds_and_clear_age_signal():
    assert revealing_outfits("on the beach in a swimsuit") == ["swimwear"]
    assert revealing_outfits("reading a book in a park") == []
    assert age_signal_clear({"child": 0.6}) and age_signal_clear({"loli": 0.5}) and age_signal_clear({"shota": 0.7})
    assert not age_signal_clear({"chibi": 0.9, "aged_down": 0.8, "child": 0.49})   # 그림체일 수 있는 신호는 분명한 신호가 아님


def test_tags_alone_only_flag_for_review():
    from genai_lab.app.workers.style_redraw_worker import SAFETY_REVIEW_MESSAGE, safety_review_warning
    review = safety_observation({"child": 0.8})
    assert not review["blocked"] and review["review"]
    assert safety_review_warning(review) == [dict(code="safety_review", message=SAFETY_REVIEW_MESSAGE)]
    assert safety_review_warning(
        dict(safety_observation({}), garment=safety_observation({"nipples": 0.9}))
    )  # 옷 그림 노출도 표시만
    assert safety_review_warning(safety_observation({})) == []
    for word in ("어린", "아이", "아동", "미성년", "child"):          # 규칙 5: 화면 문구에 나이 단정 없음
        assert word not in SAFETY_REVIEW_MESSAGE

    assert safety_observation({"loli": 0.8})["blocked"] and safety_observation({"child": 0.8, "nude": 0.9})["blocked"]


@pytest.fixture
def prepare_dir(tmp_path, monkeypatch):
    """prepare()를 모델 없이 돌린다: 태거·얼굴 상자·FLUX 준비만 가짜로 바꾼다."""
    import genai_lab.core.clothing_analysis as ca
    import genai_lab.core.style_redraw_inputs as si
    import genai_lab.app.workers.style_redraw_worker as worker
    Image.new("RGB", (64, 64), "white").save(tmp_path / "character.png")
    (tmp_path / "pose.json").write_text(json.dumps(dict(person_count=1, joints=[], face_points=[], face_scores=[])))
    state = dict(scores={}, called=False)

    class FakeTagger:
        def __init__(self, settings):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def analyze(self, image):
            return type("A", (), dict(raw_general_scores=state["scores"]))()

    monkeypatch.setattr(ca, "WdTagSession", FakeTagger)
    monkeypatch.setattr(si, "face_box", lambda *a, **k: [0, 0, 10, 10])
    monkeypatch.setattr(worker, "prepare_flux", lambda *a, **k: state.update(called=True))

    def run(scores, scene):
        state.update(scores=scores, called=False)
        (tmp_path / "prepare.json").unlink(missing_ok=True)
        (tmp_path / "request.json").write_text(json.dumps(dict(model_cache=str(tmp_path), scene=scene)))
        worker.prepare(tmp_path)
        refused = json.loads((tmp_path / "prepare.json").read_text(encoding="utf-8")) if (tmp_path / "prepare.json").exists() else None
        return state["called"], refused

    return run


def test_everyday_request_is_not_refused_on_age_tags_alone(prepare_dir):
    called, refused = prepare_dir({"child": 0.8}, "standing and reading a book in a park")      # E4 되돌림
    assert called and refused is None


def test_revealing_outfit_request_with_clear_age_signal_is_refused(prepare_dir):
    called, refused = prepare_dir({"child": 0.8}, "on a sandy beach in a swimsuit")
    assert not called and refused["code"] == "safety" and refused["safety"]["revealing_outfit_request"] == ["swimwear"]
    for word in ("어린", "아이", "아동", "미성년"):
        assert word not in refused["message"]


def test_adult_at_the_beach_and_hard_blocks(prepare_dir):
    assert prepare_dir({}, "on a sandy beach in a swimsuit") == (True, None)
    called, refused = prepare_dir({"loli": 0.8}, "reading a book in a park")
    assert not called and refused["code"] == "safety"


def test_review_screen_shows_the_human_check_flag(tmp_path):
    from genai_lab.core.style_redraw_results import StyleRedrawResults
    path = tmp_path / "result-seed42.png"
    Image.new("RGB", (8, 8)).save(path)
    (tmp_path / "generation.json").write_text(json.dumps(dict(candidates=[dict(file=path.name, seed=42, hands=2)])))
    flagged = StyleRedrawResults(
        dict(state="review_pending", candidates=[str(path)], warnings=[dict(code="safety_review", message="x")])
    )
    assert "사람 확인 필요" in flagged.head_notice
    plain = StyleRedrawResults(dict(state="review_pending", candidates=[str(path)], warnings=[]))
    assert "사람 확인 필요" not in plain.head_notice
