import json

from PIL import Image

from genai_lab.core.garment_wearer import gender_from_tags, garment_wearer_warning

# 2026-11-19 CPU 측정값(wd-vit-tagger-v3)
G01_MALE_CHARACTER = {"no_humans": 0.00, "1boy": 0.96, "1girl": 0.04}
G02_FEMALE_RENDER = {"no_humans": 0.02, "1boy": 0.00, "1girl": 0.97}
G03_BUST_MANNEQUIN = {"no_humans": 0.02, "1boy": 0.00, "1girl": 0.97}
G04_DRESS_FORM = {"no_humans": 0.10, "1boy": 0.00, "1girl": 0.84}
N1_FLAT = {"no_humans": 0.97, "1boy": 0.00, "1girl": 0.06}


def warned(scores, gender):
    return bool(garment_wearer_warning(scores, gender))


def test_only_opposite_gender_wearer_warns():
    for female_worn in (G02_FEMALE_RENDER, G03_BUST_MANNEQUIN, G04_DRESS_FORM):
        assert warned(female_worn, "male")
        assert not warned(female_worn, "female")

    assert not warned(G01_MALE_CHARACTER, "male")         # 남자가 입은 옷을 남자 캐릭터에 — 문제 없었음
    assert warned(G01_MALE_CHARACTER, "female")
    assert not warned(N1_FLAT, "male") and not warned(N1_FLAT, "female")   # 옷만 찍은 그림


def test_unknown_gender_does_not_warn():
    assert not warned(G03_BUST_MANNEQUIN, None)
    assert not warned(G03_BUST_MANNEQUIN, "unspecified")
    assert not warned({"no_humans": 0.0, "1boy": 0.7, "1girl": 0.7}, "male")    # 착용자 성별 모름
    assert garment_wearer_warning(None, "male") == []


def test_gender_from_tags():
    assert gender_from_tags({"1boy": 0.9}) == "male"
    assert gender_from_tags({"1girl": 0.99}) == "female"      # T05(중성)도 태그로는 여성 — 확인값이 필요한 이유
    assert gender_from_tags({}) is None


def test_result_screen_shows_wearer_note(tmp_path):
    from genai_lab.core.style_redraw_results import StyleRedrawResults
    path = tmp_path / "result-seed42.png"
    Image.new("RGB", (8, 8)).save(path)
    (tmp_path / "generation.json").write_text(json.dumps(dict(candidates=[dict(file=path.name, seed=42, hands=2)])))
    outcome = dict(
        state="review_pending", candidates=[str(path)], warnings=garment_wearer_warning(G03_BUST_MANNEQUIN, "male")
    )
    assert "다른 성별 착용자·마네킹의 몸이 옮겨왔을 수 있음" in StyleRedrawResults(outcome).head_notice
    clean = dict(state="review_pending", candidates=[str(path)], warnings=[])
    assert "착용자" not in StyleRedrawResults(clean).head_notice
