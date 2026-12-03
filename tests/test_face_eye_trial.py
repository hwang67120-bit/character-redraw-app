"""얼굴·눈 시험 도구(11/27) — GPU 없이 낱말·배치 규칙만."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import face_eye_trial as f  # noqa: E402


def prepared(eyes="purple eyes", hair="short blue hair"):
    traits = [dict(name="eyes", text=eyes), dict(name="skin", text="fair skin"), dict(name="hair", text=hair)]
    prompt = f"x {f.EYE_FROM}. Adult. Image 1: {eyes}; fair skin; {hair}."
    return dict(prompt=prompt, traits=traits)


def test_face_words_attach_to_eyes_or_skin_and_forehead_to_hair():
    assert f.face_pairs(prepared(), ["fang"], "forehead visible on the viewer's right, bangs swept over the viewer's left side") == [
        ("purple eyes", "purple eyes, fang"),
        ("short blue hair", "short blue hair; forehead visible on the viewer's right, bangs swept over the viewer's left side")]
    assert f.face_pairs(prepared(eyes=""), ["scar_on_face"], "") == [("fair skin", "fair skin, scar on face")]
    assert f.face_pairs(prepared(), [], "") == []


def test_eye_clause_is_rewritten_only_when_present_and_face_words_need_a_head_score():
    assert f.eye_pairs(prepared()) == [(f.EYE_FROM, f.EYE_TO)]
    assert f.eye_pairs(dict(prompt="no style here", traits=[])) == []
    assert f.face_words({"fang": 0.69, "scar": 0.4, "smile": 0.9, "tsurime": 0.55}) == ["fang", "tsurime"]
