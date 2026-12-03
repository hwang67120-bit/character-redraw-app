"""얼굴 인상 합친 시험 도구(11/27) — GPU 없이 문장 바꾸기 규칙만."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import face_identity_trial as t  # noqa: E402


def prepared(hair, scene_expression):
    sections = dict(style="gnlbq4 style illustration.",
                    identity=f"Adult. Image 1: fair skin; {hair}. Keep face/colours, neck/shoulder width, torso/limb thickness.",
                    scene=f"pointing ahead with one hand, {scene_expression}, in a kitchen.")
    return dict(prompt=" ".join(sections.values()), prompt_sections=sections,
                traits=[dict(name="hair", text=hair)], prompt_delivery=dict(token_count=1))


def test_expression_stays_in_the_smile_family_and_follows_the_original_mouth():
    assert t.expression_for(dict(smile=0.02, closed_mouth=0.56)) == "faint closed-mouth smile"      # S
    assert t.expression_for(dict(smile=0.62, closed_mouth=0.56)) == "gentle closed-mouth smile"     # 레서판다
    assert t.expression_for(dict(smile=0.94, closed_mouth=0.1)) is None                              # P1 웃는 입 그대로


def test_change_swaps_the_scene_expression_and_adds_sentences_after_the_hair_words():
    before = prepared("short black hair; scar on face", "slightly shy smile")
    after = t.change(before, "P4", ("expr", "eyes", "scar"), "faint closed-mouth smile")
    assert ", faint closed-mouth smile," in after["prompt"] and "shy smile" not in after["prompt"]
    identity = after["prompt_sections"]["identity"]
    assert identity.startswith("Adult. Image 1: fair skin; short black hair. The outer eye corners tilt upward.")
    assert "scar on face" not in identity and "viewer's right cheek" in identity and identity.endswith("torso/limb thickness.")
    assert after["prompt"] == " ".join(after["prompt_sections"].values()) and "prompt_delivery" not in after


def test_expression_only_leaves_identity_alone():
    before = prepared("short blue hair", "gentle smile")
    after = t.change(before, "panda", ("expr",), "gentle closed-mouth smile")
    assert after["prompt_sections"]["identity"] == before["prompt_sections"]["identity"]
    assert ", gentle closed-mouth smile," in after["prompt"] and ", gentle smile," not in after["prompt"]
