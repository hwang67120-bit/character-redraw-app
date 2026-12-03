"""측정 특징 문장 + 네거티브 대조 시험(11/27) — GPU 없이 문장·네거티브 규칙만."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/style_checks"))
import feature_prompt_trial as t  # noqa: E402


def eye(lash, thickness, iris, opening, tilt):
    return dict(state="ok", lash=lash, lash_thickness=thickness, iris=iris, opening=opening, tilt=tilt)


S_ORIGINAL = dict(eyes={"왼쪽": eye([46.7, 8.5, 45], 0.08, [66.5, 1.8, 56], 0.58, 25.9),
                        "오른쪽": eye([41.6, 7.8, 40], 0.107, [69.0, 1.0, 0], 0.61, -0.5)})


def test_sentences_come_only_from_measured_values():
    sentences, eye_word, skipped = t.positive_sentences(("iris", "eye_shape", "lashes"), S_ORIGINAL)
    assert eye_word == "light grey eyes" and not skipped
    assert sentences[0] == "Match Image 1's irises: light grey."

    # 원본 두 눈꼬리 기울기가 26° 차이 → 눈꼬리 낱말은 넣지 않고 뜬 정도만
    assert sentences[1] == "Match Image 1's eye shape: the upper lids rest low over the top of the irises."
    assert sentences[2] == "Match Image 1's upper eyelashes: medium greyish brown lash lines."


def test_unmeasured_features_are_skipped_with_a_reason():
    hidden = dict(eyes={"왼쪽": dict(state="uncertain"), "오른쪽": dict(state="uncertain")})
    sentences, eye_word, skipped = t.positive_sentences(("iris", "lashes"), hidden)
    assert sentences == [] and eye_word is None and len(skipped) == 2


def test_negative_only_for_errors_repeated_in_most_app_seeds():
    original = dict(colours=S_ORIGINAL)
    black = dict(eyes={k: eye([6, 3, 315], 0.1, [57, 25, 270], 0.7, 0) for k in ("왼쪽", "오른쪽")})
    same = dict(eyes={k: eye([44, 8, 43], 0.1, [67, 2, 40], 0.6, 0) for k in ("왼쪽", "오른쪽")})
    rows = [dict(seed=42, measured=dict(colours=black)), dict(seed=43, measured=dict(colours=black)),
            dict(seed=44, measured=dict(colours=same))]
    words, basis = t.repeated_errors(("iris", "lashes"), original, rows, (42, 43, 44))
    assert words == ["vivid saturated blue irises", "solid black upper eyelashes"] and set(basis) == {"iris", "lashes"}
    words, _ = t.repeated_errors(("iris", "lashes"), original, rows, (44,))          # 대상 seed에서는 맞게 나옴 → 네거티브 없음
    assert words == []


def test_change_swaps_the_eye_word_and_adds_sentences_after_the_hair_words():
    sections = dict(style="gnlbq4 style illustration.",
                    identity="Adult. Image 1: blue eyes; fair skin; short white hair. Keep face/colours, torso/limb thickness.",
                    scene="standing, in a park.")
    prepared = dict(prompt=" ".join(sections.values()), prompt_sections=sections, prompt_delivery={},
                    traits=[dict(name="eyes", text="blue eyes"), dict(name="hair", text="short white hair")])
    after = t.change(prepared, ["Match Image 1's irises: light grey."], "light grey eyes")
    assert after["prompt_sections"]["identity"] == ("Adult. Image 1: light grey eyes; fair skin; short white hair. "
                                                     "Match Image 1's irises: light grey. Keep face/colours, torso/limb thickness.")
    assert after["prompt"] == " ".join(after["prompt_sections"].values()) and "prompt_delivery" not in after
