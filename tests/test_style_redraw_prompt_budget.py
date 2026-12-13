"""지시 축약 후 참조 역할, 자유 문장, 반복 보정의 보존 계약."""
import pytest
from genai_lab.core.style_redraw_prompt import (
    compact_flux_prompt, compact_scene, corrected_rejection_prompt,
    automatic_correction_prompt, BACKGROUND_DETAIL_V8, UPPER_SCENE_FRAMING,
)
from genai_lab.core.style_redraw_flux import STYLE, STYLE_LORA_TRIGGER, UPPER_FRAMING


def prepared():
    plan = compact_flux_prompt(
        [dict(name="eyes", text="green eyes"), dict(name="hair", text="long silver hair")],
        True, ["ears"], "standing beside a window", {"ears": "cat ears"},
        UPPER_FRAMING, "female", ["white shirt", "black vest"])
    return dict(prompt=plan["prompt"], prompt_sections=plan["sections"],
                prompt_format_version=plan["format_version"], framing=UPPER_FRAMING)


def test_fixed_style_identity_reference_roles_and_anatomy_are_retained():
    p = prepared()
    assert p["prompt_sections"]["style"] == f"{STYLE_LORA_TRIGGER} {STYLE}."
    for text in ("green eyes", "long silver hair", "cat ears", "Image 2 clothes only",
                 "white shirt", "black vest", "no legs", "one elbow", "excluding hands",
                 "picture plane", "foreshortening", "rounded shoulder cap", "natural occlusion"):
        assert text in p["prompt"]


def test_exact_background_and_light_are_compacted_without_palette_leak():
    scene = (BACKGROUND_DETAIL_V8 + " Lighting: hard direct light with crisp cast shadows. "
             "Color design: muted, desaturated colours with a few small vivid accents in the background and lighting only. "
             + UPPER_SCENE_FRAMING)
    plan = compact_flux_prompt([], scene=scene, shot=UPPER_FRAMING)
    assert plan["prompt"].count("hard direct light with crisp cast shadows") == 1
    assert "Background/light only: muted, desaturated colours" in plan["prompt"]
    assert "all surfaces crisp without blur or haze" in plan["prompt"]
    assert UPPER_SCENE_FRAMING not in plan["sections"]["scene"]


def test_custom_lighting_and_unmatched_framing_are_not_removed():
    text = "Lighting: soft violet rim light. Keep the unusual spiral sleeve."
    assert compact_scene(text) == text
    assert UPPER_SCENE_FRAMING in compact_scene(UPPER_SCENE_FRAMING, "Full-body shot")


@pytest.mark.parametrize("shot,expected", [
    (UPPER_FRAMING, "head-to-waist crop, no legs"),
    ("Cowboy shot", "head-to-mid-thigh crop, no lower legs or feet"),
    ("Full-body shot", "full body and hands inside the canvas")])
def test_scene_crop_is_not_expanded_to_fit_limbs(shot, expected):
    plan = compact_flux_prompt([], scene="raise one hand", shot=shot)
    assert expected in plan["prompt"]


def test_missing_items_are_kept_with_correct_reference_and_only_duplicates_removed():
    p = prepared()
    result = automatic_correction_prompt(p, ["green_eyes", "long_hair", "green_eyes"],
                                        ["white_shirt", "black_vest", "white_shirt"])
    assert result.startswith(p["prompt"])
    added = result[len(p["prompt"]):]
    assert "image 1 features; show clearly: green eyes, long hair." in added
    assert "image 2 outfit items clearly: white shirt, black vest." in added


def test_legacy_correction_uses_original_contract():
    from genai_lab.core.identity_autofix import fixed_prompt, garment_fix_sentence
    p = dict(prompt="Keep the same face, pose and scene.", prompt_format_version=3)
    expected = fixed_prompt(p["prompt"], ["green_eyes"])
    sentence = garment_fix_sentence(["white_shirt"])
    expected = expected.replace("Keep the same face,", sentence + "Keep the same face,", 1)
    assert automatic_correction_prompt(p, ["green_eyes"], ["white_shirt"]) == expected


def test_repeated_feedback_keeps_sections_version_and_prior_instruction():
    p = prepared()
    p["prompt_delivery"] = {"stale": True}
    first = corrected_rejection_prompt(p, "Repair the overlapping fingers.", anatomy=True)
    again = corrected_rejection_prompt(first, "Repair the overlapping fingers.", anatomy=True)
    assert again["prompt"] == first["prompt"]
    result = corrected_rejection_prompt(again, "Keep the white sleeve.", anatomy=True)
    assert result["prompt_format_version"] == p["prompt_format_version"]
    assert result["prompt"] == " ".join(result["prompt_sections"].values())
    assert result["prompt"].count("Repair the overlapping fingers.") == 1
    assert "Keep the white sleeve." in result["prompt"]
    assert "prompt_delivery" not in result
    for key in ("style", "identity", "garment", "framing", "scene"):
        assert result["prompt_sections"][key] == p["prompt_sections"][key]


def test_long_free_text_is_not_silently_cut():
    text = "Keep the unusual spiral sleeve. " * 1000
    assert compact_scene(text) == text.strip()
    assert text.strip() in corrected_rejection_prompt(prepared(), text)["prompt"]


def test_full_body_camera_margin_does_not_expand_upper_body_input():
    from genai_lab.core.style_redraw_prompt import compact_flux_prompt
    from genai_lab.core.style_redraw_flux import FULL_BODY_FRAMING, UPPER_FRAMING
    full = compact_flux_prompt([], scene="standing calmly", shot=FULL_BODY_FRAMING)
    upper = compact_flux_prompt([], scene="standing calmly", shot=UPPER_FRAMING)
    assert "both feet and space below the soles" in full["sections"]["framing"]
    assert "no legs" in upper["sections"]["framing"]
    assert "both feet" not in upper["prompt"]
