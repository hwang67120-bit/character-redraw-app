"""성별 확인이 체격 측정으로 둔갑하거나 의상 조건에 원본 체격이 빠지는 회귀 방지."""
import pytest
from genai_lab.core.style_redraw_inputs import trait_rows
from genai_lab.core.style_redraw_prompt import compact_flux_prompt, automatic_correction_prompt


@pytest.mark.parametrize("gender", ["male", "female", None])
@pytest.mark.parametrize("with_garment", [False, True])
def test_body_preservation_is_gender_independent_and_reaches_correction(gender, with_garment):
    traits = trait_rows({}, {}, gender)
    by_name = {row["name"]: row for row in traits}
    assert by_name["build"]["status"] == "unmeasured"
    assert not by_name["build"]["text"]
    plan = compact_flux_prompt(traits, with_garment=with_garment, gender=gender)
    assert "Masculine" not in plan["prompt"]
    assert "broad shoulders" not in plan["prompt"]
    assert "slender" not in plan["prompt"]  # 전 캐릭터를 슬렌더로 바꾸지 않는다.
    assert "Image 1:" in plan["sections"]["identity"]
    assert "neck/shoulder width" in plan["sections"]["identity"]
    assert "torso/limb thickness" in plan["sections"]["identity"]
    assert "musculature" not in plan["prompt"]
    if with_garment:
        assert "ignore the mannequin's build" in plan["prompt"]          # 마네킹 체형(과 3.0부터 자세·다리·발)을 따르지 않음

    prepared = dict(prompt=plan["prompt"], prompt_format_version=plan["format_version"])
    corrected = automatic_correction_prompt(prepared, ["blue_hair"], ["shorts"])
    assert plan["sections"]["identity"] in corrected
    assert "shorts" in corrected


@pytest.mark.parametrize("gender", ["male", "female", None])
def test_confirmed_feminine_build_survives_prompt_and_correction(gender):
    traits = trait_rows({}, {}, gender, "feminine_slender")
    build = next(row for row in traits if row["name"] == "build")
    assert build["status"] == "user_confirmed"
    plan = compact_flux_prompt(traits, gender=gender, with_garment=True)
    assert build["text"] in plan["prompt"]
    assert ("Adult man, no makeup." in plan["prompt"]) == (gender == "male")
    corrected = automatic_correction_prompt(
        dict(prompt=plan["prompt"], prompt_format_version=plan["format_version"]), [], ["shorts"]
    )
    assert build["text"] in corrected
    if gender == "male":
        assert "Adult man, no makeup." in corrected
        assert "Adult woman" not in corrected


def test_invalid_build_is_rejected_without_generation(tmp_path):
    from genai_lab.app.style_redraw_pipeline import run_style_redraw
    with pytest.raises(ValueError, match="확정 체형"):
        run_style_redraw(tmp_path / "missing.png", tmp_path / "run", confirmed_body_build="guess", adult_confirmed=True)

    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("profile", [None, "slender", "feminine_slender"])
def test_body_contract_keeps_gender_and_records_source(profile):
    from genai_lab.core.style_redraw_quality import source_body_contract
    rows = trait_rows({}, {}, "male", profile)
    plan = compact_flux_prompt(rows, gender="male", with_garment=True)
    contract = source_body_contract(rows, {"muscular": .01}, "a" * 64, plan["sections"]["identity"])
    assert "Adult man, no makeup." in contract["instruction"]
    assert contract["profile"] == profile
    assert contract["source_role"] == "character_image_1"
    assert contract["source_sha256"] == "a" * 64
    assert set(contract["dimensions"].values()) == {"unmeasured"}
    assert contract["source_state"] == ("user_confirmed" if profile else "unmeasured")


def test_body_confirmation_cannot_disappear_before_generation():
    from genai_lab.core.style_redraw_quality import source_body_contract
    rows = trait_rows({}, {}, "male", "slender")
    with pytest.raises(ValueError, match="전달되지"):
        source_body_contract(rows, {"muscular": .01}, "a" * 64, "Adult man, no makeup.")


def test_body_tags_are_review_evidence_never_geometry_or_automatic_pass():
    from genai_lab.core.style_redraw_quality import diagnose_body_preservation
    body = {"source_tag_scores": {"muscular": .01, "abs": .9}, "source_state": "user_confirmed"}
    result = diagnose_body_preservation(body, {"muscular": .99, "abs": .99, "large_breasts": .99})
    assert result["emphasis_increase_suspected"] == ["muscular"]
    assert "large_breasts" not in result["observations"]  # 원본에 없으면 0이 아니라 '모름'이다
    assert set(result["dimensions"].values()) == {"unassessed"}
    assert result["automatic_pass"] is False
    assert result["user_quality_approved"] is False
    no_evidence = diagnose_body_preservation(None, {"1boy": .9})
    assert no_evidence["state"] == "user_review_required"
    assert no_evidence["observations"] == {}
    assert no_evidence["automatic_pass"] is False
