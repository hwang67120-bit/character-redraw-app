"""의상 그림 속 '반대 성별' 착용자·마네킹 경고(2026-11-19). 막지 않고 알린다. 작업 프로세스와 작업실 화면이 같은 규칙을 쓴다.

근거: 같은 캐릭터·seed·문장에서 여성 모델·마네킹이 입은 의상 사진은 그 몸을 결과로 옮겼고(남성·중성 캐릭터에 가슴 볼륨),
옷만 있는 사진은 원본 몸을 따랐다(no-mannequin-garments-20261119, T03·T04×N1). 남자 캐릭터가 입은 의상(G01)은 남자 캐릭터에게
문제를 만들지 않았다(direct-outfits-five-20261117). 일반 의상 사진은 대부분 사람·마네킹이 입고 있어, 모든 착용자에 경고하면 의미가
없다(사용자 11/19) → 착용자 성별이 캐릭터와 반대일 때만 알린다.

판단:
- 착용자 있음: 의상 그림 태그 no_humans < 0.5 ('mannequin' 태그는 흉상 마네킹 0.00·드레스폼 0.31로 약해 쓰지 않음.
  no_humans는 옷만 찍은 그림 0.87~0.97 / 착용자 있는 그림 0.00~0.10)
- 착용자 성별: 1girl ≥ 0.5이고 1boy < 0.5면 여성, 반대면 남성, 그 밖은 모름 (측정: 여성 모델·마네킹 0.84~0.97, 남자 캐릭터 1boy 0.96)
- 캐릭터 성별: 사용자가 확인한 값(캐릭터 기억)을 먼저, 없으면 캐릭터 그림 태그 추정. 태그는 중성 캐릭터를 여성으로 읽을 수 있다
  (T05 1girl 0.99) — 중성 캐릭터는 성별을 확인해 두어야 경고가 맞게 뜬다(D-198 사용자 확인값 우선).
둘 중 하나라도 모르면 경고하지 않는다.
"""
from pathlib import Path

GARMENT_WEARER_MESSAGE = ("의상 그림에 캐릭터와 다른 성별의 사람이나 마네킹이 옷을 입고 있습니다. 그 몸(가슴·허리 모양 등)이 결과에 "
                          "옮겨올 수 있습니다. 옷만 찍은 그림이나 같은 성별이 입은 그림을 쓰면 원본 체형이 더 잘 유지됩니다.")
GARMENT_NO_HUMANS_MIN = 0.5
GENDER_TAG_MIN = 0.5


def gender_from_tags(scores):
    """태그 점수 → 'male' | 'female' | None. 둘 다 높거나 둘 다 낮으면 모름."""
    scores = scores or {}
    boy = float(scores.get("1boy", 0.0)) >= GENDER_TAG_MIN
    girl = float(scores.get("1girl", 0.0)) >= GENDER_TAG_MIN
    return "male" if boy and not girl else "female" if girl and not boy else None


def garment_wearer_warning(garment_scores, character_gender=None):
    """의상 태그 점수와 캐릭터 성별('male'·'female', 그 밖은 모름) → 경고 목록(없으면 빈 목록)."""
    if garment_scores is None or character_gender not in ("male", "female"):
        return []
    if float(garment_scores.get("no_humans", 0.0)) >= GARMENT_NO_HUMANS_MIN:
        return []

    wearer = gender_from_tags(garment_scores)
    if wearer is None or wearer == character_gender:
        return []

    return [dict(code="garment_wearer", message=GARMENT_WEARER_MESSAGE, wearer=wearer, character=character_gender)]


def check_garment_file(path, model_cache=None, character_path=None, confirmed_gender=None):
    """의상(과 필요하면 캐릭터) 그림을 CPU 태그 분석기로 읽어 경고 목록을 돌려준다. 분석기는 쓰고 바로 닫는다.
    confirmed_gender가 없으면 캐릭터 그림 태그로 성별을 추정한다(경고 판단에만 쓰고 생성 문장에는 쓰지 않음)."""
    from PIL import Image
    from genai_lab.core.clothing_analysis import ClothingDesignAnalysisSettings, WdTagSession
    settings = (ClothingDesignAnalysisSettings(cache_dir=Path(model_cache), local_files_only=True) if model_cache
                else ClothingDesignAnalysisSettings(local_files_only=True))
    with WdTagSession(settings) as tagger:
        with Image.open(path) as image:
            scores = dict(tagger.analyze(image.convert("RGB")).raw_general_scores)

        gender = confirmed_gender if confirmed_gender in ("male", "female") else None
        if gender is None and character_path:
            with Image.open(character_path) as image:
                gender = gender_from_tags(dict(tagger.analyze(image.convert("RGB")).raw_general_scores))

    return garment_wearer_warning(scores, gender)
