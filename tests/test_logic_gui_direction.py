"""로직 파일이 화면 파일을 끌어오지 않는지 본다.

12/06 실제 생성 기록에서, 화면이 없는 그리기 작업 프로세스에 화면 파일 studio_controller가 올라와 있었다.
원인은 태그 점수로 성별·동물 부위를 추정하는 계산 함수가 화면 파일 안에 있었던 것 — 계산은 character_features로 옮겼다.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "genai_lab"
SCREEN = "genai_lab.ui.studio_controller"
LOGIC = ("core/character_features", "core/identity_anchors", "core/style_redraw_flux", "app/workers/style_redraw_worker")


def imported(name):
    """파일 하나가 끌어오는 모듈 이름(함수 안의 불러오기 포함). 입력: genai_lab 아래 경로(확장자 없이). 반환: 집합."""
    found = set()
    for node in ast.walk(ast.parse((ROOT / f"{name}.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)

    return found


@pytest.mark.parametrize("name", LOGIC)
def test_logic_file_does_not_import_the_screen_file(name):
    assert SCREEN not in imported(name)


def test_guess_rules_are_unchanged():
    from genai_lab.core.character_features import guessed_body_parts, guessed_gender
    assert guessed_gender({"character_scores": {"1boy": 0.6, "1girl": 0.88}}) == "female"
    assert guessed_gender({"character_scores": {"1boy": 0.7, "1girl": 0.2}}) == "male"
    assert guessed_gender({"character_scores": {"1boy": 0.49, "1girl": 0.3}}) == "unspecified"
    assert guessed_gender({}) == "unspecified"
    scores = {"cat_ears": 0.9, "fox_tail": 0.5, "wings": 0.49, "pointy_ears": 0.95, "ponytail": 0.9, "wing_collar": 0.9}
    assert guessed_body_parts({"character_scores": scores}) == ("ears", "tail")
    assert guessed_body_parts({"character_scores": {"pointy_ears": 0.9, "fake_animal_ears": 0.9}}) == ()
    assert guessed_body_parts({}) == ()


def test_preferences_file_loads_qt_only_when_it_opens_the_store():
    """새 프로세스에서 불러오기만 하면 Qt가 올라오지 않는다(이미 Qt를 올린 시험 프로세스에서는 볼 수 없어 따로 띄운다)."""
    import subprocess
    import sys
    code = ("import sys; import genai_lab.core.character_preferences, genai_lab.core.onepass_gender; "
            "print(sorted(n for n in sys.modules if n.split('.')[0] == 'PySide6'))")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_screen_uses_the_same_functions():
    from genai_lab.core import character_features
    from genai_lab.ui import studio_controller
    assert studio_controller.guessed_body_parts is character_features.guessed_body_parts
    assert studio_controller.guessed_gender is character_features.guessed_gender
