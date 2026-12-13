"""genai_lab 계층 규칙: 화면(ui) → 흐름(app) → 계산(core) → 기반(infra). 아래 계층은 위 계층을 가져오지 않는다.

함수 안의 불러오기도 센다 — 화면이 없는 작업 프로세스에 화면 파일이 올라오는 일(12/06, test_logic_gui_direction)이
대개 함수 안의 불러오기로 생기기 때문이다. 시험 도구(experiments)는 앱 계층 어디에서도 가져오지 않는다.
"""
import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "genai_lab"
RANK = {"infra": 0, "core": 1, "app": 2, "ui": 3}
LAYERS = (*RANK, "experiments")

# 화면 계층 밖에서 Qt를 쓰는 곳: 저장소를 열 때만 QSettings를 가져온다(test_logic_gui_direction).
QT_OUTSIDE_UI = {"genai_lab.core.character_preferences"}


def module_name(path):
    """파일 경로 → 모듈 이름. 입력: genai_lab 아래 .py 경로. 반환: 'genai_lab.core.x' 같은 이름."""
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imports(path):
    """파일 하나가 가져오는 모듈 이름(함수 안 포함, 상대 경로는 풀어서). 반환: 집합."""
    name = module_name(path)
    package = name if path.name == "__init__.py" else name.rsplit(".", 1)[0]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[:len(package.split(".")) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)

    return found


def layer(module):
    """'genai_lab.core.x' → 'core'. 계층 밖이면 None."""
    parts = module.split(".")
    return parts[1] if len(parts) > 2 and parts[0] == "genai_lab" and parts[1] in LAYERS else None


FILES = sorted(PACKAGE.rglob("*.py"))
MODULES = {module_name(p) for p in FILES}


def owning_module(name):
    """'genai_lab.app.x.run' → 'genai_lab.app.x'(가져온 이름이 함수·값이면 그 모듈로 센다)."""
    while name not in MODULES and "." in name:
        name = name.rsplit(".", 1)[0]

    return name


EDGES = {(module_name(p), owning_module(target)) for p in FILES for target in imports(p) if layer(target)}


def test_every_module_sits_in_a_layer():
    loose = sorted(p.name for p in PACKAGE.glob("*.py"))
    assert loose == [], f"genai_lab 바로 아래 파일은 계층 폴더(ui·app·core·infra·experiments)로 옮긴다: {loose}"
    folders = sorted(p.name for p in PACKAGE.iterdir() if p.is_dir() and p.name != "__pycache__")
    assert folders == sorted(LAYERS)


def test_lower_layers_do_not_import_upper_layers():
    upward = sorted((source, target) for source, target in EDGES
                    if layer(source) in RANK and layer(target) in RANK and RANK[layer(target)] > RANK[layer(source)])
    assert upward == []


def test_app_layers_do_not_import_experiments():
    used = sorted((s, t) for s, t in EDGES if layer(t) == "experiments" and layer(s) != "experiments")
    assert used == []


@pytest.mark.parametrize("path", [p for p in FILES if layer(module_name(p)) not in ("ui", "experiments")],
                         ids=lambda p: str(p.relative_to(PACKAGE)))
def test_only_the_screen_layer_imports_qt(path):
    if module_name(path) in QT_OUTSIDE_UI:
        return
    assert not any(name.split(".")[0] == "PySide6" for name in imports(path))
