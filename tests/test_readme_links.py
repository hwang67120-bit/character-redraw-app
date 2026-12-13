"""README의 코드 링크가 실제 구현을 가리키는지 본다.

README 표는 `[`함수`](파일#L시작-L끝)`으로 구현 위치를 보여 준다. 코드를 고쳐 줄이 밀리면 링크가 엉뚱한 곳을 가리키므로,
링크 줄 범위가 그 이름의 정의(함수·클래스·상수) 범위와 같은지 확인한다. 어긋나면 README의 줄 번호를 고친다.
"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
CODE_LINK = re.compile(r"\[`(\w+)`\]\(([^)#\s]+\.py)#L(\d+)(?:-L(\d+))?\)")


def definition_span(path, name):
    """파일 안에서 이름이 정의된 줄 범위. 입력: 파일 경로, 이름. 반환: (시작, 끝) 또는 None."""
    for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return min([node.lineno] + [d.lineno for d in node.decorator_list]), node.end_lineno
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.lineno, node.end_lineno

    return None


def test_readme_has_code_links():
    assert len(CODE_LINK.findall(README)) >= 40


def test_code_links_point_at_their_definitions():
    wrong = []
    for name, path, start, end in CODE_LINK.findall(README):
        linked = (int(start), int(end or start))
        actual = definition_span(path, name)
        if actual != linked:
            wrong.append(f"{name} {path}: README {linked}, 코드 {actual}")

    assert wrong == []


def test_relative_links_exist():
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", README)
    missing = sorted({t for t in targets if not t.startswith("http") and not (ROOT / t).exists()})
    assert missing == []
