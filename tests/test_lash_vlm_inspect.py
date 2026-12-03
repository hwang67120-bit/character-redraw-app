import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "style_checks"))
import lash_vlm_inspect as v  # noqa: E402


def test_prompt_does_not_name_defects_or_which_is_corrected():
    low = v.PROMPT.lower()
    for word in (
        "intru", "invad", "missing", "strand", "defect", "wrong", "error", "correct", "fix", "bleed", "blue", "black"
    ):
        assert word not in low, word


def test_jobs_pair_each_tile_with_its_characters_original(tmp_path):
    for name in ("panda-original", "panda-42-X", "panda-42-Y", "G43-original", "G43-43-X", "S-44-Y"):
        (tmp_path / f"{name}.png").write_bytes(b"")

    found = {name: (o.name, t.name) for name, o, t in v.jobs(tmp_path)}
    assert found == {"panda-42-X": ("panda-original.png", "panda-42-X.png"), "panda-42-Y": ("panda-original.png", "panda-42-Y.png"),
                     "G43-43-X": ("G43-original.png", "G43-43-X.png")}        # S는 원본 없음 → 건너뜀


def test_parse_maps_fields_to_korean_and_tolerates_extra_text():
    text = 'Sure:\n[{"item": "lash colour", "side": "screen_left", "region": "inner", "evidence": "dark", "undeterminable": false},' \
           ' {"item": "hidden", "side": "Screen_Right", "region": "sideways", "evidence": "hair", "undeterminable": true}, 3]\nDone.'
    rows, problem = v.parse(text)
    assert problem is None
    assert rows == [{"검출 항목": "lash colour", "화면 좌우": "화면 왼쪽", "구간": "눈머리", "근거": "dark", "판정 불가": False},
                    {"검출 항목": "hidden", "화면 좌우": "화면 오른쪽", "구간": "불명", "근거": "hair", "판정 불가": True}]


def test_parse_reports_unreadable_answers():
    assert v.parse("no json here") == ([], "json_array_not_found")
    assert v.parse("[{broken")[1] == "json_array_not_found"
    assert v.parse('[{"item": 1,}]')[1].startswith("json_error")
    assert v.parse("[]") == ([], None)
