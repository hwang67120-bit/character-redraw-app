"""머리 확대 측정·귀 검사·원본 참조 그림(3.2, D-260) — GPU 없이."""
from PIL import Image

from genai_lab.core import head_close_up as h
from genai_lab.core.style_redraw_inputs import trait_rows
from genai_lab.app.style_redraw_pipeline import reference_picture


def test_head_box_rule_and_point_sources():
    pose = dict(joints=[dict(joint_name="nose", x=100, y=100, detected=True), dict(joint_name="neck", x=100, y=150, detected=True),
                        dict(joint_name="right_eye", x=90, y=95, detected=True), dict(joint_name="left_eye", x=110, y=95, detected=True),
                        dict(joint_name="right_wrist", x=0, y=0, detected=True)])
    points = h.points_from_pose(pose)
    assert set(points) == {"nose", "neck", "right_eye", "left_eye"}
    assert h.head_box(points) == [32, 14, 167, 149]          # s = 52, 중심 (100, 81.8), 반변 67.6
    record = dict(
        state="observed", points=[[[100, 100], [100, 150]] + [[-1, -1]] * 12 + [[90, 95], [110, 95], [-1, -1]]]
    )
    assert h.points_from_record(record) == {
        "nose": (100.0, 100.0), "neck": (100.0, 150.0), "right_eye": (90.0, 95.0), "left_eye": (110.0, 95.0)
    }
    assert h.points_from_record(dict(state="unassessed")) == {} and h.head_box({}) is None


def test_close_up_words_exclude_braids_length_colour_and_repeat():
    head = {"braid": 0.66, "blunt_bangs": 0.55, "undercut": 0.78, "long_hair": 0.9, "pink_hair": 0.9, "scar": 0.76, "fang": 0.69,
            "spiked_hair": 0.8, "smile": 0.9}
    shapes, marks = h.gained_words(head, "short pink hair, spiked hair")
    assert shapes == ["undercut", "blunt_bangs"] and marks == ["scar", "fang"]
    assert h.ornament_kinds({"star_hair_ornament": 0.24}, {"crescent_hair_ornament": 0.64, "star_hair_ornament": 0.05}) == \
        ["crescent_hair_ornament", "star_hair_ornament"]


def test_generic_mark_dropped_when_place_tag_present():
    from genai_lab.core import head_close_up as h
    _, marks = h.gained_words({"scar": 0.76, "scar_on_face": 0.61, "mole": 0.7, "fang": 0.6}, "")
    assert marks == ["mole", "scar_on_face", "fang"]      # 점수순. P4: 'scar'가 목·가슴에 번짐 → 자리 태그만
    _, marks = h.gained_words({"mole": 0.7, "mole_under_eye": 0.55}, "")
    assert marks == ["mole_under_eye"]


def test_trait_rows_with_head_scores_and_without_is_unchanged():
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_style_redraw_inputs import features
    plain = {
        r["name"]: r
        for r in trait_rows(features(length="short_hair", colours=["blue_hair"]), {"star_hair_ornament": 0.24}, None)
    }
    assert plain["hair"]["text"] == "short blue hair, star hair ornament"
    rows = {r["name"]: r for r in trait_rows(features(length="short_hair", colours=["blue_hair"]), {"star_hair_ornament": 0.24}, None,
                                             head_scores={"braid": 0.66, "crescent_hair_ornament": 0.64, "fang": 0.69})}
    assert rows["hair"]["text"] == "short blue hair, crescent hair ornament, star hair ornament; fang"


def test_ear_check_flags_new_or_lost_kind_only():
    panda = h.ear_check({"mouse_ears": 0.29}, {"cat_ears": 0.85})
    assert panda["state"] == "changed" and panda["gained"] == ["cat_ears"] and panda["message"]
    assert h.ear_check({"sheep_ears": 0.80, "goat_ears": 0.42}, {"sheep_ears": 0.83, "goat_ears": 0.82})["state"] == "kept"
    assert h.ear_check({"cat_ears": 0.95}, {"cat_ears": 0.2})["lost"] == ["cat_ears"]


def test_reference_picture_only_when_the_canvas_shrank_the_original():
    big = Image.new("RGB", (936, 2048), "white")
    picture = reference_picture(big, (468, 1024))
    assert picture.size[0] % 16 == 0 and picture.size[1] % 16 == 0 and picture.size[0] * picture.size[1] <= 1024 * 1024
    assert picture.size == (688, 1504)
    assert reference_picture(Image.new("RGB", (400, 600)), (682, 1024)) is None
