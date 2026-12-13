import json

import numpy as np
from PIL import Image

from genai_lab.experiments import body_class_dataset as bcd

OK = {"solo": 0.95, "1boy": 0.9, "upper_body": 0.6}


def test_clean_illustration_usable():
    assert bcd.judge(OK, (800, 1200), "남성") == ("usable", [], [])


def test_exclusion_reasons():
    cases = {
        "not_illustration": {**OK, "realistic": 0.7},
        "young_looking": {**OK, "child": 0.4},
        "exposure": {**OK, "nude": 0.6},
        "not_single_person": {**OK, "solo": 0.2},
        "torso_not_visible": {**OK, "portrait": 0.8},
    }
    for reason, scores in cases.items():
        state, reasons, _ = bcd.judge(scores, (800, 1200), "중성")
        assert state == "excluded" and reason in reasons, reason

    assert "too_small" in bcd.judge(OK, (300, 1200), "중성")[1]
    assert "young_looking" in bcd.judge({**OK, "chibi": 0.6}, (800, 1200), "중성")[1]


def test_folder_mismatch_is_review_not_exclusion():
    state, reasons, review = bcd.judge({"solo": 0.9, "1girl": 0.9}, (800, 1200), "남성")
    assert state == "usable" and review == ["male_folder_but_1girl"]


def test_duplicates_identical_and_resized():
    y, x = np.indices((256, 256))
    base = Image.fromarray(((np.sin(x / 20) + np.cos(y / 31)) * 60 + 128).astype(np.uint8)).convert("RGB")
    rows = [dict(path="a", sha256="x", ahash=bcd.average_hash(base)),
            dict(path="b", sha256="x", ahash=bcd.average_hash(base)),
            dict(path="c", sha256="y", ahash=bcd.average_hash(base.resize((32, 32))))]
    kinds = {(a, b): k for a, b, k, _ in bcd.find_duplicates(rows)}
    assert kinds[("a", "b")] == "identical" and ("a", "c") in kinds


def test_check_dataset_reports_without_touching_files(tmp_path):
    y, x = np.indices((768, 512))
    for folder, pattern in (("남성", x), ("중성", y)):                # 서로 다른 무늬(중복으로 잡히지 않게)
        (tmp_path / folder).mkdir()
        Image.fromarray((pattern % 256).astype(np.uint8)).convert("RGB").save(tmp_path / folder / "a.png")

    (tmp_path / "중성" / "broken.jpg").write_bytes(b"not an image")

    class Tagger:
        def analyze(self, image):
            class R:
                raw_general_scores = tuple(OK.items())

            return R()

    summary = bcd.check_dataset(tmp_path, tmp_path / "out", tagger=Tagger())
    assert summary["counts"]["남성"] == {"total": 1, "usable": 1}
    assert summary["counts"]["중성"] == {"total": 2, "usable": 1}
    assert summary["excluded_reasons"] == {"unreadable": 1}
    assert (tmp_path / "중성" / "broken.jpg").exists()          # 지우지 않음
    assert (tmp_path / "out" / "report.csv").exists()
    assert json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["counts"]["여성"]["total"] == 0
