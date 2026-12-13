"""얼굴 재검출은 여백만 제거하고 기존 좌표·몸·거절 조건을 보존해야 한다."""
import hashlib
import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from PIL import Image

from genai_lab.core.outfit_edit import canvas
from genai_lab.core.style_redraw_pose_input import canvas_layout, checked_content_box, recover_face_from_content
from genai_lab.app.style_redraw_pipeline import run_style_redraw


def record(score=0.1, count=1):
    return dict(person_count=count, joints=[dict(joint_name="left_wrist", x=123, y=456)],
                face_points=[[10, 10], [20, 10], [20, 20], [10, 20], [15, 15]], face_scores=[score] * 5)


class FaceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.image = canvas(Image.new("RGB", (768, 354), "black"))
        self.layout = canvas_layout((768, 354), self.image)
        self.calls = 0
        self.closed = 0

    def tearDown(self):
        self.image.close()

    def backend(self, image):
        self.calls += 1
        self.assertEqual(image.size, (768, 354))

        def close():
            self.closed += 1

        return SimpleNamespace(**dict(record(0.9), joints=[]), close=close)

    def test_mapping_and_body_and_pixels_preserved(self):
        original = record()
        pixels = self.image.tobytes()
        result = recover_face_from_content(self.image, self.backend, original, self.layout)
        self.assertEqual(result["face_points"][0], [10, 345])
        self.assertEqual(result["joints"], original["joints"])
        self.assertEqual(original["face_scores"], [0.1] * 5)
        self.assertEqual(result["face_recovery"]["state"], "recovered")
        self.assertEqual(self.image.tobytes(), pixels)
        self.assertEqual((self.calls, self.closed), (1, 1))

    def test_already_valid_face_does_not_retry(self):
        original = record(0.9)
        self.assertIs(recover_face_from_content(self.image, self.backend, original, self.layout), original)
        self.assertEqual(self.calls, 0)

    def test_person_count_is_not_relaxed(self):
        for count in (0, 2):
            original = record(count=count)
            self.assertIs(recover_face_from_content(self.image, self.backend, original, self.layout), original)

        self.assertEqual(self.calls, 0)

    def test_legacy_missing_layout_stays_unresolved(self):
        result = recover_face_from_content(self.image, self.backend, record(), None)
        self.assertEqual(result["face_scores"], [0.1] * 5)
        self.assertEqual(result["face_recovery"]["reason"], "no_layout_record")
        self.assertEqual(self.calls, 0)

    def test_no_padding_does_not_retry(self):
        im = Image.new("RGB", (768, 1024))
        result = recover_face_from_content(im, self.backend, record(), canvas_layout(im.size, im))
        self.assertEqual(result["face_recovery"]["reason"], "no_added_padding")
        self.assertEqual(self.calls, 0)

    def test_stale_layout_rejected(self):
        with self.assertRaises(ValueError):
            checked_content_box(self.image, dict(self.layout, rgb_sha256="old"))

        with self.assertRaises(ValueError):
            checked_content_box(self.image, dict(self.layout, content_box=[0, 0, 768, 354]))

    def test_non_white_padding_is_not_discarded(self):
        self.image.putpixel((0, 0), (0, 0, 0))
        with self.assertRaises(ValueError):
            checked_content_box(self.image, canvas_layout((768, 354), self.image))

    def test_multi_person_retry_or_low_score_never_accepted(self):
        for score, count in ((0.9, 2), (0.1, 1)):
            def backend(image):
                return SimpleNamespace(**dict(record(score, count), joints=[]), close=lambda: None)

            result = recover_face_from_content(self.image, backend, record(), self.layout)
            self.assertEqual(result["face_recovery"]["state"], "unresolved")
            self.assertEqual(result["face_scores"], [0.1] * 5)

    def test_out_of_bounds_face_rejected(self):
        def backend(image):
            value = record(0.9)
            value["face_points"][0] = [-10, 10]
            return SimpleNamespace(**dict(value, joints=[]), close=lambda: None)

        result = recover_face_from_content(self.image, backend, record(), self.layout)
        self.assertEqual(result["face_recovery"]["state"], "unresolved")

    def test_original_white_border_is_not_inferred_as_padding(self):
        source = Image.new("RGB", (768, 354), "white")
        source.putpixel((380, 100), (0, 0, 0))
        im = canvas(source)
        self.assertEqual(checked_content_box(im, canvas_layout(source.size, im)), (0, 335, 768, 689))

    def test_portrait_integer_rounding(self):
        source = Image.new("RGB", (333, 1000), "black")
        im = canvas(source)
        box = checked_content_box(im, canvas_layout(source.size, im))
        self.assertEqual(box, (214, 0, 554, 1024))

    def test_pipeline_writes_layout_before_pose_without_changing_canvas(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.png"
            Image.new("RGB", (768, 354), "black").save(source)
            runtime = SimpleNamespace(
                model_cache="unused", head_semantic_repo="unused", head_semantic_checkpoint="unused"
            )
            stages = []

            def run(stage, directory):
                stages.append(stage)
                if stage == "pose":
                    im = Image.open(directory / "character.png")
                    self.assertEqual(im.tobytes(), self.image.tobytes())
                    self.assertEqual(checked_content_box(im, json.loads((directory / "pose-input-layout.json").read_text())),
                                     (0, 335, 768, 689))
                    (directory / "pose.json").write_text("{}")
                else:
                    self.assertEqual(stage, "prepare")
                    (directory / "prepare.json").write_text(
                        json.dumps(dict(state="refused", code="test_stop", message="CPU 시험"))
                    )

                return 0

            result = run_style_redraw(source, root / "run", runtime, run=run, adult_confirmed=True)
            self.assertEqual(result["code"], "test_stop")
            self.assertEqual(stages, ["pose", "prepare"])


if __name__ == "__main__":
    unittest.main()
