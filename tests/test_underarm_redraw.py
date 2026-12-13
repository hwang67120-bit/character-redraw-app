import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from genai_lab.experiments import androgynous_batch as ab
from genai_lab.experiments import underarm_redraw as ua


def pose(right_elbow=(74, 322), left_elbow=(945, 338)):
    """5017(손 머리 뒤)의 C 관절. OpenPose 순서: 2 오른어깨, 3 오른팔꿈치, 5 왼어깨, 6 왼팔꿈치."""
    points = np.zeros((18, 2), np.float32)
    points[2], points[3], points[5], points[6] = (316, 547), right_elbow, (696, 544), left_elbow
    return points, np.full(18, 0.9, np.float32)



class FakePipe:
    """use_loras가 부르는 set_adapters만 기록한다."""
    def __init__(self):
        self.adapters = []

    def set_adapters(self, names, adapter_weights):
        self.adapters.append((list(names), list(adapter_weights)))

class UnderarmRegionTests(unittest.TestCase):
    def test_raised_arms_find_both_underarms_near_5017_hair(self):
        regions = ua.underarm_regions(*pose())
        self.assertEqual([r[0] for r in regions], ["right", "left"])
        (rx, ry), (lx, ly) = regions[0][1], regions[1][1]
        self.assertLess(abs(rx - 265) + abs(ry - 595), 30)                # 5017 털 중심 약 (265, 595)
        self.assertLess(abs(lx - 765) + abs(ly - 595), 40)                # 약 (765, 595)

    def test_lowered_arm_is_skipped_and_both_down_is_refused(self):
        regions = ua.underarm_regions(*pose(left_elbow=(760, 900)))
        self.assertEqual([r[0] for r in regions], ["right"])
        with self.assertRaises(ValueError):
            ua.underarm_grid(*pose(right_elbow=(250, 900), left_elbow=(760, 900)), 1024, 1360)

        points, scores = pose()
        scores[5] = 0.1
        with self.assertRaises(ValueError):
            ua.underarm_regions(points, scores)

    def test_grid_covers_only_the_underarms(self):
        grid, record = ua.underarm_grid(*pose(), 1024, 1360)
        self.assertEqual(grid.shape, (85, 64))
        self.assertEqual(grid[604 // 16, 268 // 16], 1.0)                  # 오른 겨드랑이 중심
        self.assertEqual(grid[601 // 16, 746 // 16], 1.0)
        self.assertEqual(grid[700 // 16, 512 // 16], 0.0)                  # 가슴 가운데는 건드리지 않음
        self.assertEqual(grid[300 // 16, 512 // 16], 0.0)                  # 얼굴
        self.assertEqual(record["cells"], int(grid.sum()))
        self.assertNotIn("hair", ua.PROMPT)                                  # 1판 'hairless'가 털을 불렀다

    def test_clean_removes_dark_strokes_inside_underarm_only(self):
        px = np.full((1360, 1024, 3), (200, 205, 200), np.uint8)             # 회색 배경
        px[400:900, 150:900] = (225, 180, 160)                               # 피부
        for k in range(6):                                                    # 겨드랑이 안 털 선
            px[570 + 8 * k:572 + 8 * k, 235:300] = (60, 50, 50)

        px[850:852, 400:600] = (60, 50, 50)                                   # 영역 밖 어두운 선(그대로)
        out, record = ua.clean_underarms(Image.fromarray(px), *pose())
        o = np.asarray(out).astype(int)
        self.assertGreater(record["hair_pixels"], 300)
        self.assertLess(abs(o[586, 268] - np.array([225, 180, 160])).max(), 20)   # 털 자리 ≈ 피부
        self.assertEqual(o[851, 500].tolist(), [60, 50, 50])
        self.assertEqual(o[100, 100].tolist(), [200, 205, 200])


class UnderarmStageTests(unittest.TestCase):
    def test_stage_adds_named_results_and_returns_to_redrawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            folder = work / "chars" / "orig-5017-abcd"
            folder.mkdir(parents=True)
            points, scores = pose()
            np.savez(folder / "C-pose.npz", points=points[None], scores=scores[None], size=np.array([1024, 1360]))
            Image.new("RGB", (1024, 1360), (200, 170, 150)).save(folder / "redraw-050-7.png")
            ab.advance(folder, dict(id="orig-5017-abcd", c_measure={"person": 0}, redraw={"050-7": {}}, scores={}),
                       "awaiting_judgment")
            calls = []

            def fake(pipe, image, pts, scs, seed, strength, cleaned=None):
                calls.append((seed, strength, tuple(pts[2]), cleaned is not None))
                return image, dict(strength=strength)

            original_config, original_redraw = ab.config, ua.redraw_underarms
            ab.config = lambda work, gpu=False: {}
            ua.redraw_underarms = fake
            try:
                with self.assertRaises(SystemExit):
                    ab.stage_gpu_underarm(work, [], "050-7", pipe=FakePipe())

                result = ab.stage_gpu_underarm(work, ["orig-5017"], "050-7", pipe=FakePipe())
            finally:
                ab.config, ua.redraw_underarms = original_config, original_redraw

            self.assertEqual(result["underarm"], ["orig-5017-abcd"])
            self.assertEqual(calls, [(7, 0.25, (316.0, 547.0), True), (7, 0.5, (316.0, 547.0), True)])
            state = ab.read_json(folder / ab.STATE)
            self.assertEqual(state["stage"], "redrawn")
            self.assertEqual(sorted(state["redraw"]), ["050-7", "050-7-ua025-7", "050-7-ua050-7", "050-7-uacpu"])
            self.assertTrue((folder / "redraw-050-7-uacpu.png").exists())


    def test_collected_character_is_rejudged_and_old_item_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            folder = work / "chars" / "orig-5011-abcd"
            folder.mkdir(parents=True)
            points, scores = pose()
            np.savez(folder / "C-pose.npz", points=points[None], scores=scores[None], size=np.array([1024, 1360]))
            Image.new("RGB", (1024, 1360), (200, 170, 150)).save(folder / "redraw-050-7.png")
            first = dict(passed=["050-7"], by="user")
            ab.advance(folder, dict(id="orig-5011-abcd", source="s.png", source_sha256="x", c_measure={"person": 0},
                                    redraw={"050-7": {}}, scores={}, judgment=first), "collected")
            dataset = work / "dataset"
            dataset.mkdir()
            for suffix in (".png", ".txt", ".json"):
                (dataset / f"orig-5011-abcd-050-7{suffix}").write_bytes(b"old")

            original_config, original_redraw = ab.config, ua.redraw_underarms
            ab.config = lambda work, gpu=False: {}
            ua.redraw_underarms = lambda pipe, image, pts, scs, seed, strength, cleaned=None: (image, {})
            try:
                result = ab.stage_gpu_underarm(work, ["orig-5011"], "050-7", pipe=FakePipe())
            finally:
                ab.config, ua.redraw_underarms = original_config, original_redraw

            self.assertEqual(result["underarm"], ["orig-5011-abcd"])
            state = ab.read_json(folder / ab.STATE)
            self.assertEqual((state["stage"], state["previous_judgments"]), ("redrawn", [first]))
            self.assertNotIn("judgment", state)
            ab.advance(folder, state, "awaiting_judgment")
            ab.stage_judge(work, ["orig-5011:050-7-ua050-7"], [])
            ab.stage_collect(work)
            self.assertTrue((dataset / "orig-5011-abcd-050-7-ua050-7.png").exists())
            self.assertFalse((dataset / "orig-5011-abcd-050-7.png").exists())
            self.assertTrue((dataset / "replaced" / "orig-5011-abcd-050-7.png").exists())
            self.assertEqual(ab.read_json(dataset / "replaced" / "orig-5011-abcd-050-7.replaced.json")["replaced_by"],
                             "orig-5011-abcd-050-7-ua050-7")


class AndrogynousLoraBatchTests(unittest.TestCase):
    CFG = dict(lora_sha256="style", androgynous_lora_weight=1.0,
               androgynous_loras={"s400": dict(path="a", sha256="A"), "s1000": dict(path="b", sha256="B")})

    def test_originals_alternate_by_seed_and_record_the_choice(self):
        pipe = FakePipe()
        rec = ab.use_loras(pipe, self.CFG, dict(id="orig-5042-x", original=dict(seed=5042)))
        self.assertEqual((rec["androgynous"], rec["androgynous_sha256"]), ("s400", "A"))
        self.assertEqual(pipe.adapters[-1], (["style", "andro_s400"], [1.0, 1.0]))
        self.assertEqual(ab.androgynous_choice(self.CFG, dict(id="orig-5043-x", original=dict(seed=5043))), "s1000")
        self.assertIn(ab.androgynous_choice(self.CFG, dict(id="N99-abc")), ("s400", "s1000"))      # 외부 그림은 id 해시
        self.assertEqual(ab.use_loras(pipe, {}, dict(id="x"))["androgynous"], None)                # 설정 없으면 그림체만
        self.assertEqual(pipe.adapters[-1], (["style"], [1.0]))

    def test_made_from_names_underarm_and_lora(self):
        state = dict(c=dict(loras=dict(androgynous="s1000")))
        self.assertEqual(ab.made_from_text(state, "050-7-ua050-7"),
                         "chest_patch_flow + redraw_chest + underarm_redraw + androgynous_lora_s1000")
        self.assertEqual(ab.made_from_text({}, "050-42"), "chest_patch_flow + redraw_chest")

    def test_auto_underarm_only_when_hair_is_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            points, scores = pose()
            np.savez(folder / "C-pose.npz", points=points[None], scores=scores[None], size=np.array([1024, 1360]))
            for name in ("050-7", "050-42"):
                Image.new("RGB", (1024, 1360), (200, 170, 150)).save(folder / f"redraw-{name}.png")

            state = dict(id="orig-5044-x", c_measure={"person": 0})
            counts = iter([ua.HAIR_AUTO_MIN + 500, ua.HAIR_AUTO_MIN - 500])
            original_clean, original_redraw = ua.clean_underarms, ua.redraw_underarms
            ua.clean_underarms = lambda image, p, s: (image, dict(hair_pixels=next(counts)))
            ua.redraw_underarms = lambda pipe, image, p, s, seed, strength, cleaned=None: (
                image, dict(strength=strength)
            )
            try:
                out = ab.auto_underarm(FakePipe(), folder, state, ["050-7", "050-42"])
            finally:
                ua.clean_underarms, ua.redraw_underarms = original_clean, original_redraw

            self.assertEqual(list(out), ["050-7-ua050-7"])                    # 털 없는 050-42는 건너뜀
            self.assertTrue(out["050-7-ua050-7"]["auto"])
            self.assertTrue((folder / "redraw-050-7-ua050-7.png").exists())
            self.assertGreater(ua.HAIR_AUTO_MIN, 1968)                           # 보정본의 접힘선(최대 1,968픽셀)은 건드리지 않음
            self.assertLess(ua.HAIR_AUTO_MIN, 2806)                              # 털 있는 결과(최소 2,806픽셀)는 잡음

if __name__ == "__main__":
    unittest.main()
