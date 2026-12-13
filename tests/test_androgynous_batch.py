import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from genai_lab.experiments import androgynous_batch as ab


def person(cx=512, sw=300, torso=420, top=400, elbow_out=0.6, wrist_y=None):
    """OpenPose 18점 한 사람. elbow_out = 팔꿈치가 몸 옆선에서 떨어진 정도(어깨 폭 비율)."""
    p = np.zeros((18, 2), np.float32)
    s = np.full(18, 0.9, np.float32)
    p[2], p[5] = (cx - sw / 2, top), (cx + sw / 2, top)
    p[8], p[11] = (cx - sw / 3, top + torso), (cx + sw / 3, top + torso)
    ey = top + torso * 0.5
    for sh, el, wr, hip, side in ((2, 3, 4, 8, -1), (5, 6, 7, 11, 1)):
        side_x = p[sh][0] + 0.5 * (p[hip][0] - p[sh][0])
        p[el] = (side_x + side * elbow_out * sw, ey)
        p[wr] = (p[el][0], wrist_y if wrist_y is not None else ey + 150)

    return p, s


class AndrogynousBatchTests(unittest.TestCase):
    def test_main_person_ignores_off_centre_and_small_figures(self):
        big, sb = person(cx=520, sw=300)
        card, sc = person(cx=100, sw=500)              # 화면 가장자리(배경 카드)
        small, ss = person(cx=500, sw=80)
        points, scores = np.stack([card, small, big]), np.stack([sc, ss, sb])
        self.assertEqual(ab.main_person(points, scores, 1024), 2)
        scores[2][5] = 0.1
        self.assertEqual(ab.main_person(points, scores, 1024), 1)

    def test_measure_accepts_open_arms_and_rejects_known_failures(self):
        size = np.array([1024, 1360])
        ok, reasons, m = ab.measure(*[x[None] for x in person()], size, ab.MIN_ARM_GAP)
        self.assertTrue(ok, reasons)
        self.assertGreater(min(m["arm_gap"]), 0.45)
        ok, reasons, _ = ab.measure(*[x[None] for x in person(elbow_out=0.1)], size, ab.MIN_ARM_GAP)
        self.assertIn("arm_close_to_torso", reasons)                     # N35·N16
        ok, reasons, _ = ab.measure(*[x[None] for x in person(sw=90, torso=200)], size, ab.MIN_ARM_GAP)
        self.assertIn("upper_body_too_small", reasons)                   # N01·T01
        ok, reasons, _ = ab.measure(*[x[None] for x in person(wrist_y=520)], size, ab.MIN_ARM_GAP)
        p, s = person(wrist_y=520)
        p[4] = (512, 520)                                                # 손목이 가슴 한가운데
        ok, reasons, _ = ab.measure(p[None], s[None], size, ab.MIN_ARM_GAP)
        self.assertIn("hand_over_chest", reasons)                        # N23 원본
        ok, reasons, _ = ab.measure(np.zeros((0, 18, 2)), np.zeros((0, 18)), size, ab.MIN_ARM_GAP)
        self.assertEqual(reasons, ["no_main_person"])

    def test_flags_follow_provisional_rules(self):
        self.assertTrue(ab.flags(dict(flat_chest=0.3, medium_breasts=0.01, cleavage=0.01, nipples=0.0))["candidate"])
        self.assertFalse(ab.flags(dict(flat_chest=0.1, medium_breasts=0.01, cleavage=0.01, nipples=0.0))["candidate"])
        f = ab.flags(dict(flat_chest=0.5, medium_breasts=0.01, cleavage=0.01, nipples=0.8))
        self.assertTrue(f["exposure"])
        self.assertFalse(f["candidate"])

    def test_sheet_judge_collect_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m.png", garment_image="g.png", pose_python="py", pose_models="pm",
                                          redraw=[[0.5, 7], [0.25, 7]]))
            folder = work / "chars" / "abc-12345678"
            folder.mkdir(parents=True)
            for name in ("C", "patch", "redraw-050-7", "redraw-025-7"):
                Image.new("RGB", (64, 64), (200, 180, 170)).save(folder / f"{name}.png")

            ok = dict(flat_chest=0.4, small_breasts=0.5, medium_breasts=0.01, cleavage=0.01, abs=0.0, nipples=0.0)
            bad = dict(ok, nipples=0.9)
            state = dict(id="abc-12345678", source="src.png", source_sha256="ff" * 32, label=ab.LABEL,
                         redraw={"050-7": {}, "025-7": {}},
                         scores={"C": dict(ok, **ab.flags(ok)), "patch": dict(ok, **ab.flags(ok)),
                                 "redraw-050-7": dict(ok, **ab.flags(ok)), "redraw-025-7": dict(bad, **ab.flags(bad))})
            ab.advance(folder, state, "scored")
            result = ab.stage_sheets(work)
            self.assertEqual(len(result["sheets"]), 1)
            self.assertEqual(result["counts"], {"awaiting_judgment": 1})
            with self.assertRaises(SystemExit):
                ab.stage_judge(work, ["abc:999-1"], [])

            ab.stage_judge(work, ["abc:050-7"], [])
            ab.stage_collect(work)
            data = work / "dataset"
            self.assertTrue((data / "abc-12345678-050-7.png").exists())
            caption = (data / "abc-12345678-050-7.txt").read_text(encoding="utf-8")
            self.assertIn(ab.LABEL, caption)
            record = json.loads((data / "abc-12345678-050-7.json").read_text(encoding="utf-8"))
            self.assertEqual(record["training_allowed"], "pending_user_decision")
            self.assertEqual(ab.summary(work)["counts"], {"collected": 1})

    def test_source_box_maps_source_person_onto_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p, s = person(cx=368, sw=200, torso=300, top=200)            # 736x736 원본
            np.savez(folder / "source-pose.npz", points=p[None], scores=s[None], size=np.array([736, 736]))
            box = ab.source_box_on_canvas(folder, dict(screen=dict(person=0)))
            scale = 1024 / 736                                            # 가로에 맞춰 줄어듦, 세로 가운데 놓임
            top = (1360 - 1024) // 2
            self.assertLessEqual(box[0], (368 - 100) * scale)
            self.assertGreaterEqual(box[2], (368 + 100) * scale)
            self.assertLessEqual(box[1], 200 * scale + top)
            self.assertTrue(0 <= box[0] < box[2] <= 1024 and 0 <= box[1] < box[3] <= 1360)

    def test_requeue_returns_held_to_its_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for cid, at in (("aaa-1", "c_done"), ("bbb-2", "patched"), ("ccc-3", "new")):
                folder = work / "chars" / cid
                folder.mkdir(parents=True)
                ab.advance(folder, dict(id=cid), at)
                ab.hold(folder, ab.read_json(folder / ab.STATE), "x", error=ValueError("boom"))
                self.assertTrue((folder / "error.txt").exists())

            result = ab.stage_requeue(work, stages=["c_done", "patched"])
            self.assertEqual(sorted(result["requeued"]), ["aaa-1", "bbb-2"])
            self.assertEqual(result["counts"], {"c_done": 1, "patched": 1, "held": 1})
            self.assertFalse((work / "chars" / "aaa-1" / "error.txt").exists())

    def test_import_adds_outside_pass_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            image, source = work / "r.png", work / "s.png"
            Image.new("RGB", (8, 8)).save(image)
            Image.new("RGB", (8, 8), (9, 9, 9)).save(source)
            ab.stage_import(work, "T05-43-seed7", image, source, "chest-patch-flow-fill-redraw-20261120")
            record = json.loads((work / "dataset" / "T05-43-seed7.json").read_text(encoding="utf-8"))
            self.assertEqual(record["source_sha256"], ab.sha(source))
            self.assertTrue(record["judgment"]["imported"])
            self.assertIn(ab.LABEL, (work / "dataset" / "T05-43-seed7.txt").read_text(encoding="utf-8"))
            with self.assertRaises(SystemExit):
                ab.stage_import(work, "T05-43-seed7", image, source, "again")

    def test_upper_body_box_turns_small_full_body_into_passing_input(self):
        size = np.array([1024, 2000])
        p, s = person(cx=512, sw=200, torso=260, top=500, elbow_out=0.6)
        p[0], p[9], p[12] = (512, 420), (470, 1100), (554, 1100)          # 코·무릎
        ok, reasons, _ = ab.measure(p[None], s[None], size, ab.MIN_ARM_GAP)
        self.assertEqual(reasons, ["upper_body_too_small"])
        box = ab.upper_body_box(p, s, size)
        self.assertLess(box[1], 420)                                       # 머리 위부터
        self.assertTrue(760 < box[3] < 1100)                               # 허벅지 중간까지
        cropped = p - np.array([box[0], box[1]], np.float32)
        ok, reasons, m = ab.measure(
            cropped[None], s[None], np.array([box[2] - box[0], box[3] - box[1]]), ab.MIN_ARM_GAP
        )
        self.assertTrue(ok, reasons)
        self.assertGreater(m["torso_fraction"], ab.MIN_TORSO_FRACTION)

    def test_exclude_marks_and_lists_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            folder = work / "chars" / "aac8e8f6a5-12345678"
            folder.mkdir(parents=True)
            ab.advance(folder, dict(id="aac8e8f6a5-12345678", source=str(work / "aac8e8f6a5.jpg")), "held")
            result = ab.stage_exclude(work, ["aac8e8f6"], "user: too adult to call androgynous")
            self.assertEqual(result["counts"], {"excluded": 1})
            self.assertIn("aac8e8f6a5.jpg", ab.config(work)["exclude"])

    def test_redo_c_keeps_old_results_and_returns_to_screened(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            for cid, stage in (
                ("orig-5010-aaaa", "awaiting_judgment"), ("orig-5011-bbbb", "passed"), ("orig-5008-cccc", "held")
            ):
                folder = work / "chars" / cid
                folder.mkdir(parents=True)
                state = dict(id=cid, source="s.png", screen={"ok": True})
                if stage != "held":
                    state.update(c=dict(seed=42), patch={}, redraw={"050-7": {}}, scores={}, sheet="sheet-01.png")
                    for name in ("C.png", "patch.png", "redraw-050-7.png", "canvas.png"):
                        (folder / name).write_bytes(b"x")

                ab.advance(folder, state, stage)

            with self.assertRaises(SystemExit):
                ab.stage_redo_c(work, [])                                  # 전부 다시 돌리지 않음

            result = ab.stage_redo_c(work, ["orig-5010", "orig-5011", "orig-5008"])
            self.assertEqual(result["redone"], ["orig-5010-aaaa"])          # 통과작·거르기 보류는 그대로
            folder = work / "chars" / "orig-5010-aaaa"
            state = ab.read_json(folder / ab.STATE)
            self.assertEqual(state["stage"], "screened")
            self.assertNotIn("c", state)
            self.assertEqual(state["screen"], {"ok": True})
            old = folder / "previous" / "c1-1"
            self.assertTrue((old / "C.png").exists() and (old / "redraw-050-7.png").exists())
            self.assertEqual(ab.read_json(old / ab.STATE)["stage"], "awaiting_judgment")
            self.assertFalse((folder / "C.png").exists())
            self.assertTrue((folder / "canvas.png").exists())                # 입력 쪽은 그대로
            self.assertEqual(state["redone"], ["previous/c1-1"])

    def test_redo_patch_keeps_c_and_replaces_same_name_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            folder = work / "chars" / "orig-5035-aaaa"
            folder.mkdir(parents=True)
            for name in ("C.png", "C-pose.npz", "canvas.png", "patch.png", "seam.npy", "redraw-050-42.png"):
                (folder / name).write_bytes(b"x")

            first = dict(passed=["050-42"], by="user")
            ab.advance(folder, dict(id="orig-5035-aaaa", source="s.png", source_sha256="x", c=dict(seed=42),
                                    patch=dict(method="flat_chest_patch_v1"), redraw={"050-42": {}}, scores={},
                                    judgment=first), "collected")
            dataset = work / "dataset"
            dataset.mkdir()
            for suffix in (".png", ".txt", ".json"):
                (dataset / f"orig-5035-aaaa-050-42{suffix}").write_bytes(b"old")

            with self.assertRaises(SystemExit):
                ab.stage_redo_patch(work, [])

            result = ab.stage_redo_patch(work, ["orig-5035"])
            self.assertEqual(result["redone"], ["orig-5035-aaaa"])
            state = ab.read_json(folder / ab.STATE)
            self.assertEqual((state["stage"], state["previous_judgments"]), ("c_done", [first]))
            self.assertEqual(state["c"], dict(seed=42))                       # C는 그대로
            self.assertTrue((folder / "C.png").exists() and not (folder / "patch.png").exists())
            self.assertTrue((folder / "previous" / "patchv1-1" / "redraw-050-42.png").exists())
            (folder / "redraw-050-42.png").write_bytes(b"new")                 # 새로 만든 결과가 통과했다고 치고
            ab.advance(folder, state, "awaiting_judgment", redraw={"050-42": {}})
            ab.stage_judge(work, ["orig-5035:050-42"], [])
            ab.stage_collect(work)
            self.assertEqual((dataset / "orig-5035-aaaa-050-42.png").read_bytes(), b"new")
            self.assertEqual(len(list((dataset / "replaced").glob("orig-5035-aaaa-050-42-*.png"))), 1)

    def test_policy_generated_only_moves_outside_items_and_allows_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            dataset = work / "dataset"
            dataset.mkdir()
            img = work / "x.png"
            img.write_bytes(b"x")
            cfg = ab.config(work)
            ab.write_dataset_item(
                dataset, "orig-5010-a-050-7", img, cfg, "s", "h", "m", {}, dict(kind="generated", seed=5010)
            )
            ab.write_dataset_item(dataset, "N23-armsdown-seed7", img, cfg, "s", "h", "manual trial", {})
            self.assertEqual(
                ab.read_json(dataset / "N23-armsdown-seed7.json")["training_allowed"], "pending_user_decision"
            )
            with self.assertRaises(SystemExit):
                ab.stage_policy(work, "everything")

            result = ab.stage_policy(work, "generated_only")
            self.assertEqual((result["allowed"], result["excluded"]), (["orig-5010-a-050-7"], ["N23-armsdown-seed7"]))
            self.assertFalse((dataset / "N23-armsdown-seed7.png").exists())
            self.assertTrue((dataset / "excluded" / "N23-armsdown-seed7.png").exists())
            self.assertEqual(ab.read_json(dataset / "orig-5010-a-050-7.json")["training_allowed"], ab.ALLOWED_GENERATED)
            ab.write_dataset_item(dataset, "N99", img, ab.config(work), "s", "h", "manual trial", {})   # 정책 뒤 새 외부 자료
            self.assertTrue((dataset / "excluded" / "N99.png").exists() and not (dataset / "N99.png").exists())

    def test_recaption_adds_body_words_and_keeps_garment(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            dataset = work / "dataset"
            dataset.mkdir()
            img = work / "x.png"
            img.write_bytes(b"x")
            ab.write_dataset_item(
                dataset, "orig-5010-a-050-7", img, ab.config(work), "s", "h", "m", {}, dict(kind="generated")
            )
            before = (dataset / "orig-5010-a-050-7.txt").read_text(encoding="utf-8")
            self.assertNotIn("ribs", before)
            result = ab.stage_recaption(work, "a slim body and visible ribs")
            text = (dataset / "orig-5010-a-050-7.txt").read_text(encoding="utf-8")
            self.assertEqual(text, "gnlbq4 style illustration. an androgynous male character with a slim body and visible ribs, "
                                   "wearing a white bra-style top with front seams, white tie-side swim bottoms.")
            self.assertEqual(result["recaptioned"], ["orig-5010-a-050-7"])
            self.assertEqual(ab.read_json(dataset / "orig-5010-a-050-7.json")["caption"], text)
            ab.write_dataset_item(
                dataset, "orig-5011-b-050-7", img, ab.config(work), "s", "h", "m", {}, dict(kind="generated")
            )
            self.assertEqual((dataset / "orig-5011-b-050-7.txt").read_text(encoding="utf-8"), text)   # 새 자료도 같은 캡션

    def test_direct_generation_specs_captions_and_names(self):
        specs = [ab.direct_spec(s) for s in range(7000, 7000 + 45)]
        tops = ab.direct_seeds(7009, 10, tops_only=True)
        self.assertEqual(len(tops), 10)
        self.assertFalse([s for s in tops if "bikini" in ab.direct_spec(s)["outfit"]])
        self.assertEqual(ab.direct_seeds(7009, 3), [7009, 7010, 7011])
        covered = ab.direct_seeds(7027, 12, covered_only=True)               # 3차: 배를 덮는 상의만
        self.assertEqual(len(covered), 12)
        self.assertFalse([s for s in covered if ab.exposes_midriff(ab.direct_spec(s)["outfit"])])
        self.assertEqual({ab.direct_spec(s)["outfit"] for s in covered},
                         {o for o in ab.DIRECT_OUTFITS if not ab.exposes_midriff(o)})
        self.assertEqual(len({ab.direct_spec(s)["choices"]["pose"] for s in covered}), 5)   # 자세는 고루
        self.assertEqual(specs[0]["id"], "direct-7000")
        pairs = {(sp["outfit"], sp["choices"]["pose"]) for sp in specs}
        self.assertEqual(len(pairs), 45)                                    # 옷 9 × 자세 5가 한 번씩
        for outfit in ab.DIRECT_OUTFITS:
            self.assertEqual(ab.check_garment_text(outfit), outfit)

        cfg = dict(body_caption="a slim body and visible ribs")
        self.assertEqual(ab.caption(cfg, "a fitted white tank top and black shorts"),
                         "gnlbq4 style illustration. an androgynous male character, wearing a fitted white tank top and black shorts.")
        self.assertIn("with a slim body and visible ribs, wearing a pink ruffled bandeau bikini",
                      ab.caption(cfg, "a pink ruffled bandeau bikini with a short ruffled skirt"))
        self.assertIn("wearing a white bra-style top", ab.caption(cfg))          # 합성 자료는 그대로
        self.assertEqual(ab.made_from_text(dict(c=dict(loras=dict(androgynous="s400"))), "direct-ua050-7"),
                         "direct_generation + underarm_redraw + androgynous_lora_s400")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "redraw-direct.png").write_bytes(b"x")
            self.assertEqual(ab.result_names(folder, dict(redraw={"direct": {}})), ["redraw-direct"])
            (folder / "C.png").write_bytes(b"x")
            (folder / "patch.png").write_bytes(b"x")
            self.assertEqual(ab.result_names(folder, dict(redraw={"050-7": {}})), ["C", "patch", "redraw-050-7"])

    def test_original_character_prompt_is_seeded_and_complete(self):
        from genai_lab.experiments import androgynous_originals as ao
        a, b = ao.character(5000), ao.character(5000)
        self.assertEqual(a, b)                                            # 같은 seed = 같은 조합
        self.assertNotEqual(ao.character(5000)["choices"], ao.character(5003)["choices"])
        text = a["prompt"]
        self.assertTrue(text.startswith("gnlbq4 style illustration."))
        for must in ("Original adult character", "androgynous", "femboy", "in his early twenties", "Both arms are clearly away",
                     "nonsexual, fully clothed", a["choices"]["pose"], a["choices"]["face"], a["choices"]["expression"]):
            self.assertIn(must, text)

        self.assertNotIn("breast", text)                                  # 가슴은 문장으로 누르지 않는다
        self.assertNotRegex(text, r"(man|male|muscle|muscular)")    # 2판: 그림체 LoRA에서 'man' = 남성다운 얼굴·넓은 어깨
        self.assertEqual(a["prompt_version"], 9)
        self.assertEqual(sum("behind the head" in p for p in ao.POSE), 1)     # 겨드랑이가 드러나는 자세는 하나만
        self.assertFalse([p for p in ao.POSE if "peace" in p])                  # 손가락 3개로 그려지는 피스 사인 없음
        self.assertEqual(len(ao.POSE), 5)
        self.assertIn("zipped all the way up", " ".join(ao.OUTFIT))    # 5029·5038 열린 재킷
        self.assertNotIn("hair falls", text)                              # 5판 문장이 긴 머리를 불렀다
        self.assertFalse([h for h in ao.HAIR if "long" in h])             # 가슴 앞으로 내려오는 긴 머리 선택지 없음
        self.assertIn("smooth clean underarms", text)
        self.assertIn("Soft, even light and gentle shading on the skin", text)
        poses = {ao.character(s)["choices"]["pose"] for s in range(5008, 5008 + len(ao.POSE))}
        outfits = {ao.character(s)["choices"]["outfit"] for s in range(5008, 5008 + len(ao.OUTFIT))}
        self.assertEqual((len(poses), len(outfits)), (len(ao.POSE), len(ao.OUTFIT)))   # 이어진 seed는 자세·옷이 겹치지 않음

    def test_screen_reads_originals_with_their_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, src = Path(tmp) / "work", Path(tmp) / "src"
            src.mkdir()
            Image.new("RGB", (8, 8)).save(src / "m.png")
            ab.stage_init(
                work, src, dict(material=str(src / "m.png"), garment_image="g", pose_python="p", pose_models="pm")
            )
            (work / "originals").mkdir()
            Image.new("RGB", (1024, 1360), (230, 220, 210)).save(work / "originals" / "orig-5000.png")
            ab.write_json(work / "originals" / "orig-5000.json", dict(seed=5000, license="x", origin="generated"))
            p, s = person()
            original = ab.run_pose
            ab.run_pose = lambda cfg, jobs: [np.savez(o, points=p[None], scores=s[None], size=np.array([1024, 1360]))
                                             for _, o in jobs if not Path(o).exists()]
            try:
                result = ab.stage_screen(work)
            finally:
                ab.run_pose = original

            self.assertEqual(result["counts"], {"screened": 1})
            state = ab.characters(work)[0][1]
            self.assertEqual(state["origin"], "generated")
            self.assertEqual(state["original"]["seed"], 5000)

    def test_config_requires_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            ab.stage_init(tmp, tmp, {})
            with self.assertRaises(SystemExit):
                ab.config(tmp)

            ab.stage_init(tmp, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
            ab.config(tmp)
            with self.assertRaises(SystemExit):
                ab.config(tmp, gpu=True)

    def test_c_prompt_matches_trial_wording(self):
        cfg = dict(garment_description=ab.DEFAULT_GARMENT)
        text = ab.c_prompt(cfg)
        self.assertTrue(text.startswith("Preserve Image 1's own slim, soft body proportions. gnlbq4 style."))
        self.assertNotRegex(text, r"(male|man|muscle|muscular)")     # 2판: 남성 낱말이 드러난 몸에 근육선을 부름
        self.assertIn("Soft, even light and gentle shading on smooth skin", text)
        self.assertEqual(ab.C_PROMPT_VERSION, 3)
        self.assertIn("clean underarms", text)
        self.assertIn(ab.DEFAULT_GARMENT, text)
        self.assertNotIn("Flat male chest", text)


if __name__ == "__main__":
    unittest.main()
