import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from genai_lab.experiments import androgynous_batch as ab
from genai_lab.experiments import androgynous_lora as al

CHOICES = dict(hair="a chin-length black bob", eyes="violet", skin="pale", face="f", expression="e",
               outfit="a sailor-style top and shorts",
               pose="Both hands raised to shoulder height with palms facing forward, elbows bent and held out to the sides.")


def make_work(tmp, policy="generated_only"):
    work = Path(tmp) / "work"
    ab.stage_init(work, tmp, dict(material="m", garment_image="g", pose_python="p", pose_models="pm"))
    cfg = ab.config(work)
    cfg.update(training_policy=policy, body_caption="a slim body and visible ribs")
    ab.write_json(work / "config.json", cfg)
    (work / "originals").mkdir()
    clothed = work / "originals" / "orig-5018.png"
    Image.new("RGB", (1024, 1360), (40, 40, 60)).save(clothed)
    ab.write_json(clothed.with_suffix(".json"), dict(seed=5018, choices=CHOICES, sha256=al.sha(clothed)))
    (work / "dataset").mkdir()
    bikini = work / "x.png"
    Image.new("RGB", (1024, 1360), (230, 210, 200)).save(bikini)
    ab.write_dataset_item(work / "dataset", "orig-5018-2230-050-7", bikini, ab.config(work), "s", "h",
                          "chest_patch_flow + redraw_chest", dict(passed=["050-7"]), dict(kind="generated", seed=5018))
    return work


class AndrogynousLoraDataTests(unittest.TestCase):
    def test_builds_bikini_and_clothed_with_pose_and_background_in_captions(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = make_work(tmp)
            rows = al.build_dataset(work, Path(tmp) / "data")
            self.assertEqual([r["file_name"] for r in rows], ["bikini-5018.png", "clothed-5018.png"])
            lines = [
                json.loads(l) for l in (Path(tmp) / "data" / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            bikini, clothed = lines[0]["text"], lines[1]["text"]
            self.assertTrue(bikini.startswith("gnlbq4 style illustration. an androgynous male character with a slim body "
                                              "and visible ribs, wearing a white bra-style top"))
            for text in (bikini, clothed):
                self.assertIn("A chin-length black bob and violet eyes.", text)
                self.assertIn(CHOICES["pose"], text)
                self.assertTrue(text.endswith("Plain light background."))

            self.assertIn("wearing a sailor-style top and shorts.", clothed)
            self.assertNotIn("ribs", clothed)                                 # 옷에 가린 몸은 적지 않는다
            prov = json.loads((Path(tmp) / "data" / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(prov["counts"], dict(bikini=1, clothed=1, direct=0))
            self.assertEqual(prov["style_lora_sha256"], al.STYLE_LORA_SHA)

    def test_refuses_without_originals_only_policy_or_with_changed_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = make_work(tmp, policy=None)
            with self.assertRaises(SystemExit):
                al.build_dataset(work, Path(tmp) / "data")

        with tempfile.TemporaryDirectory() as tmp:
            work = make_work(tmp)
            Image.new("RGB", (8, 8)).save(work / "originals" / "orig-5018.png")     # 기록 뒤 바뀐 원본
            with self.assertRaises(SystemExit):
                al.build_dataset(work, Path(tmp) / "data")

    def test_v2_adds_direct_items_and_skips_bad_hands(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = make_work(tmp)
            img = work / "x.png"
            ab.write_dataset_item(work / "dataset", "direct-7009-direct", img, ab.config(work), "s", "h",
                                  "direct_generation + androgynous_lora_s1000", dict(passed=["direct"]),
                                  dict(kind="generated", seed=7009), garment="a tight black long-sleeved turtleneck and trousers")
            ab.write_dataset_item(work / "dataset", "orig-5010-x-050-7", img, ab.config(work), "s", "h",
                                  "chest_patch_flow + redraw_chest", dict(passed=["050-7"]), dict(kind="generated", seed=5010))
            rows = al.build_dataset(work, Path(tmp) / "data", train=al.TRAIN_V2)
            kinds = {r["file_name"]: r["kind"] for r in rows}
            self.assertEqual(
                kinds, {"bikini-5018.png": "bikini", "clothed-5018.png": "clothed", "direct-7009.png": "direct"}
            )
            direct = next(r for r in rows if r["kind"] == "direct")
            self.assertTrue(direct["text"].startswith("gnlbq4 style illustration. an androgynous male character, wearing a tight "
                                                      "black long-sleeved turtleneck and trousers."))
            self.assertNotIn("ribs", direct["text"])
            self.assertTrue(direct["text"].endswith("Plain light background."))
            prov = json.loads((Path(tmp) / "data" / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(prov["counts"], dict(bikini=1, clothed=1, direct=1))
            self.assertEqual([x["seed"] for x in prov["skipped"]], [5010])     # 손가락 틀린 자료 제외
            self.assertEqual(prov["train"]["max_train_steps"], 1600)

    def test_v3_names_bare_midriff_only_where_the_belly_shows_and_drops_extra_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = make_work(tmp)
            img = work / "x.png"
            for seed, garment in ((7001, "a cropped grey T-shirt and jeans"), (7010, "a cropped grey T-shirt and jeans"),
                                  (7016, "a fitted white tank top and black shorts")):
                ab.write_dataset_item(work / "dataset", f"direct-{seed}-direct", img, ab.config(work), "s", "h",
                                      "direct_generation + androgynous_lora_s1000", dict(passed=["direct"]),
                                      dict(kind="generated", seed=seed), garment=garment)

            rows = al.build_dataset(work, Path(tmp) / "data", train=al.TRAIN_V3, midriff=True, drop=al.V3_DROP)
            text = {r["file_name"]: r["text"] for r in rows}
            self.assertEqual(
                sorted(text), ["bikini-5018.png", "clothed-5018.png", "direct-7001.png", "direct-7016.png"]
            )
            self.assertIn("swim bottoms. " + al.MIDRIFF + " A chin-length", text["bikini-5018.png"])
            self.assertIn("and jeans. " + al.MIDRIFF, text["direct-7001.png"])
            for name in ("clothed-5018.png", "direct-7016.png"):
                self.assertNotIn("navel", text[name])                         # 배를 덮은 옷에는 적지 않는다

            prov = json.loads((Path(tmp) / "data" / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual([x["seed"] for x in prov["skipped"]], [7010])
            self.assertEqual(prov["train"]["max_train_steps"], 2000)
            self.assertEqual(prov["midriff_caption"], al.MIDRIFF)
            rows2 = al.build_dataset(work, Path(tmp) / "data2", train=al.TRAIN_V2)      # 2차 방식은 그대로
            self.assertFalse(any("navel" in r["text"] for r in rows2))

    def test_conditions_start_with_style_only(self):
        conds = al.conditions({"s400": "a", "s1000": "b"}, (0.5, 1.0))
        self.assertEqual([c[0] for c in conds], ["style", "s400-w050", "s400-w100", "s1000-w050", "s1000-w100"])
        self.assertEqual(conds[0], ("style", None, 0.0))
        self.assertEqual(al.TRAIN["rank"], 16)
        self.assertFalse(set(al.EVAL_SEEDS) & set(range(5000, 5042)))     # 학습에 쓴 seed와 겹치지 않음

    def test_step_conditions_add_first_k_step_variants(self):
        conds = al.step_conditions({"v2": "a"}, (1.0,), (2, 3))
        self.assertEqual(conds, [("style", None, 0.0, None), ("v2-w100", "v2", 1.0, None),
                                 ("v2-w100-k2", "v2", 1.0, 2), ("v2-w100-k3", "v2", 1.0, 3)])
        self.assertEqual([c[:3] for c in al.step_conditions({"v2": "a"}, (1.0,))], al.conditions({"v2": "a"}, (1.0,)))

    def test_step_callback_turns_lora_off_after_k_steps(self):
        calls = []

        class Pipe:
            def set_adapters(self, names, adapter_weights):
                calls.append((tuple(names), tuple(adapter_weights)))

        self.assertIsNone(al.lora_step_callback(None))
        cb = al.lora_step_callback(2)
        pipe = Pipe()
        for step in range(4):                                    # 4단계 생성: 0,1 다음에 끈다
            kwargs = {"latents": step}
            self.assertIs(cb(pipe, step, 0, kwargs), kwargs)
            if step == 0:
                self.assertEqual(calls, [])

        self.assertEqual(calls, [(("style",), (1.0,))])

    def test_generalization_outfits_change_only_the_outfit(self):
        from genai_lab.experiments.androgynous_originals import character
        self.assertEqual(len(al.GENERALIZATION_OUTFITS), 5)
        self.assertNotIn("bikini", " ".join(al.GENERALIZATION_OUTFITS.values()))     # 학습 자료와 다른 옷
        base = character(6000)
        for outfit in al.GENERALIZATION_OUTFITS.values():
            c = character(6000, outfit=outfit)
            self.assertEqual(c["choices"]["outfit"], outfit)
            self.assertIn(outfit, c["prompt"])
            self.assertEqual({k: v for k, v in c["choices"].items() if k != "outfit"},
                             {k: v for k, v in base["choices"].items() if k != "outfit"})   # 같은 얼굴·머리·자세

    def test_restricted_swimwear_is_refused_everywhere(self):
        from genai_lab.experiments.androgynous_originals import OUTFIT, character
        for bad in ("a white micro bikini", "a slingshot bikini", "a navy school swimsuit", "sukumizu"):
            with self.assertRaises(SystemExit):
                ab.check_garment_text(bad)

            with self.assertRaises(SystemExit):
                character(6000, outfit=bad)

        for ok in list(al.GENERALIZATION_OUTFITS.values()) + list(OUTFIT) + [ab.DEFAULT_GARMENT,
                                                                             "a fashion bikini with ruffles", "a rash guard"]:
            self.assertEqual(ab.check_garment_text(ok), ok)

        self.assertIn("rash guard", al.GENERALIZATION_OUTFITS["rashguard"])
        self.assertNotIn("swimsuit", " ".join(al.GENERALIZATION_OUTFITS.values()))

    def test_dress_prompt_names_the_top_without_body_words(self):
        text = ab.dress_prompt(al.GENERALIZATION_OUTFITS["tank"])
        self.assertIn("now wearing a fitted white tank top and black shorts.", text)
        self.assertTrue(text.endswith(ab.C_PROMPT_TAIL))
        head = text[:-len(ab.C_PROMPT_TAIL)].lower()
        for word in ("chest", "breast", "flat", "navel", "belly", "nipple"):
            self.assertNotIn(word, head)

        with self.assertRaises(SystemExit):
            ab.dress_prompt("a white micro bikini")

        self.assertIn("Replace the swimwear completely", text)
        redress = ab.dress_prompt(al.LOOSE_OUTFITS["hoodie"], "the original clothing")
        self.assertIn("now wearing an oversized hoodie and shorts.", redress)
        self.assertIn("Replace the original clothing completely", redress)
        for outfit in al.LOOSE_OUTFITS.values():
            self.assertEqual(ab.check_garment_text(outfit), outfit)

    def test_as_drawn_overrides_choices(self):
        self.assertEqual(al.hair_eyes(dict(CHOICES, **al.AS_DRAWN[5030])), "Long pastel blue hair and violet eyes.")


if __name__ == "__main__":
    unittest.main()
