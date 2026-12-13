import unittest

import numpy as np
from PIL import Image

from genai_lab.experiments import androgynous_consistency as ac
from genai_lab.experiments import androgynous_lora as al


def picture(value=120):
    return Image.fromarray(np.full((64, 48, 3), value, np.uint8))


class ConsistencyTests(unittest.TestCase):
    def test_cases_stay_inside_the_support_range(self):
        names = [c["name"] for c in ac.CASES]
        self.assertEqual(len(set(names)), len(names))
        for case in ac.CASES:
            if case["outfit"]:
                self.assertIn(case["outfit"], al.LOOSE_OUTFITS)            # 헐렁한 상의만(몸에 붙는 상의는 범위 밖)
            if case["kind"] == "redress":
                self.assertLess(names.index(case["source"]), names.index(case["name"]))   # 입력이 먼저 그려짐

        self.assertTrue(any(not c["lora"] for c in ac.CASES))               # 그림체만 기준선
        self.assertEqual(len(ac.LORA_SHA), 64)

    def test_identical_similar_and_different(self):
        a = picture()
        same = ac.compare_images(a, picture())
        self.assertEqual(ac.verdict(same)[0], "identical")
        noisy = np.asarray(a).copy()
        noisy[:2, :, :] += 30                                               # 6% 픽셀이 조금 바뀜
        near = ac.compare_images(a, Image.fromarray(noisy))
        self.assertEqual(ac.verdict(near, {"small_breasts": 0.1}, {"small_breasts": 0.2})[0], "similar")
        self.assertEqual(ac.verdict(near, {"small_breasts": 0.1}, {"small_breasts": 0.5})[0], "different")   # 체형이 바뀜
        far = ac.compare_images(a, picture(200))
        self.assertEqual(ac.verdict(far)[0], "different")
        self.assertEqual(ac.verdict(ac.compare_images(a, Image.new("RGB", (10, 10))))[0], "different")

    def test_overall_is_the_worst(self):
        self.assertEqual(ac.overall({"a": {"verdict": "identical"}, "b": {"verdict": "similar"}}), "similar")
        self.assertEqual(ac.overall({"a": {"verdict": "identical"}, "b": {"verdict": "different"}}), "different")
        self.assertEqual(ac.overall({"a": {"verdict": "identical"}}), "identical")


if __name__ == "__main__":
    unittest.main()
