import unittest

import numpy as np
from PIL import Image

from genai_lab.experiments import chest_flatten as cf

W, H = 1024, 1360


def pose():
    """어깨 (400, 500)·(624, 500), 엉덩이 (440, 1100)·(584, 1100) → 몸통 600, 어깨 폭 224."""
    points = np.zeros((18, 2), np.float32)
    points[2], points[5], points[8], points[11] = (400, 500), (624, 500), (440, 1100), (584, 1100)
    return points, np.full(18, 0.9, np.float32)


def top_with_bust():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (200, 205, 212)
    img[450:1150, 330:694] = (200, 215, 235)        # 파란 천
    yy, xx = np.mgrid[0:H, 0:W]
    for cx in (462, 562):                            # 둥근 볼륨의 밝은 면
        img[((xx - cx) ** 2 + (yy - 650) ** 2) < 45 ** 2] = (225, 235, 250)
        img[((xx - cx) ** 2 + (yy - 665) ** 2) < 4 ** 2] = (150, 165, 190)    # 젖꼭지 점

    img[735:750, 420:604] = (150, 165, 190)          # 밑가슴 그림자
    img[450:520, 470:554] = (235, 200, 180)          # 목둘레 살
    img[520:523, 470:554] = (20, 20, 30)             # 목둘레 외곽선
    return img


class ChestFlattenTests(unittest.TestCase):
    def test_region_covers_bust_band_not_belly(self):
        pts, sc = pose()
        (cx, cy), (rx, ry), width = cf.chest_region(pts, sc)
        self.assertAlmostEqual(cy, 500 + 0.29 * 600, places=3)
        self.assertLess(cy - ry, 500 + 0.15 * 600)
        self.assertGreater(cy + ry, 500 + 0.45 * 600)
        self.assertLess(cy + ry, 500 + 0.55 * 600)                     # 배꼽 줄(0.6~0.78)은 밖
        sc[8] = 0.1
        with self.assertRaises(ValueError):
            cf.chest_region(pts, sc)

    def test_flatten_removes_bust_shading_and_keeps_skin_and_lines(self):
        pts, sc = pose()
        img = top_with_bust()
        out, record, changed = cf.flatten_chest(Image.fromarray(img), pts, sc)
        o = np.asarray(out).astype(int)
        self.assertLess(record["shading_std_after"], record["shading_std_before"] / 2)
        self.assertLess(abs(o[665, 462] - o[700, 512]).max(), 12)          # 젖꼭지 점이 주변 천과 비슷해짐
        self.assertLess(abs(o[742, 512] - o[700, 512]).max(), 12)          # 밑가슴 그림자도
        np.testing.assert_array_equal(o[460:510, 480:544], img[460:510, 480:544])   # 목둘레 살 그대로
        np.testing.assert_array_equal(o[521, 480:544], img[521, 480:544])            # 외곽선 그대로
        self.assertFalse(changed[900:].any())                               # 배 쪽은 안 바뀜

    def test_dark_cloth_is_refused(self):
        pts, sc = pose()
        img = top_with_bust()
        img[450:1150, 330:694] = (25, 25, 30)
        with self.assertRaises(ValueError):
            cf.flatten_chest(Image.fromarray(img), pts, sc)

    def test_grid_covers_every_changed_pixel(self):
        pts, sc = pose()
        out, _, changed = cf.flatten_chest(Image.fromarray(top_with_bust()), pts, sc)
        grid, _ = cf.chest_grid(pts, sc, W, H, changed)
        cells = changed.reshape(H // 16, 16, W // 16, 16).any(axis=(1, 3))
        self.assertTrue((grid[cells] == 1).all())

    def test_prompt_avoids_body_words(self):
        text = cf.PROMPT.lower()
        for word in ("chest", "breast", "bust", "flat", "nipple", "skin"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
