import unittest

import numpy as np
from PIL import Image

from genai_lab.experiments import belly_redraw as br

W, H = 1024, 1360


def pose():
    """어깨 (400, 500)·(624, 500), 엉덩이 (440, 1150)·(584, 1150) → 몸통 650, 어깨 폭 224."""
    points = np.zeros((18, 2), np.float32)
    points[2], points[5], points[8], points[11] = (400, 500), (624, 500), (440, 1150), (584, 1150)
    return points, np.full(18, 0.9, np.float32)


def shirt(colour=(225, 228, 235)):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (200, 205, 212)                    # 회색 배경
    img[450:1200, 330:694] = colour            # 흰 천(R < B)
    return img


class BellyRegionTests(unittest.TestCase):
    def test_region_sits_below_the_chest_around_the_navel_line(self):
        pts, sc = pose()
        (cx, cy), (rx, ry) = br.belly_region(pts, sc)
        self.assertAlmostEqual(cx, 512.0)
        self.assertAlmostEqual(cy, 500 + 0.72 * 650, places=3)
        self.assertGreater(cy - ry, 500 + 0.3 * 650)              # 가슴(몸통 0.3 위)은 밖
        self.assertAlmostEqual(rx, 0.5 * 224, places=3)
        sc[11] = 0.1
        with self.assertRaises(ValueError):
            br.belly_region(pts, sc)

    def test_navel_spot_is_filled_and_arm_from_outside_is_kept(self):
        pts, sc = pose()
        img = shirt()
        img[955:975, 505:520] = (150, 110, 90)     # 갈색 배꼽점(영역 안)
        img[300:1000, 600:640] = (235, 200, 180)   # 위에서 내려온 팔(영역 밖이 더 김)
        out, record, changed = br.cover_belly(Image.fromarray(img), pts, sc)
        self.assertTrue(record["fixed"])
        self.assertEqual(record["dropped_from_outside"], 1)
        o = np.asarray(out)
        self.assertLess(int(o[955:975, 505:520, 0].astype(int).mean() - o[955:975, 505:520, 2].astype(int).mean()), 0)
        np.testing.assert_array_equal(o[300:1000, 600:640], img[300:1000, 600:640])   # 팔 그대로
        self.assertFalse(changed[:850].any())                                        # 가슴 쪽은 안 바뀜

    def test_wide_skin_patch_is_painted_with_cloth_colour(self):
        pts, sc = pose()
        img = shirt()
        img[900:1100, 430:600] = (230, 195, 175)   # 넓게 비친 피부
        out, record, changed = br.cover_belly(Image.fromarray(img), pts, sc)
        self.assertEqual(record["fill"], "ring_median")
        o = np.asarray(out).astype(int)
        self.assertLessEqual(abs(o[1000, 515] - np.array([225, 228, 235])).max(), 2)
        grid, rec = br.belly_grid(pts, sc, W, H, changed)
        cells = changed.reshape(H // 16, 16, W // 16, 16).any(axis=(1, 3))
        self.assertTrue((grid[cells] == 1).all())                                  # 바뀐 픽셀은 모두 다시 그릴 칸 안

    def test_clean_shirt_is_left_alone(self):
        pts, sc = pose()
        img = shirt()
        out, record, changed = br.cover_belly(Image.fromarray(img), pts, sc)
        self.assertFalse(record["fixed"])
        np.testing.assert_array_equal(np.asarray(out), img)
        self.assertFalse(changed.any())

    def test_outside_changed_counts_only_pixels_outside_the_redraw_area(self):
        pts, sc = pose()
        before = Image.fromarray(shirt())
        grid, _ = br.belly_grid(pts, sc, W, H)
        after = np.asarray(before).copy()
        after[960, 512] = 0                        # 영역 안
        self.assertEqual(br.outside_changed(before, Image.fromarray(after), grid), 0)
        after[520, 512] = 0                        # 가슴(영역 밖)
        self.assertEqual(br.outside_changed(before, Image.fromarray(after), grid), 1)

    def test_belt_below_exposed_skin_is_protected_but_navel_is_not(self):
        pts, sc = pose()                                   # 타원 중심 y = 968, 아래 끝 1163
        img = shirt((90, 95, 105))                         # 어두운 회색 셔츠
        img[900:1060, 430:600] = (230, 195, 175)          # 짧아진 상의 아래 드러난 배
        img[960:975, 505:520] = (120, 80, 60)             # 배꼽(어두운 안쪽)
        img[1060:1100, 380:650] = (25, 22, 20)            # 가죽 허리띠
        img[1076:1082, 400:460] = (160, 110, 70)          # 허리띠 위 밝은 가죽 결(1판에서 결함으로 잡힘)
        img[1065:1095, 495:530] = (190, 190, 195)         # 금속 버클
        image = Image.fromarray(img)
        protect = br.protect_mask(image, pts, sc)
        self.assertTrue(protect[1080, 512])                # 버클까지 보호
        self.assertTrue(protect[1079, 420])
        self.assertFalse(protect[967, 512])                # 배꼽 안쪽은 보호하지 않음
        out, record, changed = br.cover_belly(image, pts, sc)
        o = np.asarray(out)
        np.testing.assert_array_equal(o[1060:1100, 380:650], img[1060:1100, 380:650])   # 허리띠·버클 그대로
        self.assertLess(int(o[967, 512, 0]) - int(o[967, 512, 2]), 20)                   # 배꼽도 천 색으로
        grid, rec = br.belly_grid(pts, sc, W, H, changed, protect)
        mask = br.redraw_area(grid, protect, W, H)
        self.assertGreater(rec["protected_cells"], 0)
        self.assertEqual(float(mask[1080 // 16, 512 // 16]), 0.0)                       # 허리띠 칸은 다시 그리지 않음
        after = o.copy()
        after[1080, 512] = 0
        self.assertEqual(br.outside_changed(image, Image.fromarray(after), grid, mask), 1)

    def test_cpu_cover_and_redraw_share_one_editable_area(self):
        pts, sc = pose()
        img = shirt((90, 95, 105))
        img[900:1060, 430:600] = (230, 195, 175)
        img[1060:1100, 380:650] = (25, 22, 20)
        img[1065:1095, 495:530] = (190, 190, 195)
        image = Image.fromarray(img)
        plan = br.plan_belly(image, pts, sc)
        cleaned, cover, changed = br.cover_belly(image, pts, sc, plan)
        self.assertEqual(cover["changed_outside_editable"], 0)
        self.assertFalse((changed & ~plan["editable"]).any())
        fake = np.asarray(cleaned).copy()
        fake[plan["alpha"] > 0] = (255, 0, 255)              # 다시 그린 범위 전체를 바꾼 가짜 결과
        final, outside, protected = br.finish_redraw(image, Image.fromarray(fake), plan)
        self.assertEqual((outside, protected), (0, 0))
        np.testing.assert_array_equal(np.asarray(final)[1060:1100, 380:650], img[1060:1100, 380:650])

    def test_prompt_avoids_body_words(self):
        text = br.PROMPT.lower()
        for word in ("navel", "belly", "stomach", "skin", "abdomen", "midriff"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
