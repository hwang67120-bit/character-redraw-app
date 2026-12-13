import math
import unittest

import numpy as np
import torch
from PIL import Image

from genai_lab.experiments import chest_composite as cc


def pose(shoulder_r, shoulder_l, hip_r=(442, 800), hip_l=(582, 800)):
    """OpenPose 순서: 2 오른어깨, 5 왼어깨, 8 오른골반, 11 왼골반."""
    points = np.zeros((18, 2))
    points[2], points[5], points[8], points[11] = shoulder_r, shoulder_l, hip_r, hip_l
    return points, np.full(18, 0.9)


class ChestCompositeTests(unittest.TestCase):
    def test_similarity_maps_shoulders(self):
        src, ss = pose((100, 200), (300, 200))
        dst, ds = pose((412, 400), (612, 400))
        matrix, fit = cc.similarity_from_shoulders(src, ss, dst, ds)
        for i in (2, 5):
            mapped = matrix @ np.array([*src[i], 1.0])
            np.testing.assert_allclose(mapped, dst[i], atol=1e-6)

        self.assertEqual((fit["scale"], fit["angle_deg"]), (1.0, 0.0))

    def test_similarity_refuses_tilt_and_low_confidence(self):
        src, ss = pose((100, 200), (300, 200))
        tilted, ts = pose((412, 400), (612, 400 + 200 * math.tan(math.radians(50))))
        with self.assertRaises(ValueError):
            cc.similarity_from_shoulders(src, ss, tilted, ts)

        ss = ss.copy()
        ss[5] = 0.1
        dst, ds = pose((412, 400), (612, 400))
        with self.assertRaises(ValueError):
            cc.similarity_from_shoulders(src, ss, dst, ds)

    def test_composite_changes_chest_only(self):
        base = Image.new("RGB", (1024, 1360), (255, 255, 255))
        material = Image.new("RGB", (600, 800), (0, 0, 0))
        src, ss = pose((200, 250), (400, 250), (230, 650), (370, 650))
        dst, ds = pose((412, 400), (612, 400))
        image, weights, record = cc.composite_chest(base, material, src, ss, dst, ds)
        px = np.asarray(image)
        self.assertEqual(px[472, 520].tolist(), [0, 0, 0])            # 가슴 한가운데 = 재료
        self.assertEqual(px[160, 520].tolist(), [255, 255, 255])      # 얼굴 높이 그대로
        self.assertEqual(px[1000, 520].tolist(), [255, 255, 255])     # 골반 아래 그대로
        self.assertEqual(weights.shape, (85, 64))
        self.assertGreaterEqual(record["coverage"], 0.95)

    def test_composite_refuses_material_that_misses_chest(self):
        base = Image.new("RGB", (1024, 1360), (255, 255, 255))
        material = Image.new("RGB", (220, 260), (0, 0, 0))           # 어깨 아래가 거의 없는 재료
        src, ss = pose((10, 250), (210, 250), (40, 650), (180, 650))
        dst, ds = pose((412, 400), (612, 400))
        with self.assertRaises(ValueError):
            cc.composite_chest(base, material, src, ss, dst, ds)

    def test_adjust_fit_moves_and_scales_about_centre(self):
        matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        moved = cc.adjust_fit(matrix, dx=10, dy=-5, scale=1.0)
        np.testing.assert_allclose(moved @ [3.0, 4.0, 1.0], [13.0, -1.0])
        scaled = cc.adjust_fit(matrix, scale=2.0, centre=(100.0, 100.0))
        np.testing.assert_allclose(scaled @ [100.0, 100.0, 1.0], [100.0, 100.0])    # 중심은 그대로
        np.testing.assert_allclose(scaled @ [110.0, 100.0, 1.0], [120.0, 100.0])
        with self.assertRaises(ValueError):
            cc.adjust_fit(matrix, scale=3.0)

    def test_recolor_dark_garment_only_inside_region(self):
        px = np.full((60, 60, 3), 230, np.uint8)       # 밝은 피부
        px[20:40, 10:50] = 20                           # 검은 천
        px[20:40, 27:33] = 200                          # 밝은 지퍼(가운데는 그대로)
        px[45:55, 10:50] = 20                           # 영역 밖 검은 것(그대로)
        region = np.zeros((60, 60), np.float32)
        region[15:44, 5:55] = 1.0
        out, record = cc.recolor_dark_garment(Image.fromarray(px), region)
        o = np.asarray(out)
        self.assertGreater(o[30, 20].mean(), 180)      # 천 안쪽은 밝게
        self.assertEqual(o[30, 30].tolist(), [200, 200, 200])
        self.assertEqual(o[50, 20].tolist(), [20, 20, 20])
        self.assertEqual(o[5, 5].tolist(), [230, 230, 230])
        self.assertGreater(record["recolored_pixels"], 500)
        with self.assertRaises(ValueError):
            cc.recolor_dark_garment(Image.fromarray(np.full((60, 60, 3), 230, np.uint8)), region)

    def test_recolor_can_cover_metal_zipper(self):
        px = np.full((80, 80, 3), 230, np.uint8)
        px[20:60, 10:70] = 20                           # 검은 천
        px[20:60, 36:44] = 200                          # 가운데 밝은 지퍼(8px)
        region = np.zeros((80, 80), np.float32)
        region[15:65, 5:75] = 1.0
        kept, _ = cc.recolor_dark_garment(Image.fromarray(px), region)
        self.assertEqual(np.asarray(kept)[40, 40].tolist(), [200, 200, 200])     # 기본: 지퍼 그대로
        covered, record = cc.recolor_dark_garment(Image.fromarray(px), region, keep_metal=False)
        o = np.asarray(covered).astype(int)
        self.assertGreater(record["metal_covered_pixels"], 200)
        self.assertLess(abs(o[40, 40] - o[40, 25]).max(), 12)                     # 지퍼 자리 ≈ 옆 천
        self.assertEqual(o[5, 5].tolist(), [230, 230, 230])                       # 영역 밖 그대로

    def test_triangle_cups_cuts_inner_edges_at_45_degrees(self):
        px = np.full((200, 200, 3), 220, np.uint8)
        g = np.zeros((200, 200), bool)
        g[40:80, 55:60] = True                          # 왼쪽 끈
        g[40:80, 140:145] = True                        # 오른쪽 끈
        g[80:160, 40:160] = True                        # 컵 + 아랫단(사각형 브라)
        px[g] = 250
        out, record = cc.triangle_cups(Image.fromarray(px), g)
        o = np.asarray(out)
        lx, ly = record["straps"][0]
        self.assertEqual((lx, ly), (57, 72))                      # 컵이 넓어지기 8줄 위
        self.assertTrue(205 < o[90, 99].mean() <= 220)            # 가운데 위쪽 = 잘려서 피부(위쪽 색, 조금 어둡게)
        self.assertGreater(o[100, 50].mean(), 240)                # 바깥쪽 컵은 그대로
        self.assertGreater(o[155, 100].mean(), 240)               # 아랫단 그대로
        self.assertGreater(record["removed_pixels"], 500)
        with self.assertRaises(ValueError):
            cc.triangle_cups(Image.fromarray(px), np.zeros((200, 200), bool))

    def test_triangle_fill_ignores_transparent_black_above_strap(self):
        # 끈이 조각 위 끝까지 올라간 열: 꼭대기 위는 조각 밖(검정). 1판은 그 검정으로 잘라 낸 자리를 채워 회색 네모가 됐다.
        px = np.full((200, 200, 3), 220, np.uint8)
        px[:40] = 0                                     # 조각 밖(투명 = 검정)
        g = np.zeros((200, 200), bool)
        for y in range(40, 80):                         # 비스듬한 끈(안쪽 위로), 위 끝이 조각 위 끝
            g[y, 58 + (80 - y) // 2:65 + (80 - y) // 2] = True
            g[y, 135 - (80 - y) // 2:142 - (80 - y) // 2] = True

        g[80:160, 40:160] = True
        px[g] = 250
        out, record = cc.triangle_cups(Image.fromarray(px), g)
        o = np.asarray(out).astype(int)
        removed = np.argwhere(g & (o.mean(axis=2) < 249))
        self.assertGreater(record["removed_pixels"], 500)
        self.assertGreater(min(o[y, x].mean() for y, x in removed if 82 <= y <= 120), 150)   # 검정으로 채우지 않음

    def test_redraw_mask_adds_ring(self):
        w = np.zeros((5, 5), np.float32)
        w[2, 2] = 1.0
        m = cc.redraw_mask(w, margin=1)
        self.assertEqual(m[2, 2], 1.0)
        self.assertEqual(m[1, 1], 0.5)
        self.assertEqual(m[0, 0], 0.0)

    def test_keep_outside_restores_known_latents(self):
        class Scheduler:
            sigmas = torch.tensor([0.8, 0.5, 0.0])

        class Pipe:
            scheduler = Scheduler()

        noise = torch.full((1, 3, 2), 2.0)
        known = torch.full((1, 3, 2), 10.0)
        mask = torch.tensor([1.0, 0.5, 0.0]).reshape(1, 3, 1)
        cb = cc.keep_outside(noise, known, mask)
        latents = torch.zeros(1, 3, 2)
        mid = cb(Pipe(), 0, None, dict(latents=latents))["latents"]      # sigma 0.5 → 밖 = 0.5·2 + 0.5·10 = 6
        self.assertEqual(mid[0, :, 0].tolist(), [0.0, 3.0, 6.0])
        last = cb(Pipe(), 1, None, dict(latents=latents))["latents"]     # sigma 0 → 밖 = 붙인 그림 그대로
        self.assertEqual(last[0, :, 0].tolist(), [0.0, 5.0, 10.0])

    def test_redraw_refuses_bad_inputs(self):
        img = Image.new("RGB", (1024, 1360))
        mask = np.ones((85, 64), np.float32)
        with self.assertRaises(ValueError):
            cc.redraw_chest(None, composite=img, references=[img], prompt="x", mask=mask, seed=1, strength=1.0)

        with self.assertRaises(ValueError):
            cc.redraw_chest(
                None, composite=img, references=[img], prompt="x", mask=np.zeros((85, 64)), seed=1, strength=0.5
            )


if __name__ == "__main__":
    unittest.main()
