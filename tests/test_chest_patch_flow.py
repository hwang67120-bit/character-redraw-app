import unittest

import numpy as np
from PIL import Image

from genai_lab.experiments import chest_composite as cc
from genai_lab.experiments import chest_patch_flow as flow


def bra_mask(shape=(300, 300), dy=0):
    """끈 둘 + 사각 브라 몸판."""
    g = np.zeros(shape, bool)
    g[60 + dy:110 + dy, 98:103] = True
    g[60 + dy:110 + dy, 198:203] = True
    g[110 + dy:170 + dy, 80:220] = True
    return g


class ChestPatchFlowTests(unittest.TestCase):
    def test_perspective_maps_four_points_exactly(self):
        src = np.array([[100, 100], [200, 100], [90, 200], [210, 210]], float)
        dst = np.array([[110, 80], [205, 85], [95, 190], [220, 215]], float)
        coeffs = flow.perspective_coefficients(src, dst)
        np.testing.assert_allclose(flow.apply_perspective(coeffs, dst), src, atol=1e-6)

    def test_landmarks_follow_strap_ends_and_lower_outer_corners(self):
        points = cc.garment_landmarks(bra_mask())
        np.testing.assert_allclose(points[0], [100, 102])
        np.testing.assert_allclose(points[1], [200, 102])
        np.testing.assert_allclose(points[2], [80, 169])
        np.testing.assert_allclose(points[3], [219, 169])
        moved = cc.garment_landmarks(bra_mask(dy=30))
        np.testing.assert_allclose(moved - points, [[0, 30]] * 4)

    def test_colour_mask_separates_white_cloth_from_pale_skin(self):
        px = np.zeros((100, 100, 3), np.float32)
        px[:] = (0.93, 0.85, 0.80)                      # 하얀 피부(붉은 기운)
        px[30:70, 30:70] = (0.92, 0.92, 0.93)           # 흰 천
        px[30:70, 45:55] = (0.70, 0.70, 0.72)           # 그늘진 흰 천
        px[0:10, 0:10] = (0.93, 0.93, 0.93)             # 배경 회색(멀리 떨어진 덩어리)
        image = Image.fromarray((px * 255).astype(np.uint8))
        m = flow.colour_mask(image, np.ones((100, 100)), (0.95, 0.95, 0.96), centre=(50, 50))
        self.assertTrue(m[50, 40] and m[50, 50])        # 밝은 천·그늘진 천
        self.assertFalse(m[80, 80])                     # 피부
        self.assertFalse(m[5, 5])                       # 배경 덩어리

    def test_colour_mask_uses_warmth_and_splits_before_closing(self):
        px = np.zeros((300, 300, 3), np.float32)
        px[:] = (0.95, 0.955, 0.95)                     # 배경(차가운 회색 흰색)
        px[20:280, 0:38] = (0.94, 0.90, 0.875)          # 하얀 피부 밝은 곳(색 기운 차는 작지만 따뜻함)
        px[98:202, 38:162] = (0.2, 0.2, 0.2)            # 천을 두른 가는 윤곽선(2px)
        px[100:200, 40:160] = (0.97, 0.975, 0.98)       # 흰 천
        px[100:200, 70:80] = (0.77, 0.75, 0.79)         # 그늘진 흰 천(차가움)
        image = Image.fromarray((px * 255).astype(np.uint8))
        m = flow.colour_mask(image, np.ones((300, 300)), (0.95, 0.95, 0.96), centre=(60, 150))
        self.assertTrue(m[150, 50] and m[150, 75])      # 천·그늘진 천
        self.assertFalse(m[150, 20])                    # 하얀 피부
        self.assertFalse(m[150, 200])                   # 윤곽선 너머 배경(먼저 메우면 붙어 버림)

    def test_garment_hull_covers_cups_and_upper_chest_but_not_shoulders(self):
        c = bra_mask()                                   # 끈 x 98~102·198~202, 몸판 x 80~219, y 110~169
        landmarks = cc.garment_landmarks(c)
        layer = np.zeros((300, 300), bool)
        layer[30:200, 40:260] = True
        hull = flow.garment_hull(c, landmarks, layer, margin=0)
        self.assertTrue(hull[140, 85] and hull[140, 215])    # 컵 양옆 끝까지
        self.assertTrue(hull[60, 150])                       # 두 끈 사이 위쪽 가슴
        self.assertFalse(hull[60, 60] or hull[60, 240])      # 끈 바깥 어깨
        self.assertFalse(hull[140, 240])                     # 몸판 밖(팔 쪽)
        self.assertFalse(hull[20, 150])                      # 조각이 없는 위쪽

    def test_thin_runs_keeps_only_narrow_pieces(self):
        m = np.zeros((4, 60), bool)
        m[0, 5:10] = True                               # 끈(5px)
        m[1, 5:40] = True                               # 컵(35px)
        m[2, 5:10] = True
        m[2, 20:45] = True
        out = flow.thin_runs(m, 18)
        self.assertTrue(out[0, 5:10].all())
        self.assertFalse(out[1].any())
        self.assertTrue(out[2, 5:10].all() and not out[2, 20:45].any())

    def test_match_skin_moves_mean(self):
        px = np.full((40, 40, 3), 0.9, np.float32)
        px[::2] = 0.88
        ref = np.full((40, 40, 3), (0.88, 0.77, 0.72), np.float32)
        ref[::2] = (0.86, 0.75, 0.70)
        out, record = flow.match_skin(px, np.ones((40, 40), bool), ref, np.ones((40, 40), bool))
        np.testing.assert_allclose(out.reshape(-1, 3).mean(0), ref.reshape(-1, 3).mean(0), atol=1e-3)
        with self.assertRaises(ValueError):
            flow.match_skin(px, np.zeros((40, 40), bool), ref, np.ones((40, 40), bool))

    def test_seam_grid_marks_border_and_leftover_only(self):
        alpha = np.zeros((320, 320), np.float32)
        alpha[64:256, 64:256] = 1.0
        leftover = np.zeros((320, 320), bool)
        leftover[290:300, 10:20] = True
        grid = flow.seam_grid(alpha, leftover, 320, 320, band=6, margin=0)
        self.assertEqual(grid.shape, (20, 20))
        self.assertEqual(grid[4, 10], 1.0)              # 위 경계
        self.assertEqual(grid[10, 10], 0.0)             # 조각 안쪽(가슴 피부)은 다시 그리지 않음
        self.assertEqual(grid[18, 0], 1.0)              # 덮지 못한 C 천


if __name__ == "__main__":
    unittest.main()
