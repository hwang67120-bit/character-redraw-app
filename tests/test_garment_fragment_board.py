import unittest

import numpy as np

from genai_lab.experiments.garment_fragment_board import build_fragment_board, candidate_patches, select_patches

SKIN = (205, 143, 79)       # 사진 마네킹 황갈색(G03에서 잰 값 근처)


def textured(h, w, colour, seed):
    rng = np.random.default_rng(seed)
    base = np.array(colour, np.int16)
    noise = rng.integers(-40, 41, (h, w, 1))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def mannequin_scene():
    """위 옷감(빨강 무늬) · 가운데 맨살 마네킹 · 아래 옷감(파랑 무늬). 영역은 셋 다 포함(분할이 마네킹을 옷으로 본 경우)."""
    rgb = np.full((600, 300, 3), 255, np.uint8)
    rgb[50:200, 50:250] = textured(150, 200, (200, 40, 40), 1)
    rgb[200:400, 50:250] = SKIN
    rgb[400:550, 50:250] = textured(150, 200, (40, 60, 200), 2)
    mask = np.zeros((600, 300), bool)
    mask[50:550, 50:250] = True
    return rgb, mask


class FragmentBoardTests(unittest.TestCase):
    def test_smooth_skin_patches_rejected_fabric_kept(self):
        rgb, mask = mannequin_scene()
        board, report = build_fragment_board(rgb, mask, size=60)
        self.assertEqual(report["state"], "applied")
        self.assertGreater(report["rejected"].get("smooth_skin_tone", 0), 0)
        for p in report["picked"]:
            x0, y0, x1, y1 = p["box"]
            self.assertFalse(y0 >= 200 and y1 <= 400, "맨살 조각이 뽑혔습니다")
            self.assertLess(p["smooth_skin"], 0.2)

        self.assertEqual(board.mode, "RGB")

    def test_top_and_bottom_both_represented(self):
        rgb, mask = mannequin_scene()
        _, report = build_fragment_board(rgb, mask, size=60)
        centres = [(p["box"][1] + p["box"][3]) / 2 for p in report["picked"]]
        self.assertTrue(any(c < 200 for c in centres) and any(c > 400 for c in centres))

    def test_same_colour_garment_covers_bands(self):
        rgb = np.full((600, 200, 3), 255, np.uint8)
        rgb[0:600, 20:180] = textured(600, 160, (230, 220, 190), 3)
        mask = rgb.min(2) < 250
        patches, size = candidate_patches(rgb, mask, 60)
        picked = select_patches(patches, size)
        centres = sorted((p["box"][1] + p["box"][3]) / 2 for p in picked)
        self.assertLess(centres[0], 200)
        self.assertGreater(centres[-1], 400)

    def test_only_body_fails_instead_of_returning_garment_image(self):
        rgb = np.full((400, 300, 3), 255, np.uint8)
        rgb[20:380, 20:280] = SKIN
        mask = rgb.min(2) < 250
        board, report = build_fragment_board(rgb, mask, size=60)
        self.assertIsNone(board)
        self.assertEqual(report["state"], "failed")

    def test_light_neutral_dress_form_rejected(self):
        rgb, mask = mannequin_scene()
        rgb[200:400, 50:250] = (222, 218, 214)
        _, report = build_fragment_board(rgb, mask, size=60)
        self.assertGreater(report["rejected"].get("smooth_light_neutral", 0), 0)

    def test_rejects_bad_inputs(self):
        rgb, mask = mannequin_scene()
        with self.assertRaises(ValueError):
            build_fragment_board(rgb, mask[:10])

        with self.assertRaises(ValueError):
            build_fragment_board(rgb.astype(np.float32), mask)


if __name__ == "__main__":
    unittest.main()
