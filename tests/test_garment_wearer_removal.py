import unittest

import numpy as np

from genai_lab.experiments.garment_wearer_removal import KEEP_PARTS, overlay, remove_wearer


def scene():
    """흰 바탕 위 피부색 몸(마네킹) + 그 위의 옷 사각형."""
    rgb = np.full((40, 30, 3), 255, np.uint8)
    rgb[5:35, 8:22] = (230, 190, 160)       # 착용자 몸
    rgb[12:20, 8:22] = (200, 30, 30)        # 상의
    parts = {name: np.zeros((40, 30), bool) for name in KEEP_PARTS + ("face", "hair", "tail", "objects")}
    parts["topwear"][12:20, 8:22] = True
    return rgb, parts


class WearerRemovalTests(unittest.TestCase):
    def test_body_removed_garment_kept(self):
        rgb, parts = scene()
        out, report = remove_wearer(rgb, parts, guard=0)
        self.assertEqual(report["state"], "applied")
        self.assertTrue((out[12:20, 8:22] == rgb[12:20, 8:22]).all())
        self.assertTrue((out[5:12] == 255).all())
        self.assertTrue((out[20:] == 255).all())
        self.assertGreater(report["removed_fraction"], 0)
        self.assertIn("garment_silhouette_kept", report["limits"])

    def test_guard_protects_edge(self):
        rgb, parts = scene()
        out, _ = remove_wearer(rgb, parts, guard=1)
        self.assertTrue((out[11, 8:22] == rgb[11, 8:22]).all())
        self.assertTrue((out[9] == 255).all())

    def test_no_garment_returns_original(self):
        rgb, parts = scene()
        parts["topwear"][:] = False
        out, report = remove_wearer(rgb, parts)
        self.assertIs(out, rgb)
        self.assertEqual(report["state"], "skipped")
        self.assertFalse(report["changed"])

    def test_rejects_mismatched_parts(self):
        rgb, parts = scene()
        parts["bottomwear"] = np.zeros((10, 10), bool)
        with self.assertRaises(ValueError):
            remove_wearer(rgb, parts)

        del parts["bottomwear"]
        with self.assertRaises(ValueError):
            remove_wearer(rgb, parts)

    def test_overlay_marks_only_removed(self):
        rgb, parts = scene()
        out, _ = remove_wearer(rgb, parts, guard=0)
        shown = overlay(rgb, out)
        self.assertTrue((shown[12:20, 8:22] == rgb[12:20, 8:22]).all())
        self.assertGreater(int(shown[6, 10, 0]), int(shown[6, 10, 1]) + 50)
        self.assertTrue((shown[0, 0] == 255).all())


if __name__ == "__main__":
    unittest.main()
