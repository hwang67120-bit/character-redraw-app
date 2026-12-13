import inspect
import unittest

from PIL import Image

from genai_lab.experiments import source_anchored_redraw as sar


class SourceAnchoredRedrawTests(unittest.TestCase):
    def test_schedule_matches_measured_values(self):
        # 2026-11-18 diffusers 식·실제 스케줄러로 대조한 1024x1360·4단계 값
        self.assertEqual([round(s, 3) for s in sar.sigma_schedule(1024, 1360)], [1.0, 0.922, 0.799, 0.569])

    def test_tail_reproduces_four_step_schedule(self):
        for strength, count in ((1.0, 4), (0.75, 3), (0.5, 2), (0.25, 1)):
            tail, expected = sar.tail_plan(1024, 1360, strength)
            self.assertEqual(len(tail), count)
            self.assertEqual(expected, sar.sigma_schedule(1024, 1360)[4 - count:])

        self.assertEqual(sar.tail_plan(1024, 1360, 0.75)[0], [0.75, 0.5, 0.25])

    def test_small_canvas_rejected_for_tail(self):
        with self.assertRaises(ValueError):
            sar.tail_plan(880, 1168, 0.75)      # 토큰 4015개: mu가 단계 수에 따라 달라짐

    def test_downscaled_canvas_explains_first_gpu_mismatch(self):
        self.assertAlmostEqual(sar.start_sigma(880, 1168, 0.75), 0.9672, places=4)

    def test_mix_start(self):
        import torch
        noise, source = torch.ones(1, 2, 2, 2), torch.zeros(1, 2, 2, 2)
        self.assertTrue(torch.allclose(sar.mix_start(noise, source, 0.8), torch.full((1, 2, 2, 2), 0.8)))
        with self.assertRaises(ValueError):
            sar.mix_start(noise, torch.zeros(1, 2, 2, 3), 0.8)

        with self.assertRaises(ValueError):
            sar.mix_start(noise, source, 0.0)

    def test_uses_direct_pipeline_not_inpaint(self):
        code = inspect.getsource(sar.draw_from_source)
        self.assertNotIn("Inpaint", code)
        self.assertIn("latents=start", code)
        self.assertIn("sigmas=tail", code)

    def test_request_validation(self):
        source = Image.new("RGB", (1024, 1360))
        garment = Image.new("RGB", (512, 512))
        sar.validate_request(source, [source, garment], 0.5, 1024, 1360)
        with self.assertRaises(ValueError):
            sar.validate_request(source, [source, garment], 0.9, 1024, 1360)

        with self.assertRaises(ValueError):
            sar.validate_request(source, [garment, source], 0.5, 1024, 1360)

        with self.assertRaises(ValueError):
            sar.validate_request(Image.new("RGB", (1000, 1360)), [Image.new("RGB", (1000, 1360))], 0.5, 1000, 1360)


if __name__ == "__main__":
    unittest.main()
