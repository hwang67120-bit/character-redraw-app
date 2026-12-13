import unittest

import numpy as np
import torch

from genai_lab.experiments import regional_chest as rc


def standing_pose():
    """OpenPose 순서(easy_dwpose): 2 오른어깨, 5 왼어깨, 8 오른골반, 11 왼골반."""
    points = np.zeros((18, 2))
    scores = np.full(18, 0.9)
    points[2], points[5] = (412, 400), (612, 400)
    points[8], points[11] = (442, 800), (582, 800)
    return points, scores


class RegionalChestTests(unittest.TestCase):
    def test_weights_cover_chest_only(self):
        points, scores = standing_pose()
        w, record = rc.chest_weights(points, scores, 1024, 1360)
        self.assertEqual(w.shape, (85, 64))
        self.assertEqual(w[29, 32], 1.0)            # 가슴 한가운데(y≈472, x≈520)
        self.assertEqual(w[10, 32], 0.0)            # 얼굴 높이
        self.assertEqual(w[60, 32], 0.0)            # 골반 아래
        self.assertGreater(record["tokens_full"], 0)

    def test_low_confidence_or_coco_order_refused(self):
        points, scores = standing_pose()
        scores[8] = 0.2
        with self.assertRaises(ValueError):
            rc.chest_weights(points, scores, 1024, 1360)

        coco = np.zeros((18, 2))                    # COCO 순서로 넣으면 어깨·골반 자리가 비어 정면 상체로 보지 않음
        coco[5], coco[6], coco[11], coco[12] = (412, 400), (612, 400), (442, 800), (582, 800)
        with self.assertRaises(ValueError):
            rc.chest_weights(coco, np.full(18, 0.9), 1024, 1360)

    def test_enlarging_words_rejected(self):
        rc.validate_chest_prompt("Flat adult male chest: a level pectoral plane, the crochet top lies flat on it.")
        for bad in ("large breasts", "a bust", "cleavage", "curvy chest"):
            with self.assertRaises(ValueError):
                rc.validate_chest_prompt("male chest, " + bad)

    def test_blend_only_target_tokens(self):
        main = torch.zeros(1, 6, 2)
        chest = torch.ones(1, 4, 2)
        w = torch.tensor([0.0, 1.0, 0.5, 0.0])
        out = rc.blend_target(main, chest, w)
        self.assertEqual(out[0, :4, 0].tolist(), [0.0, 1.0, 0.5, 0.0])
        self.assertEqual(out[0, 4:].abs().sum().item(), 0.0)    # 참조 토큰은 그대로

    def test_wrapper_runs_chest_pass_without_references(self):
        seen = []

        class Transformer:
            def forward(self, **kw):
                seen.append(dict(n=kw["hidden_states"].shape[1], text=kw["encoder_hidden_states"]))
                return (kw["encoder_hidden_states"].mean() * torch.ones_like(kw["hidden_states"]),)

        class Pipe:
            transformer = Transformer()

        rows, cols = 2, 2
        target_ids = torch.tensor([[0, r, c, 0] for r in range(rows) for c in range(cols)])
        ref_ids = torch.tensor([[10, 0, c, 0] for c in range(3)])
        kw = dict(hidden_states=torch.zeros(1, 7, 2), img_ids=torch.cat([target_ids, ref_ids])[None],
                  encoder_hidden_states=torch.zeros(1, 5, 3), txt_ids=torch.zeros(1, 5, 4), timestep=torch.tensor([1.0]))
        weights = np.array([[1.0, 0.0], [0.0, 0.0]], np.float32)
        pipe = Pipe()
        with rc.RegionalChest(pipe, weights, torch.ones(1, 4, 3), torch.zeros(1, 4, 4)) as regional:
            out = pipe.transformer.forward(**kw)[0]

        self.assertEqual([s["n"] for s in seen], [7, 4])          # 두 번째 호출은 생성 대상 토큰만(참조 없음)
        self.assertEqual(out[0, :, 0].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(regional.calls, 1)
        self.assertEqual(pipe.transformer.forward.__func__, Transformer.forward)   # 끝나면 원래대로

        seen.clear()
        with rc.RegionalChest(pipe, weights, torch.ones(1, 4, 3), torch.zeros(1, 4, 4), active_steps=1) as regional:
            first = pipe.transformer.forward(**kw)[0]
            second = pipe.transformer.forward(**kw)[0]

        self.assertEqual([s["n"] for s in seen], [7, 4, 7])     # 두 번째 단계는 가슴 예측을 부르지 않음
        self.assertEqual(first[0, 0, 0].item(), 1.0)
        self.assertEqual(second[0, 0, 0].item(), 0.0)
        self.assertEqual((regional.calls, regional.blended_calls), (2, 1))

        seen.clear()                                            # 가슴 전용 참조(조각판) 2토큰을 붙여도 앞 4개만 섞음
        refs = (torch.zeros(1, 2, 2), torch.tensor([[[10, 0, 0, 0], [10, 0, 1, 0]]]))
        with rc.RegionalChest(pipe, weights, torch.ones(1, 4, 3), torch.zeros(1, 4, 4), chest_references=refs):
            out = pipe.transformer.forward(**kw)[0]

        self.assertEqual([s["n"] for s in seen], [7, 6])
        self.assertEqual(out[0, :, 0].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        seen.clear()                                            # region: 가슴 칸(+여유 0)만 보고 그 칸만 섞음
        with rc.RegionalChest(pipe, weights, torch.ones(1, 4, 3), torch.zeros(1, 4, 4), chest_references=refs,
                              chest_context="region", context_margin=0) as regional:
            out = pipe.transformer.forward(**kw)[0]

        self.assertEqual([s["n"] for s in seen], [7, 3])        # 생성 대상 1칸 + 조각판 2칸
        self.assertEqual(out[0, :, 0].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(regional.context_tokens, 1)
        with self.assertRaises(ValueError):
            rc.RegionalChest(pipe, weights, torch.ones(1, 4, 3), torch.zeros(1, 4, 4), chest_context="face")

    def test_step_strengths_scale_and_skip(self):
        seen = []

        class Transformer:
            def forward(self, **kw):
                seen.append(kw["hidden_states"].shape[1])
                return (kw["encoder_hidden_states"].mean() * torch.ones_like(kw["hidden_states"]),)

        class Pipe:
            transformer = Transformer()

        target_ids = torch.tensor([[0, r, c, 0] for r in range(2) for c in range(2)])
        kw = dict(hidden_states=torch.zeros(1, 4, 2), img_ids=target_ids[None],
                  encoder_hidden_states=torch.zeros(1, 5, 3), txt_ids=torch.zeros(1, 5, 4), timestep=torch.tensor([1.0]))
        weights = np.array([[1.0, 0.5], [0.0, 0.0]], np.float32)
        pipe = Pipe()
        with rc.RegionalChest(pipe, weights, torch.ones(1, 4, 3), torch.zeros(1, 4, 4),
                              step_strengths=(1.0, 0.5, 0, 0)) as regional:
            outs = [pipe.transformer.forward(**kw)[0][0, :2, 0].tolist() for _ in range(4)]

        self.assertEqual(outs, [[1.0, 0.5], [0.5, 0.25], [0.0, 0.0], [0.0, 0.0]])   # 가중치 × 단계 세기
        self.assertEqual(seen, [4, 4, 4, 4, 4, 4])            # 세기 0인 단계는 가슴 예측을 부르지 않음
        self.assertEqual((regional.calls, regional.blended_calls, regional.blended_tokens), (4, 2, 2))

    def test_step_strengths_validated(self):
        self.assertEqual(rc.validate_step_strengths([1, 0.5, 0, 0]), (1.0, 0.5, 0.0, 0.0))
        for bad in ((1.0, 0.5), (0, 0, 0, 0), (1.2, 0, 0, 0), (-0.1, 1, 0, 0)):
            with self.assertRaises(ValueError):
                rc.validate_step_strengths(bad)

        with self.assertRaises(ValueError):
            rc.RegionalChest(object(), np.zeros((2, 2)), None, None, active_steps=1, step_strengths=(1, 0, 0, 0))

    def test_dilate_grid(self):
        m = np.zeros((5, 5), bool)
        m[2, 2] = True
        self.assertEqual(int(rc.dilate_grid(m, 1).sum()), 9)
        self.assertEqual(int(rc.dilate_grid(m, 0).sum()), 1)


if __name__ == "__main__":
    unittest.main()
