import unittest
from genai_lab.core.style_redraw_generation_contract import build_original_pose_prompt, review_generation

class GenerationContractTests(unittest.TestCase):
    def test_original_instruction_preserved_and_idempotent(self):
        base = "Flat male chest. Keep red 23 logo and short skirt."
        text = build_original_pose_prompt(base)
        self.assertTrue(text.startswith(base))
        self.assertEqual(build_original_pose_prompt(text), text)
        self.assertIn("same original gripping hand", text)
        self.assertIn("never keep duplicate", text)
        self.assertNotIn("symmetric features", text)

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            build_original_pose_prompt(" ")

    def test_missing_detector_evidence_cannot_pass(self):
        self.assertEqual(review_generation({})["state"], "held_for_review")

    def test_extra_hands_override_consistent_pose(self):
        record = {"hands": 3, "eligible_for_review": True,
                  "arm_evidence": {"state": "evidence_consistent", "issues": []}}
        decision = review_generation(record)
        self.assertIn("excess_hands_suspected", decision["findings"])
        self.assertFalse(decision["automatic_adoption_allowed"])

    def test_clean_detectors_do_not_prove_props_or_quality(self):
        record = {"hands": 2, "eligible_for_review": True,
                  "arm_evidence": {"state": "evidence_consistent", "issues": []}}
        self.assertEqual(review_generation(record)["state"], "visual_review_required")
        self.assertFalse(review_generation(record)["user_quality_approved"])
        self.assertEqual(
            review_generation(record, user_reported_errors=["floating_microphone"])["state"], "held_for_review"
        )
