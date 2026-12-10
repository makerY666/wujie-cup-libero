"""Tests for final-uninterrupted target credit and score boundaries."""

import unittest

from libero_challenge.scoring import score_targets, update_attainment


class ScoringTests(unittest.TestCase):
    def test_loss_clears_credit_and_regain_restarts_interval(self):
        attainment = [None]
        trace = [True, True, False, True, True]
        for step, state in enumerate(trace, start=1):
            update_attainment(attainment, step, [state])
        self.assertEqual(attainment, [4])

    def test_completion_requires_final_state(self):
        attainment = [None]
        update_attainment(attainment, 2, [True])
        update_attainment(attainment, 3, [False])
        self.assertEqual(score_targets(attainment, [300])["automatic_score"], 0.)

    def test_efficiency_boundaries(self):
        self.assertAlmostEqual(score_targets([150], [300])["efficiency_score"], 40.)
        self.assertAlmostEqual(score_targets([300], [300])["efficiency_score"], 20.)
        self.assertAlmostEqual(score_targets([450], [300])["efficiency_score"], 0.)
        self.assertAlmostEqual(score_targets([500], [300])["efficiency_score"], 0.)

    def test_two_targets_share_weight(self):
        scores = score_targets([100, None], [300, 300])
        self.assertAlmostEqual(scores["completion_score"], 30.)
        self.assertAlmostEqual(scores["efficiency_score"], 20.)
        self.assertAlmostEqual(scores["automatic_score"], 50.)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            update_attainment([None], 1, [True, False])
        with self.assertRaises(TypeError):
            update_attainment([None], 1, [1])
        with self.assertRaises(ValueError):
            score_targets([], [])
        with self.assertRaises(ValueError):
            score_targets([1], [0])


if __name__ == "__main__":
    unittest.main()
