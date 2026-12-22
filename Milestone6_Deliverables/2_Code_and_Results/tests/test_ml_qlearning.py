import unittest

from aco import evaluate
from ml_qlearning import (
    QLearningConfig,
    confidence_interval_95,
    rollout_qpolicy,
    train_qlearning,
)
from run_milestone5 import load_problem


class QLearningTests(unittest.TestCase):
    def test_training_is_deterministic_and_generalizes_zero_shot(self):
        cfg = QLearningConfig(episodes=100)
        p1 = train_qlearning(config=cfg, seed=0)
        p2 = train_qlearning(config=cfg, seed=0)
        self.assertEqual(p1.weights, p2.weights)
        self.assertEqual(len(p1.train_history), 100)

        for case in ('exact6', 'reference30', 'battery75'):
            prob = load_problem(case)
            sol = rollout_qpolicy(prob, p1, seed=0, rollouts=1)
            self.assertEqual(evaluate(prob, sol.routes), sol)
            self.assertTrue(sol.feasible, f'Expected feasible zero-shot rollout on {case}')

    def test_confidence_interval_helper(self):
        mu, hw = confidence_interval_95([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(mu, 3.0)
        self.assertGreater(hw, 0.0)


if __name__ == '__main__':
    unittest.main()
