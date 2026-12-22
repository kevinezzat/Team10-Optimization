import unittest
from dataclasses import replace

from aco import evaluate, exact_optimum
from run_milestone5 import load_problem
from tlbo import TLBOConfig, decode_vector, solve_tlbo


class RoutingTLBOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem6 = load_problem('exact6')
        cls.problem7 = load_problem('exact7')

    def test_seeded_reproducibility_budget_and_exact6_optimum(self):
        config = TLBOConfig(population=10, evaluations=105, elites=2)
        result = solve_tlbo(self.problem6, config, seed=2)
        self.assertEqual(result, solve_tlbo(self.problem6, config, seed=2))
        self.assertEqual(result.evaluations, 105)
        self.assertEqual(result.history[-1][0], 105)
        self.assertTrue(result.best.feasible)
        costs = [cost for _, cost, _ in result.history if cost is not None]
        self.assertEqual(costs, sorted(costs, reverse=True))
        self.assertEqual(evaluate(self.problem6, result.best.routes), result.best)
        self.assertTrue(all(self.problem6.compatible(k, task)
                            for k, route in enumerate(result.best.routes) for task in route))
        self.assertAlmostEqual(result.best.objective, exact_optimum(self.problem6).objective)

    def test_exact7_reaches_known_optimum_within_budget(self):
        config = TLBOConfig(population=20, evaluations=400, elites=2)
        result = solve_tlbo(self.problem7, config, seed=0)
        self.assertTrue(result.best.feasible)
        self.assertAlmostEqual(result.best.objective, exact_optimum(self.problem7).objective)

    def test_impossible_resource_limits_leave_complete_infeasible_solution(self):
        problem = replace(self.problem6, t_max=1.0, payload=[0.1, 0.1], battery=[0.1, 0.1])
        result = solve_tlbo(problem, TLBOConfig(population=4, evaluations=12, elites=1), seed=0)
        self.assertFalse(result.best.feasible)
        self.assertGreater(result.best.violation, 0.0)
        self.assertEqual(evaluate(problem, result.best.routes), result.best)
        self.assertTrue(all(cost is None for _, cost, _ in result.history))

    def test_config_and_problem_validation(self):
        with self.assertRaises(ValueError):
            TLBOConfig(population=1)
        with self.assertRaises(ValueError):
            TLBOConfig(population=10, elites=10)
        with self.assertRaises(ValueError):
            TLBOConfig(teaching_factor=3)
        bad_problem = replace(self.problem6, m_a=0, ttype=[2] * self.problem6.n)
        with self.assertRaisesRegex(ValueError, 'no compatible vehicle'):
            solve_tlbo(bad_problem)
        with self.assertRaises(ValueError):
            decode_vector(self.problem6, [0.5] * self.problem6.n)

    def test_battery75_achieves_feasibility(self):
        battery75 = load_problem('battery75')
        result = solve_tlbo(battery75, TLBOConfig(population=20, evaluations=300, elites=2), seed=0)
        self.assertTrue(result.best.feasible)
        self.assertEqual(evaluate(battery75, result.best.routes), result.best)


if __name__ == '__main__':
    unittest.main()
