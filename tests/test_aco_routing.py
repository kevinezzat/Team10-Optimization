import unittest
from dataclasses import replace
from itertools import permutations, product

from aco import ACOConfig, evaluate, exact_optimum, solve_aco
from run_milestone5 import CASES, baseline_rows, load_problem


class RoutingACOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = load_problem('exact6')

    def test_exact_oracle_matches_independent_full_route_enumeration(self):
        problem = self.problem
        tasks = range(1, problem.n + 1)
        costs = []
        for assignment in product(range(problem.m), repeat=problem.n):
            if not all(problem.compatible(k, t) for k, t in zip(assignment, tasks)):
                continue
            routes = [[t for t, vehicle in zip(tasks, assignment) if vehicle == k] for k in range(problem.m)]
            for candidate in product(*(permutations(route) for route in routes)):
                solution = evaluate(problem, candidate)
                if solution.feasible:
                    costs.append(solution.objective)
        self.assertAlmostEqual(exact_optimum(problem).objective, min(costs))

    def test_seeded_budget_history_and_feasible_task_coverage(self):
        config = ACOConfig(ants=10, evaluations=103)
        result = solve_aco(self.problem, config, seed=4)
        self.assertEqual(result, solve_aco(self.problem, config, seed=4))
        self.assertEqual(result.evaluations, 103)
        self.assertEqual([row[0] for row in result.history], [*range(10, 101, 10), 103])
        self.assertTrue(result.best.feasible)
        costs = [cost for _, cost, _ in result.history if cost is not None]
        self.assertEqual(costs, sorted(costs, reverse=True))
        self.assertEqual(evaluate(self.problem, result.best.routes), result.best)
        self.assertTrue(all(self.problem.compatible(k, task)
                            for k, route in enumerate(result.best.routes) for task in route))
        self.assertAlmostEqual(result.best.objective, exact_optimum(self.problem).objective)

    def test_impossible_resource_limits_leave_a_complete_infeasible_solution(self):
        problem = replace(self.problem, t_max=1.0, payload=[0.1, 0.1], battery=[0.1, 0.1])
        result = solve_aco(problem, ACOConfig(ants=2, evaluations=5, evaporation=1.0))
        self.assertFalse(result.best.feasible)
        self.assertGreater(result.best.violation, 0.0)
        self.assertEqual(evaluate(problem, result.best.routes), result.best)
        self.assertTrue(all(cost is None for _, cost, _ in result.history))
        self.assertIsNone(exact_optimum(problem))

    def test_incompatible_fleet_and_invalid_task_coverage_are_rejected(self):
        problem = replace(self.problem, m_a=0, ttype=[2] * self.problem.n)
        with self.assertRaisesRegex(ValueError, 'no compatible vehicle'):
            solve_aco(problem)
        with self.assertRaisesRegex(ValueError, 'each task exactly once'):
            evaluate(self.problem, ((1, 1), ()))

    def test_archived_routes_match_common_evaluator(self):
        problems = {name: load_problem(name) for name in CASES}
        baseline = list(baseline_rows(problems, range(5), {}))
        self.assertEqual(len(baseline), 80)
        self.assertTrue(all(row['seconds'] is None for row, _, _ in baseline))
