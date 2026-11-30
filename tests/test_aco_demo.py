import unittest
from math import sqrt
from random import Random

from aco_demo import CITIES, exact_optimum, sample_tour, solve_aco, tour_length, update_pheromone


class ACOTests(unittest.TestCase):
    def assert_closed_tour(self, tour):
        self.assertEqual(tour[0], 0)
        self.assertEqual(tour[-1], 0)
        self.assertEqual(sorted(tour[:-1]), list(range(len(CITIES))))

    def test_sampled_tours_visit_every_city_once_and_close(self):
        pheromone = [[1.0] * len(CITIES) for _ in CITIES]
        rng = Random(12)
        tours = [sample_tour(pheromone, rng) for _ in range(20)]
        for tour in tours:
            self.assert_closed_tour(tour)
        self.assertGreater(len(set(tours)), 1)
        self.assertAlmostEqual(tour_length((0, 2, 1, 3, 0)), 2 + 2 * sqrt(2))

    def test_same_seed_reproduces_tour_cost_and_history(self):
        settings = dict(seed=23, ants=2, iterations=8)
        self.assertEqual(solve_aco(**settings), solve_aco(**settings))

    def test_history_tracks_best_cost_across_iterations(self):
        settings = dict(seed=1, ants=1)
        result = solve_aco(iterations=8, **settings)
        self.assertEqual(len(result.history), 8)
        for iteration, cost in enumerate(result.history, start=1):
            self.assertEqual(cost, solve_aco(iterations=iteration, **settings).cost)
        self.assertGreater(result.history[0], result.history[-1])
        self.assertTrue(all(new <= old for old, new in zip(result.history, result.history[1:])))
        self.assertEqual(result.history[-1], tour_length(result.tour))

    def test_exact_and_aco_match_known_square_optimum(self):
        exact_tour, exact_cost = exact_optimum()
        self.assert_closed_tour(exact_tour)
        self.assertEqual(exact_cost, 4.0)
        result = solve_aco()
        self.assert_closed_tour(result.tour)
        self.assertEqual(result.cost, exact_cost)
        self.assertEqual(tour_length(result.tour), exact_cost)

    def test_pheromone_evaporates_and_reinforces_closed_tour(self):
        pheromone = [[1.0] * len(CITIES) for _ in CITIES]
        update_pheromone(pheromone, [((0, 1, 2, 3, 0), 4.0)])
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            self.assertAlmostEqual(pheromone[a][b], 0.7 + 0.25)
            self.assertAlmostEqual(pheromone[b][a], 0.7 + 0.25)
        self.assertAlmostEqual(pheromone[0][2], 0.7)
        self.assertAlmostEqual(pheromone[2][0], 0.7)

    def test_requires_ants_and_iterations(self):
        for settings in ({"ants": 0}, {"iterations": 0}):
            with self.subTest(**settings), self.assertRaises(ValueError):
                solve_aco(**settings)
