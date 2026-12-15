import unittest

from tlbo_validation import rastrigin, rosenbrock, solve_continuous_tlbo, sphere


class ContinuousTLBOValidationTests(unittest.TestCase):
    def test_sphere_converges_near_zero_and_is_deterministic(self):
        val1, evals1 = solve_continuous_tlbo(sphere, dim=10, low=-100.0, high=100.0,
                                             population=30, evaluations=10000, elites=2, seed=0)
        val2, evals2 = solve_continuous_tlbo(sphere, dim=10, low=-100.0, high=100.0,
                                             population=30, evaluations=10000, elites=2, seed=0)
        self.assertEqual(val1, val2)
        self.assertEqual(evals1, 10000)
        self.assertEqual(evals2, 10000)
        self.assertLess(val1, 1e-6)

    def test_rastrigin_and_rosenbrock_make_strong_progress(self):
        ras_val, _ = solve_continuous_tlbo(rastrigin, dim=5, low=-5.12, high=5.12,
                                           population=30, evaluations=6000, elites=2, seed=1)
        ros_val, _ = solve_continuous_tlbo(rosenbrock, dim=5, low=-30.0, high=30.0,
                                           population=30, evaluations=8000, elites=2, seed=1)
        self.assertLess(ras_val, 5.0)
        self.assertLess(ros_val, 5.0)


if __name__ == '__main__':
    unittest.main()
