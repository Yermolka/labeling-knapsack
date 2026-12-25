import unittest

from experiment import brute_force
from method import bellman, fractional_bound, greedy
from problem import BUDGET, make_data, totals


class TestMethod(unittest.TestCase):
    def test_defense_example(self):
        t, v = [6, 5, 5], [8, 6, 6]
        plan, F = bellman(t, v, 10)
        self.assertEqual(plan, [1, 2])
        self.assertEqual(F[0][10], 12)
        self.assertEqual(brute_force(t, v, 10), 12)
        self.assertEqual(totals(greedy(t, v, 10), t, v), (6, 8))

    def test_against_enumeration(self):
        for seed in range(20):
            t, v = make_data(9, seed=seed)
            for budget in (0, 10, 25, 50, sum(t)):
                plan, F = bellman(t, v, budget)
                used, score = totals(plan, t, v)
                self.assertEqual(len(plan), len(set(plan)))
                self.assertLessEqual(used, budget)
                self.assertEqual(F[0][budget], score)
                self.assertEqual(score, brute_force(t, v, budget))
                self.assertLessEqual(score, fractional_bound(t, v, budget)+1e-10)

    def test_main_and_monotonicity(self):
        t, v = make_data()
        self.assertEqual(make_data(), (t, v))
        plan, F = bellman(t, v, BUDGET)
        self.assertEqual(totals(plan, t, v), (119, 105))
        self.assertEqual(len(plan), 12)
        self.assertEqual(F[0], sorted(F[0]))
        self.assertEqual(fractional_bound(t, v, BUDGET), 105.625)
        self.assertEqual(totals(greedy(t, v, BUDGET, False), t, v), (117, 66))

    def test_edge_cases(self):
        self.assertEqual(bellman([], [], 10)[0], [])
        self.assertEqual(bellman([12], [2], 10)[0], [])
        self.assertEqual(bellman([2], [4], 20)[1][0][20], 4)
        self.assertEqual(bellman([3, 3], [1, 1], 3)[0], [1])
        self.assertEqual(bellman([5], [1.5], 5)[1][0][5], 1.5)
        t, v = make_data()
        self.assertEqual(bellman(t, v, sum(t))[1][0][-1], sum(v))

    def test_invalid_inputs(self):
        for args in [([1], [], 1), ([0], [2], 3), ([2.5], [1], 3),
                     ([2], [-1], 1), ([2], [51], 1), ([3], [5], -1)]:
            with self.assertRaises(ValueError):
                bellman(*args)


if __name__ == "__main__":
    unittest.main()
