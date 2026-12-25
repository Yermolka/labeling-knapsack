import unittest

from method import bellman
from problem import BUDGET, make_data
from verification import cert, count_optima, time_changes, trace


class TestReport(unittest.TestCase):
    def test_optimum_count(self):
        self.assertEqual(count_optima([2, 2], [4, 4], 2), 2)
        self.assertEqual(count_optima([1, 2], [5, 5], 2), 2)
        self.assertEqual(count_optima(*make_data(), BUDGET), 1)

    def test_relaxed_optimum(self):
        result = cert(*make_data(), BUDGET)
        self.assertEqual(result["lp"], 105.625)
        self.assertEqual(result["dual"], 105.625)
        self.assertEqual(result["kkt"], 0)
        self.assertEqual(result["rounded"], 105)
        toy = cert([6, 5, 5], [8, 6, 6], 10)
        self.assertAlmostEqual(toy["lp"], 12.8)
        self.assertEqual(toy["rounded"], 8)

    def test_processing_order(self):
        for seed in range(10):
            t, v = make_data(seed=seed)
            expected = bellman(t, v, BUDGET)[1][0][BUDGET]
            for by_rate in [True, False]:
                scores, _ = trace(t, v, BUDGET, by_rate)
                self.assertEqual(scores, sorted(scores))
                self.assertEqual(scores[-1], expected)

    def test_reserve_and_delays(self):
        t, v = make_data()
        plan, _ = bellman(t, v, BUDGET)
        self.assertEqual(bellman(t, v, BUDGET-10)[1][0][-1], 97)
        changes = time_changes(t, v, BUDGET, plan)
        self.assertEqual(changes[0]["changed"], 0)
        self.assertEqual(changes[1]["changed"], 12)


if __name__ == "__main__":
    unittest.main()
