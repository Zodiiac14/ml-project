import unittest
import numpy as np
from retrieval.cost import top, decide, paired_ci


class CostTests(unittest.TestCase):
    def test_budget_and_ties(self):
        p = np.array([[.5, .25], [.25, .5], [0, 1], [.5, .5]])
        np.testing.assert_equal(decide(p, .25), [False, False, True, False])
        np.testing.assert_equal(decide(p, 0., .25), [False, False, True, False])
        for b in [0., .33, 1.]:
            self.assertEqual(top(np.ones(10), b, 17).sum(), int(10*b))
        with self.assertRaises(ValueError):
            top(np.ones(4), 1.1, 0)

    def test_paired(self):
        m = np.array([True, False])
        self.assertEqual(paired_ci(np.eye(2), m, m, 0)["ci95"], [0., 0.])
