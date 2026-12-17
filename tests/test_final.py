import unittest

import numpy as np

from retrieval.final import auc_contrast, curve, exact, frontier, holm, rank


class FinalTests(unittest.TestCase):
    def test_curve_with_harm_and_ties(self):
        y = np.array([[0, 1], [1, 0], [1, 1]])
        r = rank(np.array([.8, .4, .5]))
        np.testing.assert_allclose(curve(y, r), [2/3, 1., 1., 2/3])
        self.assertEqual(set(rank(np.ones(4))), set(range(4)))

    def test_pareto_excludes_inferior_and_equal_more_costly(self):
        f = frontier({"old": np.array([.1,.4,.3,.4]), "new": np.array([.1,.2,.4,.5])},
                     ["old"], ["new"])
        self.assertEqual([v["k"] for v in f], [0, 1, 3])
        self.assertAlmostEqual(f[-1]["improvement"], .1)

    def test_paired_statistics(self):
        self.assertEqual(exact(4, 0), .125)
        self.assertEqual(exact(0, 0), 1.)
        self.assertEqual(exact(5, 3), exact(3, 5))
        x = [{"p_exact": p} for p in (.02,.01,.5)]
        holm(x)
        np.testing.assert_allclose([r["p_holm"] for r in x], [.04,.03,.5])
        a = np.array([0.,0.,1.,1.])
        b = np.ones(4)
        self.assertEqual(auc_contrast(a, b, a.astype(bool))["diff"], .5)
