import unittest
import numpy as np
from retrieval.abstention import select
from retrieval.confidence import metrics


class AbstentionTests(unittest.TestCase):
    def test_actions_and_ties(self):
        p = np.array([[.5, .75], [.0, .75], [.1, .25], [.25, .25]])
        a = select(p, .25, .25)
        np.testing.assert_equal(a, [0, 1, 2, 0])
        m = metrics(np.ones_like(p), a, .25, .25)
        self.assertEqual(m["coverage"], .75)
        self.assertEqual(m["utility"], .75)
        self.assertEqual(m["selective_accuracy"], 1.)
        self.assertEqual(m["accuracy"], .75)

    def test_decline_everything(self):
        m = metrics(np.ones((5, 2)), np.full(5, 2), .2, .3)
        self.assertIsNone(m["selective_accuracy"])
        self.assertEqual(m["accuracy"], 0.)
        self.assertEqual(m["utility"], .3)
