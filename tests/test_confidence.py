import unittest
import numpy as np
from retrieval.confidence import threshold, metrics


class ConfidenceTests(unittest.TestCase):
    def test_no_partial_ties(self):
        x = np.array([1., 1., 2.])
        y = np.array([[1, 0], [0, 1], [0, 1]])
        self.assertEqual(threshold(x, y, .1), 2.)
        self.assertGreater(threshold(x, y, 1.), 2.)

    def test_metrics(self):
        m = metrics(np.array([[0, 1], [1, 0], [0, 0]]), np.array([1, 0, 1]), .2)
        self.assertEqual(m["accuracy"], 2/3)
        self.assertAlmostEqual(m["utility"], 1.6/3)
