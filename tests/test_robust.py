import unittest
from retrieval.robust import compare, paraphrase


class RobustTests(unittest.TestCase):
    def test_pair_direction(self):
        r = compare([("no", "yes"), ("yes", "no"), ("yes", "yes")],
                    lambda qs: [int(q == "yes") for q in qs], .5)
        self.assertEqual((r["flips"], r["to_direct"], r["to_search"]), (2, 1, 1))
        self.assertEqual(paraphrase("How much is 5 plus 7?"), "Calculate 5 plus 7.")
