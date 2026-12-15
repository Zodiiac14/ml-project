import unittest
from pathlib import Path
import numpy as np
from retrieval.data import load, load_split, features, unique, FEATURES


class DataTests(unittest.TestCase):
    def test_original_data(self):
        train, val, test = load()
        self.assertEqual([s.y.shape for s in (train, val, test)], [(16000, 2), (2000, 2), (2000, 2)])
        self.assertEqual(len(set(train.ids + val.ids + test.ids)), 20000)
        self.assertEqual(set(map(tuple, train.y)), {(0, 0), (1, 0), (0, 1), (1, 1)})
        self.assertEqual(train.x.shape[1], len(FEATURES))

    def test_leakage(self):
        router = dict(entropy=1., p_answer=.6, p_web_query=.05, top5=[["a", .6], ["b", .1]])
        expected = features("Who wrote it?", router)
        for key in ["source", "nll", "gold", "correct", "passage", "answer", "label"]:
            router[key] = "poison"
        np.testing.assert_equal(expected, features("Who wrote it?", router))

    def test_reject_duplicates(self):
        with self.assertRaises(ValueError):
            unique([{"id": "bad"}] * 2)
        seen = set()
        load_split(Path("."), "val", seen)
        with self.assertRaises(ValueError):
            load_split(Path("."), "val", seen)
