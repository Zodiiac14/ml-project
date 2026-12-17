from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from label_with_model import decision_prompt
from retrieval.hidden import aligned, extract


class HiddenTests(unittest.TestCase):
    def test_no_retrieval_by_construction(self):
        s = SimpleNamespace(ids=["b", "a"], name="train", questions=["Longer?", "A?"])
        def features(batch, layers):
            self.assertEqual(layers, [23])
            return [({}, np.array([[len(q), 0]])) for q in batch]
        lm = SimpleNamespace(encode=list, features=features, n_layers=24)
        with TemporaryDirectory(dir=".") as folder:
            out = Path(folder)
            extract(lm, s, out)
            extract(None, s, out)  # restart
            np.testing.assert_equal(aligned(s, out)[:, 0], [len(decision_prompt(q)) for q in s.questions])
            s.ids.reverse()
            with self.assertRaises(ValueError):
                aligned(s, out)
            s.ids.reverse()
            s.questions.reverse()
            with self.assertRaises(ValueError):
                aligned(s, out)
