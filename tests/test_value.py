from types import SimpleNamespace
import unittest
import numpy as np
import torch
from retrieval.value import fit, predict, calibration, diagnostics


class ValueTests(unittest.TestCase):
    def test_temperature_and_bins(self):
        t = calibration(torch.tensor([[-4., 4.], [4., -4.]]), torch.tensor([[1., 1.], [0., 0.]]))
        self.assertGreater(t[0], 1.)
        self.assertLess(t[1], 1.)
        y = np.array([[0, 1], [1, 0]])
        for d in diagnostics(y, y).values():
            self.assertEqual(d["auroc"], 1.)
            self.assertEqual(d["ece"], 0.)
            self.assertEqual(d["brier"], 0.)

    def test_training_only(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(512, 2))
        train = SimpleNamespace(name="train", x=x, ids=list(range(len(x))), y=x > 0)
        val = SimpleNamespace(name="val", x=x+1, ids=list(range(512, 1024)), y=x > -1)
        for kind in ("logistic", "mlp"):
            model = fit(train, val, kind, seed=1, epochs=25)
            np.testing.assert_allclose(model["mean"], x.mean(0), atol=1e-6)
            p = predict(model, val.x)
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertGreater(((p > .5) == val.y).mean(), .8)
        with self.assertRaises(ValueError):
            fit(val, train, "mlp", seed=1)
        val.ids = train.ids
        with self.assertRaises(ValueError):
            fit(train, val, "mlp", seed=1)
