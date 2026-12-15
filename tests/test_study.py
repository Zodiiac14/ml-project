"""Exercise the CLI and independently replay the published per-question decisions."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from retrieval.data import load, rows, REVISION
from retrieval.hidden import fingerprint
from retrieval.run import main
from retrieval.value import predict


class StudyTests(unittest.TestCase):
    def test_replay(self):
        out = Path("results/offline")
        result = json.loads((out / "results.json").read_text())
        test = load()[2]
        predictions = list(rows(out / "predictions.jsonl"))
        self.assertEqual([p["id"] for p in predictions], test.ids)
        gain = np.array([p["p1"] - p["p0"] for p in predictions])
        for entry in result["models"][result["selected"]]["cost"]:
            action = gain > entry["penalty"]
            correct = test.y[np.arange(len(action)), action.astype(int)]
            self.assertEqual(correct.mean(), entry["analytic"]["accuracy"])
            self.assertEqual(action.mean(), entry["analytic"]["search"])
        for i in range(len(result["matched"]["mlp"])):
            self.assertEqual(len({curve[i]["search"] for curve in result["matched"].values()}), 1)

    def test_cli_hidden_fixture(self):
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder)
            splits = load()
            for split in splits:
                x = np.ones((len(split.ids), 2), np.float16)
                np.savez(path / f"{split.name}.npz", x=x, ids=split.ids,
                         digest=fingerprint(split), revision=REVISION)
            out = path / "fixture"
            main(["--output", str(out), "--hidden", str(path), "--budget", ".25",
                  "--penalty", ".075", "--abstain", ".1"])
            r = json.loads((out / "results.json").read_text())
            self.assertEqual(r["config"]["n_features"], 12)
            self.assertTrue((out / "selective.png").is_file())
            self.assertTrue((out / "budgets.png").is_file())
            for model in r["models"].values():
                self.assertTrue(all(e["capped"]["search"] <= .25 for e in model["cost"]))
            f = torch.load(out / (r["selected"] + ".pt"), weights_only=True)
            x = np.column_stack([splits[2].x, np.ones((2000, 2))])
            np.testing.assert_allclose(predict(f, x), [[p["p0"], p["p1"]] for p in rows(out / "predictions.jsonl")])

    def test_bad_flags(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["--penalty", "-1"], ["--abstain", "nan"], ["--budget", "2"]):
                with self.assertRaises(SystemExit):
                    main(args)
