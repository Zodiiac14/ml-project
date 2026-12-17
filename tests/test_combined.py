"""CPU-only tests of causal targets, gradient flow and restart via the real CLI."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import finetune_lora as ft


class TinyLM:
    """Character tokenizer, small frozen backbone, deterministic fake answers."""

    special = {ft.Q_OPEN: 1, ft.Q_CLOSE: 2, ft.R_OPEN: 3, ft.R_CLOSE: 4}
    pad_id = eos_id = 0
    device = "cpu"
    commit = "fixture"
    blocks_path = "blocks"
    pad_left = ft.QueryLM.pad_left

    def __init__(self):
        torch.manual_seed(12)
        self.answer_first_id = self.encode(ft.ANSWER_CUE)[0]
        self.model = nn.Module()
        self.model.embed = nn.Embedding(128, 64)
        self.model.blocks = nn.Sequential(nn.Linear(64, 128))
        self.model.requires_grad_(False).eval()

    def encode(self, text):
        return [5 + ord(char) % 123 for char in text]

    def forward(self, ids, mask):
        logits = self.model.blocks(self.model.embed(ids))
        if logits.requires_grad:
            logits.retain_grad()
        self.logits = logits
        return SimpleNamespace(logits=logits)

    def generate(self, batch, *_args, **_kwargs):
        return ["42"] * len(batch)

    def answer_from(self, gen):
        return {"answer": gen}


def rows(prefix="train"):
    for i, (route, decision) in enumerate(((True, None), (True, 0), (False, 1), (False, 0))):
        source = "popqa" if route else "gsm8k"
        key = f"{prefix}-{i}"
        d = dict(id=key, source=source, needs_search=route, prompt=f"Question {i}?", answers=["42"])
        r = dict(id=key, source=source, source_prior=route, label=decision, question=ft.format_question(d),
                 search=dict(query="test", passage="evidence", correct=True), no_search=dict(correct=False))
        yield r, d


def examples(lm, mode="combined", fraction=0., split="train"):
    args = SimpleNamespace(label_source=mode, unlabeled="skip", chat_fraction=fraction,
                           seed=17, max_answer_tokens=64, max_len=1024)
    return ft.build_examples(lm, rows(split), args, split)


class Combined(unittest.TestCase):
    def setUp(self):
        self.lm = TinyLM()

    def test_targets_and_gradients(self):
        lm = self.lm
        wrapper = ft.attach_lora(lm, rank=2, alpha=4, dropout=0.)["blocks.0"]
        batch = examples(lm)
        ids, mask, targets, roles = ft.collate(lm, batch)
        pos = [ids.size(1) - len(e["ids"]) + e["dec_pos"] for e in batch]
        self.assertEqual(roles[0, pos[0]], ft.CONTEXT)
        self.assertEqual(ids[1, pos[1]], lm.special[ft.Q_OPEN])
        self.assertEqual(targets[1, pos[1]], lm.answer_first_id)
        self.assertEqual(ids[2, pos[2]], lm.answer_first_id)
        self.assertEqual(targets[2, pos[2]], lm.special[ft.Q_OPEN])
        self.assertFalse(roles[mask == 0].any())
        self.assertTrue((roles[0, pos[0]+1:pos[0]+6] == ft.QUERY).all())
        self.assertTrue((roles[0, pos[0]+6:-4] == ft.CONTEXT).all())
        self.assertTrue((roles[0, -4:] == ft.ANSWER).all())
        loss, total = ft.batch_loss(lm, batch, 10., 2., 3.)
        self.assertEqual(total, 3 * 10 + 10 * 2 + 3 * int((roles == ft.ANSWER).sum()))
        loss.backward()
        grad = lm.logits.grad
        self.assertEqual(grad[0, pos[0]-1].abs().sum(), 0.)
        self.assertLess(grad[1, pos[1]-1, lm.answer_first_id], 0.)
        self.assertGreater(grad[1, pos[1]-1, lm.special[ft.Q_OPEN]], 0.)
        self.assertLess(grad[2, pos[2]-1, lm.special[ft.Q_OPEN]], 0.)
        for group in (ft.QUERY, ft.ANSWER):
            self.assertGreater(grad[0, :-1][roles[0, 1:] == group].abs().sum(), 0.)
        self.assertEqual(grad[:, :-1][roles[:, 1:] == ft.CONTEXT].abs().sum(), 0.)
        self.assertGreater(wrapper.lora_B.grad.abs().sum(), 0.)
        self.assertIsNone(wrapper.base.weight.grad)
        query_only, _ = ft.batch_loss(lm, batch, 0., 1., 0.)
        query_only.backward()
        self.assertEqual(lm.logits.grad[:, :-1][roles[:, 1:] != ft.QUERY].abs().sum(), 0.)

    def test_validation_drops_only_missing_decisions(self):
        batch = examples(self.lm)
        result = ft.val_metrics(self.lm, batch, 1024, 2)
        self.assertEqual(result["n_decisions"], 3)
        self.assertAlmostEqual(result["true_search_rate"], 1/3)
        masked = ft.val_metrics(self.lm, batch[:1], 1024, 2)
        self.assertIsNone(masked["decision_acc"])
        self.assertIsNone(masked["token_ce"]["decision"])
        self.assertGreater(masked["token_ce"]["answer"], 0.)

    def test_legacy_modes_and_train_only_augmentation(self):
        original = examples(self.lm)
        for mode, n in (("model", 3), ("dataset", 4)):
            batch = examples(self.lm, mode)
            self.assertEqual(len(batch), n)
            ids, _, labels, _ = ft.collate(self.lm, batch)
            self.assertTrue(torch.equal(ids, labels))
            if mode == "dataset":
                self.assertEqual([e["ids"] for e in batch], [e["ids"] for e in original])
        wrapped = examples(self.lm, fraction=1.)
        self.assertNotEqual(wrapped, original)
        self.assertEqual(wrapped, examples(self.lm, fraction=1.))
        for split in ("val", "test"):
            self.assertEqual(examples(self.lm, fraction=1., split=split), examples(self.lm, split=split))

    def test_invalid_splits_and_weights(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (["--train-split", "test"], ["--unlabeled", "search"], ["--answer-weight", "nan"],
                        ["--chat-fraction", "1.1"], ["--label-source", "dataset", "--chat-fraction", ".2"]):
                with self.assertRaises(SystemExit):
                    ft.main(["train", "--label-source", "combined", *bad])

    def test_resume_matches_uninterrupted_and_evaluates(self):
        with tempfile.TemporaryDirectory(dir=".") as directory, patch.object(ft, "load_model", side_effect=lambda _: TinyLM()), \
                patch.object(ft, "_plot_curve"), contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            for folder in ("data", "labels"):
                (root / folder).mkdir()
            for split in ("train", "val", "test"):
                for folder, records in zip(("labels", "data"), zip(*rows(split))):
                    (root / folder / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            common = ["--data-dir", str(root / "data"), "--labels-dir", str(root / "labels")]
            train = ["train", "--label-source", "combined", "--rank", "2", "--alpha", "4", "--dropout", ".2",
                     "--epochs", "2", "--accum", "1", "--max-batch-size", "2", "--save-every", "1",
                     "--eval-split", "val", *common, "--out-dir"]
            out = root / "resume"
            ft.main(train + [str(out), "--max-steps", "1"])
            ck = torch.load(out / "checkpoint.pt", weights_only=True)
            self.assertEqual(ck["step"], 1)
            self.assertFalse((out / "adapter.pt").exists())
            with self.assertRaises(SystemExit):
                ft.main(train + [str(out), "--decision-weight", "1"])
            ft.main(train + [str(out)])
            ft.main(train + [str(root / "full")])
            saved = torch.load(out / "adapter.pt", weights_only=True)
            full = torch.load(root / "full" / "adapter.pt", weights_only=True)
            self.assertEqual(saved["config"]["steps_per_epoch"], [2, 2])
            for key in ("A", "B"):
                self.assertTrue(torch.equal(saved["weights"]["blocks.0"][key], full["weights"]["blocks.0"][key]))
            self.assertTrue((out / "eval_val.json").exists())
            self.assertTrue((out / "checkpoint.pt").exists())
            ft.main(["eval", "--adapter", str(out), *common])
            report = json.loads((out / "eval_test.json").read_text())
            self.assertEqual(report["n_gradable"], 4)
            self.assertEqual(report["methods"]["fine-tuned model decides"]["accuracy"], 1.)
            self.assertEqual(report["n_factual_labeled"], 1)
            self.assertEqual(len((out / "eval_test_rows.jsonl").read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
