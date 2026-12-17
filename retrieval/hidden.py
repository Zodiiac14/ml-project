"""Extract only final-block answer-independent features. No generation or retrieval."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from label_with_model import MODEL_NAME, QueryLM, decision_prompt, pick_device_dtype, run_batched
from .data import load, REVISION


def fingerprint(split):
    return hashlib.sha256("\0".join(map(decision_prompt, split.questions)).encode()).hexdigest()


def aligned(split, folder):
    with np.load(folder / f"{split.name}.npz", allow_pickle=False) as data:
        x = data["x"]
        if (data["ids"].tolist() != split.ids or data["digest"].item() != fingerprint(split)
                or data["revision"].item() != REVISION or x.ndim != 2 or x.shape[0] != len(split.ids)
                or not x.shape[1] or not np.isfinite(x).all()):
            raise ValueError(f"hidden feature mismatch for {split.name}")
        return x


def extract(lm, split, folder):
    path = folder / f"{split.name}.npz"
    if not path.exists():
        prompts = [lm.encode(decision_prompt(q)) for q in split.questions]
        def forward(batch):
            return [x[0] for _, x in lm.features(batch, [lm.n_layers - 1])]
        vectors = run_batched(forward, prompts, list(map(len, prompts)), 4096, 32)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, ids=split.ids, digest=fingerprint(split), revision=REVISION, x=np.stack(vectors))
        tmp.replace(path)
    print(split.name, aligned(split, folder).shape, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--revision", default=REVISION, choices=[REVISION])
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lm = QueryLM(MODEL_NAME, args.revision, *pick_device_dtype("cuda", "auto"))
    if lm.commit and lm.commit != args.revision:
        raise ValueError("unexpected model revision")
    for s in load():
        extract(lm, s, args.output)


if __name__ == "__main__":
    main()
