"""Two Bernoulli marginals for direct and retrieved correctness."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from finetune_lora import auroc


def calibration(logits, targets):
    """Choose a positive temperature per head on validation, with identity as an option."""
    grid = torch.tensor([1., .7, .8, .9, .95, 1.05, 1.1, 1.2, 1.4, 1.6, 2.])
    scaled = logits[None] / grid[:, None, None]
    losses = bce(scaled, targets.expand_as(scaled), reduction="none").mean(1)
    return grid[losses.argmin(0)]


def diagnostics(p, y):
    result = {}
    for j, key in enumerate(("direct", "retrieved")):
        pred, obs = p[:, j].astype(float), y[:, j]
        if not (np.isfinite(pred) & (pred >= 0) & (pred <= 1)).all():
            raise ValueError("invalid probability")
        clipped = np.clip(pred, 1e-12, 1 - 1e-12)
        bins, ece = [], 0.
        for i in range(10):
            ix = np.minimum((pred*10).astype(int), 9) == i
            if ix.any():
                avg, rate = float(pred[ix].mean()), float(obs[ix].mean())
                ece += abs(avg - rate) * ix.mean()
                bins.append(dict(bin=i, n=int(ix.sum()), predicted=avg, observed=rate))
        result[key] = dict(bce=float(-np.where(obs, np.log(clipped), np.log1p(-clipped)).mean()),
                           brier=float(((obs - pred)**2).mean()), auroc=auroc(pred, obs),
                           ece=float(ece), bins=bins)
    return result


def network(kind, size):
    if kind == "logistic":
        return nn.Linear(size, 2)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(size, 32), nn.ReLU(), nn.Linear(32, 2))
    raise ValueError(kind)


def fit(train, val, kind, seed, epochs=40):
    if (train.name, val.name) != ("train", "val") or set(train.ids) & set(val.ids):
        raise ValueError("expected isolated training and validation data")
    torch.manual_seed(seed)
    x, v = (torch.tensor(s.x, dtype=torch.float32) for s in (train, val))
    y, vy = (torch.tensor(s.y, dtype=torch.float32) for s in (train, val))
    mean, sd = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    x, v = (x - mean) / sd, (v - mean) / sd
    model = network(kind, x.shape[1])
    lr = .025 if kind == "logistic" else .005
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    best, history = float("inf"), []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = bce(model(x[batch]), y[batch])
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = bce(model(v), vy).item()
            history.append(score)
            if score < best:
                best, chosen, state = score, epoch, deepcopy(model.state_dict())
    model.load_state_dict(state)
    with torch.no_grad():
        logits = model(v)
        temp = calibration(logits, vy)
        score = bce(logits / temp, vy).item()
    info = dict(kind=kind, epoch=chosen, val_bce=score, raw_val_bce=best,
                history=history, temperature=temp.tolist(), lr=lr)
    return dict(info=info, state=state, mean=mean, sd=sd)


@torch.no_grad()
def predict(fitted, x, calibrated=True):
    model = network(fitted["info"]["kind"], len(fitted["mean"]))
    model.load_state_dict(fitted["state"])
    inputs = (torch.as_tensor(x, dtype=torch.float32) - fitted["mean"]) / fitted["sd"]
    temp = torch.tensor(fitted["info"]["temperature"]) if calibrated else 1.
    return torch.sigmoid(model(inputs) / temp).numpy().astype(float)
