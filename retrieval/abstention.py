"""Three-way routing with a fixed payoff for declining a question."""
import numpy as np

from .confidence import metrics, report


def choices(p, penalty):
    values = p.copy()
    values[:, 1] -= penalty
    return values.argmax(1), values.max(1)


def select(p, penalty, reward):
    action, best = choices(p, penalty)
    return np.where(best >= reward, action, 2)


def evaluate(val, test, pv, pt, penalty, reward):
    _, v = choices(pv, penalty)
    # Include the analytic cutoff. Evaluate each candidate at the SAME decline payoff.
    grid = np.unique(np.r_[0., reward, np.quantile(v, np.arange(1, 100) / 100), 1.01])
    utility = [metrics(val.y, select(pv, penalty, c), penalty, reward)["utility"] for c in grid]
    cutoff = float(grid[np.argmax(utility)])
    results = {}
    for name, c in [("no_abstention", 0.), ("analytic", reward), ("tuned", cutoff)]:
        results[name] = report(test, select(pt, penalty, c), penalty, reward)
    curve = []
    for c in grid:
        m = metrics(test.y, select(pt, penalty, c), penalty, reward)
        risk = None if m["selective_accuracy"] is None else 1 - m["selective_accuracy"]
        curve.append(dict(threshold=float(c), risk=risk, **m))
    return dict(validation_cutoff=cutoff, validation_utility=max(utility), curve=curve, **results)
