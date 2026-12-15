"""Cost and budget constraints for a batch of independent questions."""
import numpy as np
from .confidence import threshold, report, metrics


def delta(p):
    return p[:, 1] - p[:, 0]


def top(scores, fraction, seed):
    """Exact quota with seeded random tie breaking independent of outcomes."""
    if not 0 <= fraction <= 1 or not np.isfinite(scores).all():
        raise ValueError("invalid budget or scores")
    order = np.lexsort((np.random.default_rng(seed).random(len(scores)), -scores))
    mask = np.zeros(len(scores), bool)
    mask[order[:int(fraction * len(scores))]] = True
    return mask


def decide(p, penalty, budget=1., seed=17):
    gain = delta(p)
    return (gain > penalty) & top(gain, budget, seed)


def sweep(val, test, pv, pt, penalties, budget, seed):
    out = []
    for penalty in penalties:
        cutoff = threshold(delta(pv), val.y, penalty)
        out.append(dict(penalty=penalty, validation_threshold=cutoff,
                        analytic=report(test, decide(pt, penalty), penalty),
                        capped=report(test, decide(pt, penalty, budget, seed), penalty),
                        tuned=report(test, delta(pt) >= cutoff, penalty)))
    return out


def matched(test, scores, budgets, seed, penalty):
    return {name: [metrics(test.y, top(score, b, seed), penalty) for b in budgets]
            for name, score in scores.items()}


def paired_ci(y, a, b, seed):
    """Paired question bootstrap for the difference A minus B in overall accuracy."""
    diff = np.where(a, y[:, 1], y[:, 0]) - np.where(b, y[:, 1], y[:, 0])
    rng = np.random.default_rng(seed)
    sampled = [rng.choice(diff, size=(100, len(diff))).mean(1) for _ in range(20)]
    return dict(difference=float(diff.mean()), ci95=np.quantile(sampled, [.025, .975]).tolist())
