"""Turn scores into a long-short portfolio and work out its returns."""
import numpy as np


def make_weights(scores, n_side=5):
    """Buy the n_side highest scores and short the n_side lowest.

    Longs add up to +1 and shorts add up to -1. Works on the last axis, so
    `scores` can hold one signal or thousands.
    """
    order = np.argsort(scores, axis=-1)
    weights = np.zeros(scores.shape, dtype="float64")
    np.put_along_axis(weights, order[..., -n_side:], 1 / n_side, axis=-1)
    np.put_along_axis(weights, order[..., :n_side], -1 / n_side, axis=-1)
    return weights


def portfolio_returns(weights, returns, cost_bps=0.0):
    """Monthly returns after trading costs.

    weights[..., m, :] is held during month m and earns returns[m, :].
    Cost = dollars traded x cost_bps. The first month pays to open positions.
    """
    gross = (weights * returns).sum(axis=-1)
    if cost_bps == 0:
        return gross
    before = np.zeros_like(weights)
    before[..., 1:, :] = weights[..., :-1, :]
    traded = np.abs(weights - before).sum(axis=-1)
    return gross - traded * cost_bps / 10_000
