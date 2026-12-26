import numpy as np
import pandas as pd

from lucky_signals.backtest import make_weights, portfolio_returns
from lucky_signals.data import month_end_prices, monthly_returns
from lucky_signals.signals import momentum_signal, random_signals
from lucky_signals.stats import (expected_best_sharpe, one_sided_p,
                                 p_after_search, sharpe)


def test_weights_buy_the_best_and_short_the_worst():
    w = make_weights(np.array([[3.0, 1.0, 2.0, 4.0]]), n_side=1)
    assert w.tolist() == [[0.0, -1.0, 0.0, 1.0]]


def test_longs_and_shorts_cancel_out():
    w = make_weights(random_signals(np.random.default_rng(1), 50, 24, 20))
    assert np.allclose(w.sum(axis=-1), 0)
    assert np.allclose(np.abs(w).sum(axis=-1), 2)


def test_return_and_cost_by_hand():
    weights = np.array([[1.0, -1.0], [-1.0, 1.0]])
    returns = np.array([[0.05, 0.02], [0.01, 0.04]])
    # Month 1: 5% - 2% = 3%. Trade $2 to open. Month 2: 3%. Trade $4 to flip.
    net = portfolio_returns(weights, returns, cost_bps=10)
    assert np.allclose(net, [0.03 - 0.002, 0.03 - 0.004])


def test_sharpe_by_hand():
    r = np.array([0.01, 0.03])
    assert np.isclose(sharpe(r), 0.02 / np.std(r, ddof=1) * np.sqrt(12))


def test_momentum_cannot_see_the_present_or_future():
    prices = month_end_prices()
    month = pd.Period("2010-06", "M")
    before = momentum_signal(prices).loc[month]
    changed = prices.copy()
    changed.loc[month - 1:] *= 7.0  # the skipped month, this month, the future
    assert np.allclose(before, momentum_signal(changed).loc[month])


def test_a_cheating_signal_is_caught_by_lagging_it():
    """Scores equal to the same month's returns should look absurdly good.

    If they didn't, months would be misaligned. Lagging removes the cheat.
    """
    r = monthly_returns(month_end_prices()).to_numpy()
    cheat = sharpe(portfolio_returns(make_weights(r), r))
    honest = sharpe(portfolio_returns(make_weights(r[:-1]), r[1:]))
    assert cheat > 5
    assert abs(honest) < 1


def test_formula_matches_the_best_of_many_normal_draws():
    draws = np.random.default_rng(2).standard_normal((2000, 1000)).max(axis=1)
    assert abs(expected_best_sharpe(1000, 12) - draws.mean()) < 0.05


def test_searching_makes_a_small_p_value_unimpressive():
    p = one_sided_p(1.0, 120)
    assert p < 0.001
    assert p_after_search(p, 1000) > 0.5
    assert np.isclose(p_after_search(p, 1), p)


def test_same_seed_gives_same_signals():
    a = random_signals(np.random.default_rng(5), 2, 3, 4)
    b = random_signals(np.random.default_rng(5), 2, 3, 4)
    assert (a == b).all()
