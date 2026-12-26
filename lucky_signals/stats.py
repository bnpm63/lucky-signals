"""Sharpe ratios, and how big the best one should be by luck."""
import numpy as np
from scipy.stats import norm

MONTHS = 12
EULER_GAMMA = 0.5772156649


def sharpe(returns):
    """Yearly Sharpe ratio from monthly returns (last axis is time).

    No risk-free rate is subtracted, because a long-short portfolio funds
    its longs with its shorts.
    """
    return returns.mean(axis=-1) / returns.std(axis=-1, ddof=1) * np.sqrt(MONTHS)


def t_stat(yearly_sharpe, n_months):
    """t-statistic for 'the true average return is zero'."""
    return yearly_sharpe * np.sqrt(n_months / MONTHS)


def expected_best_sharpe(n_signals, n_months):
    """Best yearly Sharpe to expect from n_signals signals with no skill.

    Bailey and Lopez de Prado (2014). A no-skill Sharpe has a standard error
    of about 1 / sqrt(years). The bracket is the expected largest of
    n_signals independent standard normal draws.
    """
    if n_signals == 1:
        return 0.0
    biggest = (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_signals)
    biggest += EULER_GAMMA * norm.ppf(1 - 1 / (n_signals * np.e))
    return biggest / np.sqrt(n_months / MONTHS)


def one_sided_p(yearly_sharpe, n_months):
    """Chance that ONE no-skill signal looks at least this good."""
    return float(norm.sf(t_stat(yearly_sharpe, n_months)))


def p_after_search(p, n_signals):
    """Chance that the BEST of n_signals no-skill signals looks this good."""
    return float(1 - (1 - p) ** n_signals)
