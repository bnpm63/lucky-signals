"""Load real stock prices and turn them into monthly returns."""
from skfolio.datasets import load_sp500_dataset


def month_end_prices():
    """Last adjusted price of each month for 20 large US stocks, 1990-2022."""
    prices = load_sp500_dataset().resample("ME").last()
    prices.index = prices.index.to_period("M")
    return prices


def monthly_returns(prices):
    """Row m holds each stock's return DURING month m."""
    return prices.pct_change(fill_method=None).dropna()
