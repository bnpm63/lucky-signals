"""Two kinds of signal: pure noise, and one well-known real idea."""


def random_signals(rng, n_signals, n_months, n_stocks):
    """Random scores with no information in them.

    Shape: (signal, month, stock). They are drawn without looking at prices,
    so any profit they show is luck.
    """
    return rng.standard_normal((n_signals, n_months, n_stocks), dtype="float32")


def momentum_signal(prices):
    """12-1 momentum: the past year's return, skipping the latest month.

    Row m is the score used to trade month m. It uses prices from the end of
    month m-13 to the end of month m-2, all known before month m starts.
    """
    return prices.shift(2) / prices.shift(13) - 1
