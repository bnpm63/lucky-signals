# Lucky Signals

**How good can a trading strategy look by luck alone?**

I backtest 1,000 signals made of random numbers on 20 large U.S. stocks, keep the best one, then check it on ten years of new data.

| Before costs | 2003-2012 (picked here) | 2013-2022 (new data) |
|---|---|---|
| Best of 1,000 random signals | Sharpe 0.84 | Sharpe -0.56 |
| Average of the top 10 | 0.78 | 0.02 |

On its own, the winner looks significant (p = 0.004). After counting all 1,000 attempts, p = 0.98. Over 200 repeats of the whole search, the best useless signal averages a Sharpe of about 1.

![Discovery vs holdout Sharpe](results/fig2_holdout.png)

**[Read the paper (PDF)](paper/paper.pdf)**

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest               # 9 tests
python run.py                  # about a minute; rebuilds everything in results/
```

To rebuild the PDF you also need LaTeX: `cd paper && latexmk -pdf paper.tex`

## Files

| File | What it does |
|---|---|
| `lucky_signals/data.py` | Loads prices and makes monthly returns |
| `lucky_signals/signals.py` | Random signals, plus 12-1 momentum for comparison |
| `lucky_signals/backtest.py` | Buys the top 5 stocks, shorts the bottom 5, charges trading costs |
| `lucky_signals/stats.py` | Sharpe ratio, p-values and the expected best Sharpe |
| `run.py` | Runs every experiment and saves numbers and charts |
| `tests/` | Hand-worked checks, plus tests that signals can't see the future |

## Limitations

Only 20 stocks, all of which survived to 2022. The data is an example set from the `skfolio` package, not authoritative prices. The random signals are independent, while real research ideas overlap. The paper covers these in more detail.

Student project, not investment advice.
