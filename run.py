"""Run every experiment and save the numbers, charts and paper macros.

    python run.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lucky_signals.backtest import make_weights, portfolio_returns
from lucky_signals.data import month_end_prices, monthly_returns
from lucky_signals.signals import momentum_signal, random_signals
from lucky_signals.stats import (expected_best_sharpe, one_sided_p,
                                 p_after_search, sharpe, t_stat)

SEED = 0            # chosen before looking at any result
N_SIGNALS = 1000
COST_BPS = 10
REPEATS = 200       # how many times the whole 1,000-signal search is redone
DISCOVERY = ("2003-01", "2012-12")   # pick the winner here
HOLDOUT = ("2013-01", "2022-12")     # then test it here
OUT = Path("results")

BLUE, ORANGE = "#257de0", "#f47230"
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"


def main_experiment(prices, returns):
    """Search 1,000 random signals, pick the best, then test it on new data."""
    rng = np.random.default_rng(SEED)
    r = returns.loc[DISCOVERY[0]:HOLDOUT[1]]
    n_disc = len(returns.loc[DISCOVERY[0]:DISCOVERY[1]])
    n_hold = len(r) - n_disc

    weights = make_weights(random_signals(rng, N_SIGNALS, *r.shape))
    gross = portfolio_returns(weights, r.to_numpy())
    net = portfolio_returns(weights, r.to_numpy(), COST_BPS)

    table = pd.DataFrame({
        "discovery_gross": sharpe(gross[:, :n_disc]),
        "holdout_gross": sharpe(gross[:, n_disc:]),
        "discovery_net": sharpe(net[:, :n_disc]),
        "holdout_net": sharpe(net[:, n_disc:]),
    }).rename_axis("signal")
    table.to_csv(OUT / "signals.csv", float_format="%.4f")

    d, h = table["discovery_gross"], table["holdout_gross"]
    best, top10 = d.idxmax(), d.nlargest(10).index
    p = one_sided_p(d[best], n_disc)
    traded = np.abs(np.diff(weights, axis=1)).sum(axis=-1).mean()

    # The same test applied to one real idea, fixed in advance.
    mom_w = make_weights(momentum_signal(prices).loc[r.index].to_numpy())
    mom = portfolio_returns(mom_w, r.to_numpy())
    mom_net = portfolio_returns(mom_w, r.to_numpy(), COST_BPS)
    mom_d, mom_h = sharpe(mom[:n_disc]), sharpe(mom[n_disc:])

    return table, {
        "discovery_months": n_disc, "holdout_months": n_hold,
        "mean_sharpe": d.mean(), "sd_sharpe": d.std(),
        "theory_sd": 1 / np.sqrt(n_disc / 12),
        "best_discovery": d[best], "best_holdout": h[best],
        "best_t": t_stat(d[best], n_disc),
        "best_p_alone": p, "best_p_after_search": p_after_search(p, N_SIGNALS),
        "expected_best": expected_best_sharpe(N_SIGNALS, n_disc),
        "top10_discovery": d[top10].mean(), "top10_holdout": h[top10].mean(),
        "top10_holdout_negative": int((h[top10] < 0).sum()),
        "correlation": d.corr(h),
        "n_significant": int((t_stat(d, n_disc) > 1.645).sum()),
        "n_above_half": int((d > 0.5).sum()),
        "best_net": table["discovery_net"].max(),
        "mean_net": table["discovery_net"].mean(),
        "monthly_traded": traded,
        "yearly_cost_pct": traded * COST_BPS / 10_000 * 12 * 100,
        "momentum_discovery": mom_d, "momentum_holdout": mom_h,
        "momentum_net_discovery": sharpe(mom_net[:n_disc]),
        "momentum_net_holdout": sharpe(mom_net[n_disc:]),
        "momentum_beats_pct": float((d < mom_d).mean() * 100),
        "bar_one_idea": d.quantile(0.95),
    }


def repeated_searches(returns):
    """Redo the search many times to see how big the best Sharpe usually is."""
    years = [3, 5, 10, 20, 30]
    counts = [1, 10, 100, 1000]
    n_disc = len(returns.loc[DISCOVERY[0]:DISCOVERY[1]])
    end = returns.index.get_loc(DISCOVERY[1]) + 1
    r = returns.to_numpy()
    rng = np.random.default_rng(SEED + 1)
    by_count = np.empty((REPEATS, len(counts)))
    by_years = np.empty((REPEATS, len(years)))
    for i in range(REPEATS):
        w = make_weights(random_signals(rng, N_SIGNALS, *r.shape))
        monthly = portfolio_returns(w, r)
        s = sharpe(monthly[:, end - n_disc:end])
        by_count[i] = [s[:n].max() for n in counts]
        by_years[i] = [sharpe(monthly[:, -12 * y:]).max() for y in years]

    def summary(values, names, label, theory):
        return pd.DataFrame({
            label: names, "average_best": values.mean(axis=0),
            "low_5pct": np.quantile(values, .05, axis=0),
            "high_95pct": np.quantile(values, .95, axis=0), "formula": theory})

    count_table = summary(by_count, counts, "signals_tried",
                          [expected_best_sharpe(n, n_disc) for n in counts])
    year_table = summary(by_years, years, "years",
                         [expected_best_sharpe(N_SIGNALS, 12 * y) for y in years])
    count_table.to_csv(OUT / "best_by_signals_tried.csv", index=False, float_format="%.4f")
    year_table.to_csv(OUT / "best_by_years.csv", index=False, float_format="%.4f")
    return count_table, year_table


# ---------- charts ----------

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY,
        "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": .6, "axes.axisbelow": True, "pdf.fonttype": 42,
        "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def chart_histogram(table, m):
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    ax.hist(table["discovery_gross"], bins=40, color=BLUE, edgecolor="white", linewidth=1)
    ax.grid(axis="x", visible=False)
    ax.axvline(m["best_discovery"], color=ORANGE, linewidth=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.annotate(f"Best of 1,000: {m['best_discovery']:.2f}",
                (m["best_discovery"], ax.get_ylim()[1] * .93), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="center")
    ax.set_xlabel("Yearly Sharpe ratio, 2003-2012")
    ax.set_ylabel("Number of random signals")
    save(fig, "fig1_histogram")


def chart_holdout(table, m):
    d, h = table["discovery_gross"], table["holdout_gross"]
    top = d.nlargest(10).index
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    rest = d.index.difference(top)
    ax.scatter(d[rest], h[rest], s=14, color=BLUE, alpha=.35, linewidth=0, label="Other 990 signals")
    ax.scatter(d[top], h[top], s=46, color=ORANGE, edgecolor="white", linewidth=1.2,
               label="Top 10 in 2003-2012", zorder=3)
    ax.axhline(0, color=GREY, linewidth=.9)
    best = d.idxmax()
    ax.annotate("Best signal", (d[best], h[best]), xytext=(0, -9),
                textcoords="offset points", ha="center", va="top")
    ax.set_xlabel("Sharpe in 2003-2012 (used to pick)")
    ax.set_ylabel("Sharpe in 2013-2022 (new data)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.13), ncol=2,
              handletextpad=.3)
    save(fig, "fig2_holdout")


def chart_best(count_table, year_table):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, t, x, xlabel in [
        (axes[0], count_table, "signals_tried", "Signals tried (10 years of data)"),
        (axes[1], year_table, "years", "Years of data (1,000 signals)")]:
        pos = np.arange(len(t))
        ax.vlines(pos, t["low_5pct"], t["high_95pct"], color=BLUE, linewidth=2, alpha=.45)
        ax.plot(pos, t["average_best"], "o", color=BLUE, markersize=8, label="Simulated average (bar: 5-95%)")
        ax.plot(pos, t["formula"], "_", color=ORANGE, markersize=18, markeredgewidth=2.2, label="Formula")
        for i, v in enumerate(t["average_best"]):
            ax.annotate(f"{v:.2f}", (i, v), xytext=(12, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_xticks(pos, [f"{v:,}" for v in t[x]])
        ax.set_xlim(-.45, len(t) - .3)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color="#c2c2c2", linewidth=.8)
    axes[0].set_ylabel("Best Sharpe ratio found")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.05))
    save(fig, "fig3_best_sharpe")


def write_macros(m, count_table, year_table):
    """Save numbers as LaTeX commands so the paper never has typed-in results."""
    def name(key):
        digits = {"1": "One", "0": "Zero", "3": "Three", "5": "Five", "2": "Two"}
        return "".join(digits.get(c, c) for c in key.title().replace("_", ""))
    lines = []
    for k, v in m.items():
        text = str(v) if isinstance(v, int) else f"{v:.4f}" if k == "best_p_alone" else f"{v:.0f}" if k == "momentum_beats_pct" else f"{v:.2f}"
        lines.append(rf"\newcommand{{\{name(k)}}}{{{text}}}")
    for label, t in [("CountRows", count_table), ("YearRows", year_table)]:
        rows = r" \\ ".join(f"{int(a):,} & {b:.2f} & ${c:.2f}$ to ${d:.2f}$ & {e:.2f}"
                            for a, b, c, d, e in t.itertuples(index=False))
        lines.append(rf"\newcommand{{\{label}}}{{{rows} \\}}")
    lines.append(rf"\newcommand{{\LuckBar}}{{{count_table['high_95pct'].iloc[-1]:.2f}}}")
    Path("paper/numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    prices = month_end_prices()
    returns = monthly_returns(prices)
    table, m = main_experiment(prices, returns)
    count_table, year_table = repeated_searches(returns)
    (OUT / "summary.json").write_text(json.dumps(m, indent=2, default=float) + "\n")
    style()
    chart_histogram(table, m)
    chart_holdout(table, m)
    chart_best(count_table, year_table)
    write_macros(m, count_table, year_table)
    print(json.dumps(m, indent=2, default=float))
    print(count_table.round(3).to_string(index=False))
    print(year_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
