"""Reproduce the November 2026 Daily Investment and compare covariance forecasts.

Run: python daily_experiment.py
All inputs are in data/ beside this script. Percentages in CSVs are fractions
unless a column ends in _pp (percentage points) or _bp (basis points).
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CUTOFF = pd.Timestamp("2026-11-05")
ENTRY, EXIT = "2026-11-06", "2026-11-09"
CAPITAL = 1_000_000
HALF_LIVES = [(5, 10), (10, 21), (21, 63)]
EXPERTS = ["fast", "medium", "slow"]
WARMUP, LOOKBACK = 60, 40
GRID = np.array([(i, j, 20-i-j) for i in range(21) for j in range(21-i)]) / 20
MODELS = ["Original", "IEWMA", "CM-IEWMA"]
ABLATION = "Fixed mix"


def read_history(data):
    prices = pd.read_csv(data / "close_history.csv.gz", index_col="date",
                         parse_dates=True, float_precision="round_trip").sort_index().loc[:CUTOFF]
    meta = pd.read_csv(data / "universe.csv", index_col="symbol")
    if prices.index.has_duplicates or prices.index[-1] != CUTOFF or set(meta.index) != set(prices):
        raise ValueError("Dates or stock universe do not match the original snapshot.")
    return prices, meta


def shrunk_cov(returns):
    sample = np.cov(returns[-60:], rowvar=False, ddof=1)
    return 0.7 * sample + 0.3 * np.diag(np.diag(sample))


def screen(prices, meta):
    """Recalculate the original percentile scores on the same 482-stock universe."""
    tradable = meta.loc[(meta.turnover20_usd >= 50e6) & ~meta.split_in_window]
    returns = prices[tradable.index].pct_change(fill_method=None)
    trailing = returns.tail(252).dropna(axis=1)
    if len(trailing) != 252:
        raise ValueError("252 aligned historical trading returns required.")
    def vol(days):
        return trailing.tail(days).std() * np.sqrt(252)
    m = pd.DataFrame({"vol20": vol(20), "vol60": vol(60), "vol252": vol(252)})
    m["down60"] = np.sqrt(trailing.tail(60).clip(upper=0).pow(2).mean() * 252)
    wealth = (1 + trailing).cumprod()
    m["drawdown"] = (wealth / wealth.cummax().clip(lower=1) - 1).min()
    m["score"] = (0.4*m.vol60.rank(pct=True) + 0.3*m.vol252.rank(pct=True)
                  + 0.3*m.down60.rank(pct=True))
    m["eligible"] = (m.vol20 <= 1.5*m.vol60) & (m.drawdown >= -0.30)
    eligible = m.loc[m.eligible].sort_values("score", kind="stable").copy()
    eligible["rank"] = eligible.score.rank(method="min").astype(int)
    candidates = eligible.head(20).join(meta[["sector", "company"]]).rename_axis("symbol")
    return returns[candidates.index].dropna(), candidates, len(m), len(eligible)


def portfolio_weights(ids, daily_sd, sectors):
    if max(Counter(sectors[i] for i in ids).values()) > 2:
        return None
    inverse = 1 / daily_sd[list(ids)]
    weights = inverse / inverse.sum()
    return weights if max(weights) <= 0.30 else None


def annual_risk(cov, ids, weights):
    block = cov[np.ix_(ids, ids)]
    return np.sqrt(252 * (weights @ block @ weights))


def reproduce(returns, candidates, data):
    names = sorted(candidates.index)  # fixed ordering for all Cholesky factors
    r = returns[names]
    cov = shrunk_cov(r.to_numpy())
    sd = r.tail(60).std().to_numpy()
    sectors = candidates.loc[names, "sector"].to_list()
    best = None
    for ids in combinations(range(len(names)), 5):
        w = portfolio_weights(ids, sd, sectors)
        if w is None:
            continue
        risk = annual_risk(cov, ids, w)
        if best is None or risk < best[0]:
            best = risk, ids, w
    if best is None:
        raise ValueError("No feasible five-stock allocation.")
    _, ids, weights = best
    selection = pd.Series(weights, index=[names[i] for i in ids], name="weight")
    return selection.sort_values(ascending=False)


def expert_factors(x):
    """f[t,k] is lower triangular with f @ f.T = inv(Sigma[t,k]).

    t denotes the NEXT return. Slot len(x) is the forecast just after cutoff.
    Seed with 60 observations. All parameter updates follow the forecast.
    """
    n, dimension = x.shape
    f = np.full((n+1, len(HALF_LIVES), dimension, dimension), np.nan)
    initial = shrunk_cov(x[:WARMUP])
    initial_sd = np.sqrt(np.diag(initial))
    for k, (h_vol, h_cor) in enumerate(HALF_LIVES):
        a_vol, a_cor = 0.5 ** (1/h_vol), 0.5 ** (1/h_cor)
        variance = initial_sd ** 2
        second = initial / np.outer(initial_sd, initial_sd)
        for t in range(WARMUP, n+1):
            sd = np.sqrt(variance)
            scale = sd / np.sqrt(np.diag(second))
            covariance = second * np.outer(scale, scale)
            precision = np.linalg.inv(covariance)
            f[t, k] = np.linalg.cholesky((precision + precision.T) / 2)
            if t < n:
                z = np.clip(x[t] / sd, -4.2, 4.2)
                second = a_cor * second + (1-a_cor) * np.outer(z, z)
                variance = a_vol * variance + (1-a_vol) * x[t]**2
    return f


def grid_losses(factors, realized):
    """Gaussian negative log likelihood for every weight triplet on one date."""
    # For each k, whiten r by L_k.T. Both the diagonal and whitened return
    # are linear in the mixing weights, avoiding 231 matrix factorizations.
    diag = GRID @ factors.diagonal(axis1=1, axis2=2)
    whitened = GRID @ (realized @ factors)
    return (len(realized)*np.log(2*np.pi)/2 - np.log(diag).sum(axis=1)
            + 0.5*(whitened**2).sum(axis=1))


def covariance_from_factor(factor):
    inverse = np.linalg.solve(factor, np.eye(len(factor)))
    return inverse.T @ inverse


def nll(factor, realized):
    whitened = factor.T @ realized
    return (len(realized)*np.log(2*np.pi)/2 - np.log(factor.diagonal()).sum()
            + whitened @ whitened / 2)


def forecast(returns, *, score_days=True):
    """Score fixed tickers causally; fit each day's mix on its prior 40 scores."""
    if len(returns) < WARMUP + LOOKBACK + 1:
        raise ValueError("Insufficient history for warm-up, calibration and scoring.")
    x = returns.to_numpy()
    f = expert_factors(x)
    losses = np.array([grid_losses(f[t], x[t]) for t in range(WARMUP, len(x))])
    first = WARMUP + LOOKBACK
    dates, records, weight_history = [], [], []
    for t in range(first if score_days else len(x), len(x)+1):
        offset = t-WARMUP
        pi = GRID[losses[offset-LOOKBACK:offset].sum(axis=0).argmin()]
        factor = np.einsum("k,kij->ij", pi, f[t])
        if t == len(x):
            return (pd.DataFrame(records, index=pd.DatetimeIndex(dates, name="date")),
                    pd.DataFrame(weight_history, index=pd.DatetimeIndex(dates, name="date"),
                                 columns=EXPERTS), covariance_from_factor(factor), pi)
        base = np.linalg.cholesky(np.linalg.inv(shrunk_cov(x[t-60:t])))
        models = dict(zip(MODELS + [ABLATION], [base, f[t, 1], factor, f[t].mean(axis=0)]))
        models["Fast only"] = f[t, 0]
        models["Slow only"] = f[t, 2]
        records.append({name:nll(L, x[t]) for name, L in models.items()})
        weight_history.append(pi)
        dates.append(returns.index[t])


def model_table(losses):
    primary = losses[MODELS]
    # Equal minima share the win (CM can exactly equal the medium expert).
    best = np.isclose(primary, primary.min(axis=1).to_numpy()[:, None], atol=1e-10, rtol=0)
    summary = pd.DataFrame({"mean_nll": losses.mean(), "days": len(losses)})
    summary.loc[MODELS, "three_way_win_share"] = (best/best.sum(axis=1)[:, None]).mean(axis=0)
    delta = losses.sub(losses.Original, axis=0)
    tie = np.isclose(delta, 0, atol=1e-10, rtol=0)
    summary["win_vs_original"] = ((delta < -1e-10) + 0.5*tie).mean()
    summary.loc["Original", "win_vs_original"] = np.nan
    return summary.rename_axis("model")


def substitution(returns, candidates, selection):
    names = sorted(candidates.index)
    r = returns[names]
    ids = tuple(names.index(s) for s in selection.index)
    sd = r.tail(60).std().to_numpy()
    sectors = candidates.loc[names, "sector"].to_list()
    _, _, dynamic, mix = forecast(r, score_days=False)
    models = {"original": shrunk_cov(r.to_numpy()), "cm": dynamic}
    rows = []
    for dropped in selection.index:
        for added in sorted(set(names) - set(selection.index)):
            trial = tuple(names.index(added) if names[i] == dropped else i for i in ids)
            w = portfolio_weights(trial, sd, sectors)
            row = {"dropped": dropped, "added": added, "feasible": w is not None}
            if w is not None:
                for label, cov in models.items():
                    original = annual_risk(cov, ids, selection.to_numpy())
                    risk = annual_risk(cov, trial, w)
                    row[f"{label}_vol"] = risk
                    row[f"{label}_delta_pp"] = (risk-original)*100
            rows.append(row)
    swaps = pd.DataFrame(rows)
    evidence = candidates.loc[selection.index, ["sector", "rank", "vol60"]].join(selection)
    risk_levels = {}
    for label, cov in models.items():
        block = cov[np.ix_(ids, ids)]
        w = selection.to_numpy()
        variance = w @ block @ w
        evidence[f"{label}_risk_share"] = w * (block @ w) / variance
        risk_levels[label] = np.sqrt(252*variance)
        feasible = swaps.loc[swaps.feasible]
        best = feasible.loc[feasible.groupby("dropped")[f"{label}_delta_pp"].idxmin()].set_index("dropped")
        evidence[f"{label}_best_sub"] = best.added
        evidence[f"{label}_delta_pp"] = best[f"{label}_delta_pp"]
    assert len(swaps) == 75 and swaps.loc[swaps.feasible, "original_delta_pp"].min() >= -1e-9
    return evidence.rename_axis("symbol"), swaps, risk_levels, mix


def run(data):
    prices, meta = read_history(data)
    returns, candidates, covered, eligible = screen(prices, meta)
    selection = reproduce(returns, candidates, data)
    held = returns[sorted(selection.index)]
    losses, weights, _, _ = forecast(held)
    metrics = model_table(losses)
    evidence, swaps, risk, mix = substitution(returns, candidates, selection)
    decision = pd.DataFrame([{"as_of":str(CUTOFF.date()), "universe":len(meta),
                              "covered":covered, "eligible":eligible, "candidates":len(candidates),
                              "original_vol":risk["original"], "cm_vol":risk["cm"],
                              **dict(zip(EXPERTS, mix))}])
    return dict(decision=decision, candidates=candidates, evidence=evidence, substitutions=swaps,
                model_comparison=metrics, daily_nll=losses, daily_mix=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    tables = run(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=name not in {"decision", "substitutions"})
    for name in ("decision", "model_comparison", "evidence"):
        print(tables[name].to_string(float_format=lambda value: f"{value:.5f}"))


if __name__ == "__main__":
    main()
