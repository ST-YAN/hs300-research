"""Compute comparable portfolio metrics and reconcile the net/excess return bridge."""

import numpy as np
import pandas as pd
from config import (
    START,
    END,
    MODELS,
    RULES,
    RUNS,
    INPUT,
    PRIVATE,
    STEP,
    FUNDS,
    run_id,
    save_report,
    wind_dir,
)

FEES = ["commission", "tax", "transfer", "slippage"]


def metrics(nav, years=5):
    nav = np.asarray(nav, dtype=float)
    if not np.isfinite(nav).all() or min(nav) <= 0 or not np.isclose(nav[0], 1):
        raise ValueError("NAV must be positive and start at 1.")
    r = nav[1:] / nav[:-1] - 1
    sd = r.std(ddof=1)
    dd = nav / np.maximum.accumulate(nav) - 1
    return dict(
        total=nav[-1] - 1,
        cagr=nav[-1] ** (1 / years) - 1,
        mdd=dd.min(),
        vol=sd * np.sqrt(252),
        sharpe=np.sqrt(252) * r.mean() / sd if sd > 0 else np.nan,
    )


def bridge(net, free, benchmark):
    """Exact additive decomposition in units of annualized return, no fee add-back."""
    return dict(
        free_cagr=free,
        benchmark_cagr=benchmark,
        gross_excess=free - benchmark,
        cost_drag=free - net,
        net_excess=net - benchmark,
    )


def read_path(model, n, k, p, free, days):
    uid = run_id(model, n, k, p, free)
    r = pd.read_csv(RUNS / (uid + ".csv"))
    assert r.date.tolist() == days and r.new.count() == len(
        range(p, len(days) - 2, STEP)
    )
    assert r.cash.min() >= -1 and np.isclose(r.nav.iloc[0], 1)
    np.testing.assert_allclose(r.nav, r.total_value / FUNDS, atol=1e-12, rtol=0)
    np.testing.assert_allclose(r.all_cost, r[FEES].sum(axis=1), atol=1e-7, rtol=1e-11)
    assert (r.all_cost >= 0).all() and (r.turn >= 0).all()
    assert (r.all_cost.sum() == 0) == free
    signal = np.arange(p, len(days) - 2, STEP)
    assert np.array_equal(r.new.dropna().index.to_numpy(), signal + 1)
    assert not r.loc[~r.index.isin([*(signal + 1), len(days) - 1]), "amount"].any()
    np.testing.assert_allclose(
        r.turn, r.amount / (2 * r.total_value.shift().fillna(FUNDS)), atol=1e-12
    )
    return r


def fill_audit(uid, raw, r, n):
    fills = pd.read_csv(RUNS / (uid + "_trades.csv"))
    codes = fills.order_book_id.str[:6] + np.where(
        fills.order_book_id.str.endswith(".XSHG"), ".SH", ".SZ"
    )
    idx = pd.MultiIndex.from_arrays([pd.to_datetime(fills.date), codes])
    prices = raw.reindex(idx).to_numpy()
    match = np.isclose(prices, fills.price, atol=0.0051, rtol=0)
    amounts = (
        fills.groupby("date")[["amount", "all_cost"]]
        .sum()
        .reindex(r.date, fill_value=0)
    )
    np.testing.assert_allclose(
        amounts.to_numpy(), r[["amount", "all_cost"]].to_numpy(), atol=1e-6
    )
    goals = pd.read_csv(RUNS / (uid + "_targets.csv"))
    assert goals.groupby("date").stock.nunique().eq(n).all() and len(goals) == 242 * n
    if not match.all():
        fills.loc[~match].to_csv(PRIVATE / f"{uid}_unmatched.csv", index=False)
    delta = np.nan
    model = uid.split("_")[0]
    old = INPUT / (model + "_nav.csv")
    if "_30_30_" in uid and old.exists():
        prev = pd.read_csv(old)
        assert r.date.equals(prev.date)
        delta = np.max(np.abs(r.nav - prev.nav))
        assert delta < 1e-8
    return dict(
        trades=len(fills),
        matched_opens=int(match.sum()),
        unmatched_opens=int((~match).sum()),
        unfilled=int(r.missed.sum()),
        final_positions=int(r.n.iloc[-1]),
        max_positions=int(r.n.max()),
        prev_nav_error=delta,
    )


def main():
    bm = pd.read_csv(INPUT / "benchmark.csv")
    bm = bm[bm.date.between(START, END)].reset_index(drop=True)
    assert len(bm) == 1212 and bm.date.is_monotonic_increasing and bm.date.is_unique
    days = bm.date.tolist()
    index = bm.close / bm.close.iloc[0]
    idx = metrics(index)
    yearly = bm.date.str[:4]
    quotes = pd.read_parquet(
        wind_dir() / "hs300_2016_2026.parquet", columns=["日期", "代码", "开盘价(元)"]
    )
    opens = quotes.set_index(["日期", "代码"])["开盘价(元)"]
    assert opens.index.is_unique
    summary = []
    annual = []
    phases = []
    checks = []
    closing = []
    costs = []
    for model in MODELS:
        for n, k in RULES:
            params = dict(model=model, n=n, k=k)
            for phase in range(STEP):
                r = read_path(model, n, k, phase, False, days)
                q = metrics(r.nav)
                anchor = r.nav[yearly == "2024"].iloc[-1] - 1
                phases.append(
                    {
                        **params,
                        "phase": phase,
                        **q,
                        "year_turn": r.turn.sum() / 5,
                        "cycle_turn": r.turn.sum() / r.new.count(),
                        "pre25": anchor,
                        "end_names": int(r.n.iloc[-1]),
                    }
                )
                if phase:
                    continue
                z = read_path(model, n, k, 0, True, days)
                gross = metrics(z.nav)
                uid = run_id(model, n, k, 0, False)
                checks.append({**params, **fill_audit(uid, opens, r, n)})
                stats = {
                    **params,
                    **q,
                    **bridge(q["cagr"], gross["cagr"], idx["cagr"]),
                    "free_total": gross["total"],
                    "index_total": idx["total"],
                    "index_mdd": idx["mdd"],
                    "year_turn": r.turn.sum() / 5,
                    "cycle_turn": r.turn.sum() / r.new.count(),
                    "cost_wan": r.all_cost.sum() / 10000,
                    "mean_new": r.new.dropna().iloc[1:].mean(),
                    "pre25": anchor,
                    "final_positions": int(r.n.iloc[-1]),
                }
                summary.append(stats)
                prev = np.ones(3)
                for year, part in r.groupby(yearly):
                    i = part.index[-1]
                    end = np.array([r.nav[i], z.nav[i], index[i]])
                    net, free, b = end / prev - 1
                    annual.append(
                        {
                            **params,
                            "year": year,
                            "net": net,
                            "free": free,
                            "benchmark": b,
                            "gross_excess": free - b,
                            "cost_drag": free - net,
                            "net_excess": net - b,
                            "turn": part.turn.sum(),
                            "cost_wan": part.all_cost.sum() / 10000,
                        }
                    )
                    prev = end
                for year, part in [("all", r), *list(r.groupby(yearly))]:
                    costs.append(
                        {
                            **params,
                            "year": year,
                            **{f: part[f].sum() / 10000 for f in FEES + ["all_cost"]},
                        }
                    )
                dd = r.nav / r.nav.cummax() - 1
                for month, part in r.groupby(bm.date.str[:7]):
                    i = part.index[-1]
                    closing.append(
                        {
                            **params,
                            "month": month,
                            "net_nav": r.nav[i],
                            "free_nav": z.nav[i],
                            "index_nav": index[i],
                            "month_end_drawdown": dd[i],
                        }
                    )
    stats = pd.DataFrame(summary)
    trials = pd.DataFrame(phases)
    agg = []
    for (model, n, k), x in trials.groupby(["model", "n", "k"]):
        agg.append(
            dict(
                model=model,
                n=n,
                k=k,
                phases=len(x),
                positive=(x.total > 0).sum(),
                beats_index=(x.total > idx["total"]).sum(),
                min_total=x.total.min(),
                median_total=x.total.median(),
                max_total=x.total.max(),
                median_cagr=x.cagr.median(),
                worst_mdd=x.mdd.min(),
                median_turn=x.year_turn.median(),
                positive_pre25=(x.pre25 > 0).sum(),
            )
        )
    by = pd.DataFrame(agg)
    comparisons = []
    for (model, n), x in stats.groupby(["model", "n"]):
        direct, buffer = x.sort_values("k").to_dict("records")
        twins = trials[(trials.model == model) & (trials.n == n)].pivot(
            index="phase", columns="k", values="total"
        )
        comparisons.append(
            dict(
                model=model,
                n=n,
                buffer_k=buffer["k"],
                turn_reduction=1 - buffer["year_turn"] / direct["year_turn"],
                delta_cagr=buffer["cagr"] - direct["cagr"],
                delta_free=buffer["free_cagr"] - direct["free_cagr"],
                saved_drag=direct["cost_drag"] - buffer["cost_drag"],
                delta_mdd=buffer["mdd"] - direct["mdd"],
                better_phases=int((twins[buffer["k"]] > twins[n]).sum()),
            )
        )
    for rows, name in [
        (stats, "performance"),
        (annual, "annual"),
        (phases, "phases"),
        (by, "phase_summary"),
        (checks, "execution_checks"),
        (closing, "monthly_nav"),
        (costs, "costs_wan"),
        (comparisons, "paired"),
    ]:
        save_report(pd.DataFrame(rows), name + ".csv")
    print(
        stats[
            [
                "model",
                "n",
                "k",
                "total",
                "cagr",
                "net_excess",
                "mdd",
                "cycle_turn",
                "free_cagr",
                "cost_drag",
                "pre25",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(by[by.k == 100].round(5).to_string(index=False))
    print(
        "trades checked",
        sum(d["trades"] for d in checks),
        "different opens",
        sum(d["unmatched_opens"] for d in checks),
    )


if __name__ == "__main__":
    main()
