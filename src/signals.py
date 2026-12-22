"""Check historical scores and measure cross-sectional predictability.

Only diagnostics read forward returns. The trading process accepts the score CSV alone.
"""

import numpy as np
import pandas as pd
from config import (
    INPUT,
    PRIVATE,
    START,
    END,
    HORIZONS,
    MODELS,
    STEP,
    wind_dir,
    save_report,
)


def future_return(opens, horizon):
    """Rows must include every market session, even a missing stock open."""
    return opens.shift(-(horizon + 1)).div(opens.shift(-1)) - 1


def labels(df, calendar, prices):
    cols = pd.Index(df.code.unique())
    matrix = prices.unstack().reindex(index=calendar, columns=cols)
    a = calendar.get_indexer(df.date)
    b = cols.get_indexer(df.code)
    assert (a >= 0).all() and (b >= 0).all()
    return pd.DataFrame(
        {h: future_return(matrix, h).to_numpy()[a, b] for h in HORIZONS}
    )


def forward_blocks(df, calendar, opens):
    """IC for disjoint five-session return blocks, holding the signal date fixed."""
    matrix = opens.unstack().reindex(index=calendar, columns=pd.Index(df.code.unique()))
    a = calendar.get_indexer(df.date)
    b = matrix.columns.get_indexer(df.code)
    ret = pd.DataFrame(
        {
            lag: future_return(matrix, STEP).shift(-lag).to_numpy()[a, b]
            for lag in range(0, 20, STEP)
        }
    )
    mask = ret.notna().all(axis=1)
    rows = []
    for lag in ret.columns:
        data = daily_ic(df, ret[lag].where(mask))
        for model in MODELS:
            ic = data[model].dropna()
            rows.append(
                dict(
                    model=model,
                    first=lag + 1,
                    last=lag + STEP,
                    days=len(ic),
                    observations=int(mask.sum()),
                    rank_ic=ic.mean(),
                    nw_lags=19,
                    nw_t=hac_t(ic, 19),
                )
            )
    return pd.DataFrame(rows)


def deciles(df, model):
    # Labels do not participate in sorting. The code resolves score ties.
    sorted_df = df.sort_values(["date", model, "code"], ascending=[True, True, True])
    groups = sorted_df.groupby("date", sort=False)
    band = groups.cumcount() * 10 // groups.code.transform("size") + 1
    return band.reindex(df.index)


def hac_t(x, lags):
    # Bartlett long-run variance for the sample mean. No p-value or selection correction.
    x = np.asarray(x, dtype=float)
    z = x - x.mean()
    v = z @ z
    for j in range(1, min(lags + 1, len(x))):
        v += 2 * (1 - j / (lags + 1)) * (z[j:] @ z[:-j])
    return x.sum() / np.sqrt(v) if v > 0 else np.nan


def daily_ic(df, y):
    ok = y.notna()
    day = df.loc[ok, "date"]
    vals = df.loc[ok, list(MODELS)].assign(target=y[ok])
    ranks = vals.groupby(day).rank(method="average")
    centered = ranks - ranks.groupby(day).transform("mean")
    num = centered[list(MODELS)].mul(centered.target, axis=0).groupby(day).sum()
    ss = (centered**2).groupby(day).sum()
    ic = num / np.sqrt(ss[list(MODELS)].mul(ss.target, axis=0))
    return ic.loc[day.value_counts().reindex(ic.index) >= 30]


def ic_summary(df, rets):
    rows = []
    years = []
    common = rets.notna().all(axis=1)
    for h in HORIZONS:
        ic = daily_ic(df, rets[h])
        overlap = daily_ic(df, rets[h].where(common))
        ic.to_csv(PRIVATE / f"ic_{h}.csv")
        for model in MODELS:
            u = ic[model].dropna()
            lag = max(h - 1, 5)
            rows.append(
                dict(
                    model=model,
                    horizon=h,
                    days=len(u),
                    observations=int(rets[h].count()),
                    rank_ic=u.mean(),
                    ic_sd=u.std(),
                    icir=u.mean() / u.std(),
                    positive=(u > 0).mean(),
                    nw_lags=lag,
                    nw_t=hac_t(u, lag),
                    common_ic=overlap[model].mean(),
                    common_days=len(overlap),
                )
            )
            for yr, part in u.groupby(u.index.year):
                years.append(
                    dict(
                        model=model,
                        horizon=h,
                        year=yr,
                        days=len(part),
                        rank_ic=part.mean(),
                        icir=part.mean() / part.std(),
                        positive=(part > 0).mean(),
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(years)


def portfolios(df, y, calendar):
    # Non-overlapping holding periods start at T+1 and end at T+6.
    signals = calendar[: -(STEP + 1) : STEP]
    sample = df.loc[df.date.isin(signals)].copy()
    sample["ret"] = y.reindex(sample.index)
    sample["marked"] = sample.ret.fillna(0.0)
    assert len(signals) == 242 and sample.date.nunique() == len(signals)
    uni = sample.groupby("date").marked.mean()
    summaries = []
    spreads = []
    for m in MODELS:
        bands = deciles(sample, m)
        groups = sample.groupby(["date", bands.rename("group")])
        returns = groups.marked.mean().unstack()
        available = groups.ret.mean().unstack()
        missing = groups.ret.apply(lambda p: p.isna().sum()).unstack()
        counts = groups.size().unstack()
        assert returns.notna().all().all() and counts.min().min() > 0
        assert (counts.max(axis=1) - counts.min(axis=1) <= 1).all()
        spread = returns[10] - returns[1]
        path = returns.copy()
        path.columns = [f"Q{i}" for i in path]
        path["universe"] = uni
        path["spread"] = spread
        path.to_csv(PRIVATE / f"groups_{m}.csv")
        for part in ["all", *sorted(set(signals.year))]:
            x = returns if part == "all" else returns[returns.index.year == part]
            ix = x.index
            s = spread.loc[ix]
            for q, v in x.items():
                summaries.append(
                    dict(
                        model=m,
                        year=str(part),
                        decile=q,
                        periods=len(v),
                        slots=int(counts.loc[ix, q].sum()),
                        missing=int(missing.loc[ix, q].sum()),
                        mean_5d=v.mean(),
                        total=(1 + v).prod() - 1,
                        win=(v > 0).mean(),
                        available_mean=available.loc[ix, q].mean(),
                    )
                )
            spreads.append(
                dict(
                    model=m,
                    year=str(part),
                    periods=len(x),
                    long_mean=x[10].mean(),
                    low_mean=x[1].mean(),
                    universe_mean=uni.loc[ix].mean(),
                    long_minus_universe=(x[10] - uni.loc[ix]).mean(),
                    universe_minus_low=(uni.loc[ix] - x[1]).mean(),
                    mean_5d=s.mean(),
                    win=(s > 0).mean(),
                    total=(1 + s).prod() - 1,
                    nw_t=hac_t(s, 5),
                    available_mean=(
                        available.loc[ix, 10] - available.loc[ix, 1]
                    ).mean(),
                    monotonicity=pd.Series(x.mean().rank().to_numpy()).corr(
                        pd.Series(range(1, 11))
                    ),
                    positive_steps=int((x.mean().diff() > 0).sum()),
                )
            )
    return pd.DataFrame(summaries), pd.DataFrame(spreads)


def validate_scores(frame, calendar, ret, dirpath):
    assert frame.date.drop_duplicates().tolist() == calendar.tolist()
    assert not frame.duplicated(["date", "code"]).any()
    assert np.isfinite(frame[list(MODELS)]).all().all()
    members = pd.read_csv(
        dirpath
        / "沪深300名单"
        / "hs300_daily_constituents_2016_2026_wide_trading_days.csv",
        index_col=0,
        parse_dates=True,
    )
    ix = members.index.get_indexer(frame.date)
    iy = members.columns.get_indexer(frame.code)
    assert (ix >= 0).all() and (iy >= 0).all()
    assert (members.to_numpy()[ix, iy] == 1).all()
    assert (members.reindex(calendar).sum(axis=1) == 300).all()
    original = INPUT / "oos_predictions.parquet"
    if original.exists():
        panel = (
            pd.read_parquet(original)
            .sort_values(["date", "code"])
            .reset_index(drop=True)
        )
        assert (frame.date == panel.date).all() and (frame.code == panel.code).all()
        np.testing.assert_allclose(
            frame[list(MODELS)], panel[list(MODELS)], atol=1e-9, rtol=1e-9
        )
        np.testing.assert_allclose(
            ret[5], panel.ret, rtol=0, atol=1e-12, equal_nan=True
        )
    splits = INPUT / "splits.csv"
    if splits.exists():
        folds = pd.read_csv(splits)
        assert len(folds) == 20 and (folds.train_last_exit < folds.oof_start).all()
        assert (pd.to_datetime(folds.oof_last_exit).dt.year < folds.year).all()
        save_report(folds, "folds.csv")
    weights = INPUT / "stacking_weights.csv"
    if weights.exists():
        w = pd.read_csv(weights)
        cols = ["lightgbm", "xgboost", "catboost", "histgb", "extratrees"]
        assert (w[cols] >= 0).all().all() and w.year.tolist() == list(range(2021, 2026))
        save_report(w[["year", *cols, "intercept", "oof_n"]], "stacking_weights.csv")


def main():
    source = wind_dir()
    PRIVATE.mkdir(exist_ok=True)
    df = pd.read_csv(
        INPUT / "scores.csv", parse_dates=["date"], usecols=["date", "code", *MODELS]
    )
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    cal = pd.DatetimeIndex(
        pd.read_csv(INPUT / "benchmark.csv", parse_dates=["date"]).date
    )
    cal = cal[(cal >= START) & (cal <= END)]
    assert len(cal) == 1212 and cal.is_unique and cal.is_monotonic_increasing
    cols = [
        "日期",
        "代码",
        "交易状态",
        "开盘价后复权(元)",
        "收盘价后复权(元)",
        "成交量(股)",
    ]
    data = pd.read_parquet(source / "hs300_2016_2026.parquet", columns=cols)
    tradable = (data[cols[2]] == 1) & (data[cols[3:]] > 0).all(axis=1)
    opens = data.loc[tradable & data["日期"].isin(cal)].set_index(cols[:2])[cols[3]]
    assert opens.index.is_unique
    result = labels(df, cal, opens)
    validate_scores(df, cal, result, source)
    ic, annual = ic_summary(df, result)
    groups, spread = portfolios(df, result[5], cal)
    save_report(forward_blocks(df, cal, opens), "ic_blocks.csv")
    save_report(ic, "ic_decay.csv")
    save_report(annual, "ic_yearly.csv")
    save_report(groups, "deciles.csv")
    save_report(spread, "spread.csv")
    print(
        ic[["model", "horizon", "rank_ic", "common_ic", "nw_t"]]
        .round(5)
        .to_string(index=False)
    )
    print(spread.loc[spread.year == "all"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
