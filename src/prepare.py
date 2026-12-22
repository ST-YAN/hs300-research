"""Build daily point-in-time panel. Requires local quotes and historical membership."""

import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from config import PRIVATE, HOLDOUT, wind_dir

ROOT = PRIVATE


OUT = ROOT / "results"
CA = ROOT / "cache" if HOLDOUT else Path(os.environ.get("HS300_CACHE", ROOT / "cache"))


def ensure_dirs():
    for p in (OUT, CA, ROOT / "models", ROOT / "logs"):
        p.mkdir(exist_ok=True, parents=True)


def csv(df, name):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.10g")


def slope(x, w):
    t = np.arange(w) - (w - 1) / 2
    if len(x) < w:
        return pd.Series(np.nan, index=x.index)
    return pd.Series(
        np.r_[np.full(w - 1, np.nan), np.convolve(x, t[::-1], "valid") / np.dot(t, t)],
        index=x.index,
    )


def factors(g):
    import indicators as fw

    # The competition code uses absolute time index in its rolling slope.
    # Center within each window. Put price and VWAP on the same adjustment basis.
    c = g["收盘"]
    f = fw.compute_builtin_factors(g)
    logc = np.log(c)
    for w in (10, 20):
        f[f"linreg_slope_{w}d"] = slope(logc, w)
    f["linreg_slope_20d_norm"] = f["linreg_slope_20d"] / logc.replace(0, np.nan)
    obv = (np.sign(c.pct_change().fillna(0)) * g["成交量"]).cumsum()
    f["obv_slope_10d"] = slope(obv, 10) / obv.abs().rolling(
        10, min_periods=1
    ).mean().replace(0, np.nan)
    vwap = g["成交额"] / g["成交量"] * c / g["收盘价(元)"]
    for w in (5, 10, 20):
        f[f"vwap_bias_{w}d"] = c / vwap.rolling(w, min_periods=1).mean() - 1
    return pd.DataFrame(f, index=g.index).astype("float32")


def normalize(x):
    x = x.astype(float)
    x[~np.isfinite(x)] = np.nan
    # Entirely missing cross sections carry no relative signal, including at warm-up.
    x[:, np.isnan(x).all(axis=0)] = 0.0
    med = np.nanmedian(x, axis=0)
    mad = 1.4826 * np.nanmedian(abs(x - med), axis=0)
    cap = np.where(mad > 1e-12, 5 * mad, np.inf)
    y = np.clip(x, med - cap, med + cap)
    sd = np.nanstd(y, axis=0)
    return np.nan_to_num(
        (y - np.nanmean(y, axis=0)) / np.where(sd > 1e-12, sd, np.inf)
    ).astype("float32")


def compute():
    import indicators as fw

    ensure_dirs()
    DATA = wind_dir()
    last = '2026-09-18' if HOLDOUT else '2025-12-31'
    members = pd.read_csv(
        DATA
        / "沪深300名单"
        / "hs300_daily_constituents_2016_2026_wide_trading_days.csv",
        index_col=0,
        parse_dates=True,
    ).loc["2016":last]
    bm = pd.read_csv(
        DATA / "沪深300指数行情" / "hs300_index_daily.csv",
        index_col=0,
        parse_dates=True,
    ).loc["2016":last]
    assert members.index.equals(bm.index) and (members.sum(axis=1) == 300).all()
    cal = members.index
    pos = np.nonzero(members.to_numpy() == 1)
    keys = pd.MultiIndex.from_arrays(
        [cal[pos[0]], members.columns[pos[1]]], names=["日期", "代码"]
    )
    d = pd.read_parquet(DATA / "hs300_2016_2026.parquet")
    d = d[d["日期"].isin(cal)].copy()
    d = d.set_index(["日期", "代码"]).sort_index()
    assert d.index.is_unique
    missing = keys.difference(d.index)
    csv(missing.to_frame(index=False), "missing_quotes.csv")
    csv(bm[["open", "close"]].rename_axis("date").reset_index(), "benchmark.csv")
    d["member"] = d.index.isin(keys)
    d = d.reset_index().sort_values(["代码", "日期"]).reset_index(drop=True)
    d = d.rename(
        columns={
            **{k + "价后复权(元)": k for k in ["开盘", "收盘", "最高", "最低"]},
            "换手率(%)": "换手率",
            "成交金额(元)": "成交额",
            "成交量(股)": "成交量",
        }
    )
    tradable = (
        (d["交易状态"] == 1) & (d["开盘"] > 0) & (d["收盘"] > 0) & (d["成交量"] > 0)
    )
    op = (
        d["开盘"]
        .where(tradable)
        .groupby([d["日期"], d["代码"]])
        .first()
        .unstack()
        .reindex(index=cal, columns=members.columns)
    )
    # Calendar shifts on a dense panel, never skip a halt or require future membership.
    y = op.shift(-6) / op.shift(-1) - 1
    g = d.loc[tradable].copy()
    prev = g.groupby("代码")["收盘"].shift()
    g["涨跌幅"] = 100 * (g["收盘"] / prev - 1)
    g["振幅"] = 100 * (g["最高"] - g["最低"]) / prev
    g["age"] = g.groupby("代码").cumcount() + 1
    g["日期_dt"] = g["日期"]
    assert g["换手率"].notna().all()
    audit = {
        "calendar": len(cal),
        "raw_rows": len(d),
        "expected": len(keys),
        "missing": len(missing),
        "not_trading": int((d.member & ~tradable).sum()),
        "history_short": int((g.member & (g.age < 60)).sum()),
    }
    print(audit, flush=True)
    frames = []
    for j, (code, stock) in enumerate(g.groupby("代码")):
        ids = stock.index[stock.member & (stock.age >= 60)]
        if len(ids):
            frames.append(factors(stock).loc[ids])
        if j % 100 == 0:
            print("factor build", j, flush=True)
    z = pd.concat(frames)
    z["日期_dt"] = g.loc[z.index, "日期"]
    z["code"] = g.loc[z.index, "代码"]
    z = (
        fw.add_market_features(z)
        .sort_values(["日期_dt", "code"])
        .reset_index(drop=True)
    )
    names = fw.get_factor_names()
    assert len(names) == len(set(names)) == 167 and set(names) == set(z) - {
        "日期_dt",
        "code",
    }
    single = [f for f in names if not f.startswith("mkt_")]
    others = [f for f in names if f not in single]
    dates = z["日期_dt"]
    ix = cal.get_indexer(dates)
    codes = members.columns.get_indexer(z.code)
    assert members.to_numpy()[ix, codes].all()
    label = y.to_numpy()[ix, codes].astype("float64")
    daily = z.groupby("日期_dt", sort=True)
    X = z[single].to_numpy(dtype="float32", copy=True)
    Y = np.full(len(z), np.nan)
    ics = []
    for day, idx in daily.indices.items():
        x = normalize(X[idx])
        X[idx] = x
        ok = np.isfinite(label[idx])
        if ok.sum() < 30:
            continue
        yy = rankdata(label[idx][ok])
        Y[idx[ok]] = yy / len(yy)
        xx = rankdata(x[ok], axis=0)
        xx -= xx.mean(axis=0)
        yy -= yy.mean()
        den = np.sqrt((xx**2).sum(axis=0) * np.dot(yy, yy))
        ic = np.divide(yy @ xx, den, out=np.full(len(single), np.nan), where=den > 0)
        ics.append([day, *ic])
    xall = np.column_stack([X, z[others].to_numpy(dtype="float32")])
    assert np.isfinite(xall).all()
    np.save(CA / "features.npy", xall)
    (CA / "names.json").write_text(json.dumps(single + others), encoding="utf8")
    meta = pd.DataFrame(
        {
            "date": dates,
            "code": z.code,
            "y": Y,
            "ret": label,
            "buy": pd.Series(cal).shift(-1).to_numpy()[ix],
            "exit": pd.Series(cal).shift(-6).to_numpy()[ix],
        }
    )
    meta.to_parquet(CA / "meta.parquet", index=False)
    pd.DataFrame(ics, columns=["date", *single]).to_parquet(
        CA / "ic.parquet", index=False
    )
    audit.update(
        {
            "observations": len(meta),
            "features": len(names),
            "cross_section": len(single),
            "labels": int(np.isfinite(Y).sum()),
            "first": str(dates.min().date()),
            "last": str(dates.max().date()),
        }
    )
    (OUT / "panel_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(audit)


if __name__ == "__main__":
    compute()
