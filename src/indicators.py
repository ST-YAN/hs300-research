"""Daily indicators adapted from code/src/featurework.py in the source competition project.

Window-local slopes and adjusted VWAP are computed in prepare.factors.
The feature schema pins the original order independently of dictionary insertion order.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


def _safe_div(a, b, fill=0.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(np.abs(b) > 1e-12, a / b, fill)
    return (
        pd.Series(r, index=a.index, dtype=np.float64) if isinstance(a, pd.Series) else r
    )


def _rmean(s, w):
    return s.rolling(w, min_periods=1).mean()


def _rstd(s, w):
    return s.rolling(w, min_periods=1).std()


def _rmax(s, w):
    return s.rolling(w, min_periods=1).max()


def _rmin(s, w):
    return s.rolling(w, min_periods=1).min()


def _rsum(s, w):
    return s.rolling(w, min_periods=1).sum()


def _rcorr(s1, s2, w):
    return s1.rolling(w, min_periods=max(2, w // 2)).corr(s2)


def _cnt_cons(series, d="up"):
    s = (
        (series.diff() > 0).astype(int)
        if d == "up"
        else (series.diff() < 0).astype(int)
    )
    return s * s.groupby((s != s.shift()).cumsum()).cumsum()


def compute_builtin_factors(g):
    F = {}
    c, o, h, low = (
        g["收盘"].astype(np.float64),
        g["开盘"].astype(np.float64),
        g["最高"].astype(np.float64),
        g["最低"].astype(np.float64),
    )
    v, a, t, p, amp = (
        g["成交量"].astype(np.float64),
        g["成交额"].astype(np.float64),
        g["换手率"].astype(np.float64),
        g["涨跌幅"].astype(np.float64),
        g["振幅"].astype(np.float64),
    )
    ret = c.pct_change(1).fillna(0)

    # 一、价格均线类
    for w in (5, 10, 20, 60):
        ma = _rmean(c, w)
        F[f"ma{w}_bias"] = _safe_div(c - ma, ma)
        F[f"price_vs_ma{w}"] = _safe_div(c, ma)
        F[f"ma{w}_slope"] = _safe_div(ma - ma.shift(1), ma.shift(1))
    F["ma5_10_diff"] = _rmean(c, 5) - _rmean(c, 10)
    F["ma10_20_diff"] = _rmean(c, 10) - _rmean(c, 20)
    F["ma20_60_diff"] = _rmean(c, 20) - _rmean(c, 60)
    F["ma5_10_cross"] = np.sign(_rmean(c, 5) - _rmean(c, 10)).astype(float)
    F["ma10_20_cross"] = np.sign(_rmean(c, 10) - _rmean(c, 20)).astype(float)
    F["ma20_60_cross"] = np.sign(_rmean(c, 20) - _rmean(c, 60)).astype(float)
    m5, m10, m20, m60 = _rmean(c, 5), _rmean(c, 10), _rmean(c, 20), _rmean(c, 60)
    F["ma_arrangement"] = (
        (m5 > m10).astype(float) + (m10 > m20).astype(float) + (m20 > m60).astype(float)
    )

    # 二、动量类
    for w in (1, 3, 5, 10, 20, 60):
        F[f"return_{w}d"] = c.pct_change(w).fillna(0)
    for w in (5, 10, 20):
        F[f"log_return_{w}d"] = np.log(_safe_div(c, c.shift(w), 1))
    F["momentum_1m"] = c.pct_change(20) - c.pct_change(5)
    F["momentum_3m"] = c.pct_change(60) - c.pct_change(20)
    F["accel_5_10"] = c.pct_change(5) - c.pct_change(10)
    F["accel_10_20"] = c.pct_change(10) - c.pct_change(20)
    F["return_max_20d"] = _rmax(ret, 20)
    F["return_min_20d"] = _rmin(ret, 20)

    # 三、波动率类
    for w in (5, 10, 20, 60):
        F[f"volatility_{w}d"] = _rstd(ret, w)
    lhl = np.log(_safe_div(h, low, 1))
    for w in (5, 10, 20):
        F[f"parkinson_vol_{w}d"] = np.sqrt(_rmean(lhl**2, w) / (4 * np.log(2)))
    gk = (
        0.5 * np.log(_safe_div(h, o, 1)) ** 2
        - (2 * np.log(2) - 1) * np.log(_safe_div(c, o, 1)) ** 2
    )
    for w in (5, 10, 20):
        F[f"gk_vol_{w}d"] = np.sqrt(_rmean(gk, w).clip(lower=0))
    F["vol_change_5_20"] = _safe_div(_rstd(ret, 5) - _rstd(ret, 20), _rstd(ret, 20))
    F["vol_ratio_5_20"] = _safe_div(_rstd(ret, 5), _rstd(ret, 20))
    for w in (5, 10, 20):
        F[f"amplitude_mean_{w}d"] = _rmean(amp, w)

    # 四、成交量类
    vm5, vm10, vm20 = _rmean(v, 5), _rmean(v, 10), _rmean(v, 20)
    F["vol_ratio_5d"] = _safe_div(v, vm5.shift(1))
    F["vol_ratio_10d"] = _safe_div(v, vm10.shift(1))
    F["vol_ratio_20d"] = _safe_div(v, vm20.shift(1))
    for w, vm in ((5, vm5), (10, vm10), (20, vm20)):
        F[f"vol_trend_{w}d"] = _safe_div(vm - vm.shift(1), vm.shift(1))
    vs20 = _rstd(v, 20)
    F["vol_std_20d"] = vs20
    F["vol_cv_20d"] = _safe_div(vs20, vm20)
    F["vol_surge_count_20d"] = _rsum((v > vm20.shift(1) * 2).astype(float), 20)
    F["vol_price_corr_20d"] = _rcorr(v, c, 20)
    F["vol_price_corr_60d"] = _rcorr(v, c, 60)
    obv = (np.sign(ret) * v).cumsum()
    F["obv_20d"] = obv - obv.shift(20)
    F["obv_trend_20d"] = _safe_div(obv - obv.shift(5), obv.shift(5) - obv.shift(10))
    F["vol_rank_20d"] = v.rolling(20, min_periods=1).rank(pct=True)
    F["vol_zscore_20d"] = _safe_div(v - vm20, vs20)

    # 五、成交额/换手率类
    am5, am10, am20 = _rmean(a, 5), _rmean(a, 10), _rmean(a, 20)
    F["amount_ratio_5d"] = _safe_div(a, am5.shift(1))
    F["amount_ratio_10d"] = _safe_div(a, am10.shift(1))
    F["amount_ratio_20d"] = _safe_div(a, am20.shift(1))
    F["amount_trend_5d"] = _safe_div(am5 - am5.shift(1), am5.shift(1))
    F["amount_trend_10d"] = _safe_div(am10 - am10.shift(1), am10.shift(1))
    tm5, tm10, tm20 = _rmean(t, 5), _rmean(t, 10), _rmean(t, 20)
    F["turn_mean_5d"] = tm5
    F["turn_mean_10d"] = tm10
    F["turn_mean_20d"] = tm20
    ts20 = _rstd(t, 20)
    F["turn_std_20d"] = ts20
    F["turn_trend_5d"] = _safe_div(tm5 - tm5.shift(1), tm5.shift(1))
    F["turn_vol_corr_20d"] = _rcorr(t, v, 20)
    F["avg_price_20d"] = _safe_div(am20, vm20)

    # 六、技术指标类
    # --- MACD (12, 26, 9) ---
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    dif = e12 - e26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = 2 * (dif - dea)
    F["macd_dif"] = dif
    F["macd_dea"] = dea
    F["macd_hist"] = hist
    F["macd_hist_slope"] = _safe_div(
        hist - hist.shift(1), hist.shift(1).abs().replace(0, np.nan), 0
    )

    # --- RSI ---
    delta = c.diff()
    gain, loss = delta.clip(lower=0), (-delta).clip(lower=0)
    for p in (6, 12, 24):
        rs = _safe_div(
            gain.ewm(span=p, adjust=False).mean(),
            loss.ewm(span=p, adjust=False).mean(),
            100,
        )
        F[f"rsi_{p}"] = 100 - 100 / (1 + rs)
    F["rsi_diff_6_12"] = F["rsi_6"] - F["rsi_12"]

    # --- KDJ (9) ---
    rsv = _safe_div(c - _rmin(low, 9), _rmax(h, 9) - _rmin(low, 9)) * 100
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    F["kdj_k"] = k
    F["kdj_d"] = d
    F["kdj_j"] = 3 * k - 2 * d
    F["kdj_cross"] = np.sign(k - d).astype(float)

    # --- Bollinger Bands (20, 2) ---
    bm, bs_ = _rmean(c, 20), _rstd(c, 20)
    bu, bl = bm + 2 * bs_, bm - 2 * bs_
    F["boll_upper_bias"] = _safe_div(c - bu, bs_)
    F["boll_lower_bias"] = _safe_div(c - bl, bs_)
    F["boll_width"] = _safe_div(4 * bs_, bm)
    F["boll_position"] = _safe_div(c - bl, bu - bl)

    # --- ATR (14) ---
    tr = pd.concat(
        [h - low, (h - c.shift(1)).abs(), (low - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    atr14 = tr.ewm(span=14, adjust=False).mean()
    F["atr_14"] = atr14
    F["atr_ratio_14"] = _safe_div(atr14, c)
    F["atr_change_14"] = _safe_div(atr14 - atr14.shift(1), atr14.shift(1))

    # --- CCI (14) ---
    tp = (h + low + c) / 3
    F["cci_14"] = _safe_div(tp - _rmean(tp, 14), 0.015 * _rstd(tp, 14))

    # --- WR (14) ---
    F["wr_14"] = _safe_div(_rmax(h, 14) - c, _rmax(h, 14) - _rmin(low, 14)) * (-100)

    # --- DMI (14) ---
    pdm, mdm = h.diff().clip(lower=0), (-low.diff()).clip(lower=0)
    atrd = tr.ewm(span=14, adjust=False).mean()
    pdi = _safe_div(pdm.ewm(span=14, adjust=False).mean(), atrd) * 100
    mdi = _safe_div(mdm.ewm(span=14, adjust=False).mean(), atrd) * 100
    dx = _safe_div((pdi - mdi).abs(), pdi + mdi) * 100
    adx = dx.ewm(span=14, adjust=False).mean()
    F["dmi_plus_14"] = pdi
    F["dmi_minus_14"] = mdi
    F["dmi_adx_14"] = adx
    F["dmi_dx"] = dx
    F["dmi_adxr"] = (adx + adx.shift(14)) / 2
    # 七、高级/形态因子 (18)
    h20, l20, h60, l60 = _rmax(h, 20), _rmin(low, 20), _rmax(h, 60), _rmin(low, 60)
    F["price_position_20d"] = _safe_div(c - l20, h20 - l20)
    F["price_position_60d"] = _safe_div(c - l60, h60 - l60)
    F["high_breakout_20d"] = (c >= h20.shift(1)).astype(float)
    F["low_breakout_20d"] = (c <= l20.shift(1)).astype(float)
    F["consecutive_up_5d"] = _cnt_cons(c, "up").clip(upper=5)
    F["consecutive_down_5d"] = _cnt_cons(c, "down").clip(upper=5)
    F["gap_up"] = (o > h.shift(1)).astype(float)
    F["gap_down"] = (o < low.shift(1)).astype(float)
    F["reversal_5d"] = -c.pct_change(5).fillna(0)
    F["reversal_10d"] = -c.pct_change(10).fillna(0)
    og = _safe_div(o - c.shift(1), c.shift(1))
    F["overnight_gap"] = og
    F["overnight_gap_mean_5d"] = _rmean(og, 5)
    F["turn_stability"] = _safe_div(1, ts20.replace(0, np.nan), 0)
    F["vol_concentration"] = _safe_div(_rsum(v, 5), _rsum(v, 20))
    F["price_acceleration"] = c - 2 * c.shift(1) + c.shift(2)
    pt5 = _safe_div(c - c.shift(5), c.shift(5))
    vt5 = _safe_div(_rmean(v, 5) - _rmean(v, 5).shift(5), _rmean(v, 5).shift(5))
    F["vol_price_divergence_20d"] = np.sign(pt5) * np.sign(vt5)
    cor = _safe_div(c, o)
    F["close_open_ratio_5d"] = _rmean(cor, 5)
    F["close_open_ratio_10d"] = _rmean(cor, 10)
    # 八、EMA / VWAP 类
    for w in (5, 10, 20, 60):
        ema = c.ewm(span=w, adjust=False).mean()
        F[f"ema{w}_bias"] = _safe_div(c - ema, ema)
    e5, e10, e20, e60 = (c.ewm(span=w, adjust=False).mean() for w in (5, 10, 20, 60))
    F["ema5_10_diff"] = _safe_div(e5 - e10, c)
    F["ema10_20_diff"] = _safe_div(e10 - e20, c)
    # 九、收益分布/风险类
    F["ret_skew_20d"] = ret.rolling(20, min_periods=10).skew()
    F["ret_skew_60d"] = ret.rolling(60, min_periods=30).skew()
    F["ret_kurt_20d"] = ret.rolling(20, min_periods=10).kurt()
    F["ret_kurt_60d"] = ret.rolling(60, min_periods=30).kurt()
    down = ret.clip(upper=0)
    up = ret.clip(lower=0)
    F["downside_vol_20d"] = _rstd(down, 20)
    F["upside_vol_20d"] = _rstd(up, 20)
    F["vol_asymmetry_20d"] = _safe_div(
        F["downside_vol_20d"], F["upside_vol_20d"].replace(0, np.nan), 1.0
    )
    cmax20 = c.rolling(20, min_periods=1).max()
    cmax60 = c.rolling(60, min_periods=1).max()
    F["max_drawdown_20d"] = _safe_div(c - cmax20, cmax20)
    F["max_drawdown_60d"] = _safe_div(c - cmax60, cmax60)
    F["efficiency_ratio_10d"] = _safe_div(
        (c - c.shift(10)).abs(), ret.abs().rolling(10, min_periods=1).sum(), 0
    )
    F["efficiency_ratio_20d"] = _safe_div(
        (c - c.shift(20)).abs(), ret.abs().rolling(20, min_periods=1).sum(), 0
    )

    # 十、量价/资金流类
    tp_ = (h + low + c) / 3
    mf = tp_ * v
    mf_pos = mf.where(tp_ > tp_.shift(1), 0.0)
    mf_neg = mf.where(tp_ < tp_.shift(1), 0.0)
    mrs = _safe_div(
        mf_pos.rolling(14, min_periods=7).sum(),
        mf_neg.rolling(14, min_periods=7).sum(),
        100.0,
    )
    F["mfi_14"] = 100 - 100 / (1 + mrs)
    dv = v.diff()
    gv, lv = dv.clip(lower=0), (-dv).clip(lower=0)
    rs_v = _safe_div(
        gv.ewm(span=14, adjust=False).mean(),
        lv.ewm(span=14, adjust=False).mean(),
        100.0,
    )
    F["volume_rsi_14"] = 100 - 100 / (1 + rs_v)
    F["net_money_flow_5d"] = _safe_div(
        (np.sign(ret) * a).rolling(5, min_periods=1).sum(),
        a.rolling(5, min_periods=1).sum(),
        0,
    )
    F["net_money_flow_10d"] = _safe_div(
        (np.sign(ret) * a).rolling(10, min_periods=1).sum(),
        a.rolling(10, min_periods=1).sum(),
        0,
    )
    rng = h - low
    F["close_position_day"] = _safe_div(c - low, rng, 0.5)
    F["upper_shadow"] = _safe_div(h - np.maximum(o, c), rng, 0.0)
    F["lower_shadow"] = _safe_div(np.minimum(o, c) - low, rng, 0.0)
    F["intday_momentum"] = _safe_div(c - o, o, 0.0)
    F["hl_range_5d"] = _rmean(_safe_div(h - low, c, 0.0), 5)
    F["hl_range_10d"] = _rmean(_safe_div(h - low, c, 0.0), 10)

    return F


def add_market_features(res):
    """计算可评分股票的逐日横截面均值，保留原始量纲。"""
    pairs = [
        ("mkt_ret_1d", "return_1d"),
        ("mkt_ret_5d", "return_5d"),
        ("mkt_ret_10d", "return_10d"),
        ("mkt_ret_20d", "return_20d"),
        ("mkt_mom_1m", "momentum_1m"),
        ("mkt_vol_20d", "volatility_20d"),
        ("mkt_turn_20d", "turn_mean_20d"),
        ("mkt_amt_ratio_5d", "amount_ratio_5d"),
        ("mkt_hl_range_5d", "hl_range_5d"),
    ]
    for new_name, src in pairs:
        if src in res.columns:
            res[new_name] = res.groupby("日期_dt")[src].transform("mean")
    spread_pairs = [
        ("spread_return_5d", "return_5d", "mkt_ret_5d"),
        ("spread_return_10d", "return_10d", "mkt_ret_10d"),
        ("spread_return_20d", "return_20d", "mkt_ret_20d"),
        ("spread_momentum_1m", "momentum_1m", "mkt_mom_1m"),
    ]
    for new_name, src, mkt in spread_pairs:
        if src in res.columns and mkt in res.columns:
            res[new_name] = res[src] - res[mkt]
    return res


def get_factor_names():
    return json.loads(
        Path(__file__).with_name("features.json").read_text(encoding="utf8")
    )
