"""Run using rqalpha_env. Predict after close, trade at next session's open auction."""

import os
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from config import (
    INPUT,
    RUNS,
    START,
    END,
    FUNDS,
    cases,
    positions,
    run_id,
    schedule as trade_schedule,
)
from pathlib import Path
import numpy as np
import pandas as pd
from rqalpha import run_func
from rqalpha.api import get_positions, order_shares, order_target_value
from rqalpha.environment import Environment
from rqalpha.const import INSTRUMENT_TYPE
from rqalpha.interface import TransactionCost
from rqalpha.mod.rqalpha_mod_sys_transaction_cost.deciders import (
    StockTransactionCostDecider,
)

INIT = FUNDS
RATE = 0.0003
SLIP = 0.0005


class Fees(StockTransactionCostDecider):
    def calc(self, args):
        cost = super().calc(args)
        v = args.price * args.quantity
        transfer = (
            0.00002
            if self.env.trading_dt.date().isoformat() < "2022-04-29"
            else 0.00001
        )
        return TransactionCost(cost.commission, cost.tax, v * (transfer + SLIP))


def rqid(c):
    return c[:6] + (".XSHG" if c.endswith(".SH") else ".XSHE")


class NoFees(StockTransactionCostDecider):
    def calc(self, args):
        return TransactionCost(0.0, 0.0, 0.0)


@lru_cache(maxsize=3)
def inputs(model):
    df = pd.read_csv(INPUT / "scores.csv", usecols=["date", "code", model])
    dates = pd.read_csv(INPUT / "benchmark.csv").date
    dates = dates[dates.between(START, END)].to_list()
    assert sorted(df.date.unique()) == dates and np.isfinite(df[model]).all()
    assert not df.duplicated(["date", "code"]).any()
    assert df.code.str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()
    df = df.sort_values(["date", model, "code"], ascending=[True, False, True])
    df["oid"] = df.code.map(rqid)
    ranks = [g.oid.to_list() for _, g in df.groupby("date", sort=False)]
    assert min(map(len, ranks)) >= 150
    return dates, ranks


def simulate(model, count, limit, offset, free, grid_step=None):
    start = time.monotonic()
    dest = RUNS if grid_step is None else RUNS.parent / "grid"
    dest.mkdir(parents=True, exist_ok=True)
    uid = run_id(model, count, limit, offset, free)
    dates, ranks = inputs(model)
    if grid_step is None:
        schedule = trade_schedule(dates, ranks, offset)
    else:
        uid = f"n{count}_k{limit}_d{grid_step}"
        schedule = trade_schedule(dates, ranks, offset, grid_step)
    fee_type = NoFees if free else Fees
    targets = []
    rebalances = []
    orders = []
    nav = []
    actual = []

    def init(context):
        env = Environment.get_instance()
        env.set_transaction_cost_decider(
            INSTRUMENT_TYPE.CS, fee_type(RATE / 0.0008, 5, 1, True, env.event_bus)
        )
        from rqalpha.core.events import EVENT

        def on_trade(event):
            tr = event.trade
            actual.append(
                [
                    env.trading_dt.strftime("%Y-%m-%d"),
                    tr.order_book_id,
                    tr.side.name,
                    tr.last_quantity,
                    tr.last_price,
                    tr.commission,
                    tr.tax,
                    tr.transaction_cost,
                ]
            )

        env.event_bus.add_listener(EVENT.TRADE, on_trade)

    def open_auction(context, bar_dict):
        day = context.now.strftime("%Y-%m-%d")
        if day not in schedule:
            return
        held = {p.order_book_id: p.quantity for p in get_positions() if p.quantity > 0}
        goal = []
        if schedule[day] is not None:
            goal = positions(schedule[day], held, count, limit)
            if grid_step is None and offset == 0 and not free:
                targets.extend((day, k) for k in goal)
            rebalances.append(
                (day, len(set(goal) - set(held)), len(set(held) - set(goal)))
            )
        ids = sorted(set(held) | set(goal))
        prices = {k: bar_dict[k].open for k in ids}

        def safe(k):
            return np.isfinite(prices[k]) and prices[k] > 0

        def submit(k, q, all_out=False):
            if not safe(k):
                orders.append([day, k, q, prices[k], 0, "NO_OPEN"])
                return
            order = order_target_value(k, 0) if all_out else order_shares(k, int(q))
            filled = 0 if order is None else order.filled_quantity
            status = "NO_ORDER" if order is None else order.status.name
            orders.append([day, k, q, prices[k], filled, status])

        for k in sorted(set(held) - set(goal)):
            submit(k, -held[k], True)
        if not goal:
            return
        # Equal target notional. Prior sales settle before purchases. Reserve fees, leave blocked portions in cash.
        total = context.portfolio.total_value
        target = total / len(goal)
        buys = []
        for k in goal:
            if not safe(k):
                orders.append([day, k, 0, prices[k], 0, "NO_OPEN"])
                continue
            qty = held.get(k, 0)
            delta = target / prices[k] - qty
            if delta <= -100:
                submit(k, -100 * int(-delta // 100))
            elif delta >= 100:
                buys.append((k, delta))
        gross = sum(prices[k] * q for k, q in buys)
        reserve = 0 if free else 5 * len(buys)
        factor = 1 if free else 1.00084
        ratio = (
            min(1, max(0, context.portfolio.cash - reserve) / (factor * gross))
            if gross
            else 0
        )
        for k, q in buys:
            qty = int(q * ratio // 100) * 100
            if qty:
                submit(k, qty)

    def after_trading(context):
        day = context.now.strftime("%Y-%m-%d")
        pf = context.portfolio
        pos = [p for p in get_positions() if p.quantity > 0]
        nav.append([day, pf.total_value / INIT, pf.total_value, pf.cash, len(pos)])

    cfg = {
        "base": {
            "accounts": {"stock": INIT},
            "start_date": dates[0],
            "end_date": dates[-1],
            "frequency": "1d",
            "run_type": "b",
            "capital_gain_tax_rate": 0,
            "data_bundle_path": os.environ.get(
                "RQ_BUNDLE", str(Path.home() / ".rqalpha" / "bundle")
            ),
        },
        "extra": {"log_level": "error", "locale": "en_US"},
        "mod": {
            "sys_analyser": {"enabled": False},
            "sys_progress": {"enabled": False},
            "sys_simulation": {
                "enabled": True,
                "matching_type": "current_bar",
                "price_limit": True,
                "volume_limit": False,
                "inactive_limit": True,
                "slippage": 0,
            },
            "sys_transaction_cost": {
                "enabled": True,
                "stock_commission_multiplier": RATE / 0.0008,
                "pit_tax": True,
            },
        },
    }
    run_func(
        config=cfg, init=init, open_auction=open_auction, after_trading=after_trading
    )
    assert len(rebalances) == len(schedule) - 1
    n = pd.DataFrame(nav, columns=["date", "nav", "total_value", "cash", "n"])
    o = pd.DataFrame(
        orders, columns=["date", "order_book_id", "qty", "open", "filled", "status"]
    )
    a = pd.DataFrame(
        actual,
        columns=[
            "date",
            "order_book_id",
            "side",
            "qty",
            "price",
            "commission",
            "tax",
            "all_cost",
        ],
    )
    a["amount"] = a.qty * a.price
    a["slippage"] = a.amount * (0 if free else SLIP)
    a["transfer"] = (
        a.amount * (not free) * np.where(a.date < "2022-04-29", 0.00002, 0.00001)
    )
    assert list(n.date) == dates and (n.nav > 0).all() and n.n.mean() > count * 0.90
    assert len(a) > 0 and set(a.date) <= set(schedule)
    assert np.allclose(
        a.commission, (not free) * np.maximum(a.amount * RATE, 5), rtol=1e-7
    )
    assert np.allclose(
        a.tax,
        (not free)
        * (a.side == "SELL")
        * a.amount
        * np.where(a.date < "2023-08-28", 0.001, 0.0005),
    )
    assert np.allclose(a.all_cost, a.commission + a.tax + a.slippage + a.transfer)
    check = a.merge(
        o.loc[o.filled > 0, ["date", "order_book_id", "open"]],
        on=["date", "order_book_id"],
        validate="one_to_one",
    )
    assert len(check) == len(a) and np.allclose(check.price, check.open)

    assert n.cash.min() >= -1
    assert np.allclose(
        a.transfer,
        (not free) * a.amount * np.where(a.date < "2022-04-29", 0.00002, 0.00001),
    )
    if grid_step is None and offset == 0 and not free:
        a.to_csv(dest / f"{uid}_trades.csv", index=False)
        pd.DataFrame(targets, columns=["date", "stock"]).to_csv(
            dest / f"{uid}_targets.csv", index=False
        )
        o.to_csv(dest / f"{uid}_orders.csv", index=False)
    cols = ["amount", "all_cost", "commission", "tax", "transfer", "slippage"]
    fills = a.groupby("date")[cols].sum().reindex(dates, fill_value=0)
    prev = n.total_value.shift().fillna(INIT).to_numpy()
    n["turn"] = fills.amount.to_numpy() / (2 * prev)
    for col in cols:
        n[col] = fills[col].to_numpy()
    n["missed"] = (
        o.loc[o.filled.eq(0)]
        .groupby("date")
        .size()
        .reindex(dates, fill_value=0)
        .to_numpy()
    )
    n["new"] = (
        pd.Series({day: add for day, add, _ in rebalances}).reindex(dates).to_numpy()
    )
    n.to_csv(dest / f"{uid}.tmp", index=False)
    (dest / f"{uid}.tmp").replace(dest / f"{uid}.csv")
    return f"{uid}  total={n.nav.iloc[-1]-1:.2%} elapsed={time.monotonic()-start:.1f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed files only for identical inputs and config.",
    )
    args = parser.parse_args()
    jobs = [
        j
        for j in cases()
        if not (args.resume and (RUNS / (run_id(*j) + ".csv")).exists())
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs = [pool.submit(simulate, *j) for j in jobs]
        for i, f in enumerate(as_completed(fs), 1):
            print(i, "/", len(jobs), f.result(), flush=True)


if __name__ == "__main__":
    main()
