"""Offline checks for the published experiment, using only the Python standard library."""

import csv
import json
from math import isclose, prod
from config import REPORTS, MODELS, RULES, STEP, HORIZONS, ROOT


def read(name):
    with (REPORTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def same(a, b):
    if not isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-8):
        raise ValueError(f"Inconsistent aggregates: {a} vs {b}")


def key(r):
    return r["model"], int(r["n"]), int(r["k"])


def main():
    expected = {(m, n, k) for m in MODELS for n, k in RULES}
    results = read("performance")
    assert len(results) == len(expected) and {key(x) for x in results} == expected
    scores = read("ic_decay")
    assert {(r["model"], int(r["horizon"])) for r in scores} == {
        (m, d) for m in MODELS for d in HORIZONS
    }
    for r in scores:
        same(r["days"], 1212 - 1 - int(r["horizon"]))
        same(r["icir"], float(r["rank_ic"]) / float(r["ic_sd"]))
    blocks = read("ic_blocks")
    assert len(blocks) == 12 and len({r["observations"] for r in blocks}) == 1
    assert len(read("grid")) == 100 and len(read("neighborhoods")) == 18
    folds = read("folds")
    assert len(folds) == 20 and all(
        r["train_last_exit"] < r["oof_start"] and r["oof_last_exit"][:4] < r["year"]
        for r in folds
    )
    years = read("annual")
    phases = read("phases")
    monthly = read("monthly_nav")
    assert len(years) == 60 and len(phases) == 60 and len(monthly) == 720
    for r in results:
        annual = [x for x in years if key(x) == key(r)]
        assert {x["year"] for x in annual} == set(map(str, range(2021, 2026)))
        for member, total in [
            ("net", "total"),
            ("free", "free_total"),
            ("benchmark", "index_total"),
        ]:
            same(prod(1 + float(x[member]) for x in annual) - 1, r[total])
        same((1 + float(r["total"])) ** 0.2 - 1, r["cagr"])
        same(float(r["free_cagr"]) - float(r["cost_drag"]), r["cagr"])
        same(float(r["cagr"]) - float(r["benchmark_cagr"]), r["net_excess"])
        same(float(r["gross_excess"]) - float(r["cost_drag"]), r["net_excess"])
        same(float(r["year_turn"]) * 5, 242 * float(r["cycle_turn"]))
        same(sum(float(x["cost_wan"]) for x in annual), r["cost_wan"])
        offset = {int(x["phase"]): x for x in phases if key(x) == key(r)}
        assert set(offset) == set(range(STEP))
        same(offset[0]["total"], r["total"])
        same(
            [x for x in monthly if key(x) == key(r)][-1]["net_nav"],
            1 + float(r["total"]),
        )
    for r in read("paired"):
        same(r["delta_cagr"], float(r["saved_drag"]) + float(r["delta_free"]))
    for r in read("costs_wan"):
        same(
            sum(float(r[k]) for k in ["commission", "transfer", "tax", "slippage"]),
            r["all_cost"],
        )
    for r in read("execution_checks"):
        same(r["trades"], float(r["matched_opens"]) + float(r["unmatched_opens"]))
        same(r["unmatched_opens"], 0)
        if r["prev_nav_error"]:
            same(r["prev_nav_error"], 0)
    spread = read("spread")
    groups = read("deciles")
    assert len(groups) == 180 and len(spread) == 18
    for s in spread:
        g = {
            int(z["decile"]): z
            for z in groups
            if z["model"] == s["model"] and z["year"] == s["year"]
        }
        assert set(g) == set(range(1, 11))
        same(s["mean_5d"], float(g[10]["mean_5d"]) - float(g[1]["mean_5d"]))
        same(
            s["mean_5d"],
            float(s["long_minus_universe"]) + float(s["universe_minus_low"]),
        )
    features = json.loads((ROOT / "src" / "features.json").read_text(encoding="utf8"))
    assert (
        len(features) == len(set(features)) == 167
        and sum(k.startswith("mkt_") for k in features) == 9
    )
    print(
        "OK: 167 features, 20 training blocks, 12 portfolios, 60 phase paths, 12 zero-fee paths, 100 grid points."
    )


if __name__ == "__main__":
    main()
