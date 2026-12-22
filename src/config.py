"""Shared research assumptions. The public checkout contains no account or vendor data."""

import os
from pathlib import Path

if not __debug__:
    raise RuntimeError(
        "Assertions are required for data quality checks. Run Python without -O."
    )

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path(os.environ.get("HS300_WORK", ROOT / "private")).resolve()
HOLDOUT = os.environ.get("HS300_HOLDOUT") == "1"
if HOLDOUT:
    PRIVATE = PRIVATE / "risk2026"
RUNS = PRIVATE / "runs"
REPORTS = ROOT / "reports"
# Reading precomputed predictions is optional. Training always writes into private/results.
INPUT = Path(os.environ.get("HS300_INPUT", PRIVATE / "results")).resolve()
MODELS = ("equal", "lightgbm", "stacking")
NAMES = {"equal": "等权多因子", "lightgbm": "LightGBM", "stacking": "Stacking"}
RULES = ((30, 30), (30, 75), (40, 40), (40, 100))
STEP = 5
HORIZONS = (1, 3, 5, 10, 20)
FUNDS = 100_000_000
START, END = "2021-01-04", "2025-12-31"


def run_id(model, n, k, phase, free):
    return f'{model}_{n}_{k}_p{phase}_{"free" if free else "net"}'


def cases():
    for phase in range(STEP):
        for n, k in RULES:
            for model in MODELS:
                yield model, n, k, phase, False
    for n, k in RULES:
        for model in MODELS:
            yield model, n, k, 0, True


def wind_dir():
    if not os.getenv("WIND_DIR"):
        raise EnvironmentError("Set WIND_DIR to the local Wind data directory.")
    return Path(os.environ["WIND_DIR"]).resolve()


def positions(ranked, held, n, k):
    """Keep eligible incumbents, then fill vacancies by rank. Rankings are unique."""
    if not (0 < n <= k and len(ranked) >= n):
        raise ValueError("Invalid portfolio size, rank threshold or universe.")
    keep = set([code for code in ranked[:k] if code in held][:n])
    keep.update([code for code in ranked[:n] if code not in keep][: n - len(keep)])
    goal = [code for code in ranked[:k] if code in keep]
    if len(goal) != n or len(set(goal)) != n:
        raise ValueError("Invalid ranking or duplicate stock.")
    return goal


def schedule(dates, ranks, phase, step=STEP):
    if not 0 <= phase < step or len(dates) != len(ranks):
        raise ValueError("Invalid phase or calendar.")
    # Final day is reserved for liquidation. Phase offsets may shorten the last interval.
    trade = {dates[i + 1]: ranks[i] for i in range(phase, len(dates) - 2, step)}
    trade[dates[-1]] = None
    return trade


def save_report(frame, name):
    REPORTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(REPORTS / name, index=False, float_format="%.11g", encoding="utf-8")
