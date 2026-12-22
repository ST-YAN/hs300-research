"""LightGBM sensitivity analysis. Run --simulate in the RQAlpha environment or use archived paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from config import PRIVATE, save_report

SIZES = (10, 20, 30, 40, 50)
MULT = (1, 1.5, 2, 2.5, 3)
STEPS = (3, 5, 10, 20)
CASES = [(n, int(n * r), d) for n, r, d in product(SIZES, MULT, STEPS)]


def run_case(p):
    from simulate import simulate

    n, k, d = p
    return simulate("lightgbm", n, k, 0, False, d)


def measure(p, archive):
    n, k, d = p
    name = f"n{n}_k{k}_d{d}"
    if archive:
        with np.load(archive / (name + "_o0.npz"), allow_pickle=False) as f:
            assert tuple(f["params"]) == (*p, 0)
            nav = f["nav"]
            turn = f["turnover"]
            years = np.array([str(x)[:4] for x in f["dates"]])
            left = int(f["holdings"][-1])
    else:
        path = pd.read_csv(PRIVATE / "grid" / (name + ".csv"))
        nav = path.nav.to_numpy()
        turn = path.turn.to_numpy()
        years = path.date.str[:4].to_numpy()
        left = int(path.n.iloc[-1])
    assert len(nav) == 1212 and nav[0] == 1 and np.isfinite(nav).all()
    end23 = nav[years == "2023"][-1]
    return dict(
        n=n,
        k=k,
        b=k / n,
        d=d,
        cagr=nav[-1] ** 0.2 - 1,
        total=nav[-1] - 1,
        mdd=min(nav / np.maximum.accumulate(nav) - 1),
        year_turn=turn.sum() / 5,
        pre25=nav[years == "2024"][-1] - 1,
        early=end23 ** (1 / 3) - 1,
        late=(nav[-1] / end23) ** 0.5 - 1,
        end_names=left,
    )


def neighborhoods(grid):
    baseline = grid.query("n==30 and k==30 and d==5").year_turn.item()
    out = []
    for i, j, t in product(
        range(1, len(SIZES) - 1), range(1, len(MULT) - 1), range(1, len(STEPS) - 1)
    ):
        area = grid[
            grid.n.isin(SIZES[i - 1 : i + 2])
            & grid.b.isin(MULT[j - 1 : j + 2])
            & grid.d.isin(STEPS[t - 1 : t + 2])
        ]
        assert len(area) == 27
        n = SIZES[i]
        joint = ((area.cagr > 0) & (area.year_turn < baseline)).sum()
        out.append(
            dict(
                n=n,
                k=int(n * MULT[j]),
                d=STEPS[t],
                q25=area.cagr.quantile(0.25),
                median=area.cagr.median(),
                worst=area.cagr.min(),
                joint=joint,
                pass80=int(joint >= 22),
                early_q25=area.early.quantile(0.25),
                early_median=area.early.median(),
                pre25_pos=(area.pre25 > 0).sum(),
            )
        )
    return pd.DataFrame(out).sort_values(["q25", "median", "joint"], ascending=False)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--simulate",
        action="store_true",
        help="Execute 100 grid jobs before aggregation.",
    )
    source.add_argument(
        "--archive", type=Path, help="Location of existing n*_k*_d*_o0.npz paths."
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.simulate:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run_case, CASES):
                print(result, flush=True)
    grid = pd.DataFrame([measure(p, args.archive) for p in CASES])
    regions = neighborhoods(grid)
    save_report(grid, "grid.csv")
    save_report(regions, "neighborhoods.csv")
    print(regions.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
