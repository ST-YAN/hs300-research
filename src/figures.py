"""Rebuild the public figures from small aggregate CSVs. No market feed is required."""

import os
from config import REPORTS, MODELS, PRIVATE

os.environ.setdefault("MPLCONFIGDIR", str(PRIVATE / "mpl"))
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, dates as mdates
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

DEST = REPORTS / "figures"
INK = "#173448"
SUB = "#506b7c"
TEAL = "#007d72"
GOLD = "#b7541c"
BLUE = "#3b5db6"
LIGHT = "#dce5e9"
COLORS = dict(zip(MODELS, [GOLD, TEAL, BLUE]))
TEXT = dict(zip(MODELS, ["Equal factors", "LightGBM", "Stacking"]))
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": LIGHT,
        "grid.linewidth": 0.8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "axes.titlepad": 10,
    }
)


def read(name):
    return pd.read_csv(REPORTS / (name + ".csv"))


def frame(num, title, note, height, axes=1):
    f, ax = plt.subplots(1, axes, figsize=(12, height))
    f.subplots_adjust(
        left=0.078,
        right=0.966,
        top=1 - 1.24 / height,
        bottom=0.84 / height,
        wspace=0.26,
    )
    f.text(
        0.038,
        1 - 0.30 / height,
        f"CSI 300    /    RESEARCH    {num:02d}                                        2021 — 2025",
        color=TEAL,
        weight="bold",
        size=10,
    )
    f.text(0.038, 1 - 0.69 / height, title, size=18, weight="bold")
    f.text(0.038, 0.19 / height, note, size=9.5, color=SUB)
    return f, ax


def save(f, name):
    DEST.mkdir(exist_ok=True, parents=True)
    f.savefig(DEST / (name + ".png"), dpi=145, facecolor="white")
    plt.close(f)


def legend(f, ax):
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.979, 1 - 0.10 / f.get_figheight()),
        ncol=4,
        columnspacing=1.3,
        handlelength=1.8,
        fontsize=9.5,
    )


def nav():
    v = read("monthly_nav").query("k==100")
    f, a = frame(
        1,
        "Net portfolio value with a retention buffer",
        "40 stocks  /  keep through rank 100  /  rebalance every 5 sessions  /  month-end observations, initial value = 1",
        5.25,
    )
    f.subplots_adjust(top=0.79, right=0.91)
    for m in ["index", "equal", "stacking", "lightgbm"]:
        g = v[v.model == (m if m != "index" else "equal")]
        dates = pd.to_datetime(g.month + "-01") + pd.offsets.MonthEnd()
        xx = pd.DatetimeIndex([pd.Timestamp("2021-01-04"), *dates])
        yy = np.r_[1, g.index_nav if m == "index" else g.net_nav]
        c = COLORS.get(m, "#697987")
        a.plot(
            xx,
            yy,
            color=c,
            lw=2.4 if m == "lightgbm" else 1.8,
            label=TEXT.get(m, "CSI 300 price"),
            ls="--" if m == "index" else "-",
        )
        a.annotate(
            f"{yy[-1]-1:+.1%}",
            xy=(xx[-1], yy[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            color=c,
            va="center",
            weight="bold",
        )
    a.axvspan(pd.Timestamp("2025-01-01"), xx[-1], color="#eff7f6", zorder=-2)
    a.axhline(1, c=SUB, lw=0.75, ls=":")
    a.set(xlim=(xx[0], xx[-1]), ylim=(0.4, 1.23))
    a.set_xticks(pd.to_datetime([str(i) + "-01-04" for i in range(2021, 2026)]))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.tick_params(pad=9)
    legend(f, a)
    save(f, "net_value")


def signals():
    g = read("deciles").query("year=='all'")
    b = read("ic_blocks")
    f, (a, c) = frame(
        2,
        "Where does the ranking signal come from?",
        "Deciles use equal weights before fees. The IC series use a common sample across four successive 5-day windows.",
        5.35,
        2,
    )
    a.set_title("Mean 5-day return by score decile", loc="left")
    c.set_title("Rank IC in successive windows", loc="left")
    for m in MODELS:
        kw = dict(color=COLORS[m], lw=2, ms=5, marker="o", label=TEXT[m])
        q = g[g.model == m]
        a.plot(q.decile, q.mean_5d * 10000, **kw)
        t = b[b.model == m]
        c.plot(range(4), t.rank_ic, **kw)
    a.set_xticks(range(1, 11), ["Q1", "2", "3", "4", "5", "6", "7", "8", "9", "Q10"])
    a.set_ylabel("Basis points")
    a.axhline(0, lw=1, color=SUB)
    a.tick_params(pad=8)
    c.set_xticks(range(4), ["1–5", "6–10", "11–15", "16–20"])
    c.set_xlim(-0.2, 3.2)
    c.tick_params(pad=8)
    c.set_ylim(0, 0.049)
    legend(f, a)
    save(f, "signal")


def costs():
    p = read("performance").query("n==40")
    f, (a, b) = frame(
        3,
        "Less trading, lower cost drag",
        "Fixed at 40 stocks.  Cost drag is the difference in annualized returns between a zero-fee rerun and the net simulation.",
        5.35,
        2,
    )
    x = np.arange(3)
    for ax, key, title in [
        (a, "cycle_turn", "One-way turnover per cycle"),
        (b, "cost_drag", "Annualized cost drag"),
    ]:
        ax.set_title(title, loc="left")
        for offset, k, color, desc in [
            (-0.18, 40, "#9daeb8", "Top 40"),
            (0.18, 100, TEAL, "Keep through rank 100"),
        ]:
            y = p[p.k == k].set_index("model").loc[list(MODELS), key]
            bars = ax.bar(x + offset, y, width=0.32, color=color, label=desc)
            ax.bar_label(
                bars,
                [f"{v:.1%}" if key == "cycle_turn" else f"{100*v:.2f}" for v in y],
                fontsize=9.5,
                padding=4,
                color=INK,
            )
        ax.set_xticks(x, [TEXT[m] for m in MODELS])
        ax.tick_params(pad=7)
        if key == "cycle_turn":
            ax.set_ylim(0, 0.69)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_ylim(0, 0.082)
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda y, _: f"{100*y:.0f} pp")
            )
    legend(f, a)
    save(f, "costs")


def sensitivity():
    g = read("grid")
    f, axes = plt.subplots(2, 2, figsize=(12, 8.25))
    f.subplots_adjust(
        left=0.084, right=0.965, bottom=0.116, top=0.81, hspace=0.52, wspace=0.20
    )
    f.text(
        0.038,
        0.958,
        "CSI 300    /    RESEARCH    04                                      2021 — 2025",
        color=TEAL,
        weight="bold",
    )
    f.text(
        0.038,
        0.90,
        "LightGBM annualized net return across 100 parameter sets",
        size=17,
        weight="bold",
    )
    palette = LinearSegmentedColormap.from_list(
        "c", ["#984227", "#efb488", "#f7f8f5", "#8cd0bd", "#075e56"]
    )
    norm = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=8)
    for a, d in zip(axes.ravel(), [3, 5, 10, 20]):
        mat = g[g.d == d].pivot(index="b", columns="n", values="cagr") * 100
        a.grid(False)
        a.imshow(mat, cmap=palette, norm=norm, aspect="auto")
        a.set_xticks(range(5), [str(i) for i in mat.columns])
        a.set_yticks(range(5), [f"{b:g}×" for b in mat.index])
        a.set_title(f"Rebalance every {d} sessions", loc="left")
        a.set_title(
            f"{(mat>0).sum().sum()}/25 positive", loc="right", fontsize=10, color=SUB
        )
        a.tick_params(pad=7)
        for (i, j), v in np.ndenumerate(mat.to_numpy()):
            a.text(
                j,
                i,
                f"{v:.2f}%",
                ha="center",
                va="center",
                color="white" if v > 5 or v < -4.2 else INK,
            )
        if d == 5:
            a.add_patch(
                plt.Rectangle((2.52, 2.54), 0.96, 0.92, fill=False, ec=BLUE, lw=2.4)
            )
    f.text(
        0.038,
        0.034,
        "Columns = number of holdings.  Rows = retention multiple.  Outline = 40 holdings, keep through rank 100, every 5 sessions.",
        color=SUB,
    )
    save(f, "grid")


if __name__ == "__main__":
    nav()
    signals()
    costs()
    sensitivity()
