"""Build a single-file Chinese report using only the public summary tables."""

from base64 import b64encode
from html import escape
import pandas as pd
from config import REPORTS, NAMES, MODELS


def read(key):
    return pd.read_csv(REPORTS / (key + ".csv"))


def percent(x):
    return f"{x:.2%}".replace("-", "−")


def points(x):
    return f"{x*100:+.2f}".replace("-", "−")


def table(columns, rows):
    header = "".join("<th>" + escape(t) + "</th>" for t in columns.split("|"))
    records = "".join(
        "<tr>" + "".join("<td>" + escape(str(v)) + "</td>" for v in row) + "</tr>"
        for row in rows
    )
    return (
        '<div class="scroll"><table><thead><tr>'
        + header
        + "</tr></thead><tbody>"
        + records
        + "</tbody></table></div>"
    )


def chart(key, label):
    data = b64encode((REPORTS / "figures" / (key + ".png")).read_bytes()).decode(
        "ascii"
    )
    return f'<img alt="{label}" src="data:image/png;base64,{data}">'


def build():
    report = (REPORTS.parent / "src" / "report.template").read_text(encoding="utf8")
    p = read("performance")
    candidates = p[p.k == 100]
    year = read("annual").query("k==100")
    phases = read("phase_summary").query("k==100")
    pairs = read("paired")
    spread = read("spread").query("year=='all'")
    roll = read("ic_decay")
    ic = roll[roll.horizon == 5].set_index("model").rank_ic
    block = read("ic_blocks")
    rows = [
        [
            NAMES[r.model],
            f"{ic[r.model]:.4f}",
            percent(r.cycle_turn),
            percent(r.total),
            percent(r.cagr),
            points(r.net_excess),
            f"{r.sharpe:.3f}",
            percent(r.mdd),
        ]
        for r in candidates.itertuples()
    ]
    index = p.iloc[0]
    rows.append(
        [
            "沪深300价格指数",
            "—",
            "—",
            percent(index.index_total),
            percent(index.benchmark_cagr),
            "—",
            "—",
            percent(index.index_mdd),
        ]
    )
    replace = {
        "HEAD": table(
            "模型|5 日 IC|单期换手|累计净收益|年化净收益|年化超额¹|夏普|最大回撤", rows
        ),
        "NAV": chart("net_value", "三种模型和沪深300价格指数的月末净值"),
        "SIGNAL": chart("signal", "十分组均值和分段 Rank IC"),
        "COST": chart("costs", "固定持有40只的换手与成本拖累"),
        "GRID": chart("grid", "四种调仓周期的参数敏感性"),
        "GROUPS": table(
            "模型|Q10|Q1|Q10 − Q1|正价差占比|高分端贡献|低分端贡献|NW t 值",
            [
                [
                    NAMES[r.model],
                    *[f"{10000*v:.2f}" for v in (r.long_mean, r.low_mean, r.mean_5d)],
                    percent(r.win),
                    f"{r.long_minus_universe*10000:.2f}",
                    f"{r.universe_minus_low*10000:.2f}",
                    f"{r.nw_t:.2f}",
                ]
                for r in spread.itertuples()
            ],
        ),
        "DECAY": table(
            "模型|1 日|3 日|5 日|10 日|20 日",
            [
                [
                    NAMES[m],
                    *[
                        f"{x:.4f}"
                        for x in roll[roll.model == m].sort_values("horizon").rank_ic
                    ],
                ]
                for m in MODELS
            ],
        ),
        "BLOCK": table(
            "模型|第 1—5 日|第 6—10 日|第 11—15 日|第 16—20 日",
            [
                [
                    NAMES[m],
                    *[
                        f"{x:.4f}"
                        for x in block[block.model == m].sort_values("first").rank_ic
                    ],
                ]
                for m in MODELS
            ],
        ),
        "MAIN": table(
            "模型|持仓 / 保留|单期换手|年均换手|零费用年化|成本拖累¹|年化净收益|最大回撤",
            [
                [
                    NAMES[r.model],
                    f"{r.n} / {r.k}",
                    percent(r.cycle_turn),
                    f"{r.year_turn:.2f} 倍",
                    percent(r.free_cagr),
                    f"{100*r.cost_drag:.2f}",
                    percent(r.cagr),
                    percent(r.mdd),
                ]
                for r in p.itertuples()
            ],
        ),
        "PAIRS": table(
            "模型|持仓数|换手相对降幅|零费用年化变化¹|成本拖累减少¹|净年化变化¹|改善的起点",
            [
                [
                    NAMES[r.model],
                    r.n,
                    percent(r.turn_reduction),
                    points(r.delta_free),
                    points(r.saved_drag),
                    points(r.delta_cagr),
                    f"{r.better_phases} / 5",
                ]
                for r in pairs.itertuples()
            ],
        ),
        "PHASES": table(
            "模型|盈利起点|跑赢指数|最差累计|中位累计|最好累计|最深回撤",
            [
                [
                    NAMES[r.model],
                    f"{r.positive} / 5",
                    f"{r.beats_index} / 5",
                    *[
                        percent(v)
                        for v in (r.min_total, r.median_total, r.max_total, r.worst_mdd)
                    ],
                ]
                for r in phases.itertuples()
            ],
        ),
        "YEARS": table(
            "模型|2021|2022|2023|2024|2025|截至 2024 年底累计",
            [
                [
                    NAMES[m],
                    *[
                        percent(v)
                        for v in year[year.model == m].sort_values("year").net
                    ],
                    percent(candidates.loc[candidates.model == m, "pre25"].item()),
                ]
                for m in MODELS
            ]
            + [
                [
                    "沪深300价格指数",
                    *[percent(v) for v in year[year.model == "equal"].benchmark],
                    percent(
                        year[year.model == "equal"].benchmark.iloc[:4].add(1).prod() - 1
                    ),
                ]
            ],
        ),
        "FILLS": f"{read('execution_checks').trades.sum():,}",
        "MATCHED": f"{read('execution_checks').matched_opens.sum():,}",
    }
    for key, value in replace.items():
        report = report.replace("@" + key + "@", value)
    (REPORTS / "overview.html").write_text(report, encoding="utf8")


if __name__ == "__main__":
    build()
