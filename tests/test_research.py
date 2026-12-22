"""Synthetic inputs only. Run from the repository root with unittest discovery."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import positions, schedule, cases
from prepare import normalize, slope, factors
from signals import future_return, deciles, daily_ic, hac_t
from performance import metrics, bridge
from grid import neighborhoods
from verify import main as verify_tables


class Selection(unittest.TestCase):
    def test_drop_missing_and_prioritize_incumbents(self):
        ranked = list("ABCDEFGH")
        self.assertEqual(positions(ranked, set("BFX"), 3, 6), list("ABF"))
        self.assertEqual(positions(ranked, set("BFX"), 3, 3), list("ABC"))
        self.assertEqual(positions(ranked, set("ABCDEF"), 3, 5), list("ABC"))

    def test_phase(self):
        dates = list(range(12))
        rankings = [[t] for t in dates]
        self.assertEqual(schedule(dates, rankings, 0), {1: [0], 6: [5], 11: None})
        self.assertEqual(schedule(dates, rankings, 4), {5: [4], 10: [9], 11: None})
        with self.assertRaises(ValueError):
            schedule(dates, rankings, 5)
        self.assertEqual(len(set(cases())), 72)

    def test_price_gaps_keep_calendar(self):
        p = pd.DataFrame({"A": [100, 102, np.nan, 110, 115, 112]})
        y = future_return(p, 2)
        self.assertAlmostEqual(y.A.iloc[0], 110 / 102 - 1)
        self.assertTrue(np.isnan(y.A.iloc[1]))
        self.assertTrue(y.A.iloc[-3:].isna().all())


class FeatureTests(unittest.TestCase):
    def test_missing_and_constant(self):
        x = normalize(np.array([[2, np.nan, 2], [2, np.nan, 3], [2, np.nan, 4]]))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.all(x[:, :2] == 0))
        self.assertGreater(x[2, 2], 0)

    def test_centered_slope(self):
        vals = pd.Series(50 + 3 * np.arange(40, dtype=float))
        np.testing.assert_allclose(slope(vals, 10).dropna(), 3.0)

    def test_future_extension_does_not_change_history(self):
        rng = np.random.default_rng(46)
        c = 100 + rng.normal(size=125).cumsum()
        data = pd.DataFrame(
            {
                "收盘": c,
                "开盘": c + 0.15,
                "最高": c + 0.3,
                "最低": c - 0.4,
                "成交量": rng.integers(1000, 2000, len(c)),
                "成交额": c * 1500,
                "换手率": rng.random(len(c)),
                "振幅": 70 / c,
                "收盘价(元)": c,
                "涨跌幅": 0.0,
            }
        )
        a = factors(data.iloc[:100])
        b = factors(data).iloc[:100]
        self.assertEqual(len(a.columns), 154)
        pd.testing.assert_frame_equal(a, b)


class Diagnostics(unittest.TestCase):
    def test_groups_prior_to_label(self):
        sample = pd.DataFrame(
            {"date": ["a"] * 29, "code": list(range(29)), "m": list(range(29))}
        )
        before = deciles(sample, "m")
        sample["ret"] = np.nan
        sample.loc[:9, "ret"] = 100
        self.assertTrue(deciles(sample, "m").equals(before))
        self.assertEqual(set(before), set(range(1, 11)))
        self.assertLessEqual(
            before.value_counts().max() - before.value_counts().min(), 1
        )
        self.assertEqual(before.iloc[-1], 10)

    def test_rank_and_ties(self):
        x = np.repeat(np.arange(20), 2)
        f = pd.DataFrame(
            {"date": ["a"] * len(x), "equal": x, "lightgbm": x * 2, "stacking": -x}
        )
        z = daily_ic(f, pd.Series(x)).iloc[0]
        np.testing.assert_allclose(z, [1, 1, -1])
        self.assertAlmostEqual(hac_t([1.0, 2.0, 3.0], 0), 6 / np.sqrt(2))

    def test_gross_to_net(self):
        a = bridge(0.04, 0.09, -0.01)
        self.assertAlmostEqual(a["gross_excess"] - a["cost_drag"], a["net_excess"])
        self.assertAlmostEqual(metrics([1.0, 0.8, 1.1])["mdd"], -0.2)

    def test_regions(self):
        root = Path(__file__).resolve().parents[1]
        grid = pd.read_csv(root / "reports/grid.csv")
        rows = neighborhoods(grid)
        self.assertEqual(len(rows), 18)
        self.assertTrue(rows.joint.between(0, 27).all())
        self.assertEqual(rows.iloc[0][["n", "k", "d"]].tolist(), [40, 100, 5])

    def test_snapshot(self):
        verify_tables()


if __name__ == "__main__":
    unittest.main()
