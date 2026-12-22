"""Strict time-ordered forward stacking. Cached independent fits permit adding a missing backend."""

# Set BLAS limits before importing numerical backends.
# ruff: noqa: E402
import os
import time
import json
import argparse

from config import PRIVATE as ROOT, HOLDOUT

T = int(os.environ.get("N_THREADS", "8"))
for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"
os.environ["OMP_NUM_THREADS"] = str(T)
import pandas as pd
import numpy as np
from scipy.optimize import nnls
import joblib
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from prepare import OUT, CA, csv, ensure_dirs
from threadpoolctl import threadpool_limits

MODELS = ROOT / "models"
BACKENDS = ["lightgbm", "xgboost", "catboost", "histgb", "extratrees"]


def estimator(name):
    keys = dict(random_state=42)
    if name == "lightgbm":
        return lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=7,
            min_child_samples=180,
            subsample=0.8,
            subsample_freq=5,
            colsample_bytree=0.7,
            reg_lambda=2,
            max_bin=127,
            n_jobs=T,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            **keys,
        )
    if name == "xgboost":
        return xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.045,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=120,
            reg_lambda=2,
            tree_method="hist",
            max_bin=128,
            n_jobs=T,
            **keys,
        )
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=140,
            depth=6,
            learning_rate=0.045,
            l2_leaf_reg=3,
            loss_function="MAE",
            border_count=128,
            thread_count=T,
            verbose=False,
            allow_writing_files=False,
            random_seed=42,
        )
    if name == "histgb":
        return HistGradientBoostingRegressor(
            max_iter=90,
            learning_rate=0.05,
            max_leaf_nodes=20,
            min_samples_leaf=180,
            max_bins=96,
            max_features=0.7,
            l2_regularization=2,
            early_stopping=False,
            **keys,
        )
    if name == "extratrees":
        return ExtraTreesRegressor(
            n_estimators=64,
            max_depth=13,
            min_samples_leaf=90,
            max_features=0.25,
            n_jobs=T,
            **keys,
        )
    raise ValueError(name)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run():
    ensure_dirs()
    p = argparse.ArgumentParser()
    p.add_argument("--fit", nargs="+", choices=BACKENDS)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    names = json.loads((CA / "names.json").read_text(encoding="utf8"))
    df = pd.read_parquet(CA / "meta.parquet")
    X = np.load(CA / "features.npy", mmap_mode="r")
    assert X.shape == (len(df), 167) and df.date.is_monotonic_increasing
    y = df.y.to_numpy(dtype=np.float32)
    ic = pd.read_parquet(CA / "ic.parquet").set_index("date")
    assert list(ic) == names[:158]
    year = df.date.dt.year
    exit_year = df.exit.dt.year
    audits = []
    coefs = []
    importances = []
    factor_ic = []
    scores = []
    metrics = []
    bases = BACKENDS
    if args.fit:
        bases = args.fit

    def take(mask):
        return np.flatnonzero(mask)

    for yr in ([2026] if HOLDOUT else range(2021, 2026)):
        # first three forward OOF blocks inside four training years, fourth block is validation
        blocks = []
        train = take(
            (year >= yr - 5) & (year < yr - 1) & (exit_year < yr - 1) & df.y.notna()
        )
        valid = take((year == yr - 1) & (exit_year < yr) & df.y.notna())
        test = take(year == yr)
        for vy in range(yr - 4, yr):
            tr = take((year >= yr - 5) & (year < vy) & (exit_year < vy) & df.y.notna())
            va = take((year == vy) & (exit_year < vy + 1) & df.y.notna())
            blocks.append((tr, va))
            assert df.exit.iloc[tr].max() < df.date.iloc[va].min() and df.exit.iloc[
                va
            ].max() < pd.Timestamp(vy + 1, 1, 1)
            audits.append(
                [
                    yr,
                    vy,
                    df.date.iloc[tr[0]],
                    df.date.iloc[tr[-1]],
                    df.exit.iloc[tr].max(),
                    df.date.iloc[va[0]],
                    df.date.iloc[va[-1]],
                    df.exit.iloc[va].max(),
                    len(tr),
                    len(va),
                ]
            )
        assert np.array_equal(train, blocks[-1][0]) and np.array_equal(
            valid, blocks[-1][1]
        )
        assert df.exit.iloc[valid].max() < df.date.iloc[test[0]]
        mean_ic = ic.reindex(df.date.iloc[train].unique()).mean().fillna(0)
        direction = np.sign(mean_ic).to_numpy()
        factor_ic.extend([yr, k, val, int(np.sign(val))] for k, val in mean_ic.items())

        def equal(ix):
            return X[ix, :158] @ direction / max(1, np.count_nonzero(direction))

        pred = df.iloc[test].copy()
        pred["equal"] = equal(test)
        if not args.collect:
            csv(pred[["date", "code", "equal"]], f"equal_{yr}.csv")
        meta_idx = np.concatenate([va for tr, va in blocks])
        oofs = []
        test_out = []
        for b in bases:
            save = CA / f"{yr}_{b}.npz"
            if not args.collect and (args.force or not save.exists()):
                tt = time.time()
                preds = []
                for j, (tr, va) in enumerate(blocks):
                    model = estimator(b)
                    with threadpool_limits(limits=T, user_api="openmp"):
                        model.fit(X[tr], y[tr])

                        def predict(rows):
                            if b == "lightgbm":
                                return model.booster_.predict(X[rows], num_threads=T)
                            return model.predict(X[rows])

                        preds.append(predict(va))
                        if j == 3:
                            score = predict(test)
                            joblib.dump(model, MODELS / f"{yr}_{b}.joblib", compress=1)
                            if b == "lightgbm":
                                imp = model.booster_.feature_importance(
                                    importance_type="gain"
                                )
                            elif b != "histgb":
                                imp = model.feature_importances_
                            else:
                                imp = np.zeros(len(names))
                    log(
                        yr,
                        b,
                        j + 1,
                        "of 4",
                        len(tr),
                        len(va),
                        round(time.time() - tt, 1),
                        "sec",
                    )
                np.savez(save, meta=np.concatenate(preds), pred=score, importance=imp)
            with np.load(save) as z:
                oofs.append(z["meta"])
                test_out.append(z["pred"])
                if b != "histgb":
                    importances.extend(
                        [yr, b, n, float(v)]
                        for n, v in zip(
                            names, z["importance"] / max(z["importance"].sum(), 1e-12)
                        )
                    )
        if args.fit:
            continue
        A = np.column_stack(oofs)
        B = np.column_stack(test_out)
        assert np.isfinite(A).all() and np.isfinite(B).all()
        # Fit nonnegative slopes with an unrestricted intercept. Out-of-fold labels only.
        w = nnls(
            (A - A.mean(axis=0)).astype("float64"),
            (y[meta_idx].astype(float) - y[meta_idx].mean(dtype=float)),
        )[0]
        intercept = y[meta_idx].mean(dtype=float) - A.mean(axis=0) @ w
        assert w.sum() > 0
        log("meta", yr, bases, w, intercept)
        coefs.append([yr, *w, intercept, len(meta_idx)])
        pred["lightgbm"] = B[:, bases.index("lightgbm")]
        pred["stacking"] = B @ w + intercept
        assert pred[["equal", "lightgbm", "stacking"]].notna().all().all()
        scores.append(pred)
        for name, v in [
            ("equal", equal(valid)),
            *[(b, a[-len(valid) :]) for b, a in zip(bases, oofs)],
        ]:
            val = pd.DataFrame(
                {"date": df.date.iloc[valid].to_numpy(), "y": y[valid], "p": v}
            )
            r = val.groupby("date")[["y", "p"]].rank()
            metrics.append(
                [
                    yr,
                    name,
                    len(valid),
                    float(np.abs(y[valid] - v).mean()) if name != "equal" else np.nan,
                    r.y.groupby(val.date).corr(r.p).mean(),
                ]
            )
    if args.fit:
        return
    all_scores = pd.concat(scores, ignore_index=True)
    csv(
        pd.DataFrame(
            audits,
            columns=[
                "year",
                "oof_year",
                "train_start",
                "train_end",
                "train_last_exit",
                "oof_start",
                "oof_end",
                "oof_last_exit",
                "n_train",
                "n_oof",
            ],
        ),
        "splits.csv",
    )
    csv(
        pd.DataFrame(
            metrics, columns=["year", "model", "validation_n", "MAE", "validation_IC"]
        ),
        "validation.csv",
    )
    csv(
        pd.DataFrame(coefs, columns=["year", *bases, "intercept", "oof_n"]),
        "stacking_weights.csv",
    )
    csv(
        pd.DataFrame(
            factor_ic, columns=["year", "factor", "train_rank_ic", "direction"]
        ),
        "factor_directions.csv",
    )
    csv(
        pd.DataFrame(importances, columns=["year", "model", "factor", "importance"]),
        "importance.csv",
    )
    all_scores.to_parquet(OUT / "oos_predictions.parquet", index=False)
    csv(all_scores[["date", "code", "equal", "lightgbm", "stacking"]], "scores.csv")
    (OUT / "backends.json").write_text(json.dumps(bases), encoding="utf8")
    log("done", len(all_scores))


if __name__ == "__main__":
    run()
