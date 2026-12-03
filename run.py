"""Playground S6E12 (employee attrition, ROC AUC): fixed 5-fold CV per model.

    python run.py --model lgbm                       # all folds, out-of-fold + test predictions
    python run.py --model tabpfn4 --folds 0 --dry-run  # token estimate for one fold, fits nothing

Writes scratch/oof/<model>.parquet (out-of-fold probabilities), scratch/test/<model>.parquet
(test probabilities, mean over the folds run) and appends one line per fold to results.jsonl.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA = Path("data/s6e12")
ORIGINAL = Path("data/original/employee_attrition_hr_2026.csv")
OUT = Path("scratch")
TARGET = "attrition"
N_FOLDS, SEED = 5, 42
API_MODELS = {"tabpfn4": ("v4_default", "v4")}


def load():
    tr, te = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    # The CC0 dataset the competition data was generated from (5,000 rows, NumPy-simulated):
    # kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026
    orig = pd.read_csv(ORIGINAL).drop(columns="employee_id")
    y = (tr.pop(TARGET) == "Yes").astype(int).to_numpy()
    y_orig = (orig.pop(TARGET) == "Yes").astype(int).to_numpy()
    feats = [c for c in tr.columns if c != "id"]
    orig = orig[feats]
    cats = [c for c in feats if tr[c].dtype == object or tr[c].dtype == bool]
    for c in cats:  # one shared category set so all codes agree
        dtype = pd.CategoricalDtype(sorted(set().union(*(set(d[c].astype(str)) for d in (tr, te, orig)))))
        tr[c], te[c], orig[c] = (d[c].astype(str).astype(dtype) for d in (tr, te, orig))
    return tr, te, y, feats, cats, orig, y_orig


def target_means(X_fit, y_fit, X_apply: list, feats, m: float = 20.0):
    """Per-value target means (every value, numeric or not, as a category), smoothed towards the
    prior with weight m. Fit rows get out-of-fold means from an inner 5-fold split, so a row never
    sees its own label; X_apply frames get the means of the whole fit set."""
    prior, y_s = y_fit.mean(), pd.Series(y_fit, index=X_fit.index)
    out_fit = pd.DataFrame(index=X_fit.index)
    out_apply = [pd.DataFrame(index=x.index) for x in X_apply]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(X_fit, y_fit))
    for c in feats:
        col = X_fit[c].astype(str)
        te = np.empty(len(X_fit))
        for a, b in inner:
            g = y_s.iloc[a].groupby(col.iloc[a].values).agg(["sum", "count"])
            means = (g["sum"] + m * prior) / (g["count"] + m)
            te[b] = col.iloc[b].map(means).fillna(prior).to_numpy()
        out_fit[f"te_{c}"] = te
        g = y_s.groupby(col.values).agg(["sum", "count"])
        means = (g["sum"] + m * prior) / (g["count"] + m)
        for x, o in zip(X_apply, out_apply):
            o[f"te_{c}"] = x[c].astype(str).map(means).fillna(prior).to_numpy()
    return out_fit, out_apply


def make_model(name: str):
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.7, verbose=-1, random_state=SEED)
    from tabpfn_client import TabPFNClassifier
    return TabPFNClassifier(model_path=API_MODELS[name][0], random_state=SEED)


def as_codes(df: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    """TabPFN gets categories as integer codes."""
    df = df.copy()
    for c in cats:
        df[c] = df[c].cat.codes
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lgbm", *API_MODELS])
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(N_FOLDS)))
    ap.add_argument("--te", action="store_true", help="add per-value target means as features")
    ap.add_argument("--original", action="store_true", help="add the original rows to every fit set")
    ap.add_argument("--full", action="store_true", help="fit on all training rows, predict the test set only")
    ap.add_argument("--dry-run", action="store_true", help="API models: token estimate only")
    ap.add_argument("--max-tokens", type=int, default=20_000_000)
    args = ap.parse_args()

    tr, te, y, feats, cats, X_orig, y_orig = load()
    X, X_te = tr[feats], te[feats]
    if args.model in API_MODELS:
        X, X_te, X_orig = as_codes(X, cats), as_codes(X_te, cats), as_codes(X_orig, cats)
    name = args.model + ("+orig" if args.original else "") + ("+te" if args.te else "")
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y))
    if args.full:  # one "fold" with every row in the fit set and no validation rows
        folds, args.folds, name = [(np.arange(len(X)), np.arange(0))], [0], name + "+full"
    print(f"{args.model}: {len(X):,} train rows, {len(X_te):,} test rows, {len(feats)} features, "
          f"{y.mean():.3f} positive", flush=True)

    oof, test_pred, t0 = np.full(len(X), np.nan), np.zeros(len(X_te)), time.time()
    for k, f in enumerate(args.folds, 1):
        fit_idx, val_idx = folds[f]
        X_fit, X_val, y_fit = X.iloc[fit_idx], X.iloc[val_idx], y[fit_idx]
        if args.original:  # only into the fit set, so validation stays competition data
            X_fit, y_fit = pd.concat([X_fit, X_orig]), np.concatenate([y_fit, y_orig])
        if args.te:
            te_fit, (te_val, te_te) = target_means(X_fit, y_fit, [X_val, X_te], feats)
            X_fit, X_val = pd.concat([X_fit, te_fit], axis=1), pd.concat([X_val, te_val], axis=1)
            X_te_k = pd.concat([X_te, te_te], axis=1)
        else:
            X_te_k = X_te
        X_pred = pd.concat([X_val, X_te_k])  # one API call predicts the fold and the test set
        if args.model in API_MODELS:
            from tabpfn_client import estimate_cost
            tokens = estimate_cost(X_fit, X_pred, model_version=API_MODELS[args.model][1]).estimated_cost
            print(f"[{k}/{len(args.folds)}] fold {f}: estimated {tokens:,} tokens", flush=True)
            if args.dry_run:
                continue
            if tokens > args.max_tokens:
                raise RuntimeError(f"fold {f}: {tokens:,} tokens > --max-tokens {args.max_tokens:,}")
        model = make_model(args.model)
        a = time.time()
        if args.model == "lgbm":
            import lightgbm as lgb
            model.fit(X_fit, y_fit, eval_set=[(X_val, y[val_idx])], eval_metric="auc",
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        else:
            model.fit(X_fit, y_fit)
        p = model.predict_proba(X_pred)[:, 1]
        oof[val_idx], test_pred = p[: len(val_idx)], test_pred + p[len(val_idx):] / len(args.folds)
        auc = roc_auc_score(y[val_idx], oof[val_idx]) if len(val_idx) else float("nan")
        row = {"model": name, "fold": "full" if args.full else f, "auc": None if args.full else round(auc, 5), "seconds": round(time.time() - a, 1),
               "best_iter": getattr(model, "best_iteration_", None)}
        with open("results.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        eta = (time.time() - t0) / k * (len(args.folds) - k)
        print(f"[{k}/{len(args.folds)}] fold {f}: AUC {auc:.5f} ({row['seconds']:.0f}s, ETA {eta:.0f}s)", flush=True)

    if args.dry_run:
        return
    for sub, values, ids in (("oof", oof, tr["id"]), ("test", test_pred, te["id"])):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": ids, TARGET: values}).to_parquet(OUT / sub / f"{name}.parquet")
    if args.full:
        print(f"{name}: test predictions written ({time.time() - t0:.0f}s)", flush=True)
        return
    done = ~np.isnan(oof)
    print(f"{name}: out-of-fold AUC {roc_auc_score(y[done], oof[done]):.5f} on {done.sum():,} rows "
          f"({len(args.folds)} folds, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
