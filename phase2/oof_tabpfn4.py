"""Phase 2: TabPFN-4 out-of-fold and test predictions for S6E12 on the shared SKF5 seed-42 folds.

Features: the 27 raw columns, the seven categorical columns as codes, and the integer part and
fractional part of the six one-decimal score columns (the "staircase" lead from the forum).
Each fold model is trained on four folds and predicts the held-out fold and the test set; the
test prediction is the mean over the five fold models.

Each fold is saved as soon as it finishes, and a rerun skips the folds already on disk, so an
interrupted run does not pay the API tokens twice.

Usage:
    python phase2/oof_tabpfn4.py              # full run, 5 folds
    python phase2/oof_tabpfn4.py --limit 3000  # smoke test on the first 3000 rows
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tabpfn_client import TabPFNClassifier

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "s6e12" / "train.csv"
TEST = ROOT / "data" / "s6e12" / "test.csv"
FOLDS = ROOT / "scratch" / "oof_banks" / "starter_assets" / "folds_skf5_seed42.npy"
MODEL_PATH = "v4_default"
N_FOLDS = 5

STAIRCASE_COLS = [
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "manager_support_score",
    "last_review_score",
    "perceived_ai_job_risk",
]
CATEGORICAL_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]


def build_features(train: pd.DataFrame, test: pd.DataFrame):
    """Return feature frames for train and test with categorical codes shared across both."""
    feats = []
    for df in (train, test):
        X = df.drop(columns=["id", "attrition"], errors="ignore").copy()
        for col in STAIRCASE_COLS:
            X[f"{col}_int"] = np.floor(X[col])
            X[f"{col}_frac"] = X[col] - np.floor(X[col])
        feats.append(X)
    X_train, X_test = feats
    for col in CATEGORICAL_COLS:
        categories = pd.Categorical(pd.concat([X_train[col], X_test[col]])).categories
        X_train[col] = pd.Categorical(X_train[col], categories=categories).codes
        X_test[col] = pd.Categorical(X_test[col], categories=categories).codes
    cat_idx = [X_train.columns.get_loc(c) for c in CATEGORICAL_COLS]
    return X_train, X_test, cat_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="use the first N rows (smoke test)")
    args = parser.parse_args()

    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)
    folds = np.load(FOLDS, allow_pickle=False)
    assert folds.shape == (len(train),), f"fold file has {folds.shape}, train has {len(train)} rows"
    if args.limit is not None:
        train = train.iloc[: args.limit].reset_index(drop=True)
        test = test.iloc[: args.limit].reset_index(drop=True)
        folds = folds[: args.limit]

    out_dir = ROOT / "scratch" / ("phase2_smoke" if args.limit else "oof") / "phase2_parts"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, cat_idx = build_features(train, test)
    y = (train["attrition"] == "Yes").to_numpy()  # 1 = Yes; predict_proba[:, 1] is then P(Yes)

    oof = np.full(len(train), np.nan)
    test_sum = np.zeros(len(test))
    done = []
    for k in range(N_FOLDS):
        part = out_dir / f"fold{k}.npz"
        va = folds == k
        if part.exists():
            saved = np.load(part)
            oof[va] = saved["oof"]
            test_sum += saved["test"]
            done.append(k)
            print(f"fold {k + 1}/{N_FOLDS}: loaded from {part.name}", flush=True)
            continue

        t0 = time.time()
        clf = TabPFNClassifier(model_path=MODEL_PATH, categorical_features_indices=cat_idx)
        clf.fit(X_train[~va], y[~va])
        p_va = clf.predict_proba(X_train[va])[:, 1]
        p_te = clf.predict_proba(X_test)[:, 1]
        np.savez(part, oof=p_va, test=p_te, rows=np.flatnonzero(va))
        oof[va] = p_va
        test_sum += p_te
        done.append(k)
        auc = roc_auc_score(y[va], p_va)
        print(
            f"fold {k + 1}/{N_FOLDS}: AUC {auc:.6f}, {time.time() - t0:.0f}s, saved {part.name}",
            flush=True,
        )

    if len(done) < N_FOLDS:
        print(f"stopped with {len(done)}/{N_FOLDS} folds done; rerun to finish", flush=True)
        return

    test_pred = test_sum / N_FOLDS
    oof_auc = roc_auc_score(y, oof)
    out = ROOT / "scratch" / ("phase2_smoke" if args.limit else "oof") / "phase2_tabpfn4.parquet"
    pd.DataFrame({"id": train["id"], "attrition": oof}).to_parquet(out.with_suffix(".oof.parquet"))
    pd.DataFrame({"id": test["id"], "attrition": test_pred}).to_parquet(out)
    print(
        f"DONE: OOF ROC AUC {oof_auc:.6f} over {len(train)} rows; test predictions: {len(test)} rows; "
        f"wrote {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
