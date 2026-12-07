"""Build the rank-blend candidate submissions for S6E12 from the public OOF-bank finals
downloaded into scratch/oof_banks/ and our own model test predictions.

    python stack.py

Writes scratch/kaggle_s6e12/stack_*.csv, each id,attrition, ranked to [0, 1].
Rank blending is scale-invariant, so public files that ship rank-normalized values
(mean 0.5) mix in without re-calibration.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

B = Path("scratch/oof_banks")
OUT = Path("scratch/kaggle_s6e12")
N = 299867

PUBLIC = {  # member -> file (all are finals of public notebooks, one per notebook)
    "kozykappa_v20":      B / "kozykappa_output/submission.csv",              # LB 0.83888
    "areebbb_ranks":      B / "areebbb_output/submission.csv",                # LB 0.83888
    "kalidenaiarys":      B / "kalidenaiarys_output/submission.csv",          # LB 0.83888
    "goodpjw2008":        B / "goodpjw2008_output/submission.csv",            # LB 0.83884
    "jinusun_gentf":      B / "jinusun_output/submission.csv",                # LB 0.83884
    "najiama":            B / "najiama_output/submission.csv",                # OOF 0.83768
    "monya1_fullstack":   B / "monya1_output/submission_full_stack.csv",      # nested 0.83764
    "asteriospanoras":    B / "asteriospanoras_output/submission_own_stack.csv",  # OOF 0.83727
    # the 265-member-bank generation (Dec 6):
    "areeb_fixed":        B / "areebbb_fixed_order/submission.csv",           # LB 0.83897 (row-order fix of areebbb_ranks; ranks identical)
    "jinusun_265":        B / "jinusun_265/submission.csv",                   # LB 0.83891
    "goodpjw_p4":         B / "goodpjw2008_part4/submission.csv",             # 265 OOF + GenTF bag, score pending
}
OURS = {  # member -> (file, column)
    "run1_ens": (Path("scratch/kaggle_s6e12/test.predictions_run1.csv"), "proba_Yes"),  # LB 0.83823
    "run2_ens": (Path("data/s6e12/test.predictions_run2.csv"), "proba_Yes"),            # LB 0.83824
}


def load(path: Path, col: str = "attrition"):
    df = pd.read_csv(path)
    assert col in df.columns and len(df) == N, (path, list(df.columns), len(df))
    return df["id"].values, df[col].values.astype(float)


def ranks(v: np.ndarray) -> np.ndarray:
    r = rankdata(v, method="average")
    return (r - 1) / (len(r) - 1)


def main():
    members, ids = {}, None
    for name, path in PUBLIC.items():
        i, x = load(path)
        assert ids is None or (ids == i).all(), name
        ids, members[name] = i if ids is None else ids, x
    for name, (path, col) in OURS.items():
        i, x = load(path, col)
        assert (ids == i).all(), name
        members[name] = x
    for name, x in members.items():
        assert np.isfinite(x).all(), name

    def blend(weights: dict) -> np.ndarray:
        assert abs(sum(weights.values()) - 1) < 1e-9, weights
        return sum(w * ranks(members[n]) for n, w in weights.items())

    def core(w_total: float, ours: dict) -> dict:
        w = {n: w_total / len(PUBLIC) for n in PUBLIC}
        w.update({n: w for n, w in ours.items()})
        return w

    def trio(w_total: float, ours: dict) -> dict:
        w = {n: w_total / 3 for n in ("kozykappa_v20", "areebbb_ranks", "kalidenaiarys")}
        w.update({n: w for n, w in ours.items()})
        return w

    out = {
        "stack_core8.csv":          core(1.0, {}),                                  # public bank only
        "stack_core8_r1010.csv":    core(0.8, {"run1_ens": 0.1, "run2_ens": 0.1}),
        "stack_core8_r1515.csv":    core(0.7, {"run1_ens": 0.15, "run2_ens": 0.15}),
        "stack_core8_r2_20.csv":    core(0.8, {"run2_ens": 0.2}),
        "stack_4way.csv":           {"kozykappa_v20": 0.25, "areebbb_ranks": 0.25,
                                     "run1_ens": 0.25, "run2_ens": 0.25},
        # squeeze round 2: the three 0.83888 files as core, small doses of our ensembles
        "stack_top3.csv":           trio(1.0, {}),
        "stack_top3_d04.csv":       trio(0.96, {"run1_ens": 0.02, "run2_ens": 0.02}),
        "stack_top3_d10.csv":       trio(0.90, {"run1_ens": 0.05, "run2_ens": 0.05}),
        "stack_v20_r2_05.csv":      {"kozykappa_v20": 0.95, "run2_ens": 0.05},
        "stack_top2_d04.csv":       {"kozykappa_v20": 0.48, "areebbb_ranks": 0.48,
                                     "run1_ens": 0.02, "run2_ens": 0.02},
        # round 3 (Dec 6): the 265-bank frontier - areeb_fixed 0.83897, jinusun_265 0.83891,
        # goodpjw_p4 (265 OOF + GenTF bag), V20 0.83888 (rank-identical to jinusun_265 at 0.99999)
        "stack_frontier4.csv":      {"areeb_fixed": 0.25, "jinusun_265": 0.25,
                                     "goodpjw_p4": 0.25, "kozykappa_v20": 0.25},
        "stack_frontier4_d05.csv":  {"areeb_fixed": 0.2375, "jinusun_265": 0.2375,
                                     "goodpjw_p4": 0.2375, "kozykappa_v20": 0.2375,
                                     "run2_ens": 0.05},
        "stack_areebf_d05.csv":     {"areeb_fixed": 0.95, "run2_ens": 0.05},
        "stack_j265_d05.csv":       {"jinusun_265": 0.95, "run2_ens": 0.05},
        "stack_frontier4_d10.csv":  {"areeb_fixed": 0.225, "jinusun_265": 0.225,
                                     "goodpjw_p4": 0.225, "kozykappa_v20": 0.225,
                                     "run2_ens": 0.10},
        # free dose control for round 4: run1 at the dose where run2 tied 0.83888
        "stack_v20_r1_05.csv":      {"kozykappa_v20": 0.95, "run1_ens": 0.05},
        # round 4 (Dec 7): the areeb files are empirically weak (~0.83827 as blend members,
        # though their titles claim 0.83888/0.83897) - drop them. Clean verified files:
        # jinusun_265 (0.83891, ours at 0.95+0.05 run2: 0.83890), goodpjw_p4 (0.83897 rank 14),
        # V20 (0.83888)
        "stack_j265_pure.csv":      {"jinusun_265": 1.0},
        "stack_frontier3.csv":      {"jinusun_265": 1/3, "goodpjw_p4": 1/3,
                                     "kozykappa_v20": 1/3},
        "stack_frontier3_d05.csv":  {"jinusun_265": 0.95/3, "goodpjw_p4": 0.95/3,
                                     "kozykappa_v20": 0.95/3, "run2_ens": 0.05},
        "stack_g4_d05.csv":         {"goodpjw_p4": 0.95, "run2_ens": 0.05},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, weights in out.items():
        p = OUT / name
        with open(p, "w") as f:
            f.write("id,attrition\n")
            for i, v in zip(ids, blend(weights)):
                f.write(f"{i},{str(float(v))}\n")
        print(f"{p}  ({', '.join(f'{n}:{w:.3f}' for n, w in sorted(weights.items()) if w)})")


if __name__ == "__main__":
    main()
