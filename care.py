"""B1: wind-turbine fault alerts on CARE to Compare (Gück et al. 2024, CC BY-SA 4.0,
zenodo.org/records/15846963), wind farms A and B.

Per dataset (one turbine: a training year, then a prediction period with one event) and per
component temperature, a normal-behaviour model predicts the temperature from operating conditions.
An alert fires when the 6-hour mean residual (measured minus predicted) exceeds a threshold that is
fixed on the last 10% of the training year, before the prediction period is seen.

    python care.py --farm B --model lgbm
    python care.py --farm B --model tabpfn4 --dry-run   # token estimate, fits nothing

Farm A does not suit this: in 11 of its 12 anomaly events the turbine is down (status 4) for the
whole event window, so there is no operation left to watch. Farm B's windows are 91-99% normal
operation.
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ZIP = Path("data/CARE_To_Compare.zip")
OUT = Path("scratch/care")
SEED = 42
# Per farm: component temperatures to watch (one per fault type in the farm's log) and operating
# conditions as inputs (no component temperatures). Sensor names from feature_description.csv.
FARMS = {
    "A": {
        "targets": {
            "gearbox_bearing": "sensor_11_avg",    # gearbox bearing on the high-speed shaft
            "generator_bearing": "sensor_13_avg",  # generator bearing 2, drive end
            "hydraulic_oil": "sensor_41_avg",      # oil in the hydraulic group
            "transformer": "sensor_38_avg",        # HV transformer phase L1
        },
        # ambient temperature, wind speed and spread, pitch angle, generator rpm, grid power
        "inputs": ["sensor_0_avg", "wind_speed_3_avg", "wind_speed_3_std", "sensor_5_avg", "sensor_18_avg",
                   "power_30_avg"],
        "power": "power_30_avg", "ambient": "sensor_0_avg", "zero_is_missing": False,
    },
    "B": {
        "targets": {
            "transformer_cell": "sensor_47_avg",  # transformer cell temperature
            "rotor_bearing_1": "sensor_51_avg",
            "rotor_bearing_2": "sensor_52_avg",
            "generator_bearing": "sensor_32_avg",
            "gearbox_bearing": "sensor_34_avg",
        },
        # outside temperature, wind speed and spread, pitch angle, rotor speed, active and
        # apparent power (transformer losses grow with apparent power)
        "inputs": ["sensor_8_avg", "wind_speed_61_avg", "wind_speed_61_std", "sensor_10_avg", "sensor_25_avg",
                   "power_62_avg", "sensor_26_avg"],
        "power": "power_62_avg", "ambient": "sensor_8_avg", "zero_is_missing": True,  # farm B writes NaN as 0
    },
}
NORMAL_STATUS = (0, 2)  # normal operation and idling, per the CARE README
SMOOTH = 36             # rows = 6 hours
K_SIGMA = 5.0           # threshold = calibration mean + K_SIGMA * calibration std of the smoothed residual
MAX_FIT = 20_000        # ten-minute rows are strongly autocorrelated; a random 20k subset is enough
API_MODELS = {"tabpfn4": ("v4_default", "v4")}


def folder(farm: str) -> str:
    return f"CARE_To_Compare/Wind Farm {farm}"


def load(farm: str, event_id: int) -> pd.DataFrame:
    cfg = FARMS[farm]
    with zipfile.ZipFile(ZIP) as z, z.open(f"{folder(farm)}/datasets/{event_id}.csv") as f:
        d = pd.read_csv(f, sep=";", parse_dates=["time_stamp"])
    d = d.sort_values("time_stamp").reset_index(drop=True)
    if cfg["zero_is_missing"]:
        temps = list(cfg["targets"].values()) + [cfg["ambient"]]
        d[temps] = d[temps].replace(0.0, np.nan)
    # Thermal inertia: components heat up with the power of the last hours, not only of this row.
    for w in (6, 36):
        for c in (cfg["power"], cfg["ambient"]):
            d[f"{c}_mean{w}"] = d[c].rolling(w, min_periods=1).mean()
    return d


def make_model(name: str):
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1,
                                 random_state=SEED)
    from tabpfn_client import TabPFNRegressor
    return TabPFNRegressor(model_path=API_MODELS[name][0], random_state=SEED)


def run_event(farm: str, ev: pd.Series, model_name: str, dry_run: bool) -> tuple[list[dict], int]:
    d = load(farm, int(ev.event_id))
    feats = FARMS[farm]["inputs"] + [c for c in d.columns if "_mean" in c]
    normal = d["status_type_id"].isin(NORMAL_STATUS)
    train = d[(d["train_test"] == "train") & normal]
    cut = int(len(train) * 0.9)
    fit, calib = train.iloc[:cut], train.iloc[cut:]
    pred = d[(d["train_test"] == "prediction") & normal]
    tokens = 0
    rows = []
    for comp, target in FARMS[farm]["targets"].items():
        fit_c = fit.dropna(subset=[target])
        fit_c = fit_c.sample(min(MAX_FIT, len(fit_c)), random_state=SEED)
        X_apply = pd.concat([calib[feats], pred[feats]])
        if model_name in API_MODELS:
            from tabpfn_client import estimate_cost
            tokens += estimate_cost(fit_c[feats], X_apply, model_version=API_MODELS[model_name][1]).estimated_cost
            if dry_run:
                continue
        m = make_model(model_name)
        m.fit(fit_c[feats], fit_c[target])
        p = m.predict(X_apply)
        r_cal = pd.Series(calib[target].to_numpy() - p[: len(calib)], index=calib.index)
        r_pred = pd.Series(pred[target].to_numpy() - p[len(calib):], index=pred.index)
        s_cal = r_cal.rolling(SMOOTH, min_periods=SMOOTH // 2).mean()  # NaN residuals (missing) are skipped
        s_pred = r_pred.rolling(SMOOTH, min_periods=SMOOTH // 2).mean()
        thr = s_cal.mean() + K_SIGMA * s_cal.std()
        alarm = s_pred > thr
        t = d.loc[pred.index, "time_stamp"]
        in_window = (t >= ev.event_start) & (t <= ev.event_end)
        first_in = t[alarm & in_window].min()
        z = (s_pred - s_cal.mean()) / s_cal.std()  # smoothed residual in calibration standard deviations
        rows.append({
            "farm": farm, "event_id": int(ev.event_id), "asset": int(ev.asset_id if "asset_id" in ev else ev.asset), "label": ev.event_label,
            "description": ev.event_description if isinstance(ev.event_description, str) else "",
            "component": comp, "model": model_name,
            "rmse_calib": round(float(np.sqrt(np.nanmean(r_cal ** 2))), 3), "threshold": round(float(thr), 3),
            "alarm_rows_in_window": int((alarm & in_window).sum()),
            "alarm_rows_outside_window": int((alarm & ~in_window).sum()),
            "first_alarm_in_window": None if pd.isna(first_in) else str(first_in),
            "lead_hours": None if pd.isna(first_in) else round((ev.event_end - first_in).total_seconds() / 3600, 1),
            "max_z_in_window": round(float(z[in_window].max()), 2) if in_window.any() else None,
            "max_z_outside_window": round(float(z[~in_window].max()), 2) if (~in_window).any() else None,
            "n_window": int(in_window.sum()),
            "n_fit": len(fit_c), "n_calib": len(calib), "n_pred": len(pred),
        })
    return rows, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", required=True, choices=list(FARMS))
    ap.add_argument("--model", required=True, choices=["lgbm", *API_MODELS])
    ap.add_argument("--events", type=int, nargs="*", help="event ids (default: all of farm A)")
    ap.add_argument("--dry-run", action="store_true", help="API models: token estimate only")
    args = ap.parse_args()

    with zipfile.ZipFile(ZIP) as z, z.open(f"{folder(args.farm)}/event_info.csv") as f:
        events = pd.read_csv(f, sep=";", parse_dates=["event_start", "event_end"])
    if args.events:
        events = events[events.event_id.isin(args.events)]
    OUT.mkdir(parents=True, exist_ok=True)
    res_file = Path(f"care_{args.farm}_{args.model}.jsonl")
    total_tokens, t0 = 0, time.time()
    for i, (_, ev) in enumerate(events.iterrows(), 1):
        rows, tokens = run_event(args.farm, ev, args.model, args.dry_run)
        total_tokens += tokens
        if not args.dry_run:
            with open(res_file, "a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        hits = [r["component"] for r in rows if r["alarm_rows_in_window"]]
        eta = (time.time() - t0) / i * (len(events) - i)
        print(f"[{i}/{len(events)}] event {ev.event_id} ({ev.event_label}): "
              f"{'tokens ' + format(tokens, ',') if args.dry_run else 'alarms in window: ' + (', '.join(hits) or 'none')}"
              f" (ETA {eta:.0f}s)", flush=True)
    if args.dry_run:
        print(f"estimated {total_tokens:,} tokens for {len(events)} events", flush=True)
        return
    summarise(res_file)


def summarise(res_file: Path):
    r = pd.DataFrame([json.loads(l) for l in open(res_file)])
    ev = r.groupby(["event_id", "label", "description"]).agg(
        in_window=("alarm_rows_in_window", "sum"), outside=("alarm_rows_outside_window", "sum"),
        lead=("lead_hours", "max")).reset_index()
    an, no = ev[ev.label == "anomaly"], ev[ev.label == "normal"]
    print(ev.sort_values(["label", "event_id"]).to_string(index=False), flush=True)
    print(f"anomaly events with an alarm in the event window: {(an.in_window > 0).sum()}/{len(an)}; "
          f"normal events with any alarm: {((no.in_window + no.outside) > 0).sum()}/{len(no)}; "
          f"anomaly events with alarms outside the window: {(an.outside > 0).sum()}/{len(an)}", flush=True)


if __name__ == "__main__":
    main()
