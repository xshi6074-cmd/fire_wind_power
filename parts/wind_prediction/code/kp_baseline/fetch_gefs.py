"""Cache GEFS runs at both wind farms and report availability for each issue time."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = "noaa-gefs-forecast-35-day"
FIELDS = ["wind_u_80m", "wind_v_80m", "temperature_80m", "pressure_80m"]
MEMBERS = np.arange(31)
LEADS = pd.to_timedelta(np.arange(0, 73, 3), unit="h")
AVAILABILITY_LAG = pd.Timedelta(hours=7)
MAX_RUN_AGE = pd.Timedelta(hours=48)


def choose_run(runs, issue):
    """Use the newest already available complete run with a bracket for the full horizon."""
    end = issue + pd.Timedelta(days=1)
    start = issue + pd.Timedelta(minutes=10)
    for init, good in reversed(runs):
        age = issue - init
        if age < AVAILABILITY_LAG or age > MAX_RUN_AGE:
            continue
        left = (start - init).floor("3h")
        right = (end - init).ceil("3h")
        hours = pd.timedelta_range(left, right, freq="3h")
        if good.reindex(hours, fill_value=False).all():
            return init
    return pd.NaT


def fetch(root, start, stop, locations):
    import dynamical_catalog

    ds = dynamical_catalog.open(DATASET, chunks={})
    output = root / "gefs"
    output.mkdir(parents=True, exist_ok=True)
    runs = pd.date_range(start - MAX_RUN_AGE, stop, freq="D", inclusive="left")
    issues = pd.date_range(start, stop, freq="h", inclusive="left")
    inventory = []
    for farm, coords in locations.items():
        lat, lon = coords
        subset = ds[FIELDS].sel(latitude=lat, longitude=lon, method="nearest")
        subset = subset.sel(lead_time=LEADS, ensemble_member=MEMBERS)
        cached = []
        folder = output / farm
        folder.mkdir(exist_ok=True)
        for init in runs:
            file = folder / f"{init:%Y%m%d}.parquet"
            if file.exists():
                raw = pd.read_parquet(file)
                if (raw.empty or not raw["latitude"].eq(float(subset.latitude)).all()
                        or not raw["longitude"].eq(float(subset.longitude)).all()
                        or not raw["init_time"].eq(init).all()
                        or raw.duplicated(["lead_time", "ensemble_member"]).any()):
                    raise ValueError(f"GEFS cache does not match the requested run and grid point: {file}")
            else:
                current = subset.reindex(init_time=[init.tz_localize(None)]).load()
                raw = current.to_dataframe().reset_index()[["lead_time", "ensemble_member", *FIELDS]]
                raw["init_time"] = init
                raw["valid_time"] = init + raw["lead_time"]
                raw["available_time_assumed"] = init + AVAILABILITY_LAG
                raw["latitude"] = float(subset.latitude)
                raw["longitude"] = float(subset.longitude)
                pending = file.with_suffix(".partial")
                raw.to_parquet(pending, index=False)
                pending.replace(file)
            complete = np.isfinite(raw[FIELDS]).all(axis=1)
            member_counts = raw.assign(complete=complete).groupby("lead_time")["complete"].sum()
            cached.append((init, member_counts.eq(len(MEMBERS))))
            inventory.append({"farm": farm, "init_time": init, "available_time_assumed": init + AVAILABILITY_LAG,
                              "latitude": float(subset.latitude), "longitude": float(subset.longitude),
                              "complete_leads": int(member_counts.eq(len(MEMBERS)).sum())})
        # Only two preceding days can participate for a given issue.
        by_date = dict(cached)
        rows = []
        for issue in issues:
            day = issue.floor("D")
            candidates = [(day + delta, by_date[day + delta])
                          for delta in pd.to_timedelta([-2, -1, 0], unit="D") if day + delta in by_date]
            init = choose_run(candidates, issue)
            rows.append({"farm": farm, "issue_time": issue, "init_time": init,
                         "available_time_assumed": init + AVAILABILITY_LAG, "forecast_age": issue - init})
        pd.DataFrame(rows).to_parquet(output / f"{farm}_issue_runs.parquet", index=False)
    pd.DataFrame(inventory).to_csv(output / "run_coverage.csv", index=False)
    (output / "source.json").write_text(json.dumps({
        "dataset": DATASET, "fields": FIELDS, "release_lag_hours_assumed": 7,
        "max_run_age_hours": 48, "dataset_attrs": dict(ds.attrs), "farm_coordinates": locations,
    }, default=str, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kelmarsh", type=float, nargs=2, required=True, metavar=("LAT", "LON"))
    parser.add_argument("--penmanshiel", type=float, nargs=2, required=True, metavar=("LAT", "LON"))
    parser.add_argument("--start", default="2023-01-01", help="First issue day, inclusive.")
    parser.add_argument("--stop", default="2024-01-01", help="Last issue day, exclusive.")
    args = parser.parse_args()
    start, stop = [pd.to_datetime(value, utc=True) for value in (args.start, args.stop)]
    if start >= stop or start.floor("D") != start or stop.floor("D") != stop:
        parser.error("Expected two UTC dates, with start earlier than stop.")
    fetch(args.root, start, stop, {"Kelmarsh": args.kelmarsh, "Penmanshiel": args.penmanshiel})


if __name__ == "__main__":
    main()
