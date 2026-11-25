# kp_basefit — CPU power base + wind contract (stage 2026-11-26)

Task sheet: `kimi-task-base-fit.md`. CPU only. Data and full predictions live
outside the repo (default `/data2/zian/kp_runs/KP-2026-11-26-basefit-01`);
this directory holds code and the light `config.json`.

## Pipeline

Run from the repo root with the kp env:

```bash
PY=/data2/zian/miniconda3/envs/kp/bin/python
cd /data2/zian/workspaces/fire_wind_power/parts/wind_prediction/code
$PY -m kp_basefit.run_all                          # full run, all stages
$PY -m kp_basefit.run_all kp_basefit/config.pilot.json   # small pilot
$PY -m kp_basefit.run_all --stages=features,train_base   # subset
```

Stages: `nwp_stats` (per-member 10-min interpolation of the origin-visible
GEFS init, ensemble mean/std), `features` (per-origin 144-step feature table,
full-window partition attribution, cross-boundary origins dropped),
`train_base` (pooled CatBoost on P/rated_power; OOF blocks fit Jan–Feb →
Mar–Apr, Jan–Apr → May–Jun, Jan–Jun → Jul–Aug; frozen Jan–Aug model predicts
the Sep–Oct validation), `baselines` (validation predictions: power
base/persistence/previous-day, wind NWP-mean/persistence/previous-day),
`contracts` (wind direct/error targets, historical residual series with the
lead actually used, power OOF manifest), `checks` (evidence_checks.json),
`score` (authoritative xlsx-protocol metrics).

Authoritative scoring entry for arbitrary prediction parquets (long format,
see `predict_baselines.BASE_COLS`):

```bash
$PY -m kp_basefit.score <predictions.parquet> <out_dir> [config.json]
```

## Fixed scientific choices

- Splits (this stage, new): label windows fully inside 2023 Jan–Aug = train,
  Sep–Oct = validation, Nov–Dec = held-out test (not opened here).
- GEFS availability: init + 7h (user-confirmed), via the frozen issue_runs.
- SCADA timestamp label "start" is an assumption from the frozen prep script,
  not independently verified against publisher field docs.
- Power base inputs: NWP ensemble mean/spread, u/v, wind speed, temperature,
  pressure, lead time, rated_power, hub_height, rotor_diameter, model type,
  coordinates. No turbine ID. Predictions are not clipped to [0, rated].
