"""Controlled ERA5-based transfer matrix across Kelmarsh / Penmanshiel / La Haute Borne.

Step 1 (prep): build 10-min (obs, nwp) series per farm, common task:
  hist = obs - nwp over 432 points, label = future obs - nwp, restore = nwp.
Step 2 (run): source LoRA pretrain -> target 30d fine-tune -> Sep-Oct eval.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("KP_TRANSFER_DIR", ROOT / "data" / "transfer_era5"))
OUT.mkdir(parents=True, exist_ok=True)
H, CTX = 144, 432


def _scada(path: Path) -> pd.Series:
    d = pd.read_parquet(path)
    d["timestamp_utc"] = pd.to_datetime(d.timestamp_utc, utc=True)
    return d.groupby("timestamp_utc").wind_speed_ms.mean().dropna()


def _era5_hourly(farm: str) -> pd.Series:
    if farm == "lahauteborne":
        d = pd.read_csv(ROOT / "data" / "external" / "lahauteborne" / "era5_wind_la_haute_borne.csv")
        d["timestamp_utc"] = pd.to_datetime(d["datetime"], utc=True)
        return d.set_index("timestamp_utc").ws_100m
    d = pd.read_parquet(ROOT / "data" / "raw" / "era5" / f"openmeteo_{farm}_2016_2024.parquet")
    d["timestamp_utc"] = pd.to_datetime(d.timestamp_utc).dt.tz_localize("UTC")
    return d.set_index("timestamp_utc").ws100_ms


def build_farm(farm: str, scada_path: Path, cutoff: pd.Timestamp) -> None:
    obs = _scada(scada_path)
    nwp = _era5_hourly(farm)
    idx = pd.date_range(max(obs.index.min(), nwp.index.min()),
                        min(obs.index.max(), nwp.index.max()), freq="10min", tz="UTC")
    obs = obs.reindex(idx).interpolate("time", limit=3)
    nwp = nwp.reindex(idx).interpolate("time")
    d = pd.DataFrame({"obs": obs, "nwp": nwp}).dropna()
    train = d[d.index < cutoff]
    # calibrate ERA5 to hub using only the pre-eval period
    a, b = np.polyfit(train.nwp, train.obs, 1)
    d["nwp"] = a * d.nwp + b
    d.to_parquet(OUT / f"{farm}.parquet")
    print(farm, len(d), d.index.min(), d.index.max(), "cal", round(a, 3), round(b, 3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--source_steps", type=int, default=1500)
    ap.add_argument("--target_steps", type=int, default=1000)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--pairs", default="")
    args = ap.parse_args()
    if args.prep:
        build_farm("kelmarsh", ROOT / "data" / "cleaned" / "kelmarsh" / "kelmarsh_10min_2023.parquet",
                   pd.Timestamp("2023-09-01", tz="UTC"))
        build_farm("penmanshiel", ROOT / "data" / "cleaned" / "penmanshiel" / "penmanshiel_10min_2023.parquet",
                   pd.Timestamp("2023-09-01", tz="UTC"))
        build_farm("lahauteborne", ROOT / "data" / "cleaned" / "lahauteborne" / "lahauteborne_10min.parquet",
                   pd.Timestamp("2015-09-01", tz="UTC"))
    if args.run:
        run_matrix(args)


def windows(d: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, stride: int = 6):
    idx = d.index
    out = []
    for origin in pd.date_range(start, end, freq="1h"):
        if origin < idx.min() + pd.Timedelta(minutes=10 * CTX):
            continue
        origin = origin.tz_convert("UTC") if origin.tz is not None else origin.tz_localize("UTC")
        hist_slice = d.loc[origin - pd.Timedelta(minutes=10 * (CTX - 1)):origin]
        fut_slice = d.loc[origin + pd.Timedelta(minutes=10):origin + pd.Timedelta(minutes=10 * H)]
        if len(hist_slice) != CTX or len(fut_slice) != H:
            continue
        h = hist_slice.obs.to_numpy() - hist_slice.nwp.to_numpy()
        y = fut_slice.obs.to_numpy() - fut_slice.nwp.to_numpy()
        if np.isfinite(h).all() and np.isfinite(y).all():
            out.append((h.astype(np.float32), y.astype(np.float32), fut_slice.nwp.to_numpy(np.float32)))
    return out


def run_matrix(args) -> None:
    import sys, torch
    sys.path.insert(0, os.environ.get("KP_CODE", str(ROOT / "pipeline" / "single_farm" / "code")))
    from fm_finetune import configs as C
    from fm_finetune.models import attach_lora, batch_loss, load_base_model, predict_windows

    farms = ["kelmarsh", "penmanshiel", "lahauteborne"]
    data = {f: pd.read_parquet(OUT / f"{f}.parquet") for f in farms}
    eval_start = {"kelmarsh": "2023-09-01", "penmanshiel": "2023-09-01", "lahauteborne": "2015-09-01"}
    eval_end = {"kelmarsh": "2023-11-01", "penmanshiel": "2023-11-01", "lahauteborne": "2015-11-01"}

    def ds(f):
        d = data[f]
        ev0 = pd.Timestamp(eval_start[f], tz="UTC")
        tr = windows(d, d.index.min() + pd.Timedelta(days=1), ev0 - pd.Timedelta(days=31))
        ft = windows(d, ev0 - pd.Timedelta(days=30), ev0)
        ev = windows(d, ev0, pd.Timestamp(eval_end[f], tz="UTC"))
        return tr, ft, ev

    sets = {f: ds(f) for f in farms}
    print({f: (len(sets[f][0]), len(sets[f][1]), len(sets[f][2])) for f in farms}, flush=True)

    device = f"cuda:{args.gpu}"
    model = load_base_model("chronos2", C.MODELS["chronos2"]["snapshot"], device=device)

    def train(adapter_init, wins, steps):
        import copy
        m = load_base_model("chronos2", C.MODELS["chronos2"]["snapshot"], device=device)
        if adapter_init:
            from peft import PeftModel
            peft = PeftModel.from_pretrained(m, adapter_init, is_trainable=True)
        else:
            peft, _ = attach_lora(m, "chronos2", "attn_qkvo", C.SHARED["lora"])
        opt = torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=1e-4)
        rng = np.random.default_rng(0)
        for step in range(steps):
            idx = rng.integers(0, len(wins), 8)
            b = {"hist": np.stack([wins[i][0] for i in idx]),
                 "label": np.stack([wins[i][1] for i in idx]),
                 "label_mask": np.ones((8, H), np.float32)}
            opt.zero_grad(set_to_none=True)
            loss = batch_loss(peft, "chronos2", b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in peft.parameters() if p.requires_grad], 1.0)
            opt.step()
        return peft

    def evaluate(peft, ev):
        errs = []
        with torch.no_grad():
            for i in range(0, len(ev), 16):
                batch = ev[i:i + 16]
                pred = predict_windows(peft, "chronos2",
                                       [{"hist": np.stack([b[0] for b in batch])}], device)
                pred = pred.numpy()
                for j, b in enumerate(batch):
                    errs.append(pred[j] + b[2] - (b[1] + b[2]))
        errs = np.concatenate(errs)
        return float(np.sqrt(np.mean(errs ** 2)))

    pairs = [p.split(">") for p in args.pairs.split(",") if p] or [
        ["kelmarsh", "penmanshiel"], ["penmanshiel", "kelmarsh"],
        ["kelmarsh", "lahauteborne"], ["lahauteborne", "kelmarsh"],
        ["penmanshiel", "lahauteborne"], ["lahauteborne", "penmanshiel"],
    ]
    res = {}
    adapters = {}
    for src in farms:
        peft = train(None, sets[src][0], args.source_steps)
        p = OUT / f"adapter_{src}"
        peft.save_pretrained(p)
        adapters[src] = str(p)
        print("source", src, "saved", flush=True)

    for src, tgt in pairs:
        peft = train(adapters[src], sets[tgt][1], args.target_steps)
        rmse = evaluate(peft, sets[tgt][2])
        base = train(None, sets[tgt][1], args.target_steps)
        rmse0 = evaluate(base, sets[tgt][2])
        res[f"{src}->{tgt}"] = {"source_init": rmse, "target_only": rmse0,
                                 "delta_pct": 100 * (rmse / rmse0 - 1)}
        print(src, "->", tgt, res[f"{src}->{tgt}"], flush=True)
    (OUT / "matrix.json").write_text(json.dumps(res, indent=1))
    print("done")


if __name__ == "__main__":
    main()
