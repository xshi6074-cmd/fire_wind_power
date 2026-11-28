"""生成冷启动协议的切分清单（splits_v1.json）。

用法（在本目录，指向含 data/ 的数据根）：
    python splits.py --config coldstart_v1.yaml --root <数据根目录>
    python splits.py --config coldstart_v1.yaml --root <数据根目录> --no-availability

产出：
    <root>/data/coldstart/splits_v1.json   机器可读的切分 + 校验结果 + 哈希
    <root>/data/coldstart/splits_v1.md     人读的窗口表与数据可用性

设计要点（与 ../docs/01_冷启动协议v1.md 一致）：
    1. 可见期 30 天 = 前 25 天适配 + 后 5 天校准，按整天块切，不随机；
    2. 测试期从可见期结束的次日 00:00 开始；起报逐时，标签窗 (origin, origin+24h]
       必须整段落在测试期内，因此最后一个 origin = 测试期末 − 24 h − 10 min；
    3. 任何窗口不得跨入 seal 区间（2023-11→12 的留出测试集）；
    4. 目标场在可见期的有效覆盖率必须检查——2023-01 的 Penmanshiel 就只有 5 台机
       有数据，这种"窗口选错"必须在生成清单时暴露，而不是等训练时才发现。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(".").resolve()  # 由 --root 覆盖


# ---------------------------------------------------------------- 基础工具


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


def iso(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def resolve(pattern: str, **kwargs) -> Path:
    return ROOT / pattern.format(**kwargs)


# ---------------------------------------------------------------- 数据可用性


def cleaned_years(site: str, lo: pd.Timestamp, hi: pd.Timestamp) -> list[Path]:
    directory = resolve("data/cleaned/{site}", site=site)
    files = []
    for year in range(lo.year, hi.year + 1):
        path = directory / f"{site}_10min_{year}.parquet"
        if path.exists():
            files.append(path)
    return files


def availability(
    site: str,
    lo: pd.Timestamp,
    hi: pd.Timestamp,
    excluded: list[str],
    hard_below: float = 0.5,
    warn_below: float = 0.9,
) -> dict:
    """可见期内每台机的有效覆盖率（`valid` 为真的 10 min 槽位占比）。"""
    expected = int((hi - lo) / pd.Timedelta(minutes=10))
    files = cleaned_years(site, lo, hi)
    if not files:
        return {"ok": False, "reason": f"未找到 {site} 在 {lo.date()}–{hi.date()} 的清洗文件",
                "expected_slots": expected, "turbines": {}}

    frames = []
    for path in files:
        frame = pd.read_parquet(path, columns=["timestamp_utc", "turbine_id", "valid"])
        frame = frame[(frame["timestamp_utc"] >= lo) & (frame["timestamp_utc"] < hi)]
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)

    per_turbine = {}
    for turbine, chunk in frame.groupby("turbine_id", observed=True):
        if turbine in excluded:
            continue
        per_turbine[str(turbine)] = {
            "valid_slots": int(chunk["valid"].sum()),
            "rows": int(len(chunk)),
            "coverage": round(float(chunk["valid"].mean()), 4) if len(chunk) else 0.0,
        }

    counts = sorted({len(frame[frame["turbine_id"] == t]) for t in per_turbine})
    coverages = [v["coverage"] for v in per_turbine.values()]
    return {
        "ok": len(per_turbine) > 0,
        "expected_slots_per_turbine": expected,
        "n_turbines": len(per_turbine),
        "rows_per_turbine": counts,
        "farm_coverage": round(float(sum(coverages) / len(coverages)), 4) if coverages else 0.0,
        "min_coverage": min(coverages, default=0.0),
        "hard_missing_turbines": [t for t, v in per_turbine.items() if v["coverage"] < hard_below],
        "low_coverage_turbines": [t for t, v in per_turbine.items() if hard_below <= v["coverage"] < warn_below],
        "turbines": per_turbine,
    }


# ---------------------------------------------------------------- 气候态参考


def climatology(site: str, cfg: dict, window_start: pd.Timestamp, days: int) -> dict | None:
    """窗口在 2016–2022 同日历位置中的风况分位（用于证明窗口是"按规则选的"）。"""
    path = resolve(cfg["climatology"]["source"], site=site)
    if not path.exists():
        return None
    frame = pd.read_parquet(path, columns=[cfg["climatology"]["column"], "timestamp_utc"])
    frame = frame.rename(columns={cfg["climatology"]["column"]: "ws"})
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"])

    lo_year, hi_year = cfg["climatology"]["baseline_years"]
    samples = []
    for year in range(int(lo_year), int(hi_year) + 1):
        lo = window_start.replace(year=year)
        hi = lo + pd.Timedelta(days=days)
        chunk = frame[(frame["timestamp_utc"] >= lo) & (frame["timestamp_utc"] < hi)]
        if len(chunk) > 0.9 * days * 24:
            samples.append(float(chunk["ws"].mean()))

    lo = window_start
    hi = lo + pd.Timedelta(days=days)
    current = frame[(frame["timestamp_utc"] >= lo) & (frame["timestamp_utc"] < hi)]
    if not samples or len(current) == 0:
        return None
    value = float(current["ws"].mean())
    below = sum(1 for s in samples if s < value)
    return {
        "column": cfg["climatology"]["column"],
        "window_mean_ms": round(value, 3),
        "baseline_years": [int(lo_year), int(hi_year)],
        "baseline_means_ms": [round(s, 3) for s in samples],
        "percentile_rank": round(below / len(samples), 3),
    }


# ---------------------------------------------------------------- 切分主体


def build_window(cfg: dict, window: dict) -> dict:
    split = cfg["split"]
    time_cfg = cfg["time"]

    visible_start = ts(window["visible_start"])
    visible_days = int(split["visible_days"])
    visible_end = visible_start + pd.Timedelta(days=visible_days)
    adapt_end = visible_start + pd.Timedelta(days=int(split["adapt_days"]))
    calib_start = adapt_end
    calib_end = visible_end

    test_start = visible_end
    test_end = test_start + pd.Timedelta(days=int(window["test_days"]))

    horizon = pd.Timedelta(hours=int(time_cfg["horizon_hours"]))
    step = pd.Timedelta(minutes=int(time_cfg["step_minutes"]))
    freq = pd.Timedelta(hours=int(time_cfg["origin_freq_hours"]))

    # 标签窗 (origin, origin+horizon] 必须整段落在测试期内
    last_origin = test_end - horizon
    n_origins = int((last_origin - test_start) / freq) + 1 if last_origin >= test_start else 0
    points_per_origin = int(horizon / step)

    flags = []
    if int(window["test_days"]) < int(split["min_test_days"]):
        flags.append(f"test_days<{split['min_test_days']}：按协议降级为附录窗口")

    return {
        "id": window["id"],
        "note": window.get("note", ""),
        "visible": {"start": iso(visible_start), "end": iso(visible_end), "days": visible_days},
        "adapt": {"start": iso(visible_start), "end": iso(adapt_end)},
        "calib": {"start": iso(calib_start), "end": iso(calib_end)},
        "test": {"start": iso(test_start), "end": iso(test_end), "days": int(window["test_days"])},
        "origins": {
            "freq_hours": int(time_cfg["origin_freq_hours"]),
            "first": iso(test_start),
            "last": iso(last_origin),
            "count": n_origins,
            "points_per_origin": points_per_origin,
        },
        "flags": flags,
    }


def check_seal(cfg: dict, window: dict) -> list[dict]:
    checks = []
    visible_lo, visible_hi = ts(window["visible"]["start"]), ts(window["visible"]["end"])
    test_lo, test_hi = ts(window["test"]["start"]), ts(window["test"]["end"])
    for seal in cfg.get("seal", []):
        seal_lo, seal_hi = ts(seal["start"]), ts(seal["end"])
        overlap_test = test_lo < seal_hi and test_hi > seal_lo
        overlap_visible = visible_lo < seal_hi and visible_hi > seal_lo
        checks.append({
            "name": f"{window['id']}:test_outside_seal[{seal['start']}..{seal['end']})",
            "ok": not (overlap_test or overlap_visible),
            "detail": "测试期或可见期与封存区间重叠" if (overlap_test or overlap_visible) else "无重叠",
        })
    return checks


def check_order(window: dict) -> list[dict]:
    visible_lo = ts(window["visible"]["start"])
    visible_hi = ts(window["visible"]["end"])
    adapt_hi = ts(window["adapt"]["end"])
    calib_lo = ts(window["calib"]["start"])
    test_lo = ts(window["test"]["start"])
    test_hi = ts(window["test"]["end"])
    return [
        {"name": f"{window['id']}:adapt_ends_before_calib_starts",
         "ok": adapt_hi == calib_lo, "detail": "25 天适配 + 5 天校准必须首尾相接"},
        {"name": f"{window['id']}:visible_before_test",
         "ok": visible_hi == test_lo, "detail": "测试期必须紧接可见期"},
        {"name": f"{window['id']}:test_positive",
         "ok": test_hi > test_lo, "detail": "测试期长度必须为正"},
        {"name": f"{window['id']}:origins_nonempty",
         "ok": window["origins"]["count"] > 0, "detail": "起报数必须大于 0"},
    ]


# ---------------------------------------------------------------- 输出


def write_markdown(path: Path, payload: dict) -> None:
    lines = [
        f"# 冷启动切分清单 · {payload['protocol']} v{payload['version']}",
        "",
        f"> 生成时间 {payload['generated_at']} · 配置哈希 `{payload['config_sha256'][:12]}…`",
        f"> 目标场 **{payload['target']['site']}**（{payload['target']['n_turbines']} 台） · "
        f"源场 {', '.join(payload['source']['sites'])} · "
        f"起报 {payload['time_contract']['origin_freq_hours']} h / 未来 "
        f"{payload['time_contract']['horizon_hours']} h × {payload['time_contract']['step_minutes']} min",
        "",
        "## 窗口",
        "",
        "| 窗口 | 可见 30 天 | 适配 25 天 | 校准 5 天 | 测试期 | 起报数 | 测试内 10 min 点数 | 标记 |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for w in payload["windows"]:
        lines.append(
            f"| {w['id']} | {w['visible']['start'][:10]} → {w['visible']['end'][:10]} "
            f"| {w['adapt']['start'][:10]} → {w['adapt']['end'][:10]} "
            f"| {w['calib']['start'][:10]} → {w['calib']['end'][:10]} "
            f"| {w['test']['start'][:10]} → {w['test']['end'][:10]} "
            f"| {w['origins']['count']:,} "
            f"| {w['origins']['count'] * w['origins']['points_per_origin']:,} "
            f"| {'; '.join(w['flags']) or '—'} |"
        )

    lines += ["", "## 可见期数据可用性（目标场）", "",
              "| 窗口 | 机组数 | 场均覆盖率 | 最低 | 缺席机组 | 低覆盖机组 | 气候态分位 |",
              "|---|---:|---:|---:|---|---|---:|"]
    for w in payload["windows"]:
        av = w.get("availability") or {}
        cl = w.get("climatology") or {}
        lines.append(
            f"| {w['id']} | {av.get('n_turbines', '—')} | {av.get('farm_coverage', '—')} "
            f"| {av.get('min_coverage', '—')} "
            f"| {', '.join(av.get('hard_missing_turbines', [])) or '—'} "
            f"| {', '.join(av.get('low_coverage_turbines', [])) or '—'} "
            f"| {cl.get('percentile_rank', '—')} |"
        )

    failed = [c for c in payload["checks"] if not c["ok"]]
    warned = [c for c in payload["checks"] if c["ok"] and c.get("severity") == "warn"]
    lines += ["", "## 校验", ""]
    lines.append(f"共 {len(payload['checks'])} 项：失败 {len(failed)} 项，警告 {len(warned)} 项。")
    for c in failed:
        lines.append(f"- ❌ `{c['name']}`：{c['detail']}")
    for c in warned:
        lines.append(f"- ⚠️ `{c['name']}`：{c['detail']}")
    if not failed and not warned:
        lines.append("- ✅ 全部通过：起止顺序、封存隔离、起报非空、可见期覆盖")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    global ROOT
    parser = argparse.ArgumentParser(description="生成冷启动切分清单")
    parser.add_argument("--config", default="coldstart_v1.yaml", help="协议配置（相对本脚本或绝对路径）")
    parser.add_argument("--root", default=".", help="数据根目录（需含 data/cleaned、data/raw/era5）")
    parser.add_argument("--out", default=None, help="输出目录（默认取配置 paths.output，相对 root）")
    parser.add_argument("--no-availability", action="store_true", help="跳过数据可用性检查（快）")
    args = parser.parse_args(argv)

    ROOT = Path(args.root).resolve()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = Path(__file__).resolve().parent / config_path
        config_path = candidate if candidate.exists() else (ROOT / config_path)
    cfg = load_config(config_path)
    out_dir = ROOT / (args.out or cfg["paths"]["output"])
    out_dir.mkdir(parents=True, exist_ok=True)

    site = cfg["target"]["site"]
    excluded = cfg["target"].get("exclude_turbines") or []

    windows, checks = [], []
    for window in cfg["windows"]:
        built = build_window(cfg, window)
        checks += check_order(built)
        checks += check_seal(cfg, built)

        if not args.no_availability:
            cov_cfg = cfg["split"].get("coverage", {})
            hard_below = float(cov_cfg.get("hard", 0.5))
            warn_below = float(cov_cfg.get("warn", 0.9))
            min_turbines = int(cov_cfg.get("min_turbines", 10))
            av = availability(site, ts(built["visible"]["start"]), ts(built["visible"]["end"]),
                              excluded, hard_below=hard_below, warn_below=warn_below)
            built["availability"] = av
            missing = av.get("hard_missing_turbines") or []
            soft = av.get("low_coverage_turbines") or []
            ok = bool(av.get("ok")) and not missing and av.get("n_turbines", 0) >= min_turbines
            checks.append({
                "name": f"{built['id']}:visible_coverage",
                "ok": ok,
                "severity": "fail" if not ok else ("warn" if soft else "ok"),
                "detail": (f"{av.get('n_turbines', 0)} 台，场均覆盖率 {av.get('farm_coverage', 0)}，"
                           f"最低 {av.get('min_coverage', 0)}；"
                           f"缺席 {missing or '无'}；低覆盖(<{warn_below}) {soft or '无'}"),
            })
            built["climatology"] = climatology(site, cfg, ts(built["visible"]["start"]), int(cfg["split"]["visible_days"]))
        windows.append(built)

    n_turbines = 0
    for w in windows:
        av = w.get("availability") or {}
        n_turbines = max(n_turbines, av.get("n_turbines", 0))

    payload = {
        "protocol": cfg["protocol"],
        "version": cfg["version"],
        "generated_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "target": {
            "site": site,
            "rated_kw": cfg["target"]["rated_kw"],
            "exclude_turbines": excluded,
            "n_turbines": n_turbines,
        },
        "source": cfg["source"],
        "time_contract": cfg["time"],
        "split": cfg["split"],
        "seal": cfg.get("seal", []),
        "windows": windows,
        "checks": checks,
    }

    json_path = out_dir / "splits_v1.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_dir / "splits_v1.md"
    write_markdown(md_path, payload)

    failed = [c for c in checks if not c["ok"]]
    warned = [c for c in checks if c["ok"] and c.get("severity") == "warn"]
    print(f"写出 {json_path.relative_to(ROOT)} / {md_path.relative_to(ROOT)}")
    print(f"窗口 {len(windows)} 个，校验 {len(checks)} 项，失败 {len(failed)} 项，警告 {len(warned)} 项")
    for c in failed:
        print(f"  [FAIL] {c['name']}: {c['detail']}")
    for c in warned:
        print(f"  [WARN] {c['name']}: {c['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
