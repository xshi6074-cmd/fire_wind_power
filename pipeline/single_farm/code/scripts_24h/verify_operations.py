"""CPU checks of entry paths, dependencies and first-piece release.

Model loading is deliberately intercepted: this checks the real entry up
to that boundary, NOT a forward pass or GPU training. Gate files below
are explicit synthetic fixtures, never experiment results.
"""
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
ROOT = Path(tempfile.mkdtemp(prefix="wind-operations-check-"))
os.environ.update(KP_COLD_RUN_ROOT=str(ROOT), KP_LABEL_REF=str(ROOT / "reference.parquet"),
                  CUDA_VISIBLE_DEVICES="")
(ROOT / "reference_meta.json").write_text(json.dumps({"n_usable_windows": 3}))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts_24h"))
from coldstart import dispatch as D
from build_paired_grid import cells
import release_arm_gate as release


class AtModelBoundary(Exception):
    pass


def stop(*args, **kwargs):
    raise AtModelBoundary()


report = {"gpu_training_checked": False, "gate_evidence": "synthetic fixtures"}
entry_checks = []
for name in ("coldstart.train_lora", "coldstart.eval_short",
             "coldstart.timesfm3_adapter", "coldstart.timesfm3_eval"):
    mod = importlib.import_module(name)
    assert Path(mod.__file__).is_relative_to(CODE), mod.__file__
    for loader in ("load_base_model", "load_tf3"):
        if hasattr(mod, loader):
            setattr(mod, loader, stop)
    for cleaning in ("original", "teammate"):
        for physics in ("", "wake"):
            os.environ["KP_CLEANING"] = cleaning
            if physics:
                os.environ["KP_WIND_ARM"] = physics
            else:
                os.environ.pop("KP_WIND_ARM", None)
            is_tf3 = "timesfm3" in name
            base = "timesfm3" if is_tf3 else "chronos2"
            train = name.endswith("train_lora") or name.endswith("timesfm3_adapter")
            cell = {"kind": "train" if train else "eval", "base": base,
                    "D": "7", "H": 144, "arm": "attn_qkvo",
                    "cleaning": cleaning, "adapter": True}
            if physics:
                cell["wind_arm"] = physics
            try:
                if name.endswith("train_lora"):
                    mod.train_cell(base, "7", 144, smoke=True, device="cpu")
                elif name.endswith("eval_short"):
                    mod.eval_cell(base, "7", 144, adapter=True)
                elif train:
                    mod.train_cell("attn_qkvo", "7", 144, smoke=True, device="cpu")
                else:
                    mod.eval_cell("attn_qkvo", "7", 144, adapter=True, device="cpu")
            except AtModelBoundary:
                pass
            else:
                raise AssertionError(f"{name} did not reach the explicit model boundary")
            expected = D.train_run_dir(cell) if train else D.eval_dir(cell)
            if train:
                expected = expected.with_name(expected.name + "__smoke")
            assert expected.is_dir(), (name, expected)
            entry_checks.append({"entry": name, "cleaning": cleaning,
                                 "physics": physics or "none", "path": str(expected)})

P = importlib.import_module("coldstart.power_route")
P.fit_power_map_seg = stop
for cleaning in ("original", "teammate"):
    os.environ["KP_CLEANING"] = cleaning
    for physics in ("", "wake"):
        if physics:
            os.environ["KP_WIND_ARM"] = physics
        else:
            os.environ.pop("KP_WIND_ARM", None)
        try:
            P.powerB_cell("chronos2_lora", "7", 144, smoke=True, device="cpu")
        except AtModelBoundary:
            pass
        cell = {"kind": "powerB", "base": "chronos2_lora", "D": "7", "H": 144,
                "cleaning": cleaning}
        if physics:
            cell["wind_arm"] = physics
        expected = D.eval_dir_power(cell)
        assert expected.with_name(expected.name + "__smoke").is_dir(), expected
        wind_cell = {**cell, "kind": "eval", "base": "chronos2",
                     "adapter": True, "arm": "attn_qkvo"}
        assert P.wind_points_path("chronos2_lora", "7", 144).parent == D.eval_dir(wind_cell)
report["entries_to_model_boundary"] = entry_checks

queue = cells("teammate")
for name, shard in (("w1", queue[::2]), ("w2", queue[1::2])):
    (ROOT / f"queue_{name}.json").write_text(json.dumps(shard))
# A completed producer in the other worker must satisfy this worker's dependency.
sample = next(c for c in queue if c["kind"] == "train")
cid = D.cell_id(sample)
(ROOT / "state_w2.json").write_text(json.dumps({"cells": {cid: {"status": "done"}}}))
assert D.dep_done({"cells": {}}, cid)
assert release.release()["released_cells"] == 0
first = [c for c in queue if c.get("wind_arm") == "wake"
         and str(c["D"]) in ("7", "14") and c["H"] == 144
         and c["kind"] in ("train", "eval")]
assert len(first) == 8
for c in first:
    if c["kind"] == "train":
        p = D.train_run_dir(c)
        (p / "best_adapter").mkdir(parents=True, exist_ok=True)
        (p / "summary.json").write_text(json.dumps({"budget_id": D.BUDGET_ID,
            "optimizer_steps": 1, "stop_reason": "patience", "best": {"epoch": 1},
            "update_reload_evidence": {"lora_modules_updated": 1, "reload_max_abs_diff": 0.0}}))
    else:
        p = D.eval_dir(c); p.mkdir(parents=True, exist_ok=True)
        (p / "score_val.json").write_text(json.dumps({"n_windows": 3}))
result = release.release()
assert result["released_cells"] == 40, result
assert result["groups"]["wake/teammate"]["ok"]
assert not result["groups"]["none/teammate"]["ok"]
assert release.release()["released_cells"] == 0
report.update(cross_worker_dependency=True, isolated_group_release=40,
              repeated_release=0, report_population=3, passed=True)
out = ROOT / "operations-check.json"
out.write_text(json.dumps(report, indent=2))
print(json.dumps({"passed": True, "report": str(out), "gpu_training_checked": False}))
