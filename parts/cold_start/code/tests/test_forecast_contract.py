"""Synthetic regression tests. No original data, network or model training.

Run from repository root:
    python -m unittest discover -s parts/cold_start/code/tests -v
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import forecast_contract as fc


def load_version(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VERSIONS = [load_version(n) for n in
            ("gefs_model_144", "gefs_model_144_v2", "gefs_model_144_v3")]


def prediction_frame(method="a", origin="2023-09-01"):
    start = pd.Timestamp(origin)
    leads = np.arange(1, 145)
    return pd.DataFrame({
        "target": "power", "method": method, "farm": "Kelmarsh", "turbine": "K01",
        "origin": start, "valid_time": start + pd.to_timedelta(leads * 10, unit="min"),
        "lead_hours": leads / 6., "pred": leads.astype(float), "obs": leads.astype(float),
        "label_valid": True, "rated_power_kw": 2050.,
    })


class TimeContractTests(unittest.TestCase):
    def test_all_four_partitions_purge_full_horizon(self):
        for period, (start, end) in fc.PARTITIONS.items():
            with self.subTest(period=period):
                hours = pd.date_range(start - pd.Timedelta(hours=1), end, freq="h")
                kept = fc.prediction_origins(hours, period)
                self.assertEqual(kept[0], start)
                self.assertEqual(kept[-1], end - pd.Timedelta(hours=25))
                self.assertTrue(((kept + pd.Timedelta(hours=24)) < end).all())

    def test_train_and_stop_cannot_share_target_observations(self):
        origins = pd.date_range("2023-08-13", "2023-08-16", freq="6h")
        leads = np.arange(1, 145)
        rows = pd.DataFrame({"origin": np.repeat(origins, 144),
                             "valid_time": np.repeat(origins, 144) + pd.to_timedelta(np.tile(leads, len(origins))*10, unit="min")})
        # The original origin-only split really does share label timestamps.
        boundary = pd.Timestamp("2023-08-15")
        old_train = rows.loc[rows.origin < boundary, "valid_time"]
        old_stop = rows.loc[rows.origin >= boundary, "valid_time"]
        self.assertTrue(set(old_train) & set(old_stop))
        tr = fc.partition_rows(rows, "train")
        st = fc.partition_rows(rows, "stop")
        self.assertFalse(set(tr.valid_time) & set(st.valid_time))
        self.assertNotIn(pd.Timestamp("2023-08-14 18:00"), set(tr.origin))

    def test_sparse_leads_do_not_short_circuit_24h_purge(self):
        rows = pd.DataFrame({"origin": [pd.Timestamp("2023-08-14")],
                             "valid_time": [pd.Timestamp("2023-08-14 00:10")]})
        self.assertTrue(fc.partition_rows(rows, "train").empty)

    def test_history_excludes_unavailable_current_and_future_records(self):
        x = np.arange(200., dtype=float)
        before = fc.causal_history(x, [60], 6, 10)
        x[60:] = 100000
        np.testing.assert_array_equal(before, fc.causal_history(x, [60], 6, 10))
        x[59] += 600
        self.assertAlmostEqual(float(fc.causal_history(x, [60], 6, 10)[0] - before[0]), 100)
        self.assertTrue(np.isnan(fc.causal_history(x, [0], 6, 10)[0]))

    def test_configured_zero_delay_is_explicit(self):
        x = np.arange(20.)
        self.assertEqual(fc.causal_history(x, [6], 1, 0)[0], 6.)
        self.assertEqual(fc.causal_history(x, [6], 1, 10)[0], 5.)
        with self.assertRaises(ValueError):
            fc.causal_history(x, [6], 1, -10)

    def test_missing_history_does_not_become_zero(self):
        self.assertTrue(np.isnan(fc.causal_history(np.full(10, np.nan), [8], 6)[0]))

    def test_run_names_separate_versions_variants_and_availability(self):
        a = SimpleNamespace(scada_delay_minutes=10, gefs_delay_hours=7, pooled=True, tune=False)
        b = SimpleNamespace(**{**vars(a), "pooled": False})
        c = SimpleNamespace(**{**vars(a), "tune": True})
        self.assertEqual(len({fc.run_tag(x) for x in (a, b, c)}), 3)
        with self.assertRaises(ValueError):
            fc.run_tag(SimpleNamespace(scada_delay_minutes=5, gefs_delay_hours=7))


class ScriptRegressionTests(unittest.TestCase):
    def test_actual_training_builders_align_all_sampled_weather_leads(self):
        hours = pd.date_range("2023-08-13", "2023-08-16 23:00", freq="h")
        grid = pd.date_range(hours[0], "2023-08-16 23:50", freq="10min")
        cleaned = pd.DataFrame({"timestamp_utc": grid, "turbine_id": "K01", "valid": True,
                                "p_clean_kw": np.arange(len(grid)) + 100., "wind_speed_ms": 5.})
        meta = {("Kelmarsh", "K01"): {"rated": 2050., "hub": 78.5, "model": "MM92"}}
        for mod in VERSIONS:
            channels = 4 if mod.__name__.endswith("v2") else 3
            def matrix(gefs, farm, origins):
                a = np.tile((np.arange(1,145)*10.)[None,:,None], (len(origins),1,channels))
                return a, np.ones(len(origins), dtype=bool)
            with self.subTest(version=mod.__name__), \
                 patch.object(mod, "FARMS", {"Kelmarsh": {"site": "kelmarsh"}}, create=True), \
                 patch.object(mod, "site_metadata", return_value=meta, create=True), \
                 patch.object(mod, "gfs_matrix", side_effect=matrix), \
                 patch.object(mod.pd, "read_parquet", return_value=cleaned), \
                 patch.object(mod.pd, "date_range", side_effect=lambda *a, **k: hours if k.get("freq")=="h" else grid):
                rows = mod.build_rows({}, False) if mod.__name__=="gefs_model_144" else mod.build_rows({})
                np.testing.assert_allclose(rows.gfs_speed, rows.lead_hours * 60)
                np.testing.assert_allclose(rows.gfs_temp, rows.lead_hours * 60)
                if channels == 4:
                    np.testing.assert_allclose(rows.gfs_speed_std, rows.lead_hours * 60)
                self.assertTrue(((rows.valid_time-rows.origin)/pd.Timedelta(minutes=10) == np.rint(rows.lead_hours*6)).all())
                row = rows.loc[(rows.origin==pd.Timestamp("2023-08-14 12:00")) & np.isclose(rows.lead_hours, 7/6)].iloc[0]
                self.assertEqual(row.gfs_speed, 70.)
                pos = grid.get_loc(row.origin)
                self.assertAlmostEqual(row.p_hist_1h, cleaned.p_clean_kw.iloc[pos-6:pos].mean()/2050, places=6)

    def test_actual_weather_builders_respect_init_release_boundary(self):
        origins = pd.DatetimeIndex(["2023-09-01 06:00", "2023-09-01 07:00"])
        for mod in VERSIONS:
            data = {day: {f"Kelmarsh|{key}": offset+np.arange(600.)
                          for key in ("speed", "temp", "pres", "speed_std")}
                    for day, offset in [("2023-08-31", 10000), ("2023-09-01", 20000)]}
            with self.subTest(version=mod.__name__):
                a, ok = mod.gfs_matrix(data, "Kelmarsh", origins)
                self.assertTrue(ok.all())
                self.assertEqual(a[0, 0, 0], 10000 + 30*6 + 1)
                self.assertEqual(a[1, 6, 0], 20000 + 7*6 + 7)
                self.assertEqual(a[1, 143, 0], 20000 + 7*6 + 144)

    def test_v3_prediction_keeps_missing_inputs_and_labels_in_cohort(self):
        mod = VERSIONS[2]
        grid = pd.date_range("2023-09-01", "2023-09-03 23:50", freq="10min")
        origins = pd.DatetimeIndex(["2023-09-02 00:00", "2023-09-02 01:00"])
        cleaned = pd.DataFrame({"timestamp_utc": grid, "turbine_id": "K01", "valid": True,
                                "p_clean_kw": 100., "wind_speed_ms": 5.})
        cleaned.loc[cleaned.timestamp_utc == pd.Timestamp("2023-09-02 00:10"), "p_clean_kw"] = np.nan
        preds = []
        meta = {("Kelmarsh", "K01"): {"rated": 2050., "hub": 78.5, "model": "MM92"}}
        model = SimpleNamespace(predict=lambda X: np.full(len(X), 0.1))
        with patch.object(mod.pd, "date_range", return_value=grid), \
             patch.object(mod.pd, "read_parquet", return_value=cleaned), \
             patch.object(mod, "gfs_matrix", return_value=(np.ones((2,144,3)), np.array([True,False]))):
            mod.predict(model, {}, "Kelmarsh", {"site":"kelmarsh"}, meta, origins, "test", preds)
        frame = pd.concat(preds)
        audit = fc.validate_predictions(frame, "val")
        self.assertEqual(len(frame), 288)
        self.assertEqual(audit["valid_labels"], 287)
        self.assertEqual(audit["failed_predictions_on_valid_labels"], 144)

    def test_all_main_entries_use_purged_splits_and_separate_outputs(self):
        """Exercise real main/build-X/export paths with a fake estimator, no training."""
        # Initialise Arrow before patch.dict restores sys.modules; its C registry
        # must not outlive a temporarily imported Python extension module.
        from pandas.io.parquet import get_engine
        get_engine("pyarrow")
        grid = pd.date_range("2023-09-01", "2023-09-03 23:50", freq="10min")
        hours = pd.DatetimeIndex(["2023-09-02 00:00", "2023-09-02 01:00"])
        clean = pd.DataFrame({"timestamp_utc": grid, "turbine_id": "K01", "valid": True,
                              "p_clean_kw": 100., "wind_speed_ms": 5.})
        meta = {("Kelmarsh", "K01"): {"rated": 2050., "hub": 78.5, "model": "MM92"}}
        for mod in VERSIONS:
            variants = [[], ["--pooled"], ["--pooled", "--tune"]] if mod.__name__.endswith("v2") else [[]]
            for flags in variants:
                rows = pd.DataFrame({column: np.ones(4) for column in mod.FEATURES})
                rows["origin"] = pd.to_datetime(["2023-08-13 00:00", "2023-08-14 18:00", "2023-08-16 00:00", "2023-08-31 18:00"])
                rows["valid_time"] = rows.origin + pd.Timedelta(minutes=10)
                rows["farm"], rows["turbine"], rows["y"] = "Kelmarsh", "K01", 0.2
                self_test = self
                class Estimator:
                    best_iteration_ = 1
                    def __init__(self, **kwargs):
                        pass
                    def fit(self, X, y, eval_set, **kwargs):
                        self_test.assertEqual(list(X.index), [0])
                        self_test.assertEqual(list(eval_set[0][0].index), [2])
                    def predict(self, X):
                        return np.full(len(X), 0.1)
                modules = {
                    "lightgbm": SimpleNamespace(LGBMRegressor=Estimator, early_stopping=lambda *a, **k: None),
                    "kp_basefit.common": SimpleNamespace(load_config=lambda *a: {}),
                    "kp_basefit.score": SimpleNamespace(write_outputs=lambda *a: {}),
                    "align_teammate_physical": SimpleNamespace(FARMS={"Kelmarsh":{"site":"kelmarsh"}}, site_metadata=lambda:meta),
                }
                channels = 4 if mod.__name__.endswith("v2") else 3
                summary = pd.DataFrame({"mask":["own_mask"], "lead_bin":["all"], "farm":["synthetic"],
                                        "rmse":[0.], "mae":[0.], "nrmse":[0.]})
                with self.subTest(version=mod.__name__, flags=flags), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    out, results = root/"predictions", root/"results"/mod.__name__
                    with patch.dict(sys.modules, modules), \
                         patch.object(sys, "argv", [mod.__name__, "--period", "val", *flags]), \
                         patch.object(mod, "OUT", out), patch.object(mod, "RESULTS", results), \
                         patch.object(mod, "load_gefs", return_value={}), \
                         patch.object(mod, "build_rows", return_value=rows), \
                         patch.object(mod, "gfs_matrix", return_value=(np.ones((2,144,channels)), np.array([True, False]))), \
                         patch.object(mod.pd, "date_range", side_effect=lambda *a, **k: hours if k.get("freq")=="h" else grid), \
                         patch.object(mod.pd, "read_parquet", return_value=clean), \
                         patch.object(mod.pd, "read_csv", return_value=summary):
                        mod.main()
                    files = list(out.glob("*.parquet"))
                    self.assertEqual(len(files), 1)
                    self.assertIn("timefix1_g7_s10", files[0].name)
                    predictions = pd.read_parquet(files[0])
                    audit = fc.validate_predictions(predictions, "val")
                    self.assertEqual(audit["rows"], 288)
                    self.assertEqual(audit["failed_predictions_on_valid_labels"], 144)
                    contracts = list(root.glob("results/*/val/run_contract.json"))
                    self.assertEqual(len(contracts), 1)


class PairedScoringTests(unittest.TestCase):
    def test_same_keys_and_labels_pass(self):
        fc.validate_comparison(pd.concat([prediction_frame("a"), prediction_frame("b")]), "val")

    def test_different_truth_is_rejected(self):
        other = prediction_frame("b")
        other.loc[0, "obs"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent obs"):
            fc.validate_comparison(pd.concat([prediction_frame(), other]), "val")

    def test_different_cohort_is_not_silently_intersected(self):
        other = prediction_frame("b", "2023-09-02")
        with self.assertRaisesRegex(ValueError, "different forecast keys"):
            fc.validate_comparison(pd.concat([prediction_frame(), other]), "val")

    def test_duplicates_partial_horizons_and_lead_mismatch_fail(self):
        a = prediction_frame()
        for bad in (pd.concat([a, a.iloc[:1]]), a.iloc[:-1], a.assign(lead_hours=1.)):
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                fc.validate_predictions(bad, "val")

    def test_failed_prediction_is_not_a_missing_label(self):
        a = prediction_frame()
        a.loc[0, "pred"] = np.nan
        result = fc.validate_predictions(a, "val")
        self.assertEqual(result["valid_labels"], 144)
        self.assertEqual(result["failed_predictions_on_valid_labels"], 1)
        a.loc[0, "label_valid"] = False
        with self.assertRaisesRegex(ValueError, "observations"):
            fc.validate_predictions(a, "val")


if __name__ == "__main__":
    unittest.main()
