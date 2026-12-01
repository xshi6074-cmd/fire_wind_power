"""Twelve-config LoRA fine-tune definitions for the K&P three-block study.

Blocks (supervision target / restoration):
  W_DIRECT        observed wind speed          -> direct m/s
  W_NWP_ERROR     observed wind - NWP speed    -> add back the same NWP speed
  P_BASE_RESIDUAL observed power - NWP+static base -> add back the same power base

Bases: timesfm25 (google/timesfm-2.5-200m-transformers), chronos2 (amazon/chronos-2).
Arms:  attn_qkvo (attention Q/K/V/O only), out_proj (final output_layer only).
"""

import os as _os

MODELS_ROOT = _os.environ.get("KP_MODELS_ROOT", "/data2/zian/kp_models")

BLOCKS = ["W_DIRECT", "W_NWP_ERROR", "P_BASE_RESIDUAL"]
BASES = ["timesfm25", "chronos2"]
ARMS = ["attn_qkvo", "out_proj"]

MODELS = {
    "timesfm25": {
        "repo_id": "google/timesfm-2.5-200m-transformers",
        "revision": "5a9806b9b291fad9233b5249d88263f1846304d3",
        "snapshot": f"{MODELS_ROOT}/hub/models--google--timesfm-2.5-200m-transformers/snapshots/5a9806b9b291fad9233b5249d88263f1846304d3",
        "native_train_horizon": 128,  # forward(future_values) rejects >128; loss on first 128 points
        "eval_horizon": 144,          # 128 + 16 autoregressive rollout, no padding
        "point_output": "native point head (decode_index channel of full_predictions, not P50)",
    },
    "chronos2": {
        "repo_id": "amazon/chronos-2",
        "revision": "29ec3766d36d6f73f0696f85560a422f50e8498c",
        "snapshot": f"{MODELS_ROOT}/hub/models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c",
        "native_train_horizon": 144,  # num_output_patches=9 x patch 16
        "eval_horizon": 144,
        "point_output": "median (P50) of native quantile_preds; no separate point head exists",
    },
}

SHARED = {
    "lora": {"r": 8, "alpha": 16, "dropout": 0.0, "bias": "none"},
    "seed": 42,
    "learning_rate": 1e-5,
    "max_optimizer_steps": 300,
    "effective_batch": 32,       # unit: one window (one turbine x one origin)
    "eval_every_steps": 50,
    "history_points": 432,       # 3 days x 10min
    "future_points": 144,        # 24h x 10min
    "train_origins": ["2023-03-01", "2023-09-01"],   # supervised Mar-Aug (base OOF intersection); label window must end before Sep
    "val_origins": ["2023-09-01", "2023-11-01"],     # Sep-Oct validation; Nov-Dec stays reserved
    "lead_bands_h": [[0, 1], [1, 6], [6, 12], [12, 24]],
    "rated_power_kw": 2050.0,
}

CONFIGS = [
    {"config_id": f"{block}__{base}__{arm}", "block": block, "base": base, "arm": arm}
    for block in BLOCKS for base in BASES for arm in ARMS
]

assert len(CONFIGS) == 12
