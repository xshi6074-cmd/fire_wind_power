#!/bin/bash
set -e
SEED=$1
GPU=$2
TRUTH=${3:-0.5}
STEPS=${4:-3000}
ROOT=/data/dj/wind-agent/runs/cold24_p_obj_seed${SEED}
ADAPTER=/data/dj/wind-agent/runs/synth_pretrain_obj${SEED}/adapter
mkdir -p "$ROOT/manifests" "$ROOT/manifest" "$ROOT/full_eval"
cp -r /data/dj/wind-agent/runs/cold24_p_srcinit/manifests/* "$ROOT/manifests/"
cp -r /data/dj/wind-agent/runs/cold24_p_srcinit/manifest/* "$ROOT/manifest/"
cp -r /data/dj/wind-agent/runs/cold24_p_srcinit/full_eval/* "$ROOT/full_eval/"
cd /data/dj/wind-agent/repo/pipeline/single_farm/code
export CUDA_VISIBLE_DEVICES=$GPU
export KP_MODELS_ROOT=/data/dj/wind-agent/models
export KP_DATA_ROOT=/data/dj/wind-agent/data/kp
export KP_COLD_RUN_ROOT=$ROOT
export KP_RUN_DIR=$ROOT
export KP_STEP_CAP=3000
export KP_PATIENCE=100
export KP_MIN_EPOCHS=1
export KP_INIT_ADAPTER=$ADAPTER
export PYTHONPATH=$PWD
PY=/data/dj/llm_fingerprint/envs/core/bin/python
$PY /tmp/pretrain_synthetic_lora.py --steps "$STEPS" --batch 8 --seed "$SEED" \
  --dyn_frac 0.25 --truth_frac "$TRUTH" --out "$ADAPTER"
$PY -m coldstart.train_lora --base chronos2 --D 30 --H 144 --device cuda:0
$PY -m coldstart.eval_short --base chronos2 --D 30 --H 144 --adapter || true
