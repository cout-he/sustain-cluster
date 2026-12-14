#!/usr/bin/env bash
# One-command server pipeline for HRL-MPC v1 (Phase B: Carbon-Cost 1:1 Balanced @ $0.30/kgCO2)
set -euo pipefail

# Prevent BLAS/OpenMP oversubscription on high-core-count Linux servers
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
EPISODES="${EPISODES:-80}"
EVAL_EVERY="${EVAL_EVERY:-5}"
SEED="${SEED:-123}"
CARBON_PRICE="${CARBON_PRICE:-0.30}"
DEVICE="${DEVICE:-auto}"

mkdir -p logs experiment_reports checkpoints/hrl_mpc_v1

echo "=== [1/4] Running regression & HRL-MPC unit tests ==="
"$PYTHON_BIN" -m pytest -q tests/test_hrl_mpc.py tests/test_platform_fixes.py tests/test_env_setup.py

echo "=== [2/4] Training HRL-MPC w/o Shadow Price (${EPISODES} episodes, seed=${SEED}) ==="
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py \
  --episodes "$EPISODES" \
  --eval-every "$EVAL_EVERY" \
  --seed "$SEED" \
  --carbon-price "$CARBON_PRICE" \
  --use-lower-mpc true \
  --use-shadow-price false \
  --device "$DEVICE" \
  --run-name "hrl_mpc_nosp_c030_s${SEED}" \
  --curve-csv "experiment_reports/v1_ppo_train_curve_no_sp.csv"

echo "=== [3/4] Training HRL-MPC Full v1 (${EPISODES} episodes, seed=${SEED}) ==="
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py \
  --episodes "$EPISODES" \
  --eval-every "$EVAL_EVERY" \
  --seed "$SEED" \
  --carbon-price "$CARBON_PRICE" \
  --use-lower-mpc true \
  --use-shadow-price true \
  --device "$DEVICE" \
  --run-name "hrl_mpc_full_c030_s${SEED}" \
  --curve-csv "experiment_reports/v1_ppo_train_curve_full.csv"

echo "=== [4/4] Running unified 5-group deterministic evaluation ==="
"$PYTHON_BIN" -u scripts/eval_hrl_mpc.py \
  --nosp-ckpt "checkpoints/hrl_mpc_v1/hrl_mpc_nosp_c030_s${SEED}/best_checkpoint.pt" \
  --full-ckpt "checkpoints/hrl_mpc_v1/hrl_mpc_full_c030_s${SEED}/best_checkpoint.pt" \
  --seed "$SEED" \
  --carbon-price "$CARBON_PRICE" \
  --device "$DEVICE" \
  --output-csv "experiment_reports/v1_hrl_mpc_results.csv"

echo "=== Pipeline completed! Results saved to experiment_reports/v1_hrl_mpc_results.csv ==="
