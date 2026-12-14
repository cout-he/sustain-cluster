#!/usr/bin/env bash
# 4-way parallel server pipeline for HRL-MPC v2 + Full 10-Group Benchmark (@ $0.30/kgCO2)
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
EPISODES="${EPISODES:-60}"
EVAL_EVERY="${EVAL_EVERY:-5}"
SEED="${SEED:-123}"
CARBON_PRICE="${CARBON_PRICE:-0.30}"
DEVICE="${DEVICE:-auto}"

mkdir -p logs experiment_reports checkpoints/hrl_mpc_v2

echo "=== [1/3] Running HRL-MPC v2 unit tests ==="
"$PYTHON_BIN" -m pytest -q tests/test_hrl_mpc.py

echo "=== [2/3] Training 4 RL models in parallel (${EPISODES} eps, seed=${SEED}) ==="
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py \
  --episodes "$EPISODES" --eval-every "$EVAL_EVERY" --seed "$SEED" --carbon-price "$CARBON_PRICE" \
  --use-lower-mpc false --use-shadow-price false --use-feasibility-mask true --task-credit-weight 0.70 \
  --device "$DEVICE" --output-dir "checkpoints/hrl_mpc_v2" \
  --run-name "pure_rl_c030_s${SEED}" \
  --curve-csv "experiment_reports/v2_ppo_train_curve_pure_rl.csv" \
  > logs/train_v2_pure_rl.log 2>&1 &
PID_PURE=$!

"$PYTHON_BIN" -u scripts/train_hrl_mpc.py \
  --episodes "$EPISODES" --eval-every "$EVAL_EVERY" --seed "$SEED" --carbon-price "$CARBON_PRICE" \
  --use-lower-mpc true --use-shadow-price true --use-feasibility-mask true --task-credit-weight 0.00 \
  --device "$DEVICE" --output-dir "checkpoints/hrl_mpc_v2" \
  --run-name "hrl_v2_maskonly_c030_s${SEED}" \
  --curve-csv "experiment_reports/v2_ppo_train_curve_mask_only.csv" \
  > logs/train_v2_mask_only.log 2>&1 &
PID_MASK=$!

"$PYTHON_BIN" -u scripts/train_hrl_mpc.py \
  --episodes "$EPISODES" --eval-every "$EVAL_EVERY" --seed "$SEED" --carbon-price "$CARBON_PRICE" \
  --use-lower-mpc true --use-shadow-price false --use-feasibility-mask true --task-credit-weight 0.70 \
  --device "$DEVICE" --output-dir "checkpoints/hrl_mpc_v2" \
  --run-name "hrl_v2_nosp_c030_s${SEED}" \
  --curve-csv "experiment_reports/v2_ppo_train_curve_no_sp.csv" \
  > logs/train_v2_nosp.log 2>&1 &
PID_NOSP=$!

"$PYTHON_BIN" -u scripts/train_hrl_mpc.py \
  --episodes "$EPISODES" --eval-every "$EVAL_EVERY" --seed "$SEED" --carbon-price "$CARBON_PRICE" \
  --use-lower-mpc true --use-shadow-price true --use-feasibility-mask true --task-credit-weight 0.70 \
  --device "$DEVICE" --output-dir "checkpoints/hrl_mpc_v2" \
  --run-name "hrl_v2_full_c030_s${SEED}" \
  --curve-csv "experiment_reports/v2_ppo_train_curve_full.csv" \
  > logs/train_v2_full.log 2>&1 &
PID_FULL=$!

wait "$PID_PURE" "$PID_MASK" "$PID_NOSP" "$PID_FULL"

echo "=== [3/3] Running unified 10-group deterministic benchmark ==="
"$PYTHON_BIN" -u scripts/eval_hrl_mpc.py \
  --pure-rl-ckpt "checkpoints/hrl_mpc_v2/pure_rl_c030_s${SEED}/best_checkpoint.pt" \
  --mask-only-ckpt "checkpoints/hrl_mpc_v2/hrl_v2_maskonly_c030_s${SEED}/best_checkpoint.pt" \
  --nosp-ckpt "checkpoints/hrl_mpc_v2/hrl_v2_nosp_c030_s${SEED}/best_checkpoint.pt" \
  --full-ckpt "checkpoints/hrl_mpc_v2/hrl_v2_full_c030_s${SEED}/best_checkpoint.pt" \
  --seed "$SEED" \
  --carbon-price "$CARBON_PRICE" \
  --use-feasibility-mask true \
  --device "$DEVICE" \
  --output-csv "experiment_reports/v2_full_10group_results.csv" \
  | tee logs/eval_v2_10group.log

echo "=== 10-Group Benchmark completed! Results saved to experiment_reports/v2_full_10group_results.csv ==="
