#!/usr/bin/env bash
# ==============================================================================
# HRL-MPC V3 Full Server Pipeline (48-Core Parallel Execution)
# Addresses:
#   1. Train / Val / Test strict temporal separation (4 train seasons -> Jun val -> 4 unseen test seasons)
#   2. Physical mechanism accuracy verification (M1..M5 vs. exact MPC re-solve Delta J*)
#   3. Orthogonal bidirectional shadow-price ablation (G0..G5) + V2 Lifecycle vs. V3 Incremental Credit
#   4. External literature baseline (CSCO + Carbon Threshold, IEEE Trans. Computers 2026)
#   5. Out-of-sample 4-season generalization & 15% forecast-error robustness test
# ==============================================================================
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
EPISODES="${EPISODES:-80}"
LR_DECAY_EPISODES="${LR_DECAY_EPISODES:-80}"
EVAL_EVERY="${EVAL_EVERY:-5}"
SEED="${SEED:-123}"
CARBON_PRICE="${CARBON_PRICE:-0.30}"
DEVICE="${DEVICE:-cpu}"

# Strict temporal separation (zero overlap between Train, Val, and Test!)
TRAIN_WINDOWS="2023-02-01 05:00:00,2023-05-01 05:00:00,2023-07-01 05:00:00,2023-10-01 05:00:00"
VAL_WINDOW="2023-06-01 05:00:00"
PRIMARY_TEST_WINDOW="2023-08-01 05:00:00"
FOUR_SEASON_TEST_WINDOWS="2023-08-01 05:00:00,2023-01-01 05:00:00,2023-04-01 05:00:00,2023-11-01 05:00:00"

CKPT_ROOT="checkpoints/hrl_mpc_v3"
mkdir -p logs experiment_reports "$CKPT_ROOT"

echo "=== [1/5] Running HRL-MPC V1/V2/V3 unit & numerical tests ==="
"$PYTHON_BIN" -m pytest -q tests/test_hrl_mpc.py

echo "=== [2/5] Running 7-day physical shadow-price accuracy verification (M1..M5 vs exact MPC Delta J*) ==="
"$PYTHON_BIN" -u scripts/verify_sp_accuracy.py \
  --start-utc "$PRIMARY_TEST_WINDOW" --duration-days 7 \
  --sample-every-steps 8 --max-tasks-per-sample 5 \
  --carbon-price "$CARBON_PRICE" --seed "$SEED" \
  --output-csv "experiment_reports/v3_sp_physical_accuracy.csv" \
  | tee logs/v3_verify_sp_accuracy.log

echo "=== [3/5] Training 8 RL models in parallel (${EPISODES} eps across 4 seasons, val=${VAL_WINDOW}, seed=${SEED}) ==="

COMMON_TRAIN=(
  --episodes "$EPISODES"
  --lr-decay-episodes "$LR_DECAY_EPISODES"
  --eval-every "$EVAL_EVERY"
  --seed "$SEED"
  --carbon-price "$CARBON_PRICE"
  --train-windows-utc "$TRAIN_WINDOWS"
  --val-start-utc "$VAL_WINDOW"
  --use-feasibility-mask true
  --device "$DEVICE"
  --output-dir "$CKPT_ROOT"
)

# 1. Pure RL (w/o Lower Convex MPC)
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc false --use-shadow-price false --keep-phys-state false \
  --use-multi-period-sp false --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.70 \
  --run-name "v3_pure_rl_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_pure_rl_s${SEED}.csv" \
  > "logs/train_v3_pure_rl_s${SEED}.log" 2>&1 &
PID1=$!

# 2. Legacy V2 Mechanism under identical multi-window protocol (Single-step SP + Lifecycle Credit + Fixed 30m Mask)
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp true --use-credit-sp true --keep-phys-state true \
  --use-multi-period-sp false --credit-mode lifecycle --use-dynamic-sla-mask false \
  --task-credit-weight 0.70 \
  --run-name "v3_legacy_v2_lifecycle_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_legacy_v2_lifecycle_s${SEED}.csv" \
  > "logs/train_v3_legacy_v2_s${SEED}.log" 2>&1 &
PID2=$!

# 3. G0: Unidirectional HRL-MPC (w/o Task Credit Decomposition, credit_w=0)
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp true --use-credit-sp true --keep-phys-state true \
  --use-multi-period-sp true --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.00 \
  --run-name "v3_G0_no_credit_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_G0_no_credit_s${SEED}.csv" \
  > "logs/train_v3_G0_s${SEED}.log" 2>&1 &
PID3=$!

# 4. G1: Nominal State + Nominal Credit (Orthogonal No-SP: keeps SoC & thermal margin visible!)
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp false --use-credit-sp false --keep-phys-state true \
  --use-multi-period-sp true --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.70 \
  --run-name "v3_G1_nominal_only_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_G1_nominal_only_s${SEED}.csv" \
  > "logs/train_v3_G1_s${SEED}.log" 2>&1 &
PID4=$!

# 5. G2: Forward KKT SP State Only + Nominal Credit
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp true --use-credit-sp false --keep-phys-state true \
  --use-multi-period-sp true --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.70 \
  --run-name "v3_G2_forward_sp_only_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_G2_forward_sp_only_s${SEED}.csv" \
  > "logs/train_v3_G2_s${SEED}.log" 2>&1 &
PID5=$!

# 6. G3: Nominal State + Backward KKT SP Credit Only
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp false --use-credit-sp true --keep-phys-state true \
  --use-multi-period-sp true --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.70 \
  --run-name "v3_G3_backward_sp_only_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_G3_backward_sp_only_s${SEED}.csv" \
  > "logs/train_v3_G3_s${SEED}.log" 2>&1 &
PID6=$!

# 7. G4: Bidirectional Single-Step KKT SP + V3 Incremental Credit & Dynamic Mask
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp true --use-credit-sp true --keep-phys-state true \
  --use-multi-period-sp false --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.70 \
  --run-name "v3_G4_singlestep_sp_inc_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_G4_singlestep_sp_inc_s${SEED}.csv" \
  > "logs/train_v3_G4_s${SEED}.log" 2>&1 &
PID7=$!

# 8. G5: HRL-MPC Full V3 (16-Step Multi-Period KKT SP + Incremental Credit + Dynamic SLA Mask)
"$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
  --use-lower-mpc true --use-state-sp true --use-credit-sp true --keep-phys-state true \
  --use-multi-period-sp true --credit-mode incremental --use-dynamic-sla-mask true \
  --task-credit-weight 0.70 \
  --run-name "v3_G5_full_multiperiod_s${SEED}" \
  --curve-csv "experiment_reports/v3_curve_G5_full_multiperiod_s${SEED}.csv" \
  > "logs/train_v3_G5_full_s${SEED}.log" 2>&1 &
PID8=$!

wait "$PID1" "$PID2" "$PID3" "$PID4" "$PID5" "$PID6" "$PID7" "$PID8"

CKPT_ARGS=(
  --ckpt "Pure RL (w/o Lower MPC)=${CKPT_ROOT}/v3_pure_rl_s${SEED}/best_checkpoint.pt"
  --ckpt "G0: HRL-MPC w/o Credit=${CKPT_ROOT}/v3_G0_no_credit_s${SEED}/best_checkpoint.pt"
  --ckpt "HRL-MPC V2 (Lifecycle Credit)=${CKPT_ROOT}/v3_legacy_v2_lifecycle_s${SEED}/best_checkpoint.pt"
  --ckpt "G1: Nominal State + Nominal Credit=${CKPT_ROOT}/v3_G1_nominal_only_s${SEED}/best_checkpoint.pt"
  --ckpt "G2: Forward KKT SP Only=${CKPT_ROOT}/v3_G2_forward_sp_only_s${SEED}/best_checkpoint.pt"
  --ckpt "G3: Backward KKT SP Only=${CKPT_ROOT}/v3_G3_backward_sp_only_s${SEED}/best_checkpoint.pt"
  --ckpt "G4: Single-Step KKT SP + IncCredit=${CKPT_ROOT}/v3_G4_singlestep_sp_inc_s${SEED}/best_checkpoint.pt"
  --ckpt "G5: HRL-MPC Full (V3)=${CKPT_ROOT}/v3_G5_full_multiperiod_s${SEED}/best_checkpoint.pt"
)

echo "=== [4/5] Evaluating 17-Group Out-of-Sample 4-Season Generalization (${FOUR_SEASON_TEST_WINDOWS}) ==="
"$PYTHON_BIN" -u scripts/eval_hrl_mpc.py \
  "${CKPT_ARGS[@]}" \
  --eval-windows-utc "$FOUR_SEASON_TEST_WINDOWS" \
  --duration-days 7 --seed "$SEED" --carbon-price "$CARBON_PRICE" \
  --device "$DEVICE" \
  --output-csv "experiment_reports/v3_heldout_4seasons_results_s${SEED}.csv" \
  | tee "logs/eval_v3_4seasons_s${SEED}.log"

echo "=== [5/5] Evaluating 15% Causal Forecast-Error Robustness on Held-Out Peak Summer (${PRIMARY_TEST_WINDOW}) ==="
"$PYTHON_BIN" -u scripts/eval_hrl_mpc.py \
  "${CKPT_ARGS[@]}" \
  --start-utc "$PRIMARY_TEST_WINDOW" \
  --duration-days 7 --seed "$SEED" --carbon-price "$CARBON_PRICE" \
  --forecast-noise 0.15 \
  --device "$DEVICE" \
  --output-csv "experiment_reports/v3_forecast_noise15_results_s${SEED}.csv" \
  | tee "logs/eval_v3_noise15_s${SEED}.log"

echo "=== ALL V3 EXPERIMENTS COMPLETED SUCCESSFULLY! ==="
