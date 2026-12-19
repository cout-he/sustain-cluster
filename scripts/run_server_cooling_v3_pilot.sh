#!/usr/bin/env bash
# ==============================================================================
# HRL-MPC Cooling-V3 Server Parallel Training & Evaluation Script (F1-F8)
#
# Modes (set via env var MODE):
#   MODE=pilot    (default): Phase-2 4-group pilot (A1, A3, A5, A5+) for 30 eps
#                            -> evaluates ONLY on held-out VAL_WINDOW (no test leakage!)
#   MODE=ablation          : Full 7-group orthogonal ablation (A0..A5 + A5+)
#                            -> evaluates on VAL_WINDOW by default; set RUN_FINAL_TEST=1
#                               ONLY after algorithm & hyperparameters are frozen!
#
# Key guarantees:
#   - Frozen cooling_v3 physics & 10-segment LP-MPC
#   - Zero-leakage 49-day-phase-disjoint split (0% Job-ID overlap Train/Val/Test;
#     4 formal test windows span 3 distinct unseen workload blocks across 4 seasonal regimes)
#   - Unified 94-dim Actor / 65-dim Critic & unified 16-step backward credit horizon (A0..A5+)
#   - Aligned single-step SP (zero 1-step lag) & Work_And_SoC_Adjusted_Cost_USD selection
#   - Config-checked checkpoint resume (--resume auto) + train_config.json + F7 diagnostics
#
# Usage on 48-core Ubuntu server:
#   nohup bash -c 'source ~/sustain_env/bin/activate && bash scripts/run_server_cooling_v3_pilot.sh' > logs/cooling_v3_pilot_master.log 2>&1 &
#   # Final frozen ablation + 4-season held-out test example:
#   # EPISODES=100 SEED=123 MODE=ablation RUN_FINAL_TEST=1 bash scripts/run_server_cooling_v3_pilot.sh
# ==============================================================================
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${MODE:-pilot}"
RUN_FINAL_TEST="${RUN_FINAL_TEST:-0}"
EPISODES="${EPISODES:-30}"
LR_DECAY_EPISODES="${LR_DECAY_EPISODES:-$EPISODES}"
EVAL_EVERY="${EVAL_EVERY:-5}"
SEED="${SEED:-123}"
CARBON_PRICE="${CARBON_PRICE:-0.30}"
LR="${LR:-5e-4}"
ENT_COEF="${ENT_COEF:-0.005}"
CREDIT_W="${CREDIT_W:-0.70}"
CONG_COEF="${CONG_COEF:-0.50}"
NOMINAL_PUE="${NOMINAL_PUE:-1.0}"
DEVICE="${DEVICE:-cpu}"

if [[ "$MODE" == "pilot" && "$RUN_FINAL_TEST" == "1" ]]; then
  echo "ERROR: Formal held-out TEST_WINDOWS must not be evaluated in MODE=pilot (prevents test-set leakage)." >&2
  exit 1
fi

# F1: Zero-leakage 9-window split (0% Job-ID overlap across Train/Val/Test)
TRAIN_WINDOWS="2023-02-05 05:00:00,2023-04-29 05:00:00,2023-08-12 05:00:00,2023-11-11 05:00:00"
VAL_WINDOW="2023-07-29 05:00:00"
TEST_WINDOWS="2023-04-01 05:00:00,2023-06-03 05:00:00,2023-09-02 05:00:00,2023-12-16 05:00:00"

CONG_TAG="$(printf '%s' "$CONG_COEF" | tr '.' 'p')"
CKPT_ROOT="checkpoints/cooling_v3_${MODE}"
REPORT_DIR="experiment_reports/cooling_v3_${MODE}"
mkdir -p logs "$CKPT_ROOT" "$REPORT_DIR"

echo "=== [1/3] Running local/server unit regression (HRL-MPC + Cooling-V3 + Cooling-Audit) ==="
"$PYTHON_BIN" -m pytest -q tests/test_cooling_v3.py tests/test_cooling_audit.py tests/test_hrl_mpc.py

echo "=== [2/3] Training cooling_v3 (${MODE}, eps=${EPISODES}, seed=${SEED}, lr=${LR}, ent=${ENT_COEF}, cong=${CONG_COEF}) ==="

COMMON_TRAIN=(
  --physics-mode cooling_v3
  --episodes "$EPISODES"
  --lr-decay-episodes "$LR_DECAY_EPISODES"
  --eval-every "$EVAL_EVERY"
  --seed "$SEED"
  --carbon-price "$CARBON_PRICE"
  --train-windows-utc "$TRAIN_WINDOWS"
  --val-start-utc "$VAL_WINDOW"
  --use-lower-mpc true
  --keep-phys-state true
  --unified-obs-dim true
  --align-single-step-sp true
  --nominal-pue "$NOMINAL_PUE"
  --credit-mode incremental
  --use-dynamic-sla-mask true
  --use-feasibility-mask true
  --task-credit-weight "$CREDIT_W"
  --lr "$LR"
  --critic-lr "$LR"
  --ent-coef "$ENT_COEF"
  --select-metric Work_And_SoC_Adjusted_Cost_USD
  --resume auto
  --device "$DEVICE"
  --output-dir "$CKPT_ROOT"
)

PIDS=()
CKPT_ARGS=()

launch_group() {
  local name="$1"
  local label="$2"
  shift 2
  local run_tag="${name}_s${SEED}"
  "$PYTHON_BIN" -u scripts/train_hrl_mpc.py "${COMMON_TRAIN[@]}" \
    "$@" \
    --run-name "$run_tag" \
    --curve-csv "${REPORT_DIR}/curve_${run_tag}.csv" \
    > "logs/train_${MODE}_${run_tag}.log" 2>&1 &
  PIDS+=("$!")
  CKPT_ARGS+=(--ckpt "${label}=${CKPT_ROOT}/${run_tag}/best_checkpoint.pt")
}

if [[ "$MODE" == "ablation" ]]; then
  # A0: Single-step Nominal State + Unified Multi-step Nominal Credit (cleanly isolates forward horizon vs A1 & forward SP vs A2)
  launch_group "A0_single_nominal" "A0: Single-Step Nominal" \
    --use-state-sp false --use-credit-sp false --use-multi-period-sp false --use-credit-multi-period true --defer-congestion-coef 0.0
fi

# A1: Multi-step Nominal State + Multi-step Nominal Credit
launch_group "A1_multi_nominal" "A1: Multi-Step Nominal" \
  --use-state-sp false --use-credit-sp false --use-multi-period-sp true --use-credit-multi-period true --defer-congestion-coef 0.0

if [[ "$MODE" == "ablation" ]]; then
  # A2: Single-step KKT SP State (aligned t+1) + Multi-step Nominal Credit
  launch_group "A2_single_sp" "A2: Single-Step KKT SP" \
    --use-state-sp true --use-credit-sp false --use-multi-period-sp false --use-credit-multi-period true --defer-congestion-coef 0.0
fi

# A3: Multi-step KKT SP State + Multi-step Nominal Credit
launch_group "A3_forward_sp" "A3: Multi-Step KKT SP (Forward)" \
  --use-state-sp true --use-credit-sp false --use-multi-period-sp true --use-credit-multi-period true --defer-congestion-coef 0.0

if [[ "$MODE" == "ablation" ]]; then
  # A4: Multi-step Nominal State + Multi-step KKT SP Credit
  launch_group "A4_backward_sp" "A4: Multi-Step KKT SP (Backward)" \
    --use-state-sp false --use-credit-sp true --use-multi-period-sp true --use-credit-multi-period true --defer-congestion-coef 0.0
fi

# A5: Full Multi-step KKT SP (original incremental credit, congestion_coef=0.0)
launch_group "A5_full_v3" "A5: Full V3 (Original Credit)" \
  --use-state-sp true --use-credit-sp true --use-multi-period-sp true --use-credit-multi-period true --defer-congestion-coef 0.0

# A5+: Full Multi-step KKT SP + Future Deferral Congestion Externality (distinct tag per CONG_COEF)
launch_group "A5p_cg${CONG_TAG}_full_v3_cong" "A5+: Full V3 (+Congestion ${CONG_COEF})" \
  --use-state-sp true --use-credit-sp true --use-multi-period-sp true --use-credit-multi-period true --defer-congestion-coef "$CONG_COEF"

echo "Launched ${#PIDS[@]} parallel training processes: ${PIDS[*]}"
for pid in "${PIDS[@]}"; do
  wait "$pid"
done

if [[ "$RUN_FINAL_TEST" == "1" ]]; then
  echo "=== [3/3] FINAL FROZEN EVALUATION on 4 Held-Out Test Windows (${TEST_WINDOWS}) ==="
  "$PYTHON_BIN" -u scripts/eval_hrl_mpc.py \
    --physics-mode cooling_v3 \
    --nominal-pue "$NOMINAL_PUE" \
    "${CKPT_ARGS[@]}" \
    --eval-windows-utc "$TEST_WINDOWS" \
    --duration-days 7 --seed "$SEED" --carbon-price "$CARBON_PRICE" \
    --device "$DEVICE" \
    --output-csv "${REPORT_DIR}/eval_final_4seasons_s${SEED}.csv" \
    | tee "logs/eval_${MODE}_final_4seasons_s${SEED}.log"
else
  echo "=== [3/3] Evaluating on Held-Out Validation Window ONLY (${VAL_WINDOW}; formal test set kept untouched) ==="
  "$PYTHON_BIN" -u scripts/eval_hrl_mpc.py \
    --physics-mode cooling_v3 \
    --nominal-pue "$NOMINAL_PUE" \
    "${CKPT_ARGS[@]}" \
    --start-utc "$VAL_WINDOW" \
    --duration-days 7 --seed "$SEED" --carbon-price "$CARBON_PRICE" \
    --device "$DEVICE" \
    --output-csv "${REPORT_DIR}/eval_val_s${SEED}.csv" \
    | tee "logs/eval_${MODE}_val_s${SEED}.log"
fi

echo "=== COOLING-V3 (${MODE}) PIPELINE COMPLETED SUCCESSFULLY! ==="
