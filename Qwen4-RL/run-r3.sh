#!/usr/bin/env bash
set -euo pipefail
[[ $# == 2 && ( $2 == config || $2 == train ) ]] || {
    echo "Usage: bash run-r3.sh SOURCE_ROOT config|train" >&2
    exit 2
}
root=$(cd -- "$1" && pwd -P)
: "${MODEL_PATH:?set MODEL_PATH}" "${TRAIN_FILE:?set TRAIN_FILE}" "${TEST_FILE:?set TEST_FILE}"
: "${ASCEND_TOOLKIT_HOME:?source the CANN environment first}"
for path in "$MODEL_PATH" "$TRAIN_FILE" "$TEST_FILE"; do
    [[ $path == /* ]] || { echo "Use absolute paths" >&2; exit 2; }
done
export TOTAL_TRAINING_STEPS=1000 PROFILE_STEP=5 EXPERIMENT_NAME=qwen4-r3
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=5 GEN_PP=1
export PROJECT_NAME=GRPO-Qwen4 ROLLOUT_GPU_MEM_UTIL=0.5
export PROFILE_DIR="$root/verl-qwen4-rl/profiles/rollout-pr3-tp2-dp2-ep4-2"
args=(
    actor_rollout_ref.rollout.tensor_model_parallel_size=2
    actor_rollout_ref.rollout.data_parallel_size=2
    actor_rollout_ref.rollout.expert_parallel_size=4
    actor_rollout_ref.rollout.pipeline_model_parallel_size=1
)
if [[ $2 == config ]]; then
    args+=(--cfg job)
fi
exec bash "$root/verl-qwen4-rl/run.sh" "${args[@]}"
