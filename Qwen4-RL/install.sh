#!/usr/bin/env bash
# Run in a fresh Python 3.12.13 environment with the matching A3 stack.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd -- "${1:?pass restored source directory}" && pwd -P)
bash "$here/restore.sh" --verify "$root"
export GIT_CONFIG_GLOBAL="$root/.gitconfig-build"
python3 -m pip install --no-deps -r "$here/requirements-image.txt"
python3 "$here/check.py" base
install_project() {
    python3 -m pip install --no-deps --no-build-isolation -e "$root/$1"
}
# A depth-one checkout cannot derive the original package versions.
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.1.dev26177+g65ada0c40.empty install_project vllm-qwen4exp_moe
SOC_VERSION=${SOC_VERSION:-ascend910_9382} COMPILE_CUSTOM_KERNELS=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev7488+gba13f3aff install_project vllm-ascend-qwen4exp_moe
install_project FSDPTurbo
install_project verl-qwen4-rl
python3 "$here/check.py" inventory
python3 "$here/check.py" runtime "$root"
