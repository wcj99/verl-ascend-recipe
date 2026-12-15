#!/usr/bin/env bash
# Run from the checkout of verl-ascend-recipe on a dedicated A3 host.
set -euo pipefail
image=quay.io/ascend/vllm-ascend@sha256:cafa8e559367fcee1ff0878ef80cc7da8064e259f8e8c998a27c3e94d23fadb8
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
: "${MODEL_PATH:?absolute host checkpoint path}" "${TRAIN_FILE:?absolute host parquet}" "${TEST_FILE:?absolute host parquet}"
[[ -d "$MODEL_PATH" && -f "$TRAIN_FILE" && -f "$TEST_FILE" ]] || {
    echo "Check MODEL_PATH, TRAIN_FILE and TEST_FILE" >&2
    exit 2
}
devices=()
for dev in /dev/davinci{0..15} /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -c "$dev" ]] || { echo "Missing $dev" >&2; exit 1; }
    devices+=(--device "$dev")
done
mounts=()
for path in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info /usr/local/bin/npu-smi /etc/hccn.conf; do
    if [[ -e "$path" ]]; then mounts+=(-v "$path:$path:ro"); fi
done
docker pull --platform linux/arm64 "$image"
exec docker run -it --name "${CONTAINER_NAME:-qwen4-r3-repro}" \
    --platform linux/arm64 --network host --ipc host --ulimit memlock=-1:-1 \
    "${devices[@]}" "${mounts[@]}" \
    --mount "type=bind,src=$repo,dst=/workspace" -w /workspace \
    --mount "type=bind,src=$MODEL_PATH,dst=/inputs/model,readonly" \
    --mount "type=bind,src=$TRAIN_FILE,dst=/inputs/train.parquet,readonly" \
    --mount "type=bind,src=$TEST_FILE,dst=/inputs/test.parquet,readonly" \
    -e MODEL_PATH=/inputs/model -e TRAIN_FILE=/inputs/train.parquet -e TEST_FILE=/inputs/test.parquet \
    --entrypoint /bin/bash "$image"
