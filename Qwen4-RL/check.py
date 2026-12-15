"""Compare a target environment or the training inputs with the R3 snapshot."""

import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import os
import platform
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECTS = {
    "fsdp-turbo": ("fsdp_turbo", "FSDPTurbo"),
    "verl": ("verl", "verl-qwen4-rl"),
    "vllm": ("vllm", "vllm-qwen4exp_moe"),
    "vllm-ascend": ("vllm_ascend", "vllm-ascend-qwen4exp_moe"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inputs():
    rows = (HERE / "inputs.sha256").read_text().splitlines()
    keys = {line.split("  ", 1)[1] for line in rows}
    required = {"TRAIN_FILE", "TEST_FILE", "MODEL_PATH/config.json"}
    required.update(f"MODEL_PATH/model-{i:05d}-of-00033.safetensors" for i in range(1, 34))
    if len(rows) != 56 or not required <= keys or len(keys) != len(rows):
        raise SystemExit("Malformed or incomplete input manifest")
    for line in rows:
        expected, key = line.split("  ", 1)
        var, _, relative = key.partition("/")
        path = Path(os.environ[var]) / relative
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f"Missing or different input: {key}")
        print("OK", key, flush=True)


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def check(mode, root):
    errors = []
    if platform.python_version() != "3.12.13" or platform.machine() != "aarch64":
        errors.append("Expected Python 3.12.13 on aarch64")
    toolkit = os.environ.get("ASCEND_TOOLKIT_HOME")
    if not toolkit or not Path(toolkit).is_dir():
        errors.append("Load CANN 9.3.0.P253 first")
    elif Path(toolkit).resolve().name != "cann-9.3.0.P253":
        errors.append(f"Unexpected toolkit: {Path(toolkit).resolve()}")
    driver = Path("/usr/local/Ascend/driver/version.info")
    if not driver.is_file() or "Version=25.5.1" not in driver.read_text().splitlines():
        errors.append("Expected Ascend driver 25.5.1")
    expected = {}
    for row in (HERE / "packages.snapshot").read_text().splitlines():
        name, version = row.split("==")
        expected.setdefault(normalize(name), set()).add(version)
    installed = {}
    for dist in metadata.distributions():
        if dist.name:
            installed.setdefault(normalize(dist.name), set()).add(dist.version)
    core = {
        "torch",
        "torch-npu",
        "transformers",
        "ray",
        "triton",
        "triton-ascend",
        "flash-linear-attention-npu-a3",
        "flash-attn-npu",
        "setuptools-scm",
    }
    if mode == "inventory":
        for name in sorted(installed.keys() - expected.keys()):
            errors.append(f"Unexpected package: {name}")
    for name, versions in expected.items():
        if mode == "base" and name in PROJECTS:
            continue
        actual = installed.get(name, set())
        if actual != versions:
            msg = f"{name}: expected {sorted(versions)}, found {sorted(actual)}"
            if mode == "inventory" or name in core or name in PROJECTS:
                errors.append(msg)
            else:
                print("WARN", msg)
    if mode == "runtime":
        for module, folder in PROJECTS.values():
            spec = importlib.util.find_spec(module)
            if not (spec and spec.origin and Path(spec.origin).resolve().is_relative_to((root / folder).resolve())):
                errors.append(f"{module} does not resolve under {folder}")
    if errors:
        raise SystemExit("\n".join(errors))
    if mode == "runtime":
        import torch
        import torch_npu  # noqa: F401
        import vllm_ascend.vllm_ascend_C  # noqa: F401

        if torch.npu.device_count() != 16:
            raise SystemExit("Expected 16 visible NPUs")
        devices = {torch.npu.get_device_name(i) for i in range(16)}
        if devices != {"Ascend910_9382"}:
            raise SystemExit(f"Unexpected NPU models: {devices}")
        print("OK 16 Ascend910_9382")
    print("OK", mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inputs", "base", "runtime", "inventory"])
    parser.add_argument("root", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "inputs":
        inputs()
    else:
        if args.mode == "runtime" and not args.root:
            parser.error("runtime requires SOURCE_ROOT")
        check(args.mode, args.root)
