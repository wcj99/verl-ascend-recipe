"""Check the full Hydra job config, allowing only relocated paths and map order."""

import hashlib
import json
import os
import sys
from pathlib import Path

import yaml


def fingerprint(text, root):
    start = text.index("model_engine: dp\n")
    paths = {key: os.environ[key] for key in ("MODEL_PATH", "TRAIN_FILE", "TEST_FILE")}
    paths["ROOT"] = str(Path(root).resolve())
    raw = json.dumps(yaml.safe_load(text[start:]), sort_keys=True, separators=(",", ":"))
    for key, value in sorted(paths.items(), key=lambda pair: -len(pair[1])):
        raw = raw.replace(value.rstrip("/"), f"@{key}@")
    return hashlib.sha256(raw.encode()).hexdigest()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 verify_config.py SOURCE_ROOT CONFIG_LOG")
    actual = fingerprint(Path(sys.argv[2]).read_text(), sys.argv[1])
    expected = Path(__file__).with_name("config.sha256").read_text().strip()
    if actual != expected:
        raise SystemExit(f"Different Hydra config: {actual}, expected {expected}")
    print("OK Hydra job", actual)
