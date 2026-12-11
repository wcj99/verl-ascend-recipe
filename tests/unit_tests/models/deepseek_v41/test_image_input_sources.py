# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify image sources accepted by the DeepSeek V4.1 processor."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).resolve().parents[4] / "fsdp_turbo/models/deepseek/deepseek_v41/image_processor.py"
SPEC = importlib.util.spec_from_file_location("image_processor_source_test", SCRIPT)
processor = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {"torch": SimpleNamespace(Tensor=object), "numpy": SimpleNamespace()}):
    sys.modules[SPEC.name] = processor
    SPEC.loader.exec_module(processor)


@pytest.fixture(name="image_module")
def image_module_fixture():
    class Image:
        pass

    with patch.dict(sys.modules, {"PIL": SimpleNamespace(Image=SimpleNamespace(Image=Image))}):
        yield


@pytest.mark.parametrize(
    "record",
    [
        "http://example.com/a.png",
        {"url": "https://example.com/a.png"},
        {"source": {"url": "http://example.com/a.png"}},
        "HTTP://example.com/a.png",
        {"url": "HtTpS://example.com/a.png"},
    ],
)
def test_remote_urls_are_rejected_without_network_access(image_module, record):
    with (
        patch("socket.create_connection", side_effect=AssertionError("network access")),
        pytest.raises(ValueError, match="Remote image URLs are not supported"),
    ):
        processor.load_image_bytes(record)


def test_local_and_embedded_images_remain_supported(image_module, tmp_path):
    local_image = tmp_path / "image.png"
    local_image.write_bytes(b"local")
    assert processor.load_image_bytes(str(local_image)) == b"local"
    assert processor.load_image_bytes({"url": "data:image/png;base64,aW1hZ2U="}) == b"image"
    assert processor.load_image_bytes({"data": b"memory"}) == b"memory"
