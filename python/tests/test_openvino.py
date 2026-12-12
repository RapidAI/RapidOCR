# -*- encoding: utf-8 -*-
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

# Skip rather than injecting dependency stubs into sys.modules: stubbed modules
# stay cached in rapidocr.inference_engine.openvino after monkeypatch teardown.
pytest.importorskip("openvino")

from rapidocr.inference_engine.openvino import main as openvino_main  # noqa: E402


class _FakeTensor:
    def __init__(self, data: np.ndarray):
        self.data = data


class _FakeInferRequest:
    def __init__(self, outputs):
        self._outputs = outputs
        self.last_inputs = None
        self.requested_indices = []

    def infer(self, inputs):
        self.last_inputs = inputs

    def get_output_tensor(self, index=None):
        self.requested_indices.append(index)
        if index is None:
            if len(self._outputs) != 1:
                raise RuntimeError(
                    "Check 'outputs.size() == 1' failed: "
                    "get_output_tensor() must be called on a function with exactly one parameter."
                )
            return _FakeTensor(self._outputs[0])
        return _FakeTensor(self._outputs[index])


class _FakeCompiledModel:
    def __init__(self, request):
        self._request = request

    def create_infer_request(self):
        return self._request


def _make_session(outputs):
    fake_request = _FakeInferRequest(outputs)
    session = object.__new__(openvino_main.OpenVINOInferSession)
    session.compiled_model = _FakeCompiledModel(fake_request)
    session._requests = threading.local()
    return session, fake_request


def test_openvino_single_output_returns_first_tensor():
    expected = np.ones((1, 1, 8, 8), dtype=np.float32)
    session, fake_request = _make_session([expected])

    inp = np.zeros((1, 3, 8, 8), dtype=np.float32)
    actual = session(inp)

    assert np.array_equal(actual, expected)
    assert fake_request.last_inputs == [inp]
    assert fake_request.requested_indices == [0]


def test_openvino_multi_output_returns_first_tensor():
    primary = np.full((1, 1, 8, 8), 2.0, dtype=np.float32)
    aux = np.zeros((1, 1, 8, 8), dtype=np.float32)
    session, fake_request = _make_session([primary, aux])

    inp = np.zeros((1, 3, 8, 8), dtype=np.float32)
    actual = session(inp)

    assert np.array_equal(actual, primary)
    assert fake_request.requested_indices == [0]
