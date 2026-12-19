# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path

import pytest
from rapidocr.inference_engine.openvino.device_config import CPUConfig
from rapidocr.utils.parse_parameters import ParseParams
from rapidocr.utils.typings import InferencePrecisionHint

root_dir = Path(__file__).resolve().parent.parent
config_path = root_dir / "rapidocr" / "config.yaml"


@pytest.fixture()
def cfg():
    return ParseParams.load(config_path)


# --- InferencePrecisionHint enum -------------------------------------------------


def test_precision_hint_enum_member_values():
    assert InferencePrecisionHint.F32.value == "f32"
    assert InferencePrecisionHint.BF16.value == "bf16"
    assert InferencePrecisionHint.F16.value == "f16"
    assert InferencePrecisionHint.UNDEFINED.value == "undefined"


def test_precision_hint_is_enum_not_str():
    assert not isinstance(InferencePrecisionHint.F32, str)


def test_precision_hint_constructs_from_value():
    assert InferencePrecisionHint("f32") is InferencePrecisionHint.F32


def test_precision_hint_rejects_invalid_value():
    with pytest.raises(ValueError):
        InferencePrecisionHint("fp32")


# --- ParseParams._precision_hint normalization ----------------------------------


def test_precision_hint_helper_none_passthrough():
    assert ParseParams._precision_hint(None) is None


def test_precision_hint_helper_enum_passthrough():
    assert (
        ParseParams._precision_hint(InferencePrecisionHint.F16)
        is InferencePrecisionHint.F16
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("f32", InferencePrecisionHint.F32),
        ("F32", InferencePrecisionHint.F32),
        ("bf16", InferencePrecisionHint.BF16),
        ("BF16", InferencePrecisionHint.BF16),
        ("f16", InferencePrecisionHint.F16),
        ("undefined", InferencePrecisionHint.UNDEFINED),
    ],
)
def test_precision_hint_helper_normalizes_strings(raw, expected):
    assert ParseParams._precision_hint(raw) == expected


def test_precision_hint_helper_rejects_invalid_string():
    with pytest.raises(ValueError):
        ParseParams._precision_hint("fp32")


# --- ParseParams.load / update_batch integration --------------------------------


def test_load_normalizes_default_precision_hint(cfg):
    hint = cfg.EngineConfig.openvino.inference_precision_hint
    assert isinstance(hint, InferencePrecisionHint)
    assert hint == InferencePrecisionHint.F32
    assert hint.value == "f32"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("f32", InferencePrecisionHint.F32),
        ("BF16", InferencePrecisionHint.BF16),
        (InferencePrecisionHint.F16, InferencePrecisionHint.F16),
        ("undefined", InferencePrecisionHint.UNDEFINED),
    ],
)
def test_update_batch_normalizes_precision_hint(cfg, raw, expected):
    ParseParams.update_batch(
        cfg, {"EngineConfig.openvino.inference_precision_hint": raw}
    )
    got = cfg.EngineConfig.openvino.inference_precision_hint
    assert isinstance(got, InferencePrecisionHint)
    assert got == expected
    assert got.value == expected.value


def test_update_batch_clears_precision_hint_with_none(cfg):
    ParseParams.update_batch(
        cfg, {"EngineConfig.openvino.inference_precision_hint": None}
    )
    assert cfg.EngineConfig.openvino.inference_precision_hint is None


def test_update_batch_rejects_invalid_precision_hint(cfg):
    with pytest.raises(ValueError):
        ParseParams.update_batch(
            cfg, {"EngineConfig.openvino.inference_precision_hint": "fp32"}
        )


# --- End-to-end regression guard: ParseParams -> CPUConfig ----------------------


def test_cpu_config_emits_raw_value_after_load(cfg):
    # Must be the literal "f32", never "InferencePrecisionHint.F32".
    config = CPUConfig(cfg.EngineConfig.openvino).get_config()
    assert config["INFERENCE_PRECISION_HINT"] == "f32"


def test_cpu_config_emits_raw_value_after_update_batch(cfg):
    ParseParams.update_batch(
        cfg, {"EngineConfig.openvino.inference_precision_hint": "BF16"}
    )
    config = CPUConfig(cfg.EngineConfig.openvino).get_config()
    assert config["INFERENCE_PRECISION_HINT"] == "bf16"


def test_cpu_config_omits_hint_when_cleared(cfg):
    ParseParams.update_batch(
        cfg, {"EngineConfig.openvino.inference_precision_hint": None}
    )
    config = CPUConfig(cfg.EngineConfig.openvino).get_config()
    assert "INFERENCE_PRECISION_HINT" not in config
