"""Shared helpers for the test suite."""

import builtins
import importlib.util
import sys
import types
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_FILES_DIR = PROJECT_ROOT / "tests" / "test_files"
CONFIG_PATH = PROJECT_ROOT / "rapidocr" / "config.yaml"
DEFAULT_MODELS_PATH = PROJECT_ROOT / "rapidocr" / "default_models.yaml"


class AttrDict(dict):
    """Dict with attribute access, used to stand in for DictConfig."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


def to_attr_dict(obj):
    if isinstance(obj, dict):
        return AttrDict({k: to_attr_dict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_attr_dict(v) for v in obj]
    return obj


def to_plain_dict(obj):
    if isinstance(obj, dict):
        return {k: to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_dict(v) for v in obj]
    return obj


def module_unavailable(name: str) -> bool:
    return name not in sys.modules and importlib.util.find_spec(name) is None


def install_missing_runtime_stubs(monkeypatch):
    """Stub optional runtime deps so unit tests can import rapidocr in isolation."""
    if module_unavailable("cv2"):
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))

    if module_unavailable("colorlog"):
        colorlog_mod = types.ModuleType("colorlog")

        class ColoredFormatter:
            def __init__(self, *args, **kwargs):
                pass

        colorlog_mod.ColoredFormatter = ColoredFormatter
        monkeypatch.setitem(sys.modules, "colorlog", colorlog_mod)

    if module_unavailable("omegaconf"):
        omegaconf_mod = types.ModuleType("omegaconf")

        class OmegaConf:
            @staticmethod
            def load(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    return to_attr_dict(yaml.safe_load(f))

            @staticmethod
            def to_container(cfg):
                return to_plain_dict(cfg)

            @staticmethod
            def update(cfg, key, value):
                parts = key.split(".")
                cur = cfg
                for part in parts[:-1]:
                    cur = cur[part]
                cur[parts[-1]] = value

            @staticmethod
            def select(cfg, key):
                cur = cfg
                for part in key.split("."):
                    if not isinstance(cur, dict) or part not in cur:
                        return None
                    cur = cur[part]
                return cur

        omegaconf_mod.DictConfig = AttrDict
        omegaconf_mod.OmegaConf = OmegaConf
        monkeypatch.setitem(sys.modules, "omegaconf", omegaconf_mod)

    if module_unavailable("pyclipper"):
        monkeypatch.setitem(sys.modules, "pyclipper", types.ModuleType("pyclipper"))

    if module_unavailable("shapely"):
        shapely_mod = types.ModuleType("shapely")
        geom_mod = types.ModuleType("shapely.geometry")
        geom_mod.Polygon = object
        shapely_mod.geometry = geom_mod
        monkeypatch.setitem(sys.modules, "shapely", shapely_mod)
        monkeypatch.setitem(sys.modules, "shapely.geometry", geom_mod)


def install_fake_bidi(monkeypatch, get_display=None):
    """Inject a fake ``bidi`` package into ``sys.modules``."""
    bidi_module = types.ModuleType("bidi")
    algorithm_module = types.ModuleType("bidi.algorithm")
    algorithm_module.get_display = get_display or (lambda text: text[::-1])
    bidi_module.algorithm = algorithm_module
    monkeypatch.setitem(sys.modules, "bidi", bidi_module)
    monkeypatch.setitem(sys.modules, "bidi.algorithm", algorithm_module)


def block_bidi_import(monkeypatch):
    """Make any ``import bidi...`` fail, even if the package is installed."""
    original_import = builtins.__import__

    def missing_bidi(name, *args, **kwargs):
        if name.startswith("bidi"):
            raise ModuleNotFoundError("No module named 'bidi'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_bidi)
