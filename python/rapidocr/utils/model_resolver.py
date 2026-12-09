# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional, Union

from omegaconf import OmegaConf

from .typings import ModelType, OCRVersion, TaskType

MODEL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "default_models.yaml"
_MODEL_CONFIG = OmegaConf.load(MODEL_CONFIG_PATH)
MODEL_ROUTES = _MODEL_CONFIG.get("model_routes", {})


def load_lang_mapping(lang_mapping: Dict[str, Any]) -> Dict[str, Any]:
    flat_map = {}
    for main_code, info in lang_mapping.items():
        cn = info["cn"]
        en = info["en"]
        aliases = info.get("aliases", [])

        if main_code in flat_map:
            raise ValueError(f"Duplicate definition for main code {main_code}!")

        flat_map[main_code] = {"cn": cn, "en": en}

        for alias in aliases:
            if alias in flat_map:
                raise ValueError(f"Conflict: alias {alias} already exists!")

            flat_map[alias] = {"cn": cn, "en": en}
    return flat_map


LANG_MAPPING = load_lang_mapping(_MODEL_CONFIG.get("lang_mapping", {}))


def route_to_model_key(
    task_type: TaskType,
    ocr_version: OCRVersion,
    lang_type: Union[Enum, str],
    model_type: ModelType,
) -> str:
    task_cfg = _get_task_config(task_type, ocr_version)
    if task_cfg is None:
        _raise_unsupported(task_type, ocr_version, None)

    lang_type = normalize_lang(lang_type)
    lang = _get_aliases(task_cfg, ocr_version).get(lang_type, lang_type)

    routes = task_cfg.get(model_type.value)
    if routes is None:
        _raise_unsupported(task_type, ocr_version, model_type)

    for route in routes:
        supported_langs = route.get("supported_langs", [])
        if lang in supported_langs:
            return route["model_key"]

    supported_langs = [
        f"{x} ({LANG_MAPPING.get(x, {}).get('en', x)})" for x in _supported(routes)
    ]
    raise ValueError(
        f"Unsupported {task_type.value}.lang_type={lang!r} for {ocr_version.value} {model_type.value} model. "
        f"Supported languages: {', '.join(supported_langs)}"
    )


def list_supported_langs(
    task_type: TaskType, ocr_version: OCRVersion, model_type: Optional[ModelType] = None
) -> List[str]:
    task_cfg = _get_task_config(task_type, ocr_version)
    if task_cfg is None:
        return []

    if model_type is not None:
        return _supported(task_cfg.get(model_type.value))

    values = set()
    for key, routes in task_cfg.items():
        if key != "aliases":
            values.update(_supported(routes))

    return sorted(values)


def normalize_lang(lang_type: Union[Enum, str]) -> str:
    value = lang_type.value if isinstance(lang_type, Enum) else lang_type
    return str(value).strip().lower()


def _get_task_config(task_type: TaskType, ocr_version: OCRVersion) -> Any:
    version_cfg = MODEL_ROUTES.get(ocr_version.value)
    return version_cfg.get(task_type.value) if version_cfg else None


def _raise_unsupported(
    task_type: TaskType,
    ocr_version: OCRVersion,
    model_type: Optional[ModelType],
) -> NoReturn:
    version_cfg = MODEL_ROUTES.get(ocr_version.value)
    if version_cfg is None:
        versions = ", ".join(
            key for key in MODEL_ROUTES if key not in ("_defs", "aliases")
        )
        raise ValueError(
            f"Unsupported ocr_version={ocr_version.value} for {task_type.value}. "
            f"Supported versions: {versions}"
        )

    if model_type is None:
        tasks = ", ".join(
            key for key in version_cfg if key not in ("_defs", "aliases")
        )
        raise ValueError(
            f"Unsupported {task_type.value} for {ocr_version.value}. "
            f"Supported tasks: {tasks}"
        )

    task_cfg = version_cfg.get(task_type.value) or {}
    model_types = ", ".join(key for key in task_cfg if key != "aliases")
    raise ValueError(
        f"Unsupported {task_type.value}.model_type={model_type.value!r} for {ocr_version.value}. "
        f"Supported model types: {model_types}"
    )


def _get_aliases(task_cfg: Any, ocr_version: OCRVersion) -> Dict[str, str]:
    version_cfg = MODEL_ROUTES.get(ocr_version.value)
    aliases = dict((version_cfg or {}).get("aliases", {}) or {})
    aliases.update(dict((task_cfg or {}).get("aliases", {}) or {}))
    return aliases


def _supported(routes: Any) -> List[str]:
    values = set()
    for route in routes or []:
        supported_langs = route.get("supported_langs", [])
        values.update(str(x) for x in supported_langs)
    return sorted(values)
