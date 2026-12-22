# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import hashlib
import importlib
from pathlib import Path
from sys import platform
from typing import Any, List, Optional, Tuple, Union
from unicodedata import bidirectional
from urllib.parse import urlparse

import cv2
import numpy as np


def validate_rtl_dependency():
    try:
        from bidi.algorithm import get_display  # noqa: F401
    except ImportError as exc:
        raise ModuleNotFoundError(
            "RTL recognition requires the optional dependency 'python-bidi'. "
            "Install it with: pip install 'rapidocr[rtl]'"
        ) from exc


def reorder_bidi_for_display(
    texts: Tuple[Union[str, bytes], ...],
) -> Tuple[Union[str, bytes], ...]:
    validate_rtl_dependency()

    from bidi.algorithm import get_display  # noqa: F401

    return tuple([get_display(text) for text in texts])


# Two stand-in characters for each bidi class found in recognized text.
BIDI_MARKERS = {
    "L": "ab",
    "R": "\u05d0\u05d1",
    "AL": "\u0628\u062a",
    "AN": "\u0660\u0661",
    "EN": "01",
    "ES": "+-",
    "ET": "#$",
    "CS": ",.",
    "NSM": "\u064b\u064c",
    "ON": "!&",
    "WS": " \u2003",
}


def get_bidi_positions(text: str) -> Optional[List[int]]:
    """Where reorder_bidi_for_display moves each character of text.

    python-bidi only looks at the bidi class of a character (0.5.x also pairs brackets,
    so it is excluded in pyproject.toml). Each pass writes one
    bit of every character's index with the two markers of its class, so reading the
    markers back from the reordered text gives the index that ended up there.
    """
    markers = [BIDI_MARKERS.get(bidirectional(char)) for char in text]
    if None in markers:
        return None

    passes = tuple(
        "".join(pair[i >> bit & 1] for i, pair in enumerate(markers))
        for bit in range(len(text).bit_length())
    )
    ones = {pair[1] for pair in BIDI_MARKERS.values()}
    sources = [0] * len(text)
    for bit, reordered in enumerate(reorder_bidi_for_display(passes)):
        for position, char in enumerate(reordered):
            sources[position] |= (char in ones) << bit

    positions = [0] * len(text)
    for position, source in enumerate(sources):
        positions[source] = position
    return positions


def filter_by_indices(
    data: Union[np.ndarray, List[Any], Tuple[Any]],
    indices: Union[np.ndarray, List[int], Tuple[int, ...]],
) -> Union[np.ndarray, List[Any], Tuple[Any]]:
    if isinstance(data, np.ndarray):
        return data[indices]

    if isinstance(data, (list, tuple)):
        return [data[i] for i in indices]

    raise TypeError(f"Unsupported data type: {type(data)}")


def mkdir(dir_path):
    Path(dir_path).mkdir(parents=True, exist_ok=True)


def quads_to_rect_bbox(bbox: np.ndarray) -> Tuple[float, float, float, float]:
    if bbox.ndim != 3:
        raise ValueError("bbox shape must be 3")

    if bbox.shape[1] != 4 and bbox.shape[2] != 2:
        raise ValueError("bbox shape must be (N, 4, 2)")

    all_x, all_y = (bbox[:, :, 0].flatten(), bbox[:, :, 1].flatten())
    x_min, y_min = np.min(all_x), np.min(all_y)
    x_max, y_max = np.max(all_x), np.max(all_y)
    return float(x_min), float(y_min), float(x_max), float(y_max)


def is_chinese_char(ch: str) -> bool:
    return (
        "\u4e00" <= ch <= "\u9fff"  # 汉字
        or "\u3000" <= ch <= "\u303f"  # CJK 标点（如 。 、 “” 《》 ……）
        or "\uff00" <= ch <= "\uffef"  # 全角符号（如 ，．！？【】）
    )


def has_chinese_char(text: str) -> bool:
    return any(is_chinese_char(ch) for ch in text)


def get_file_sha256(file_path: Union[str, Path], chunk_size: int = 65536) -> str:
    with open(file_path, "rb") as file:
        sha_signature = hashlib.sha256()
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            sha_signature.update(chunk)

    return sha_signature.hexdigest()


def save_img(save_path: Union[str, Path], img: np.ndarray):
    if not Path(save_path).parent.exists():
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    if platform.startswith("win32"):
        cv2.imencode(Path(save_path).suffix, img)[1].tofile(str(save_path))
        return

    cv2.imwrite(str(save_path), img)


def is_url(url: str) -> bool:
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except Exception as e:
        return False


def import_package(name, package=None):
    try:
        module = importlib.import_module(name, package=package)
        return module
    except ModuleNotFoundError:
        return None
