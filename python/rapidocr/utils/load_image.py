# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from ctypes import string_at
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

from .utils import is_url

root_dir = Path(__file__).resolve().parent


class MemoryImage:
    def __init__(self, address: int, length: int):
        self.address = address
        self.length = length


class RawMemoryImage:
    """Metadata needed to read an uncompressed pixel buffer by address."""

    def __init__(
        self,
        address: int,
        length: int,
        width: int,
        height: int,
        pixel_format: str = "BGRA",
        stride: Optional[int] = None,
        bottom_up: bool = False,
    ):
        self.address = address
        self.length = length
        self.width = width
        self.height = height
        self.pixel_format = pixel_format
        self.stride = stride
        self.bottom_up = bottom_up


InputType = Union[
    str, np.ndarray, bytes, Path, Image.Image, MemoryImage, RawMemoryImage
]
_NEEDS_RGB_TO_BGR_INPUTS = (str, Path, bytes, Image.Image)


class LoadImage:
    def __init__(self):
        pass

    def __call__(self, img: InputType) -> np.ndarray:
        if not isinstance(img, InputType.__args__):
            raise LoadImageError(
                f"The img type {type(img)} does not in {InputType.__args__}"
            )

        needs_rgb_to_bgr = isinstance(img, _NEEDS_RGB_TO_BGR_INPUTS)
        return self.convert_img(self.load_img(img), needs_rgb_to_bgr=needs_rgb_to_bgr)

    def load_img(self, img: InputType) -> np.ndarray:
        if isinstance(img, (str, Path)):
            if is_url(str(img)):
                source = requests.get(img, stream=True, timeout=60).raw
            else:
                self.verify_exist(img)
                source = img
            return self._decode_image(source, f"cannot decode image file {img}")

        if isinstance(img, bytes):
            return self._decode_image(BytesIO(img), "cannot decode image from bytes")

        if isinstance(img, np.ndarray):
            return img

        if isinstance(img, Image.Image):
            return self._decode_image(img, "cannot decode image from PIL.Image")

        if isinstance(img, MemoryImage):
            return self.load_memory_image(img)

        if isinstance(img, RawMemoryImage):
            try:
                return self.load_raw_memory_image(img)
            except Exception as e:
                raise LoadImageError(f"RawMemoryImage loading failed: {e}") from e

        raise LoadImageError(f"{type(img)} is not supported!")

    def _decode_image(self, source: Any, label: str) -> np.ndarray:
        """Decode a PIL-readable source into an RGB-ordered ndarray."""
        try:
            opened = source if isinstance(source, Image.Image) else Image.open(source)
            return self.img_to_ndarray(self.exif_transpose(opened))
        except Exception as e:
            raise LoadImageError(f"{label}: {e}") from e

    @staticmethod
    def verify_exist(file_path: Union[str, Path]):
        if not Path(file_path).exists():
            raise LoadImageError(f"{file_path} does not exist.")

    @staticmethod
    def exif_transpose(img: Image.Image) -> Image.Image:
        try:
            img_corrected = ImageOps.exif_transpose(img)
            if img_corrected is None:
                return img
            return img_corrected
        except Exception:
            return img

    def img_to_ndarray(self, img: Image.Image) -> np.ndarray:
        if img.mode == "1":
            img = img.convert("L")
            return np.array(img)

        # The raw arrays of these modes hold palette indices or ink values,
        # not the colours later steps expect.
        if img.mode == "P":
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        elif img.mode == "CMYK":
            img = img.convert("RGB")
        return np.array(img)

    def convert_img(
        self, img: np.ndarray, needs_rgb_to_bgr: bool = False
    ) -> np.ndarray:
        if isinstance(needs_rgb_to_bgr, type):  # 兼容旧调用方传类型对象
            needs_rgb_to_bgr = issubclass(
                needs_rgb_to_bgr, (str, Path, bytes, Image.Image)
            )

        if img.dtype.kind == "u" and img.dtype.itemsize == 2:
            img = self.uint16_to_uint8(img)

        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        if img.ndim == 3:
            channel = img.shape[2]
            if channel == 1:
                return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            if channel == 2:
                return self.cvt_two_to_three(img)

            if channel == 3:
                if needs_rgb_to_bgr:
                    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                return img

            if channel == 4:
                return self.cvt_four_to_three(img)

            raise LoadImageError(
                f"The channel({channel}) of the img is not in [1, 2, 3, 4]"
            )

        raise LoadImageError(f"The ndim({img.ndim}) of the img is not in [2, 3]")

    @staticmethod
    def uint16_to_uint8(img: np.ndarray) -> np.ndarray:
        """Convert unsigned 16-bit images to 8-bit for OCR.

        16-bit images (PIL mode I;16, cv2.IMREAD_UNCHANGED) can hold values
        up to 65535, but the models expect 0-255. Values are scaled by the
        image maximum, not by a fixed 65535, so 12-bit data in a 16-bit
        container keeps its contrast. Full-range data maps exactly
        (v * 257 -> v), but an image whose brightest pixel is below 65535 is
        stretched: the result differs from cv2.imread(..., IMREAD_COLOR),
        which keeps the high byte. Arrays already within 0-255 are only cast.

        The maximum is taken over all channels, alpha included. If color and
        alpha use different effective bit depths, both are scaled by that
        single maximum; scale them separately before calling this helper if
        that is not wanted.
        """
        max_val = int(img.max()) if img.size else 0
        if max_val <= 255:
            return img.astype(np.uint8)
        img = img.astype(np.uint32) * 255 + max_val // 2
        return (img // max_val).astype(np.uint8)

    @staticmethod
    def cvt_two_to_three(img: np.ndarray) -> np.ndarray:
        """gray + alpha → BGR"""
        if img.dtype != np.uint8:
            raise LoadImageError("Expected an 8-bit grayscale image with alpha")
        gray, alpha = cv2.split(img)
        foreground = cv2.multiply(gray, alpha, scale=1 / 255)
        blended = cv2.add(foreground, cv2.bitwise_not(alpha))
        return cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def cvt_four_to_three(img: np.ndarray) -> np.ndarray:
        """自动调整背景颜色，以增强文字对比度"""

        rgb = img[:, :, :3]  # shape (H, W, 3)
        alpha = img[:, :, 3]  # shape (H, W)

        # 获取非透明区域的 RGB 像素
        mask = alpha > 0
        non_transparent_rgb = rgb[mask]  # shape (N, 3)
        if non_transparent_rgb.size == 0:
            # 全透明图像：默认用白色背景
            bg_color = (255, 255, 255)
        else:
            # 使用加权灰度公式计算亮度均值
            # luminance = 0.299*R + 0.587*G + 0.114*B
            r, g, b = (
                non_transparent_rgb[:, 0],
                non_transparent_rgb[:, 1],
                non_transparent_rgb[:, 2],
            )
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            avg_luminance = np.mean(luminance)

            # 根据平均亮度选择高对比度背景
            bg_color = (255, 255, 255) if avg_luminance < 128 else (0, 0, 0)

        # 构建背景图像
        background = np.full_like(rgb, bg_color, dtype=np.uint8)

        # 合成：前景 = rgb * (alpha/255), 背景 = bg * (1 - alpha/255)
        alpha_norm = alpha.astype(np.float32) / 255.0
        foreground_blend = rgb.astype(np.float32) * alpha_norm[..., None]
        background_blend = background.astype(np.float32) * (1.0 - alpha_norm)[..., None]

        blended = (foreground_blend + background_blend).astype(np.uint8)

        return cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)

    def load_memory_image(self, img: MemoryImage) -> np.ndarray:
        if img.address <= 0 or img.length <= 0:
            raise LoadImageError(
                "MemoryImage loading failed: invalid memory address or length"
            )

        encoded = string_at(img.address, img.length)
        decoded = self._decode_image(BytesIO(encoded), "MemoryImage loading failed")
        return self.convert_img(decoded, needs_rgb_to_bgr=True)

    @staticmethod
    def load_raw_memory_image(img: RawMemoryImage) -> np.ndarray:
        if img.address <= 0 or img.length <= 0:
            raise LoadImageError("invalid memory address or length")
        if img.width <= 0 or img.height <= 0:
            raise LoadImageError("width and height must be positive")

        pixel_format = str(img.pixel_format).upper()
        channels_by_format = {
            "GRAY": 1,
            "GRAY8": 1,
            "BGR": 3,
            "BGR24": 3,
            "RGB": 3,
            "RGB24": 3,
            "BGRA": 4,
            "BGRA32": 4,
            "BGRX": 4,
            "RGBA": 4,
            "RGBA32": 4,
            "RGBX": 4,
        }
        channels = channels_by_format.get(pixel_format)
        if channels is None:
            supported = ", ".join(channels_by_format)
            raise LoadImageError(
                f"unsupported pixel format {img.pixel_format!r}; supported: {supported}"
            )

        row_bytes = img.width * channels
        stride = row_bytes if img.stride is None else img.stride
        if stride < row_bytes:
            raise LoadImageError(
                f"stride ({stride}) is smaller than row size ({row_bytes})"
            )

        required_length = stride * img.height
        if img.length < required_length:
            raise LoadImageError(
                f"buffer is too small: need {required_length} bytes, got {img.length}"
            )

        raw = string_at(img.address, required_length)
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(img.height, stride)
        pixels = rows[:, :row_bytes]
        if channels == 1:
            pixels = pixels.reshape(img.height, img.width)
        else:
            pixels = pixels.reshape(img.height, img.width, channels)

        if img.bottom_up:
            pixels = pixels[::-1]

        if pixel_format in {"GRAY", "GRAY8"}:
            return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
        if pixel_format in {"RGB", "RGB24"}:
            return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        if pixel_format in {"BGRA", "BGRA32", "BGRX"}:
            return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
        if pixel_format in {"RGBA", "RGBA32", "RGBX"}:
            return cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
        return np.ascontiguousarray(pixels)


class LoadImageError(Exception):
    pass
