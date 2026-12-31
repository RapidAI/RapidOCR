# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from ctypes import string_at
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Tuple, Union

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
            label = f"cannot decode image file {img}"
            if is_url(str(img)):
                try:
                    with requests.get(img, stream=True, timeout=60) as response:
                        response.raise_for_status()
                        # Pillow reads raw stream, bypassing requests' content decoding.
                        response.raw.decode_content = True
                        return self._decode_image(response.raw, label)
                except requests.RequestException as e:
                    raise LoadImageError(
                        f"Failed to load image from URL {img}: {e}"
                    ) from e
            self.verify_exist(img)
            return self._decode_image(img, label)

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

        # The raw arrays of these modes hold palette indices, ink values,
        # padding bytes, premultiplied alpha, or non-RGB colour spaces,
        # not the pixels later steps expect.
        if img.mode == "P":
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        elif img.mode in ("PA", "RGBa"):
            img = img.convert("RGBA")
        elif img.mode == "La":
            img = img.convert("LA")
        elif img.mode in ("CMYK", "RGBX", "YCbCr", "HSV"):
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
    def cvt_two_to_three(
        img: np.ndarray, bg_color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """gray + alpha → BGR, composited on white by default (#782)."""
        if img.dtype != np.uint8:
            raise LoadImageError("Expected an 8-bit grayscale image with alpha")

        gray, alpha = cv2.split(img)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        chosen = LoadImage._normalize_bg_color(
            (255, 255, 255) if bg_color is None else bg_color
        )
        return LoadImage._blend_alpha_to_bgr(rgb, alpha, chosen)

    @staticmethod
    def cvt_four_to_three(
        img: np.ndarray, bg_color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """rgb + alpha → BGR; background comes from the most opaque pixels by default."""
        if img.dtype != np.uint8:
            raise LoadImageError("Expected an 8-bit RGBA image")

        rgb = img[:, :, :3]
        alpha = img[:, :, 3]
        chosen = LoadImage._normalize_bg_color(
            LoadImage._pick_rgba_background(rgb, alpha)
            if bg_color is None
            else bg_color
        )
        return LoadImage._blend_alpha_to_bgr(rgb, alpha, chosen)

    @staticmethod
    def _normalize_bg_color(bg_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
        try:
            normalized = tuple(int(c) for c in bg_color)
        except (TypeError, ValueError) as e:
            raise LoadImageError("bg_color must be a 3-tuple of ints") from e

        if len(normalized) != 3 or any(not 0 <= c <= 255 for c in normalized):
            raise LoadImageError("bg_color must be a 3-tuple of ints in 0..255")
        return normalized

    @staticmethod
    def _pick_rgba_background(
        rgb: np.ndarray, alpha: np.ndarray
    ) -> Tuple[int, int, int]:
        """Pick a contrasting background from the most opaque pixels.

        Low-alpha halos must not decide the background: a bright, faint halo
        would otherwise flip the whole image to black and erase dark text.
        Fully transparent images keep a white background.
        """
        max_alpha = int(alpha.max()) if alpha.size else 0
        if max_alpha == 0:
            return (255, 255, 255)

        pixels = rgb[alpha == max_alpha]
        luminance = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
        return (255, 255, 255) if luminance.mean() < 128 else (0, 0, 0)

    @staticmethod
    def _blend_alpha_to_bgr(
        rgb: np.ndarray, alpha: np.ndarray, bg_color: Tuple[int, int, int]
    ) -> np.ndarray:
        """Composite RGB + alpha onto bg_color and return BGR.

        Uses integer floor arithmetic so results do not depend on OpenCV's
        uint8 rounding in cv2.multiply (which differs across versions).
        """
        rgb_u16 = rgb.astype(np.uint16)
        alpha_u16 = alpha.astype(np.uint16)[..., None]
        bg_u16 = np.asarray(bg_color, dtype=np.uint16).reshape(1, 1, 3)

        foreground = (rgb_u16 * alpha_u16) // 255
        background = (bg_u16 * (255 - alpha_u16)) // 255
        blended = (foreground + background).astype(np.uint8)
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
