import numpy as np
import pytest
from PIL import Image
from rapidocr.utils.load_image import LoadImage, LoadImageError


def test_grayscale_alpha_blends_with_white():
    img = Image.new("LA", (5, 1))
    img.putdata([(64, 0), (64, 128), (128, 128), (64, 255), (64, 1)])

    result = LoadImage()(img)

    white = Image.new("RGBA", img.size, "white")
    expected = Image.alpha_composite(white, img.convert("RGBA")).convert("RGB")
    np.testing.assert_array_equal(result, np.asarray(expected))


def test_rgba_background_ignores_semi_transparent_pixels():
    rgba = np.full((10, 10, 4), 255, dtype=np.uint8)
    rgba[..., :3] = (250, 250, 250)
    rgba[..., 3] = 10
    rgba[4:6, 4:6, :3] = (30, 30, 30)
    rgba[4:6, 4:6, 3] = 255

    result = LoadImage()(rgba)

    assert result[0, 0].tolist() == [254, 254, 254]  # white background
    assert result[4, 4].tolist() == [30, 30, 30]  # opaque dark text


def test_rgba_background_uses_most_opaque_pixels_without_opaque_data():
    rgba = np.full((10, 10, 4), 255, dtype=np.uint8)
    rgba[..., :3] = (250, 250, 250)
    rgba[..., 3] = 10
    rgba[4:6, 4:6, :3] = (30, 30, 30)
    rgba[4:6, 4:6, 3] = 128

    result = LoadImage()(rgba)

    assert result[0, 0].min() - result[4, 4].max() > 80


def test_rgba_bg_color_override():
    rgba = np.array([[[200, 200, 200, 128]]], dtype=np.uint8)

    default = LoadImage.cvt_four_to_three(rgba)
    overridden = LoadImage.cvt_four_to_three(rgba, bg_color=(255, 255, 255))

    assert default[0, 0, 0] == 100  # brightest alpha pixel is bright → black bg
    assert overridden[0, 0, 0] == 227


def test_bright_rgba_uses_black_background():
    rgba = np.array([[[255, 255, 255, 128]]], dtype=np.uint8)

    result = LoadImage()(rgba)

    assert result[0, 0].tolist() == [128, 128, 128]


@pytest.mark.parametrize("bg_color", [(255, 255), (0, 0, 0, 0), (0, 300, 0)])
def test_rgba_rejects_invalid_bg_color(bg_color):
    rgba = np.array([[[200, 200, 200, 128]]], dtype=np.uint8)

    with pytest.raises(LoadImageError, match="bg_color must be a 3-tuple"):
        LoadImage.cvt_four_to_three(rgba, bg_color=bg_color)


def test_rgba_rejects_non_uint8_input():
    rgba = np.array([[[200, 200, 200, 128]]], dtype=np.uint16)

    with pytest.raises(LoadImageError, match="Expected an 8-bit RGBA image"):
        LoadImage.cvt_four_to_three(rgba)
