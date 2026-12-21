# -*- encoding: utf-8 -*-
import numpy as np
import pytest
from rapidocr.ch_ppocr_det import TextDetector


def make_box(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


@pytest.mark.parametrize("degrees", [0, 2, -2, 5, -5])
def test_sorted_boxes_reads_tilted_page_row_by_row(degrees):
    rows = [
        make_box(col * 170, row * 30, 80, 18) for row in range(20) for col in range(5)
    ]
    angle = np.deg2rad(degrees)
    rotation = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )
    expected = np.round(np.array(rows) @ rotation).astype(np.float32)
    shuffled = np.random.default_rng(0).permutation(expected)

    np.testing.assert_array_equal(TextDetector.sorted_boxes(shuffled), expected)


def test_sorted_boxes_keeps_order_inside_staggered_columns():
    # The right column sits 8 px lower, so no two neighbouring boxes are 10 px
    # apart vertically. The x offsets are the jitter detection normally gives.
    jitter = [3, 1, 2, 0]
    left = [make_box(30 + dx, 30 + i * 17, 300, 14) for i, dx in enumerate(jitter)]
    right = [make_box(400 + dx, 38 + i * 17, 300, 14) for i, dx in enumerate(jitter)]

    result = TextDetector.sorted_boxes(np.array(left + right, dtype=np.float32))

    for column in (result[result[:, 0, 0] < 400], result[result[:, 0, 0] >= 400]):
        assert np.all(np.diff(column[:, 0, 1]) > 0)


def test_sorted_boxes_keeps_large_and_small_text_on_one_line():
    # Small text lined up with the bottom of the large text next to it.
    expected = np.array(
        [make_box(40, 64, 150, 16), make_box(240, 40, 300, 40)], dtype=np.float32
    )

    result = TextDetector.sorted_boxes(expected[::-1])

    np.testing.assert_array_equal(result, expected)


def test_sorted_boxes_is_not_misled_by_noise_boxes():
    # Detected in white_font_color_transparent.png: three pieces of one line, a
    # speck inside the first piece and a diagonal stroke at the end.
    expected = np.array(
        [
            [[352, 108], [667, 121], [655, 403], [340, 390]],
            [[566, 148], [590, 187], [566, 201], [543, 162]],
            [[608, 115], [888, 104], [899, 382], [619, 393]],
            [[828, 73], [1416, 89], [1406, 443], [818, 427]],
            [[1382, 341], [1475, 246], [1503, 273], [1410, 368]],
        ],
        dtype=np.float32,
    )

    result = TextDetector.sorted_boxes(expected[::-1])

    np.testing.assert_array_equal(result, expected)


def test_sorted_boxes_keeps_tight_lines_apart():
    # Boxes are taller than the line pitch, so neighbouring lines overlap.
    jitter = [4, 2, 3, 0]
    expected = np.array(
        [make_box(40 + dx, 40 + i * 24, 300, 42) for i, dx in enumerate(jitter)],
        dtype=np.float32,
    )

    result = TextDetector.sorted_boxes(expected[::-1])

    np.testing.assert_array_equal(result, expected)
