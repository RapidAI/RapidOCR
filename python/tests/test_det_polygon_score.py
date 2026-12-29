import cv2
import numpy as np
import pytest

from rapidocr.ch_ppocr_det.utils import DBPostProcess


@pytest.mark.parametrize(
    "vertices",
    [
        [(3.2, 2.7), (8.8, 1.5), (9.1, 6.0), (4.5, 7.9)],
        [(-3.6, 1), (6, -1), (14, 6), (0, 11)],
        [(2, 2), (6, 2), (6, 4), (4, 4), (4, 7), (2, 7)],
        [(11, 9), (13, 9), (13, 12), (11, 12)],
        [(15, 3), (17, 3), (17, 4), (15, 4)],
    ],
)
def test_polygon_scores_match_full_bitmap_mask(vertices):
    bitmap = np.arange(120, dtype=np.float32).reshape(10, 12) / 120
    box = np.array(vertices, dtype=np.float32)
    contour = box.astype(np.int32).reshape(-1, 1, 2)
    # OpenCV requires contiguous vertices even when the input is a strided view.
    strided = np.repeat(contour, 2, axis=0)[::2]
    original_box, original_contour = box.copy(), contour.copy()
    mask = np.zeros(bitmap.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [contour], 1)
    expected = cv2.mean(bitmap, mask)[0]

    postprocess = DBPostProcess()
    assert postprocess.box_score_fast(bitmap, box) == pytest.approx(expected)
    assert postprocess.box_score_slow(bitmap, contour) == pytest.approx(expected)
    assert postprocess.box_score_slow(bitmap, strided) == pytest.approx(expected)
    np.testing.assert_array_equal(box, original_box)
    np.testing.assert_array_equal(contour, original_contour)
