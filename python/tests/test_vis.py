# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

root_dir = Path(__file__).resolve().parent.parent

from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.utils import vis_res

tests_dir = root_dir / "tests" / "test_files"
img_path = tests_dir / "ch_en_num.jpg"


@pytest.fixture()
def engine():
    engine = RapidOCR()
    return engine


def test_vis_only_det(engine):
    img_path = tests_dir / "ch_en_num.jpg"
    result = engine(img_path, use_det=True, use_cls=False, use_rec=False)
    vis_img = result.vis()
    assert vis_img.shape[2] == 3


def test_vis_only_det_preserves_original_image_after_resize(engine):
    img = cv2.imread(str(tests_dir / "ch_en_num.jpg"))
    big_img = cv2.resize(img, None, fx=6, fy=6)
    ori_copy = big_img.copy()

    result = engine(big_img, use_det=True, use_cls=False, use_rec=False)
    vis_img = result.vis()

    assert result.boxes is not None and len(result.boxes) > 0
    assert result.img.shape == big_img.shape
    assert vis_img.shape == big_img.shape
    assert np.array_equal(big_img, ori_copy)
    assert not np.array_equal(vis_img, ori_copy)


def test_vis_only_det_preserves_original_image_after_padding(engine):
    crop = cv2.imread(str(tests_dir / "text_rec.jpg"))
    h, w = crop.shape[:2]
    wide_img = np.full((h, max(w, h * 10), 3), 255, dtype=np.uint8)
    wide_img[:, :w] = crop
    ori_copy = wide_img.copy()

    result = engine(wide_img, use_det=True, use_cls=False, use_rec=False)
    vis_img = result.vis()

    assert result.boxes is not None and len(result.boxes) > 0
    assert result.img.shape == wide_img.shape
    assert vis_img.shape == wide_img.shape
    assert np.array_equal(wide_img, ori_copy)
    assert not np.array_equal(vis_img, ori_copy)


def test_draw_dt_boxes_does_not_mutate_input_array():
    img = np.full((100, 200, 3), 255, dtype=np.uint8)
    ori_copy = img.copy()
    boxes = np.array([[[10, 10], [100, 10], [100, 50], [10, 50]]], dtype=np.float32)

    vis_img = vis_res.VisRes().draw_dt_boxes(img, boxes, [0.95])

    assert np.array_equal(img, ori_copy)
    assert not np.array_equal(vis_img, ori_copy)


def test_vis_only_rec(engine):
    img_path = tests_dir / "text_rec.jpg"
    result = engine(img_path, use_det=False, use_cls=False, use_rec=True)
    vis_img = result.vis()
    assert vis_img.shape[2] == 3


def test_vis_only_cls(engine):
    img_path = tests_dir / "text_rec.jpg"
    result = engine(img_path, use_det=False, use_cls=True, use_rec=False)
    vis_img = result.vis()
    assert vis_img.shape[2] == 3


def test_vis_det_cls_rec(engine):
    img_path = tests_dir / "ch_en_num.jpg"
    result = engine(img_path, use_det=True, use_cls=True, use_rec=True)
    vis_img = result.vis()
    assert vis_img.shape[2] == 3


ARABIC_TEXT = "امروز هوا خوبه"


def ink_box(img):
    return ImageOps.invert(img.convert("L")).getbbox()


def test_vis_draws_rtl_text_with_khatt(monkeypatch):
    khatt = pytest.importorskip("khatt")
    drawn = []
    draw_text = khatt.draw_text

    def spy(img, xy, txt, **kwargs):
        drawn.append(txt)
        return draw_text(img, xy, txt, **kwargs)

    monkeypatch.setattr(vis_res.khatt, "draw_text", spy)
    engine = RapidOCR(
        params={
            "Rec.lang_type": LangRec.ARABIC,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
        }
    )
    result = engine(
        tests_dir / "arabic.png", use_det=False, use_cls=False, use_rec=True
    )
    vis_img = result.vis()
    assert vis_img.shape[2] == 3
    assert drawn == list(result.txts)


def test_rtl_line_starts_at_the_right_edge_and_fits_its_box():
    pytest.importorskip("khatt")
    vis = vis_res.VisRes(lang_type=LangRec.ARABIC)
    img = Image.new("RGB", (300, 60), (255, 255, 255))
    box = [[20, 10], [280, 10], [280, 50], [20, 50]]
    vis.draw_line(img, ImageDraw.Draw(img), box, ARABIC_TEXT, 40)

    left, top, right, bottom = ink_box(img)
    assert right == 280
    assert left >= 20 and top >= 10 and bottom <= 50


def test_rtl_line_shrinks_below_10px_to_fit_a_small_box():
    pytest.importorskip("khatt")
    vis = vis_res.VisRes(lang_type=LangRec.ARABIC)
    img = Image.new("RGB", (100, 30), (255, 255, 255))
    box = [[20, 10], [60, 10], [60, 18], [20, 18]]
    vis.draw_line(img, ImageDraw.Draw(img), box, ARABIC_TEXT, 10)

    left, top, right, bottom = ink_box(img)
    assert left >= 20 and right <= 60 and top >= 10 and bottom <= 18


def test_ltr_line_is_drawn_by_pillow(monkeypatch):
    pytest.importorskip("khatt")
    monkeypatch.setattr(
        vis_res.khatt, "draw_text", lambda *args, **kwargs: pytest.fail("khatt used")
    )
    vis = vis_res.VisRes()
    img = Image.new("RGB", (300, 60), (255, 255, 255))
    vis.draw_line(
        img,
        ImageDraw.Draw(img),
        [[20, 10], [280, 10], [280, 50], [20, 50]],
        "Hello",
        32,
    )
    assert ink_box(img) is not None


def test_rtl_line_without_khatt_is_drawn_by_pillow(monkeypatch):
    monkeypatch.setattr(vis_res, "khatt", None)
    vis = vis_res.VisRes(lang_type=LangRec.ARABIC)
    img = Image.new("RGB", (300, 60), (255, 255, 255))
    vis.draw_line(
        img,
        ImageDraw.Draw(img),
        [[20, 10], [280, 10], [280, 50], [20, 50]],
        ARABIC_TEXT,
        32,
    )
    assert ink_box(img)[0] >= 20
