# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from pytest import mark

root_dir = Path(__file__).resolve().parent.parent

from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
from rapidocr.ch_ppocr_cls import main as classifier_module

tests_dir = root_dir / "tests" / "test_files"
img_path = tests_dir / "ch_en_num.jpg"


@mark.parametrize(
    "engine_type",
    [
        EngineType.ONNXRUNTIME,
        EngineType.PADDLE,
        EngineType.OPENVINO,
        EngineType.MNN,
    ],
)
def test_ppocrv5_cls_mobile(engine_type):
    engine = RapidOCR(
        params={
            "Cls.ocr_version": OCRVersion.PPOCRV5,
            "Cls.model_type": ModelType.MOBILE,
            "Cls.engine_type": engine_type,
        }
    )
    img_path = tests_dir / "text_cls.jpg"
    result = engine(img_path, use_det=False, use_cls=True, use_rec=False)

    assert result.cls_res is not None
    assert result.cls_res[0][0] == "180"


def test_ppocrv5_cls_server():
    engine = RapidOCR(
        params={
            "Cls.ocr_version": OCRVersion.PPOCRV5,
            "Cls.model_type": ModelType.SERVER,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
        }
    )
    img_path = tests_dir / "text_cls.jpg"
    result = engine(img_path, use_det=False, use_cls=True, use_rec=False)

    assert result.cls_res is not None
    assert result.cls_res[0][0] == "180"


def test_ppocrv4_cls_keeps_context_for_moderately_wide_line(monkeypatch):
    monkeypatch.setattr(classifier_module, "get_engine", lambda _: lambda _: None)
    classifier = classifier_module.TextClassifier(
        OmegaConf.create(
            {
                "engine_type": EngineType.ONNXRUNTIME,
                "ocr_version": OCRVersion.PPOCRV4,
                "cls_batch_num": 1,
                "cls_thresh": 0.9,
                "label_list": ["0", "180"],
            }
        )
    )
    _, height, width = classifier.cls_image_shape
    line = np.zeros((height, 2 * width, 3), dtype=np.uint8)
    line[:, : width // 2] = 255
    line[:, -width // 2 :] = 255

    normalized = classifier.resize_norm_img(line)

    np.testing.assert_array_equal(normalized[:, :, 0], 1)
    np.testing.assert_array_equal(normalized[:, :, -1], 1)
    np.testing.assert_array_equal(normalized[:, :, width // 2], -1)


def test_ppocrv4_cls_long_line():
    # A long line used to be squeezed into the 192x48 input of the v2.0 model,
    # which then missed that it was upside down (#744). Pinned to PP-OCRv4 so
    # that a change of the default classifier cannot bypass the crop.
    engine = RapidOCR(params={"Cls.ocr_version": OCRVersion.PPOCRV4})
    img = cv2.imread(str(tests_dir / "test_letterbox_like.jpg"))
    thresh = engine.cfg.Cls.cls_thresh

    result = engine(img, use_det=False, use_cls=True, use_rec=False)
    label, score = result.cls_res[0]
    assert not ("180" in label and score > thresh)

    rotated = cv2.rotate(img, cv2.ROTATE_180)
    result = engine(rotated, use_det=False, use_cls=True, use_rec=False)
    label, score = result.cls_res[0]
    assert "180" in label and score > thresh
