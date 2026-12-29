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
from rapidocr.ch_ppocr_cls.main import TextClassifier

tests_dir = root_dir / "tests" / "test_files"
img_path = tests_dir / "ch_en_num.jpg"


@mark.parametrize("version", [OCRVersion.PPOCRV4, OCRVersion.PPOCRV5])
def test_cls_batches_by_aspect_ratio(monkeypatch, version):
    batches = []

    def session(batch):
        assert batch.flags.c_contiguous
        batches.append(batch)
        return np.tile([[1.0, 0.0]], (len(batch), 1))

    monkeypatch.setattr(
        "rapidocr.ch_ppocr_cls.main.get_engine", lambda _: lambda cfg: session
    )
    classifier = TextClassifier(
        OmegaConf.create(
            {
                "ocr_version": version,
                "engine_type": EngineType.ONNXRUNTIME,
                "cls_batch_num": 2,
                "cls_thresh": 0.9,
                "label_list": ["0", "180"],
            }
        )
    )
    images = [np.full((20, w, 3), w, dtype=np.uint8) for w in (40, 160, 16)]
    result = classifier(images)

    assert len(batches) == 2
    for batch, indices in zip(batches, ([2, 0], [1])):
        expected = np.stack([classifier.resize_norm_img(images[i]) for i in indices])
        assert batch.dtype == np.float32
        np.testing.assert_array_equal(batch, expected)
    for actual, original in zip(result.img_list, images):
        np.testing.assert_array_equal(actual, original)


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
