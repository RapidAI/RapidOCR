# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path

import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent

from rapidocr import RapidOCR
from rapidocr.utils.to_markdown import ToMarkdown

tests_dir = root_dir / "tests" / "test_files"
img_path = tests_dir / "ch_en_num.jpg"


@pytest.fixture()
def engine():
    engine = RapidOCR()
    return engine


def test_to_json(engine):
    result = engine(img_path)

    assert result.txts is not None
    result_json = result.to_json()
    assert result_json[0]["txt"] == "正品促销"


def test_to_markdown(engine):
    result = engine(img_path)

    assert result.txts is not None

    result_markdown = result.to_markdown()
    assert len(result_markdown.split("\n")) == 11


@pytest.mark.parametrize(
    "left, right, expected",
    [
        ("Hello", "World", "Hello World"),
        ("Hello,", "World", "Hello, World"),
        ("Hello ", "World", "Hello World"),
        ("¥", "5.8", "¥5.8"),
        ("你好", "世界", "你好世界"),
        ("カタ", "カナ", "カタカナ"),
        ("总价", "42", "总价42"),
    ],
)
def test_to_markdown_overlapping_boxes(left, right, expected):
    # Detected boxes are padded, so the boxes of neighboring words can overlap
    boxes = np.array(
        [
            [[10, 10], [122, 10], [122, 40], [10, 40]],
            [[108, 10], [220, 10], [220, 40], [108, 40]],
        ],
        dtype=float,
    )

    assert ToMarkdown.to(boxes, (left, right)) == expected
