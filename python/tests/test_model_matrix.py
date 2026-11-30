# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from pathlib import Path

from tools.generate_model_matrix import OUTPUT_PATH, render_model_matrix

DOC_PATH = Path(__file__).resolve().parents[2] / "docs" / "model_matrix.md"


def test_committed_matrix_is_in_sync():
    assert DOC_PATH.read_text(encoding="utf-8") == render_model_matrix()


def test_output_path_points_at_committed_doc():
    assert OUTPUT_PATH == DOC_PATH
