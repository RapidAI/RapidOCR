# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import time
from typing import Any, Dict

import numpy as np

from rapidocr.inference_engine.base import get_engine

from .utils import DBPostProcess, DetPreProcess, TextDetOutput

# Share of the shorter box's height two boxes must have in common to be one line.
_LINE_MIN_Y_OVERLAP = 0.5
# Share of the narrower box's width above which boxes are stacked, not side by side.
_LINE_MAX_X_OVERLAP = 0.5


class TextDetector:
    def __init__(self, cfg: Dict[str, Any]):
        self.limit_side_len = cfg.get("limit_side_len")
        self.limit_type = cfg.get("limit_type")
        self.mean = cfg.get("mean")
        self.std = cfg.get("std")
        self.preprocess_op = None

        post_process = {
            "thresh": cfg.get("thresh", 0.3),
            "box_thresh": cfg.get("box_thresh", 0.5),
            "max_candidates": cfg.get("max_candidates", 1000),
            "unclip_ratio": cfg.get("unclip_ratio", 1.6),
            "use_dilation": cfg.get("use_dilation", True),
            "score_mode": cfg.get("score_mode", "fast"),
        }
        self.postprocess_op = DBPostProcess(**post_process)

        self.session = get_engine(cfg.engine_type)(cfg)

    def __call__(self, img: np.ndarray) -> TextDetOutput:
        start_time = time.perf_counter()

        if img is None:
            raise ValueError("img is None")

        ori_img_shape = img.shape[0], img.shape[1]
        self.preprocess_op = self.get_preprocess()
        prepro_img = self.preprocess_op(img)
        if prepro_img is None:
            return TextDetOutput()

        preds = self.session(prepro_img)
        boxes, scores = self.postprocess_op(preds, ori_img_shape)
        if len(boxes) < 1:
            return TextDetOutput()

        boxes = self.sorted_boxes(boxes)
        elapse = time.perf_counter() - start_time
        return TextDetOutput(img, boxes, scores, elapse=elapse)

    def get_preprocess(self) -> DetPreProcess:
        return DetPreProcess(self.limit_side_len, self.limit_type, self.mean, self.std)

    @staticmethod
    def sorted_boxes(dt_boxes: np.ndarray) -> np.ndarray:
        """Sort boxes into text lines, top to bottom, then left to right."""
        if len(dt_boxes) == 0:
            return dt_boxes

        # Rotate the coordinates by the page tilt so that lines are level.
        slope = TextDetector.estimate_slope(dt_boxes)
        xs = dt_boxes[:, :, 0] + slope * dt_boxes[:, :, 1]
        ys = dt_boxes[:, :, 1] - slope * dt_boxes[:, :, 0]

        # Plain lists: indexing single numpy elements in the loop is slow.
        left, right = xs.min(axis=1).tolist(), xs.max(axis=1).tolist()
        top, bottom = ys[:, :2].mean(axis=1).tolist(), ys[:, 2:].mean(axis=1).tolist()

        def overlap(start, end, i, j):
            """Shared length of two boxes along an axis, relative to the shorter."""
            shared = min(end[i], end[j]) - max(start[i], start[j])
            return shared / max(min(end[i] - start[i], end[j] - start[j]), 1e-6)

        def level(i, j):
            return overlap(top, bottom, i, j) > _LINE_MIN_Y_OVERLAP

        def stacked(i, j):
            return overlap(left, right, i, j) > _LINE_MAX_X_OVERLAP and not level(i, j)

        lines = []
        for cur in np.argsort(ys.mean(axis=1), kind="stable").tolist():
            if (
                lines
                and level(cur, lines[-1][-1])
                and not any(stacked(cur, other) for other in lines[-1])
            ):
                lines[-1].append(cur)
            else:
                lines.append([cur])

        order = [i for line in lines for i in sorted(line, key=left.__getitem__)]
        return dt_boxes[order]

    @staticmethod
    def estimate_slope(dt_boxes: np.ndarray) -> float:
        """Slope of the text, as the median over the boxes weighted by width."""
        # Average of the top and bottom edges, both pointing right.
        edges = (dt_boxes[:, 1] - dt_boxes[:, 0] + dt_boxes[:, 2] - dt_boxes[:, 3]) / 2
        heights = np.linalg.norm(dt_boxes[:, 3] - dt_boxes[:, 0], axis=1)

        # A box taller than wide says nothing about the direction of the text.
        edges = edges[edges[:, 0] > heights]
        if len(edges) == 0:
            return 0.0

        slopes = edges[:, 1] / edges[:, 0]
        order = np.argsort(slopes)
        weights = np.cumsum(edges[order, 0])
        return float(slopes[order][np.searchsorted(weights, weights[-1] / 2)])
