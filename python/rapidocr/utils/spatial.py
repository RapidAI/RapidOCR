from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .to_markdown import ToMarkdown


class ToSpatialMetadata:
    """Export RapidOCR outputs as deterministic, JSON-serializable spatial metadata.

    Mirrors ``ToJSON`` and ``ToMarkdown`` conventions while reusing
    ``ToMarkdown``'s adaptive height-relative line grouping heuristic.
    """

    @classmethod
    def to(
        cls,
        boxes: np.ndarray,
        txts: Sequence[str],
        scores: Sequence[float],
        img_shape: Optional[Tuple[int, ...]] = None,
        word_results: Optional[Sequence[Any]] = None,
        scale: int = 1000,
    ) -> Dict[str, Any]:
        """Build a structured spatial metadata dictionary.

        Args:
            boxes: Array of 4-point polygons with shape ``(N, 4, 2)``.
            txts: Sequence of recognized text strings of length ``N``.
            scores: Sequence of recognition confidence scores of length ``N``.
            img_shape: Original image shape ``(height, width, ...)``. If omitted,
                dimensions are inferred from the max box coordinates.
            word_results: Optional per-line word results from ``RapidOCROutput``.
            scale: Coordinate normalization scale (e.g., ``1000`` for integer
                ``[0..1000]`` boxes, or ``1`` for float ``[0.0..1.0]`` boxes).

        Returns:
            JSON-serializable dict with ``image_size``, ``scale``, ``telemetry``,
            and reading-order-sorted ``blocks``.
        """
        if boxes is None or txts is None or scores is None or len(boxes) == 0:
            return {
                "image_size": {"width": 0, "height": 0},
                "scale": scale,
                "telemetry": {
                    "num_lines": 0,
                    "num_blocks": 0,
                    "mean_score": 0.0,
                    "min_score": 0.0,
                },
                "blocks": [],
            }

        img_h, img_w = cls._resolve_image_size(boxes, img_shape)
        has_words = cls._has_valid_words(word_results, len(boxes))

        items = []
        for idx, (box, txt, score) in enumerate(zip(boxes, txts, scores)):
            arr = np.asarray(box, dtype=np.float64)
            props = ToMarkdown.get_box_properties(arr)
            line_words = word_results[idx] if has_words else None
            items.append(
                {
                    "text": txt,
                    "score": float(score),
                    "props": props,
                    "raw_words": line_words,
                }
            )

        lines = cls._group_into_lines(items)

        blocks: List[Dict[str, Any]] = []
        reading_order = 0
        for line_id, line in enumerate(lines):
            line["items"].sort(key=lambda item: item["props"]["left"])
            for item in line["items"]:
                props = item["props"]
                bbox_px = [
                    int(round(props["left"])),
                    int(round(props["top"])),
                    int(round(props["right"])),
                    int(round(props["bottom"])),
                ]
                bbox_norm = cls.normalize_bbox(
                    props["left"],
                    props["top"],
                    props["right"],
                    props["bottom"],
                    img_w,
                    img_h,
                    scale=scale,
                )
                words = cls._format_words(item["raw_words"], img_w, img_h, scale)
                blocks.append(
                    {
                        "reading_order": reading_order,
                        "line_id": line_id,
                        "text": item["text"],
                        "score": round(item["score"], 5),
                        "bbox_px": bbox_px,
                        "bbox_norm": bbox_norm,
                        "words": words,
                    }
                )
                reading_order += 1

        score_vals = [float(s) for s in scores]
        return {
            "image_size": {"width": img_w, "height": img_h},
            "scale": scale,
            "telemetry": {
                "num_lines": len(lines),
                "num_blocks": len(blocks),
                "mean_score": round(float(np.mean(score_vals)), 5),
                "min_score": round(float(np.min(score_vals)), 5),
            },
            "blocks": blocks,
        }

    @staticmethod
    def _resolve_image_size(
        boxes: np.ndarray, img_shape: Optional[Tuple[int, ...]]
    ) -> Tuple[int, int]:
        if img_shape is not None and len(img_shape) >= 2:
            return int(img_shape[0]), int(img_shape[1])

        arr = np.asarray(boxes, dtype=np.float64)
        max_x = int(np.ceil(np.max(arr[:, :, 0])))
        max_y = int(np.ceil(np.max(arr[:, :, 1])))
        return max(max_y, 1), max(max_x, 1)

    @staticmethod
    def _group_into_lines(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        sorted_items = sorted(
            items, key=lambda item: (item["props"]["center_y"], item["props"]["left"])
        )
        lines: List[Dict[str, Any]] = []
        for item in sorted_items:
            matched_line = None
            for line in lines:
                if ToMarkdown.is_same_line(item["props"], line["props"]):
                    matched_line = line
                    break

            if matched_line is None:
                lines.append({"items": [item], "props": dict(item["props"])})
                continue

            matched_line["items"].append(item)
            matched_line["props"] = ToMarkdown.merge_props(
                matched_line["props"], item["props"]
            )

        lines.sort(key=lambda line: (line["props"]["top"], line["props"]["left"]))
        return lines

    @staticmethod
    def normalize_bbox(
        left: float,
        top: float,
        right: float,
        bottom: float,
        img_w: int,
        img_h: int,
        scale: int = 1000,
    ) -> List[Union[int, float]]:
        """Normalize an axis-aligned bbox into ``[0, scale]`` and clamp bounds."""
        safe_w = max(float(img_w), 1.0)
        safe_h = max(float(img_h), 1.0)

        x0 = min(max(left / safe_w, 0.0), 1.0) * scale
        y0 = min(max(top / safe_h, 0.0), 1.0) * scale
        x1 = min(max(right / safe_w, 0.0), 1.0) * scale
        y1 = min(max(bottom / safe_h, 0.0), 1.0) * scale

        if scale == 1:
            return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]
        return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]

    @staticmethod
    def _has_valid_words(
        word_results: Optional[Sequence[Any]], expected_len: int
    ) -> bool:
        if not word_results or len(word_results) != expected_len:
            return False
        first = word_results[0]
        if (
            isinstance(first, tuple)
            and len(first) == 3
            and isinstance(first[0], str)
            and first[2] is None
        ):
            return False
        return True

    @classmethod
    def _format_words(
        cls,
        raw_words: Optional[Sequence[Any]],
        img_w: int,
        img_h: int,
        scale: int,
    ) -> List[Dict[str, Any]]:
        if not raw_words:
            return []

        formatted = []
        for word_item in raw_words:
            if (
                not isinstance(word_item, (tuple, list))
                or len(word_item) != 3
                or word_item[2] is None
            ):
                continue
            w_txt, w_score, w_box = word_item
            w_arr = np.asarray(w_box, dtype=np.float64)
            w_props = ToMarkdown.get_box_properties(w_arr)
            formatted.append(
                {
                    "text": w_txt,
                    "score": round(float(w_score), 5),
                    "bbox_px": [
                        int(round(w_props["left"])),
                        int(round(w_props["top"])),
                        int(round(w_props["right"])),
                        int(round(w_props["bottom"])),
                    ],
                    "bbox_norm": cls.normalize_bbox(
                        w_props["left"],
                        w_props["top"],
                        w_props["right"],
                        w_props["bottom"],
                        img_w,
                        img_h,
                        scale=scale,
                    ),
                }
            )
        return formatted
