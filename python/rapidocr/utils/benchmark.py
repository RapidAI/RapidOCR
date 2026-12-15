# -*- encoding: utf-8 -*-
import importlib
import os
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from ..ch_ppocr_cls.utils import TextClsOutput
from ..ch_ppocr_det.utils import TextDetOutput
from ..ch_ppocr_rec.typings import TextRecOutput
from .load_image import LoadImage

STAGE_NAMES = ("det", "cls", "rec")
ENGINE_MODULES = {
    "onnxruntime": "onnxruntime",
    "openvino": "openvino",
    "paddle": "paddle",
    "torch": "torch",
    "tensorrt": "tensorrt",
    "mnn": "MNN",
}
# A partial pipeline returns its one stage's output, which has `elapse` only.
PARTIAL_OUTPUT_STAGES = {
    TextDetOutput: "det",
    TextClsOutput: "cls",
    TextRecOutput: "rec",
}


@dataclass
class ImageBenchmark:
    name: str
    height: int
    width: int
    num_txts: int = 0
    total_ms: List[float] = field(default_factory=list)
    stage_ms: Dict[str, List[float]] = field(default_factory=dict)


def run_benchmark(
    ocr_engine: Callable[[np.ndarray], Any],
    img_paths: Sequence[Union[str, Path]],
    warmup: int = 2,
    runs: int = 10,
) -> List[ImageBenchmark]:
    """Time the OCR engine on each image.

    Each image is decoded once before timing, so the numbers cover inference
    only, not file reading or downloading. The first ``warmup`` calls per
    image are not timed. At least one is required, because the first call
    also loads the models.
    """
    if warmup < 1:
        raise ValueError("warmup must be >= 1")
    if runs < 1:
        raise ValueError("runs must be >= 1")

    load_img = LoadImage()
    results: List[ImageBenchmark] = []
    for img_path in img_paths:
        img = load_img(img_path)

        for _ in range(warmup):
            ocr_engine(img)

        bench = ImageBenchmark(
            name=Path(str(img_path)).name, height=img.shape[0], width=img.shape[1]
        )
        for _ in range(runs):
            start = time.perf_counter()
            output = ocr_engine(img)
            bench.total_ms.append((time.perf_counter() - start) * 1000)

            for stage, elapse in get_stage_elapses(output).items():
                bench.stage_ms.setdefault(stage, []).append(elapse * 1000)

        txts = getattr(output, "txts", None)
        bench.num_txts = len(txts) if txts else 0
        results.append(bench)
    return results


def get_stage_elapses(output: Any) -> Dict[str, float]:
    """Seconds per executed stage, for full and partial pipeline outputs."""
    stage = PARTIAL_OUTPUT_STAGES.get(type(output))
    if stage is not None:
        pairs = [(stage, output.elapse)]
    else:
        pairs = zip(STAGE_NAMES, getattr(output, "elapse_list", None) or [])
    return {name: elapse for name, elapse in pairs if isinstance(elapse, float)}


def get_env_info(cfg: Optional[Any] = None) -> Dict[str, str]:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": str(os.cpu_count()),
    }
    if cfg is None:
        return info

    engines = []
    for stage in STAGE_NAMES:
        stage_cfg = cfg.get(stage.capitalize())
        if stage_cfg is None or not cfg.Global.get(f"use_{stage}", True):
            continue

        engine = str(getattr(stage_cfg.engine_type, "value", stage_cfg.engine_type))
        if engine not in engines:
            engines.append(engine)
        info[stage] = " ".join(
            str(getattr(v, "value", v))
            for v in (engine, stage_cfg.ocr_version, stage_cfg.model_type)
        )

    for engine in engines:
        try:
            module = importlib.import_module(ENGINE_MODULES.get(engine, engine))
            info[engine] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            info[engine] = "not installed"
    return info


def format_report(
    results: Sequence[ImageBenchmark],
    env_info: Optional[Dict[str, str]] = None,
    warmup: int = 2,
    runs: int = 10,
) -> str:
    lines = ["RapidOCR benchmark", ""]
    for key, value in (env_info or {}).items():
        lines.append(f"{key:<12}{value}")
    lines.append(f"{'runs':<12}{runs} per image, after {warmup} warm-up run(s)")
    lines.append("")

    header = (
        f"{'image':<24}{'size':>11}{'lines':>7}"
        f"{'mean':>9}{'median':>9}{'min':>9}{'det':>9}{'cls':>9}{'rec':>9}"
    )
    lines.append(header + "   (ms)")
    lines.append("-" * len(header))

    for bench in results:
        stage_cols = "".join(
            f"{statistics.mean(bench.stage_ms[s]):>9.1f}"
            if bench.stage_ms.get(s)
            else f"{'-':>9}"
            for s in STAGE_NAMES
        )
        lines.append(
            f"{bench.name[:23]:<24}"
            f"{f'{bench.width}x{bench.height}':>11}"
            f"{bench.num_txts:>7}"
            f"{statistics.mean(bench.total_ms):>9.1f}"
            f"{statistics.median(bench.total_ms):>9.1f}"
            f"{min(bench.total_ms):>9.1f}"
            f"{stage_cols}"
        )

    lines.append("")
    lines.append("mean/median/min: whole call, incl. pre- and post-processing")
    lines.append("det/cls/rec: mean per stage; '-' = stage off or no text found")
    return "\n".join(lines)
