# -*- encoding: utf-8 -*-
"""Standalone offline converter: RapidOCR ONNX -> hosted Core ML .mlpackage (.zip).

Requires macOS 15+ with ``coremltools>=8.0`` and ``onnx>=1.16``
(``pip install "coremltools>=8.0" "onnx>=1.16"``).

Produces weight-sharing Multifunction ``.mlpackage`` bundles (macOS 15+) with
embedded RapidOCR metadata (``character``, static bucket shapes,
``in_graph_argmax``, and exact ``rec`` width-to-timestep lookup table) so
``CoreMLInferSession`` loads hosted models with zero runtime ``onnx``
dependency.

Examples:
    # Convert a single ONNX model to a hosted-ready .mlpackage.zip
    python tools/convert_onnx_to_coreml.py \
        --onnx models/PP-OCRv6_rec_small.onnx \
        --task rec \
        --out dist_coreml/PP-OCRv6_rec_small.mlpackage \
        --zip

    # Batch-convert official RapidOCR PP-OCRv6 (or v5 / v4) ONNX models
    python tools/convert_onnx_to_coreml.py \
        --preset ppocrv6 \
        --out-dir dist_coreml/PP-OCRv6 \
        --zip
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from rapidocr.inference_engine.base import FileInfo, InferSession
from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
from rapidocr.utils.log import logger
from rapidocr.utils.typings import (
    EngineType,
    LangCls,
    LangDet,
    LangRec,
    ModelType,
    OCRVersion,
    TaskType,
)
from tools.coreml_onnx_to_mil import build_multifunction_mlpackage

DEFAULT_DET_BUCKETS: List[Tuple[int, int]] = [
    (512, 512),
    (640, 640),
    (768, 512),
    (512, 768),
    (768, 768),
    (1024, 768),
    (768, 1024),
    (1280, 768),
    (768, 1280),
    (1280, 960),
    (960, 1280),
    (1280, 1280),
]
DEFAULT_REC_BATCH_BUCKETS: List[int] = [1, 6]
DEFAULT_REC_WIDTH_BUCKETS: List[int] = [
    96,
    160,
    224,
    288,
    352,
    448,
    544,
    640,
    800,
    960,
    1120,
    1280,
]
DEFAULT_CLS_BATCH_BUCKETS: List[int] = [1, 6]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _zip_mlpackage(pkg_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for child in sorted(p for p in pkg_dir.rglob("*") if p.is_file()):
            arcname = str(Path(pkg_dir.name) / child.relative_to(pkg_dir))
            zf.write(child, arcname=arcname)
    return zip_path


def default_shapes_for_task(
    task: str,
    cls_hw: Tuple[int, int] = (48, 192),
    rec_h: int = 48,
) -> List[Tuple[int, ...]]:
    if task == "det":
        return [(1, 3, hb, wb) for hb, wb in DEFAULT_DET_BUCKETS]
    if task == "rec":
        return [
            (nb, 3, rec_h, wb)
            for nb in DEFAULT_REC_BATCH_BUCKETS
            for wb in DEFAULT_REC_WIDTH_BUCKETS
        ]
    if task == "cls":
        return [(nb, 3, cls_hw[0], cls_hw[1]) for nb in DEFAULT_CLS_BATCH_BUCKETS]
    raise ValueError(f"Unsupported task: {task}")


def convert_one(
    onnx_path: Path,
    task: str,
    out_pkg: Path,
    *,
    precision: str = "fp16",
    in_graph_argmax: bool = True,
    dict_path: Optional[Path] = None,
    make_zip: bool = False,
    cls_hw: Tuple[int, int] = (48, 192),
    shapes: Optional[List[Tuple[int, ...]]] = None,
) -> Path:
    import onnx

    onnx_model = onnx.load(str(onnx_path))
    character: Optional[str] = None
    if dict_path is not None:
        character = dict_path.read_text(encoding="utf-8")

    bucket_shapes = (
        shapes if shapes is not None else default_shapes_for_task(task, cls_hw=cls_hw)
    )
    pkg = build_multifunction_mlpackage(
        onnx_model,
        bucket_shapes,
        out_pkg,
        task=task,
        precision=precision,
        in_graph_argmax=(task == "rec" and in_graph_argmax),
        character=character,
        source_onnx_name=onnx_path.name,
        source_onnx_sha256=_sha256_file(onnx_path),
    )
    pkg_mb = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
    print(
        f"[OK] {onnx_path.name} -> {pkg} ({len(bucket_shapes)} buckets, {pkg_mb:.2f} MB)"
    )

    if make_zip:
        zip_path = pkg.parent / f"{pkg.name}.zip"
        _zip_mlpackage(pkg, zip_path)
        sha = _sha256_file(zip_path)
        zip_mb = zip_path.stat().st_size / 1e6
        print(f"     ZIP: {zip_path.name} ({zip_mb:.2f} MB)  SHA256: {sha}")
        return zip_path
    return pkg


_PRESETS = {
    "ppocrv6": [
        (OCRVersion.PPOCRV6, TaskType.DET, LangDet.CH, ModelType.TINY, (48, 192)),
        (OCRVersion.PPOCRV6, TaskType.DET, LangDet.CH, ModelType.SMALL, (48, 192)),
        (OCRVersion.PPOCRV6, TaskType.REC, LangRec.CH, ModelType.TINY, (48, 192)),
        (OCRVersion.PPOCRV6, TaskType.REC, LangRec.CH, ModelType.SMALL, (48, 192)),
    ],
    "ppocrv5": [
        (OCRVersion.PPOCRV5, TaskType.DET, LangDet.CH, ModelType.MOBILE, (80, 160)),
        (OCRVersion.PPOCRV5, TaskType.CLS, LangCls.CH, ModelType.MOBILE, (80, 160)),
        (OCRVersion.PPOCRV5, TaskType.REC, LangRec.CH, ModelType.MOBILE, (80, 160)),
    ],
    "ppocrv4": [
        (OCRVersion.PPOCRV4, TaskType.DET, LangDet.CH, ModelType.MOBILE, (48, 192)),
        (OCRVersion.PPOCRV4, TaskType.CLS, LangCls.CH, ModelType.MOBILE, (48, 192)),
        (OCRVersion.PPOCRV4, TaskType.REC, LangRec.CH, ModelType.MOBILE, (48, 192)),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert RapidOCR ONNX models to hosted Core ML .mlpackage bundles."
    )
    parser.add_argument("--onnx", type=Path, help="Path to a single .onnx model")
    parser.add_argument(
        "--task", choices=["det", "cls", "rec"], help="Task type for --onnx"
    )
    parser.add_argument("--out", type=Path, help="Output .mlpackage path for --onnx")
    parser.add_argument(
        "--dict-path",
        type=Path,
        default=None,
        help="Optional character dictionary file (overrides ONNX embedded character)",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(_PRESETS),
        help="Batch-convert an official RapidOCR model preset",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("coreml_models"),
        help="Output directory for --preset mode",
    )
    parser.add_argument(
        "--onnx-cache-dir",
        type=Path,
        default=Path("coreml_onnx_cache"),
        help="Download cache for source ONNX models in --preset mode",
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "fp32"],
        default="fp16",
        help="Compute precision",
    )
    parser.add_argument(
        "--no-in-graph-argmax",
        action="store_true",
        help="Disable in-graph argmax+reduce_max for rec models",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Also create a .mlpackage.zip archive and print its SHA256",
    )
    args = parser.parse_args()

    if args.onnx is not None:
        if not args.task or not args.out:
            parser.error("--onnx requires both --task and --out")
        convert_one(
            args.onnx,
            args.task,
            args.out,
            precision=args.precision,
            in_graph_argmax=not args.no_in_graph_argmax,
            dict_path=args.dict_path,
            make_zip=args.zip,
        )
        return

    if args.preset:
        args.onnx_cache_dir.mkdir(parents=True, exist_ok=True)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for ver, task, lang, mt, cls_hw in _PRESETS[args.preset]:
            info = InferSession.get_model_url(
                FileInfo(EngineType.ONNXRUNTIME, ver, task, lang, mt)
            )
            onnx_p = args.onnx_cache_dir / Path(info["model_dir"]).name
            DownloadFile.run(
                DownloadFileInput(
                    file_url=info["model_dir"],
                    sha256=info["SHA256"],
                    save_path=onnx_p,
                    logger=logger,
                )
            )
            out_pkg = args.out_dir / f"{onnx_p.stem}.mlpackage"
            convert_one(
                onnx_p,
                task.value,
                out_pkg,
                precision=args.precision,
                in_graph_argmax=not args.no_in_graph_argmax,
                make_zip=args.zip,
                cls_hw=cls_hw,
            )
        return

    parser.error("Provide either --onnx or --preset")


if __name__ == "__main__":
    main()
