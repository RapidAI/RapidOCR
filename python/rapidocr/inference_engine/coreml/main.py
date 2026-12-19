# -*- encoding: utf-8 -*-
"""Core ML inference session for RapidOCR on macOS 15+ (Apple Silicon ANE + GPU)."""

import copy
import hashlib
import json
import os
import platform
import shutil
import stat
import sys
import tempfile
import threading
import traceback
import zipfile
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from ...utils.download_file import DownloadFile, DownloadFileInput
from ...utils.log import logger
from ...utils.typings import EngineType, TaskType
from ...utils.utils import mkdir
from ..base import FileInfo, InferSession

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

_CACHE_FORMAT_VERSION = "v3"
_META_FILENAME = "rapidocr_meta.json"
_SHARED_WEIGHT_FILENAME = "shared_weight.bin"
_MIN_MACOS_MAJOR = 15

_VALID_COMPUTE_UNITS = ("ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY")

_DET_TILE_OVERLAP = 384
_DET_TILE_MARGIN = 96
_REC_WINDOW_OVERLAP = 256
_REC_TIMESTEP_STRIDE = 8


def _import_coremltools():
    import coremltools as ct

    return ct


def _resolve_compute_units(cu_name: str):
    if cu_name not in _VALID_COMPUTE_UNITS:
        raise ValueError(
            f"Unsupported Core ML compute_units: {cu_name}. "
            f"Expected one of {sorted(_VALID_COMPUTE_UNITS)}."
        )
    ct = _import_coremltools()
    return getattr(ct.ComputeUnit, cu_name)


def _macos_major_version() -> int:
    ver = platform.mac_ver()[0]
    if not ver:
        return 0
    try:
        return int(ver.split(".")[0])
    except ValueError:
        return 0


def _is_apple_silicon() -> bool:
    return platform.machine().lower() in ("arm64", "aarch64")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Safely extract a zip archive, blocking path traversal and symlinks."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            mode = (member.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise CoreMLError(
                    f"Refusing symlink entry in Core ML archive: {member.filename}"
                )
            raw_name = member.filename.replace("\\", "/")
            if Path(raw_name).is_absolute() or raw_name.startswith("/"):
                raise CoreMLError(
                    f"Unsafe absolute path in Core ML archive: {member.filename}"
                )
            target_member = (extract_dir / raw_name).resolve()
            try:
                is_inside = target_member.is_relative_to(root_resolved)
            except AttributeError:  # pragma: no cover - Python < 3.9
                is_inside = os.path.commonpath(
                    [str(root_resolved), str(target_member)]
                ) == str(root_resolved)
            if not is_inside:
                raise CoreMLError(f"Unsafe path in Core ML archive: {member.filename}")
        zf.extractall(extract_dir)


def _shape_function_name(shape: Tuple[int, ...]) -> str:
    return "s_" + "x".join(str(int(d)) for d in shape)


def _fast_source_fingerprint(path: Path, length: int = 12) -> str:
    """Compute a fast cache fingerprint without hashing large model weights every run.

    ``Manifest.json`` is hashed by content rather than mtime so external tools
    updating its timestamp never trigger spurious cache misses.
    """
    h = hashlib.sha256()
    if path.is_dir():
        for child in sorted(p for p in path.rglob("*") if p.is_file()):
            if child.name.startswith("."):
                continue
            rel = str(child.relative_to(path))
            if child.name == "Manifest.json":
                h.update(f"{rel}:".encode("utf-8"))
                h.update(child.read_bytes())
                h.update(b"\n")
            else:
                st = child.stat()
                h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
    else:
        st = path.stat()
        h.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:length]


def _select_det_bucket(
    h: int, w: int, buckets: Sequence[Tuple[int, int]]
) -> Optional[Tuple[int, int]]:
    """Return the smallest preset (Hb, Wb) bucket fitting (h, w), or None."""
    candidates = [(hb, wb) for hb, wb in buckets if hb >= h and wb >= w]
    if candidates:
        return min(candidates, key=lambda pair: pair[0] * pair[1])
    return None


def _select_largest_det_tile(
    h: int, w: int, buckets: Sequence[Tuple[int, int]]
) -> Tuple[int, int]:
    """Select the best preset tile bucket for an oversized (h, w) det image."""
    h_fit = [(hb, wb) for hb, wb in buckets if hb >= h]
    if h_fit:
        return max(h_fit, key=lambda pair: (pair[1], -pair[0]))
    w_fit = [(hb, wb) for hb, wb in buckets if wb >= w]
    if w_fit:
        return max(w_fit, key=lambda pair: (pair[0], -pair[1]))
    return max(buckets, key=lambda pair: pair[0] * pair[1])


def _select_1d_bucket(val: int, buckets: Sequence[int]) -> int:
    """Select the smallest preset bucket >= val, clamped to max(buckets)."""
    ordered = sorted(int(b) for b in buckets)
    for b in ordered:
        if b >= val:
            return b
    return ordered[-1]


def _tile_starts(total: int, tile: int, overlap: int) -> List[int]:
    """Generate 1D tile start offsets covering [0, total) with overlap."""
    if total <= tile:
        return [0]
    step = max(1, tile - overlap)
    starts = list(range(0, total - tile, step))
    last = total - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _rec_window_starts(
    total: int,
    tile: int,
    overlap: int = _REC_WINDOW_OVERLAP,
    stride: int = _REC_TIMESTEP_STRIDE,
) -> List[int]:
    """Generate stride-aligned 1D window start offsets covering [0, total).

    Keeping every window start a multiple of ``stride`` (8 px for PP-OCR rec
    backbones) aligns window timestep grids to exact global timestep indices,
    eliminating phase shift and off-by-one timestep drift across seams.
    """
    if total <= tile:
        return [0]
    step = max(stride, ((tile - overlap) // stride) * stride)
    starts = list(range(0, total - tile + 1, step))
    if not starts:
        starts = [0]
    if starts[-1] + tile < total:
        last = ((total - tile + stride - 1) // stride) * stride
        if last > starts[-1]:
            starts.append(last)
    while len(starts) >= 3 and (starts[-3] + tile - starts[-1]) >= max(
        stride * 4, overlap // 2
    ):
        starts.pop(-2)
    return starts


def _stitch_rec_argmax_windows(
    windows: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    total_t: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stitch stride-aligned rec argmax windows using CTC blank-agreement seams.

    Each element of ``windows`` is ``(g0, idx_w, prob_w)`` where ``g0`` is the
    starting global timestep of that window and ``idx_w``/``prob_w`` have shape
    ``(n, t_w)``. For each sample in the batch, consecutive windows are joined
    at a timestep inside the overlap interior where both windows predict CTC
    blank (class 0), choosing the agreement point closest to the overlap
    midpoint so characters near a seam are neither split nor dropped.
    """
    n = int(windows[0][1].shape[0])
    out_idx = np.zeros((n, total_t), dtype=np.int64)
    out_prob = np.zeros((n, total_t), dtype=np.float32)

    num_w = len(windows)
    for b in range(n):
        cuts: List[int] = [0]
        for wi in range(num_w - 1):
            g0_a, idx_a, _ = windows[wi]
            g1_a = g0_a + int(idx_a.shape[1])
            g0_b, idx_b, _ = windows[wi + 1]
            ov_start = max(g0_b, cuts[-1])
            ov_end = min(g1_a, total_t)
            if ov_end <= ov_start:
                cuts.append(min(g1_a, total_t))
                continue

            mid = (ov_start + ov_end) // 2
            margin = min(4, (ov_end - ov_start) // 4)
            lo = ov_start + margin
            hi = max(lo + 1, ov_end - margin)
            best_g = mid
            best_dist = hi - lo + 1
            for g in range(lo, hi):
                if idx_a[b, g - g0_a] == 0 and idx_b[b, g - g0_b] == 0:
                    d = abs(g - mid)
                    if d < best_dist:
                        best_dist = d
                        best_g = g
            cuts.append(best_g)
        cuts.append(total_t)

        for wi, (g0, idx_w, prob_w) in enumerate(windows):
            c0 = cuts[wi]
            c1 = min(cuts[wi + 1], g0 + int(idx_w.shape[1]))
            if c1 > c0:
                out_idx[b, c0:c1] = idx_w[b, c0 - g0 : c1 - g0]
                out_prob[b, c0:c1] = prob_w[b, c0 - g0 : c1 - g0]

    return out_idx, out_prob


def _is_supported_coreml_model(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.endswith(".mlmodelc")
        or name.endswith(".mlcache")
        or name.endswith(".mlpackage")
        or name.endswith(".mlpackage.zip")
    )


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:  # pragma: no cover - Windows
        yield
        return
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_mlpackage_spec(pkg_path: Path):
    """Read a .mlpackage protobuf spec without mutating the source directory."""
    from coremltools.proto import Model_pb2

    model_file = pkg_path / "Data" / "com.apple.CoreML" / "model.mlmodel"
    if model_file.is_file():
        spec = Model_pb2.Model()
        spec.ParseFromString(model_file.read_bytes())
        return spec
    ct = _import_coremltools()
    return ct.utils.load_spec(str(pkg_path))


def _deduplicate_weight_file(
    weight_file: Path,
    shared_weight: Path,
    *,
    shared_sha256: Optional[str] = None,
) -> bool:
    """Replace a compiled bucket's weight.bin with a relative symlink if byte-identical.

    Verifies size and SHA-256 against ``shared_weight`` before replacing so a
    future Core ML compiler that transforms weights per bucket never gets
    silently corrupted. Returns True if replaced with a symlink/hardlink.
    """
    if not weight_file.is_file() or not shared_weight.is_file():
        return False
    if weight_file.stat().st_size != shared_weight.stat().st_size:
        logger.warning(
            f"Skipping weight deduplication for {weight_file.parent.parent.name}: "
            "compiled weight size differs from shared_weight.bin."
        )
        return False
    expected_sha = (
        shared_sha256 if shared_sha256 is not None else _sha256_file(shared_weight)
    )
    if _sha256_file(weight_file) != expected_sha:
        logger.warning(
            f"Skipping weight deduplication for {weight_file.parent.parent.name}: "
            "compiled weight SHA-256 differs from shared_weight.bin."
        )
        return False

    rel_target = os.path.relpath(shared_weight, start=weight_file.parent)
    try:
        weight_file.unlink()
        os.symlink(rel_target, weight_file)
        return True
    except OSError:
        try:
            if not weight_file.exists():
                os.link(shared_weight, weight_file)
                return True
        except OSError:
            if not weight_file.exists():
                shutil.copy2(shared_weight, weight_file)
    return False


def _atomic_install_dir(
    tmp_dir_src: Path,
    out_path: Path,
    *,
    force_rebuild: bool = False,
) -> Path:
    """Atomically install ``tmp_dir_src`` at ``out_path`` without breaking readers."""
    if out_path.exists():
        if not force_rebuild and (out_path / ".ready").exists():
            return out_path
        stale = out_path.parent / f".{out_path.name}.stale.{os.getpid()}"
        if stale.exists():
            shutil.rmtree(stale, ignore_errors=True)
        os.replace(str(out_path), str(stale))
        try:
            os.replace(str(tmp_dir_src), str(out_path))
        finally:
            shutil.rmtree(stale, ignore_errors=True)
    else:
        os.replace(str(tmp_dir_src), str(out_path))
    return out_path


def _compile_package_to_cache(
    src_path: Path,
    out_cache_path: Path,
    *,
    force_rebuild: bool = False,
) -> Path:
    """Compile a pre-converted .mlpackage (or .mlpackage.zip) into a fast local cache.

    Multifunction ``.mlpackage`` bundles are split into per-function single-shape
    ``.mlmodelc`` directories that share ONE ``shared_weight.bin`` via relative
    symlinks. This keeps disk usage identical to the original bundle while
    eliminating Core ML's O(num_functions) MIL re-parsing cost when loading
    individual buckets in a fresh process (~27 ms vs ~340 ms per bucket).

    Reads ``Data/com.apple.CoreML/model.mlmodel`` directly so read-only
    ``.mlpackage`` source directories are never modified.
    """
    ct = _import_coremltools()
    src_path = Path(src_path)
    out_cache_path = Path(out_cache_path)
    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{out_cache_path.name}.", dir=str(out_cache_path.parent)
        )
    )
    try:
        pkg_path = src_path
        if src_path.is_file() and src_path.suffix.lower() == ".zip":
            extract_dir = tmp_dir / "extracted"
            _safe_extract_zip(src_path, extract_dir)
            pkgs = list(extract_dir.glob("*.mlpackage"))
            if not pkgs:
                pkgs = list(extract_dir.rglob("*.mlpackage"))
            if not pkgs:
                raise CoreMLError(f"No .mlpackage directory found inside {src_path}")
            pkg_path = pkgs[0]

        spec = _read_mlpackage_spec(pkg_path)
        meta = dict(spec.description.metadata.userDefined)
        tmp_cache = tmp_dir / out_cache_path.name
        fn_names = list(spec.mlProgram.functions.keys())

        if len(fn_names) > 1:
            tmp_cache.mkdir(parents=True, exist_ok=True)
            weights_dir = pkg_path / "Data" / "com.apple.CoreML" / "weights"
            src_weight = weights_dir / "weight.bin"
            shared_weight = tmp_cache / _SHARED_WEIGHT_FILENAME
            shared_sha256: Optional[str] = None
            writable_weights_dir: Optional[Path] = None
            if src_weight.is_file():
                shutil.copyfile(src_weight, shared_weight)
                os.chmod(shared_weight, 0o644)
                shared_sha256 = _sha256_file(shared_weight)
                writable_weights_dir = tmp_dir / "weights"
                writable_weights_dir.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(shared_weight, writable_weights_dir / "weight.bin")
                except OSError:
                    shutil.copyfile(shared_weight, writable_weights_dir / "weight.bin")

            fn_desc_map = {fd.name: fd for fd in spec.description.functions}
            for fn_name in fn_names:
                single = copy.deepcopy(spec)
                fn_prog = copy.deepcopy(spec.mlProgram.functions[fn_name])
                single.mlProgram.functions.clear()
                single.mlProgram.functions["main"].CopyFrom(fn_prog)

                fd = fn_desc_map.get(fn_name)
                single.description.ClearField("functions")
                single.description.ClearField("defaultFunctionName")
                if fd is not None:
                    single.description.ClearField("input")
                    single.description.ClearField("output")
                    single.description.ClearField("state")
                    single.description.input.extend(fd.input)
                    single.description.output.extend(fd.output)
                    single.description.state.extend(fd.state)

                tmp_fn_pkg = tmp_dir / f"{fn_name}.mlpackage"
                ct.utils.save_spec(
                    single,
                    str(tmp_fn_pkg),
                    weights_dir=(
                        str(writable_weights_dir)
                        if writable_weights_dir is not None
                        else None
                    ),
                )
                fn_mlc = tmp_cache / f"{fn_name}.mlmodelc"
                ct.models.utils.compile_model(
                    str(tmp_fn_pkg), destination_path=str(fn_mlc)
                )
                shutil.rmtree(tmp_fn_pkg, ignore_errors=True)
                _deduplicate_weight_file(
                    fn_mlc / "weights" / "weight.bin",
                    shared_weight,
                    shared_sha256=shared_sha256,
                )

            ready_val = f"{_CACHE_FORMAT_VERSION}:split"
        else:
            ct.models.utils.compile_model(
                str(pkg_path), destination_path=str(tmp_cache)
            )
            ready_val = f"{_CACHE_FORMAT_VERSION}:single"

        (tmp_cache / _META_FILENAME).write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
        (tmp_cache / ".ready").write_text(ready_val, encoding="utf-8")
        return _atomic_install_dir(
            tmp_cache, out_cache_path, force_rebuild=force_rebuild
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class CoreMLInferSession(InferSession):
    """Native macOS 15+ Core ML inference session for hosted Multifunction models.

    Requires macOS 15+ and is designed for Apple Silicon (``arm64``) with Apple
    Neural Engine (ANE). Loads pre-converted ``.mlpackage``, ``.mlpackage.zip``,
    ``.mlcache``, or ``.mlmodelc`` models produced by
    ``python/tools/convert_onnx_to_coreml.py`` without any runtime ``onnx``
    dependency. ``.mlpackage`` / ``.zip`` bundles are compiled once into
    ``<cache_dir>/*.mlcache`` (splitting multifunction buckets into per-function
    ``.mlmodelc`` stubs sharing a verified symlinked ``shared_weight.bin``) and
    executed via ``CompiledMLModel`` so macOS's persistent ANE compilation cache
    is reused across processes.

    Note on first-run cost per machine: the very first time a bucket shape is
    executed on a given macOS installation, Apple's ANE compiler compiles and
    caches that bucket (~1 min total if all 24 ``rec`` buckets are exercised);
    subsequent runs and fresh processes reuse the persistent OS cache.

    Oversized inputs exceeding the preset static buckets are handled via
    overlapping 2D tiling (det), stride-aligned 1D sliding windowing with CTC
    blank-agreement seams (rec), and batch chunking without creating new cache
    entries.
    """

    def __init__(self, cfg: Dict[str, Any]):
        if sys.platform != "darwin":
            raise CoreMLError(
                f"CoreMLInferSession is only supported on macOS {_MIN_MACOS_MAJOR}+ "
                f"(Apple Silicon recommended; got platform '{sys.platform}')."
            )
        macos_ver = _macos_major_version()
        if macos_ver < _MIN_MACOS_MAJOR:
            raise CoreMLError(
                f"CoreMLInferSession requires macOS {_MIN_MACOS_MAJOR}+ "
                f"(Apple Silicon recommended; detected macOS "
                f"{platform.mac_ver()[0] or 'unknown'})."
            )
        if not _is_apple_silicon():
            logger.warning(
                f"CoreMLInferSession is optimized for Apple Silicon (arm64 / ANE), "
                f"but detected architecture '{platform.machine()}'. "
                "Core ML will fall back to CPU/GPU with lower performance."
            )

        self.cfg = cfg
        self.engine_cfg = cfg.get("engine_cfg", {}) or {}
        self.task_type: TaskType = cfg.task_type

        cu_name = str(self.engine_cfg.get("compute_units", "CPU_AND_NE")).upper()
        self.compute_units = _resolve_compute_units(cu_name)
        self.force_rebuild: bool = bool(self.engine_cfg.get("force_rebuild", False))
        self.max_cached_models: int = max(
            1, int(self.engine_cfg.get("max_cached_models", 32))
        )

        self.model_root_dir: Optional[Path] = None
        self.model_source_path: Path = self._resolve_model_source_path(cfg)
        self.cache_dir: Path = self._resolve_cache_dir(cfg)
        mkdir(self.cache_dir)

        self.det_buckets: List[Tuple[int, int]] = []
        self.rec_batch_buckets: List[int] = []
        self.rec_width_buckets: List[int] = []
        self.cls_batch_buckets: List[int] = []
        self.in_graph_argmax: bool = False
        self._shapes: List[Tuple[int, ...]] = []
        self._shapes_set: set = set()
        self._rec_widths_by_batch: Dict[int, List[int]] = {}
        self._w_to_t: Dict[int, int] = {}
        self._max_precomputed_w: int = 0
        self._metadata: Dict[str, str] = {}
        self._cache_path: Path = self._prepare_compiled_bundle()
        self._is_split_cache: bool = False
        self._load_bundle_metadata()

        self._lock = threading.Lock()
        self._models: "OrderedDict[Tuple[int, ...], Any]" = OrderedDict()

        # Persistent float32 input buffers per bucket shape.
        # Avoids per-call allocation and mitigates a known coremltools issue
        # (apple/coremltools#2829, merged upstream, unreleased in 9.0) where
        # libcoremlpython releases temporary input NumPy arrays from Core ML's
        # MLE5ExecutionStream.resetQueue without acquiring the Python GIL.
        # Keeping each buffer referenced on ``self`` prevents its refcount from
        # dropping to zero on the background queue (mitigation until an upstream
        # coremltools release containing #2829 is installed).
        self._input_buffers: Dict[
            Tuple[int, ...], Tuple[np.ndarray, Dict[str, np.ndarray]]
        ] = {}

        logger.info(
            f"Initialized CoreMLInferSession ({self.task_type.value}, "
            f"compute_units={cu_name}, buckets={len(self._shapes)}, "
            f"model={self.model_source_path.name})"
        )

    def _resolve_model_source_path(self, cfg: Dict[str, Any]) -> Path:
        model_path = cfg.get("model_path", None)
        if model_path is None:
            model_root_dir = cfg.get("model_root_dir", None)
            if model_root_dir is None:
                raise ValueError(
                    "Either model_path or model_root_dir must be provided in "
                    "the configuration."
                )
            self.model_root_dir = Path(model_root_dir)
            mkdir(self.model_root_dir)

            try:
                model_info = self.get_model_url(
                    FileInfo(
                        engine_type=EngineType.COREML,
                        ocr_version=cfg.ocr_version,
                        task_type=cfg.task_type,
                        lang_type=cfg.lang_type,
                        model_type=cfg.model_type,
                    )
                )
            except (ValueError, KeyError) as e:
                task_prefix = cfg.task_type.value.capitalize()
                raise CoreMLError(
                    f"No hosted Core ML model is registered in default_models.yaml for "
                    f"({cfg.ocr_version.value}, {cfg.task_type.value}, "
                    f"{cfg.lang_type.value}, {cfg.model_type.value}). "
                    f"Pass a pre-converted .mlpackage / .mlpackage.zip / .mlcache / "
                    f".mlmodelc via `{task_prefix}.model_path`, or convert an ONNX model "
                    "offline with `python tools/convert_onnx_to_coreml.py`."
                ) from e
            model_path = self.model_root_dir / Path(model_info["model_dir"]).name
            DownloadFile.run(
                DownloadFileInput(
                    file_url=model_info["model_dir"],
                    sha256=model_info["SHA256"],
                    save_path=model_path,
                    logger=logger,
                )
            )

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} does not exist.")
        if not _is_supported_coreml_model(model_path):
            raise CoreMLError(
                f"CoreMLInferSession only loads pre-converted Core ML models "
                f"(.mlpackage, .mlpackage.zip, .mlcache, or .mlmodelc), got "
                f"'{model_path.name}'. Convert ONNX models offline with "
                "`python tools/convert_onnx_to_coreml.py`."
            )
        return model_path

    def _resolve_cache_dir(self, cfg: Dict[str, Any]) -> Path:
        cache_dir = self.engine_cfg.get("cache_dir", None)
        if cache_dir is not None:
            return Path(cache_dir)
        if self.model_root_dir is not None:
            return self.model_root_dir / "coreml_cache"
        model_root_dir = cfg.get("model_root_dir", None)
        if model_root_dir is not None:
            return Path(model_root_dir) / "coreml_cache"
        return self.model_source_path.parent / "coreml_cache"

    def _prepare_compiled_bundle(self) -> Path:
        src = self.model_source_path
        lower_name = src.name.lower()
        if lower_name.endswith(".mlmodelc") or lower_name.endswith(".mlcache"):
            return src

        stem = src.name
        for suffix in (".mlpackage.zip", ".mlpackage"):
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)]
                break

        ct = _import_coremltools()
        ct_ver = str(getattr(ct, "__version__", "unknown")).replace(".", "_")
        fp = _fast_source_fingerprint(src)
        cache_path = (
            self.cache_dir / f"{stem}_{fp}_{_CACHE_FORMAT_VERSION}_ct{ct_ver}.mlcache"
        )
        ready = cache_path / ".ready"
        if ready.exists() and not self.force_rebuild:
            return cache_path

        lock_path = self.cache_dir / f".{cache_path.name}.lock"
        with _file_lock(lock_path):
            if ready.exists() and not self.force_rebuild:
                return cache_path
            logger.info(f"Compiling Core ML package {src.name} -> {cache_path.name}")
            _compile_package_to_cache(src, cache_path, force_rebuild=self.force_rebuild)
        return cache_path

    def _load_bundle_metadata(self) -> None:
        meta_file = self._cache_path / _META_FILENAME
        if not meta_file.exists():
            raise CoreMLError(
                f"Missing {_META_FILENAME} in {self._cache_path}. "
                "Please convert the model with `python tools/convert_onnx_to_coreml.py`."
            )
        raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        self._metadata = {str(k): str(v) for k, v in raw_meta.items()}

        if "rapidocr_buckets" not in self._metadata:
            raise CoreMLError(
                f"Missing 'rapidocr_buckets' metadata in {self._cache_path}."
            )
        self._shapes = [
            tuple(int(d) for d in s)
            for s in json.loads(self._metadata["rapidocr_buckets"])
        ]
        if not self._shapes:
            raise CoreMLError(f"Empty 'rapidocr_buckets' in {self._cache_path}.")
        self._shapes_set = set(self._shapes)

        first_fn_dir = (
            self._cache_path / f"{_shape_function_name(self._shapes[0])}.mlmodelc"
        )
        self._is_split_cache = first_fn_dir.is_dir()

        if self.task_type == TaskType.DET:
            self.det_buckets = sorted({(s[2], s[3]) for s in self._shapes})
        elif self.task_type == TaskType.REC:
            self.rec_batch_buckets = sorted({s[0] for s in self._shapes})
            self.rec_width_buckets = sorted({s[3] for s in self._shapes})
            self._rec_widths_by_batch = {
                nb: sorted({s[3] for s in self._shapes if s[0] == nb})
                for nb in self.rec_batch_buckets
            }
        elif self.task_type == TaskType.CLS:
            self.cls_batch_buckets = sorted({s[0] for s in self._shapes})

        self.in_graph_argmax = (
            self._metadata.get("rapidocr_in_graph_argmax", "false").lower() == "true"
        )
        if "rapidocr_rec_w_to_t" in self._metadata:
            w_map = json.loads(self._metadata["rapidocr_rec_w_to_t"])
            self._w_to_t = {int(k): int(v) for k, v in w_map.items()}
            self._max_precomputed_w = max(self._w_to_t) if self._w_to_t else 0

    def _exact_rec_timesteps(self, w: int) -> int:
        if w in self._w_to_t:
            return self._w_to_t[w]
        if self._w_to_t and w > self._max_precomputed_w:
            # Exact stride-8 shift invariance: t(w + 8) = t(w) + 1 across PP-OCRv4/v5/v6
            steps = (w - self._max_precomputed_w + _REC_TIMESTEP_STRIDE - 1) // (
                _REC_TIMESTEP_STRIDE
            )
            base_w = w - steps * _REC_TIMESTEP_STRIDE
            if base_w in self._w_to_t:
                return self._w_to_t[base_w] + steps
        return max(1, ((w + 1) // 2 + 1) // 2 // 2)

    def _get_or_load_function(self, static_shape: Tuple[int, ...]) -> Any:
        if static_shape not in self._shapes_set:
            raise CoreMLError(
                f"Requested bucket shape {static_shape} is not present in "
                f"{self._cache_path.name} (available: {self._shapes})."
            )
        with self._lock:
            if static_shape in self._models:
                self._models.move_to_end(static_shape)
                return self._models[static_shape]

            ct = _import_coremltools()
            fn_name = _shape_function_name(static_shape)
            if self._is_split_cache:
                mlmodel = ct.models.CompiledMLModel(
                    str(self._cache_path / f"{fn_name}.mlmodelc"),
                    compute_units=self.compute_units,
                )
            else:
                kwargs: Dict[str, Any] = {"compute_units": self.compute_units}
                if len(self._shapes) > 1:
                    kwargs["function_name"] = fn_name
                mlmodel = ct.models.CompiledMLModel(str(self._cache_path), **kwargs)

            self._models[static_shape] = mlmodel
            self._models.move_to_end(static_shape)
            while len(self._models) > self.max_cached_models:
                self._models.popitem(last=False)
            return mlmodel

    def _prepare_input_dict(
        self, arr: np.ndarray, target_shape: Tuple[int, ...]
    ) -> Dict[str, np.ndarray]:
        entry = self._input_buffers.get(target_shape)
        if entry is None:
            buf = np.zeros(target_shape, dtype=np.float32)
            entry = (buf, {"x": buf})
            self._input_buffers[target_shape] = entry
        buf, inp_dict = entry
        if tuple(arr.shape) == target_shape:
            np.copyto(buf, arr, casting="unsafe")
        else:
            buf.fill(0.0)
            slices = tuple(slice(0, int(d)) for d in arr.shape)
            buf[slices] = arr.astype(np.float32, copy=False)
        return inp_dict

    def _run_bucket_raw(
        self, arr: np.ndarray, bucket_shape: Tuple[int, ...]
    ) -> np.ndarray:
        mlmodel = self._get_or_load_function(bucket_shape)
        with self._lock:
            inp_dict = self._prepare_input_dict(arr, bucket_shape)
            raw = mlmodel.predict(inp_dict)["output"]
            return np.array(raw, dtype=np.float32, copy=True)

    def _run_bucket_argmax(
        self, arr: np.ndarray, bucket_shape: Tuple[int, ...]
    ) -> Tuple[np.ndarray, np.ndarray]:
        mlmodel = self._get_or_load_function(bucket_shape)
        with self._lock:
            inp_dict = self._prepare_input_dict(arr, bucket_shape)
            res = mlmodel.predict(inp_dict)
            idx = np.array(res["argmax_idx"], dtype=np.int64, copy=True)
            prob = np.array(res["max_prob"], dtype=np.float32, copy=True)
            return idx, prob

    def _predict_det(self, input_content: np.ndarray) -> np.ndarray:
        n, c, h, w = (int(d) for d in input_content.shape)
        if n > 1:
            return np.concatenate(
                [self._predict_det(input_content[i : i + 1]) for i in range(n)],
                axis=0,
            )

        bucket = _select_det_bucket(h, w, self.det_buckets)
        if bucket is not None:
            hb, wb = bucket
            out = self._run_bucket_raw(input_content, (1, c, hb, wb))
            return np.ascontiguousarray(out[:, :, :h, :w])

        # Oversized image: 2D overlapping tiling with border-margin discard and
        # max-blending across the overlap interior so DBNet text-kernel maps
        # stay connected across tile seams without splitting lines.
        th, tw = _select_largest_det_tile(h, w, self.det_buckets)
        ys = _tile_starts(h, th, _DET_TILE_OVERLAP)
        xs = _tile_starts(w, tw, _DET_TILE_OVERLAP)
        stitched: Optional[np.ndarray] = None

        for yi, y0 in enumerate(ys):
            y1 = min(h, y0 + th)
            tile_h = y1 - y0
            ly0 = 0 if yi == 0 else min(_DET_TILE_MARGIN, tile_h // 4)
            ly1 = (
                tile_h
                if yi == len(ys) - 1
                else max(ly0 + 1, tile_h - min(_DET_TILE_MARGIN, tile_h // 4))
            )
            for xi, x0 in enumerate(xs):
                x1 = min(w, x0 + tw)
                tile_w = x1 - x0
                lx0 = 0 if xi == 0 else min(_DET_TILE_MARGIN, tile_w // 4)
                lx1 = (
                    tile_w
                    if xi == len(xs) - 1
                    else max(lx0 + 1, tile_w - min(_DET_TILE_MARGIN, tile_w // 4))
                )

                tile_in = input_content[:, :, y0:y1, x0:x1]
                tile_out = self._run_bucket_raw(tile_in, (1, c, th, tw))
                if stitched is None:
                    stitched = np.zeros((1, tile_out.shape[1], h, w), dtype=np.float32)
                dst = stitched[:, :, y0 + ly0 : y0 + ly1, x0 + lx0 : x0 + lx1]
                np.maximum(dst, tile_out[:, :, ly0:ly1, lx0:lx1], out=dst)

        return np.ascontiguousarray(stitched)

    def _predict_cls(self, input_content: np.ndarray) -> np.ndarray:
        n, c, h, w = (int(d) for d in input_content.shape)
        max_b = max(self.cls_batch_buckets)
        if n > max_b:
            chunks = [
                self._predict_cls(input_content[i : i + max_b])
                for i in range(0, n, max_b)
            ]
            return np.concatenate(chunks, axis=0)

        nb = _select_1d_bucket(n, self.cls_batch_buckets)
        out = self._run_bucket_raw(input_content, (nb, c, h, w))
        return np.ascontiguousarray(out[:n])

    def _select_rec_bucket(self, n: int, w: int) -> Tuple[int, int, bool]:
        """Return ``(nb, wb, fits_single_window)`` guaranteed to exist in ``self._shapes``."""
        candidate_batches = [b for b in self.rec_batch_buckets if b >= n]
        if not candidate_batches:
            candidate_batches = [self.rec_batch_buckets[-1]]

        for nb in candidate_batches:
            widths = self._rec_widths_by_batch[nb]
            if w <= widths[-1]:
                return nb, _select_1d_bucket(w, widths), True

        nb_best = max(
            candidate_batches, key=lambda b: (self._rec_widths_by_batch[b][-1], -b)
        )
        return nb_best, self._rec_widths_by_batch[nb_best][-1], False

    def _predict_rec_raw_chunk(self, chunk: np.ndarray) -> np.ndarray:
        n, c, h, w = (int(d) for d in chunk.shape)
        nb, wb, fits = self._select_rec_bucket(n, w)
        if fits:
            out = self._run_bucket_raw(chunk, (nb, c, h, wb))
            t_valid = min(out.shape[1], self._exact_rec_timesteps(w))
            return np.ascontiguousarray(out[:n, :t_valid, :])

        max_w = wb
        total_t = self._exact_rec_timesteps(w)
        starts = _rec_window_starts(w, max_w, _REC_WINDOW_OVERLAP, _REC_TIMESTEP_STRIDE)
        win_outs: List[Tuple[int, np.ndarray]] = []
        for x0 in starts:
            x1 = min(w, x0 + max_w)
            win = chunk[:, :, :, x0:x1]
            out = self._run_bucket_raw(win, (nb, c, h, max_w))
            t_win = min(out.shape[1], self._exact_rec_timesteps(x1 - x0))
            win_outs.append((x0 // _REC_TIMESTEP_STRIDE, out[:n, :t_win, :]))

        num_classes = int(win_outs[0][1].shape[2])
        stitched = np.zeros((n, total_t, num_classes), dtype=np.float32)
        cuts: List[int] = [0]
        for wi in range(len(win_outs) - 1):
            g0_a, out_a = win_outs[wi]
            g1_a = g0_a + int(out_a.shape[1])
            g0_b, _ = win_outs[wi + 1]
            ov_start = max(g0_b, cuts[-1])
            ov_end = min(g1_a, total_t)
            cuts.append((ov_start + ov_end) // 2 if ov_end > ov_start else ov_end)
        cuts.append(total_t)

        for wi, (g0, out_w) in enumerate(win_outs):
            c0 = cuts[wi]
            c1 = min(cuts[wi + 1], g0 + int(out_w.shape[1]))
            if c1 > c0:
                stitched[:, c0:c1, :] = out_w[:, c0 - g0 : c1 - g0, :]
        return np.ascontiguousarray(stitched)

    def _predict_rec_argmax_chunk(
        self, chunk: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        n, c, h, w = (int(d) for d in chunk.shape)
        nb, wb, fits = self._select_rec_bucket(n, w)
        if fits:
            idx, prob = self._run_bucket_argmax(chunk, (nb, c, h, wb))
            t_valid = min(idx.shape[1], self._exact_rec_timesteps(w))
            return (
                np.ascontiguousarray(idx[:n, :t_valid]),
                np.ascontiguousarray(prob[:n, :t_valid]),
            )

        max_w = wb
        total_t = self._exact_rec_timesteps(w)
        starts = _rec_window_starts(w, max_w, _REC_WINDOW_OVERLAP, _REC_TIMESTEP_STRIDE)
        windows: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for x0 in starts:
            x1 = min(w, x0 + max_w)
            win = chunk[:, :, :, x0:x1]
            idx, prob = self._run_bucket_argmax(win, (nb, c, h, max_w))
            t_win = min(idx.shape[1], self._exact_rec_timesteps(x1 - x0))
            windows.append(
                (x0 // _REC_TIMESTEP_STRIDE, idx[:n, :t_win], prob[:n, :t_win])
            )

        out_idx, out_prob = _stitch_rec_argmax_windows(windows, total_t)
        return np.ascontiguousarray(out_idx), np.ascontiguousarray(out_prob)

    def _predict_rec_raw(self, input_content: np.ndarray) -> np.ndarray:
        if self.in_graph_argmax:
            raise CoreMLError(
                "This pre-converted Core ML rec model was exported with "
                "in_graph_argmax=True and only supports infer_argmax(). "
                "Export with --no-in-graph-argmax if raw logits via __call__() are needed."
            )
        n = int(input_content.shape[0])
        max_b = max(self.rec_batch_buckets)
        if n <= max_b:
            return self._predict_rec_raw_chunk(input_content)
        chunks = [
            self._predict_rec_raw_chunk(input_content[i : i + max_b])
            for i in range(0, n, max_b)
        ]
        return np.concatenate(chunks, axis=0)

    def _predict_raw(self, input_content: np.ndarray) -> np.ndarray:
        if input_content.ndim == 4:
            if self.task_type == TaskType.DET:
                return self._predict_det(input_content)
            if self.task_type == TaskType.CLS:
                return self._predict_cls(input_content)
            if self.task_type == TaskType.REC:
                return self._predict_rec_raw(input_content)
        in_shape = tuple(int(d) for d in input_content.shape)
        return self._run_bucket_raw(input_content, in_shape)

    def __call__(self, input_content: np.ndarray) -> np.ndarray:
        try:
            return self._predict_raw(input_content)
        except CoreMLError:
            raise
        except Exception as e:
            error_info = traceback.format_exc()
            raise CoreMLError(
                f"Core ML inference failed for input shape {input_content.shape}:\n"
                f"{error_info}"
            ) from e

    def infer_argmax(self, input_content: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not (self.task_type == TaskType.REC and self.in_graph_argmax):
            return super().infer_argmax(input_content)

        try:
            n = int(input_content.shape[0])
            max_b = max(self.rec_batch_buckets)
            if n <= max_b:
                return self._predict_rec_argmax_chunk(input_content)
            idx_chunks = []
            prob_chunks = []
            for i in range(0, n, max_b):
                ic, pc = self._predict_rec_argmax_chunk(input_content[i : i + max_b])
                idx_chunks.append(ic)
                prob_chunks.append(pc)
            return np.concatenate(idx_chunks, axis=0), np.concatenate(
                prob_chunks, axis=0
            )
        except CoreMLError:
            raise
        except Exception as e:
            error_info = traceback.format_exc()
            raise CoreMLError(
                f"Core ML infer_argmax failed for input shape {input_content.shape}:\n"
                f"{error_info}"
            ) from e

    def have_key(self, key: str = "character") -> bool:
        return key in self._metadata

    def get_character_list(self, key: str = "character") -> List[str]:
        return self._metadata[key].splitlines()

    @classmethod
    def get_dict_key_url(cls, file_info: FileInfo) -> Optional[str]:
        for engine_type in (EngineType.PADDLE, EngineType.ONNXRUNTIME):
            try:
                fallback = FileInfo(
                    engine_type=engine_type,
                    ocr_version=file_info.ocr_version,
                    task_type=file_info.task_type,
                    lang_type=file_info.lang_type,
                    model_type=file_info.model_type,
                )
                model_dict = cls.get_model_url(fallback)
                if "dict_url" in model_dict:
                    return model_dict["dict_url"]
            except (ValueError, KeyError):
                continue
        return None


class CoreMLError(Exception):
    """Raised when Core ML session initialization or inference fails."""
