# -*- encoding: utf-8 -*-
import json
import os
import stat
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.inference_engine.base import FileInfo, InferSession
from rapidocr.inference_engine.coreml import CoreMLError, CoreMLInferSession
from rapidocr.inference_engine.coreml import main as coreml_main
from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
from rapidocr.utils.log import logger
from rapidocr.utils.parse_parameters import ParseParams
from rapidocr.utils.typings import LangCls, LangDet, TaskType
from rapidocr.utils.utils import import_package

tests_dir = root_dir / "tests" / "test_files"
HAS_COREML = sys.platform == "darwin" and import_package("coremltools")
HAS_COREML_CONVERT = HAS_COREML and import_package("onnx")


def _download_onnx(dst_dir: Path, ver, task, lang, mt) -> Path:
    info = InferSession.get_model_url(
        FileInfo(EngineType.ONNXRUNTIME, ver, task, lang, mt)
    )
    out = dst_dir / Path(info["model_dir"]).name
    if not out.exists():
        DownloadFile.run(
            DownloadFileInput(
                file_url=info["model_dir"],
                sha256=info["SHA256"],
                save_path=out,
                logger=logger,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Platform-independent unit tests (run on Linux, Windows, and macOS CI
# without requiring coremltools or macOS 15).
# ---------------------------------------------------------------------------


def test_coreml_config_defaults():
    cfg = ParseParams.load(root_dir / "rapidocr" / "config.yaml")
    assert EngineType.COREML.value == "coreml"
    assert "coreml" in cfg.EngineConfig
    coreml_cfg = cfg.EngineConfig.coreml
    assert coreml_cfg.compute_units == "CPU_AND_NE"
    assert coreml_cfg.cache_dir is None
    assert coreml_cfg.force_rebuild is False
    assert coreml_cfg.max_cached_models == 32


def test_coreml_bucket_selection_tiling_and_windowing_helpers():
    det_buckets = [
        (512, 512),
        (640, 640),
        (768, 768),
        (1024, 768),
        (768, 1024),
        (1280, 768),
        (768, 1280),
        (1280, 1280),
    ]
    assert coreml_main._select_det_bucket(480, 500, det_buckets) == (512, 512)
    assert coreml_main._select_det_bucket(736, 736, det_buckets) == (768, 768)
    assert coreml_main._select_det_bucket(736, 960, det_buckets) == (768, 1024)
    assert coreml_main._select_det_bucket(992, 736, det_buckets) == (1024, 768)
    assert coreml_main._select_det_bucket(1600, 736, det_buckets) is None
    assert coreml_main._select_largest_det_tile(1600, 736, det_buckets) == (1280, 768)
    assert coreml_main._select_largest_det_tile(736, 1600, det_buckets) == (768, 1280)
    assert coreml_main._select_largest_det_tile(1600, 1600, det_buckets) == (1280, 1280)

    assert coreml_main._tile_starts(1000, 1280, 384) == [0]
    assert coreml_main._tile_starts(1600, 1280, 384) == [0, 320]
    assert coreml_main._tile_starts(2752, 1280, 384) == [0, 896, 1472]

    # Stride-8 aligned rec windowing: every start must be a multiple of 8 and
    # the last window must cover the tail without exceeding tile width.
    for w in (1280, 1281, 1284, 1500, 2304, 2305, 2600, 3500):
        starts = coreml_main._rec_window_starts(w, 1280, overlap=256, stride=8)
        assert starts[0] == 0
        assert all(s % 8 == 0 for s in starts)
        assert starts[-1] + 1280 >= w
        if w > 1280:
            assert w - starts[-1] <= 1280

    widths = [96, 160, 224, 288, 352, 448, 544, 640, 800, 960, 1120, 1280]
    assert coreml_main._select_1d_bucket(80, widths) == 96
    assert coreml_main._select_1d_bucket(320, widths) == 352
    assert coreml_main._select_1d_bucket(1600, widths) == 1280

    # CTC blank-agreement seam stitching must not drop a character that is
    # phase-shifted by 1 timestep across the overlap midpoint.
    idx_a = np.zeros((1, 40), dtype=np.int64)
    idx_b = np.zeros((1, 40), dtype=np.int64)
    prob_a = np.full((1, 40), 0.99, dtype=np.float32)
    prob_b = np.full((1, 40), 0.99, dtype=np.float32)
    # Overlap is global [20, 40), midpoint is g=30. Place char=7 at g=30 in A
    # and g=29 in B (blank at g=28 and g=31 in both). Naive cut at g=30 would
    # take blank from A[..29] and blank from B[30..], dropping char=7!
    idx_a[0, 30] = 7
    idx_b[0, 29 - 20] = 7
    stitched_idx, stitched_prob = coreml_main._stitch_rec_argmax_windows(
        [(0, idx_a, prob_a), (20, idx_b, prob_b)], total_t=60
    )
    assert stitched_idx.shape == (1, 60)
    assert stitched_prob.shape == (1, 60)
    assert int((stitched_idx[0] == 7).sum()) == 1


def test_coreml_platform_and_input_guards(tmp_path, monkeypatch, caplog):
    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"onnx")

    class _Cfg(dict):
        task_type = TaskType.DET
        ocr_version = OCRVersion.PPOCRV6
        lang_type = LangDet.CH
        model_type = ModelType.SMALL

    cfg = _Cfg(model_path=str(dummy_onnx), engine_cfg={})

    monkeypatch.setattr(coreml_main.sys, "platform", "linux")
    with pytest.raises(CoreMLError, match="only supported on macOS"):
        CoreMLInferSession(cfg)

    monkeypatch.setattr(coreml_main.sys, "platform", "darwin")
    monkeypatch.setattr(coreml_main, "_macos_major_version", lambda: 14)
    with pytest.raises(CoreMLError, match="macOS 15"):
        CoreMLInferSession(cfg)

    monkeypatch.setattr(coreml_main, "_macos_major_version", lambda: 15)
    monkeypatch.setattr(coreml_main, "_resolve_compute_units", lambda _: "CPU_AND_NE")
    with pytest.raises(CoreMLError, match="pre-converted Core ML models"):
        CoreMLInferSession(cfg)

    # Intel Mac (x86_64) warning check
    monkeypatch.setattr(coreml_main.platform, "machine", lambda: "x86_64")
    with caplog.at_level("WARNING"):
        with pytest.raises(CoreMLError, match="pre-converted Core ML models"):
            CoreMLInferSession(cfg)
    assert any("Apple Silicon" in rec.message for rec in caplog.records)

    # Missing model_path when default_models.yaml has no hosted Core ML URL yet
    monkeypatch.setattr(coreml_main.platform, "machine", lambda: "arm64")
    no_path_cfg = _Cfg(model_root_dir=str(tmp_path), engine_cfg={})
    with pytest.raises(CoreMLError, match="No hosted Core ML model is registered"):
        CoreMLInferSession(no_path_cfg)


def test_coreml_safe_zip_and_weight_deduplication(tmp_path):
    # 1. _safe_extract_zip blocks path traversal, prefix-collision bypass,
    # absolute paths, and symlinks, while allowing normal archives.
    for bad_name, is_link in (
        ("../evil.txt", False),
        ("../extracted_evil/pwn.txt", False),
        ("/etc/passwd", False),
        ("link_entry", True),
    ):
        zpath = tmp_path / f"bad_{abs(hash((bad_name, is_link)))}.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zi = zipfile.ZipInfo(bad_name)
            if is_link:
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(zi, b"payload")
        with pytest.raises(CoreMLError):
            coreml_main._safe_extract_zip(zpath, tmp_path / "extracted")

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("demo.mlpackage/Manifest.json", b"{}")
    good_out = tmp_path / "good_out"
    coreml_main._safe_extract_zip(good_zip, good_out)
    assert (good_out / "demo.mlpackage" / "Manifest.json").is_file()

    # 2. _deduplicate_weight_file symlinks only when byte-identical.
    shared = tmp_path / "shared_weight.bin"
    shared.write_bytes(b"identical-weight-bytes-123456")

    same_dir = tmp_path / "b_same.mlmodelc" / "weights"
    same_dir.mkdir(parents=True)
    same_w = same_dir / "weight.bin"
    same_w.write_bytes(b"identical-weight-bytes-123456")
    assert coreml_main._deduplicate_weight_file(same_w, shared) is True
    assert same_w.is_symlink()
    assert same_w.read_bytes() == b"identical-weight-bytes-123456"

    diff_dir = tmp_path / "b_diff.mlmodelc" / "weights"
    diff_dir.mkdir(parents=True)
    diff_w = diff_dir / "weight.bin"
    diff_w.write_bytes(b"different-weight-bytes-999999")
    assert coreml_main._deduplicate_weight_file(diff_w, shared) is False
    assert not diff_w.is_symlink()
    assert diff_w.read_bytes() == b"different-weight-bytes-999999"


def test_coreml_converter_presets_cover_v6_det_tiny():
    from tools.convert_onnx_to_coreml import _PRESETS

    v6_entries = _PRESETS["ppocrv6"]
    assert any(
        task == TaskType.DET and mt == ModelType.TINY
        for _, task, _, mt, _ in v6_entries
    )
    for preset_entries in _PRESETS.values():
        for ver, task, lang, mt, _ in preset_entries:
            info = InferSession.get_model_url(
                FileInfo(EngineType.ONNXRUNTIME, ver, task, lang, mt)
            )
            assert "model_dir" in info and "SHA256" in info


def test_coreml_mocked_session_det_rec_cls_and_timesteps(tmp_path, monkeypatch):
    """Exercise CoreMLInferSession runtime logic on any OS with mocked CompiledMLModel."""
    monkeypatch.setattr(coreml_main.sys, "platform", "darwin")
    monkeypatch.setattr(coreml_main, "_macos_major_version", lambda: 15)

    loaded_paths = []

    class _FakeCompiledMLModel:
        def __init__(self, path, compute_units=None, function_name=None):
            loaded_paths.append((Path(path).name, function_name))
            self.path = Path(path)

        def predict(self, inp):
            x = inp["x"]
            n, _, h, w = x.shape
            parent = self.path.parent.name
            if parent.startswith("det"):
                # Echo channel 0 so tiling max-blend can be verified exactly
                return {"output": x[:, :1, :, :].copy()}
            if parent.startswith("cls"):
                return {"output": np.ones((n, 2), dtype=np.float32)}
            t = ((w + 1) // 2 + 1) // 2 // 2
            return {
                "argmax_idx": np.zeros((n, t), dtype=np.int32),
                "max_prob": np.ones((n, t), dtype=np.float32),
            }

    fake_ct = types.SimpleNamespace(
        __version__="9.0",
        ComputeUnit=types.SimpleNamespace(
            ALL="ALL",
            CPU_AND_NE="CPU_AND_NE",
            CPU_AND_GPU="CPU_AND_GPU",
            CPU_ONLY="CPU_ONLY",
        ),
        models=types.SimpleNamespace(CompiledMLModel=_FakeCompiledMLModel),
    )
    monkeypatch.setattr(coreml_main, "_import_coremltools", lambda: fake_ct)

    class _Cfg(dict):
        def __init__(self, task_type, **kw):
            super().__init__(**kw)
            self.task_type = task_type

    def _make_split_cache(name: str, shapes, *, in_graph_argmax=False, w_to_t=None):
        cdir = tmp_path / f"{name}.mlcache"
        cdir.mkdir()
        for shp in shapes:
            (cdir / f"{coreml_main._shape_function_name(shp)}.mlmodelc").mkdir()
        meta = {
            "rapidocr_buckets": json.dumps([list(s) for s in shapes]),
            "rapidocr_in_graph_argmax": "true" if in_graph_argmax else "false",
            "character": "a\nb\nc",
        }
        if w_to_t is not None:
            meta["rapidocr_rec_w_to_t"] = json.dumps(w_to_t)
        (cdir / coreml_main._META_FILENAME).write_text(
            json.dumps(meta), encoding="utf-8"
        )
        (cdir / ".ready").write_text("v3:split", encoding="utf-8")
        return cdir

    # 1. DET split-cache + 2D max-blend tiling
    det_cache = _make_split_cache("det", [(1, 3, 768, 1280), (1, 3, 1280, 768)])
    det_sess = CoreMLInferSession(
        _Cfg(TaskType.DET, model_path=str(det_cache), engine_cfg={})
    )
    assert det_sess._is_split_cache is True
    wide_img = np.ones((1, 3, 736, 2000), dtype=np.float32) * 0.75
    det_out = det_sess(wide_img)
    assert det_out.shape == (1, 1, 736, 2000)
    assert np.allclose(det_out, 0.75)

    # 2. REC split-cache: non-Cartesian B=1/B=6 + exact timesteps for w in 1281..2600
    w_to_t = {str(w): ((w + 1) // 2 + 1) // 2 // 2 for w in range(16, 2049)}
    rec_cache = _make_split_cache(
        "rec",
        [(1, 3, 48, 160), (6, 3, 48, 640), (6, 3, 48, 1280)],
        in_graph_argmax=True,
        w_to_t=w_to_t,
    )
    rec_sess = CoreMLInferSession(
        _Cfg(TaskType.REC, model_path=str(rec_cache), engine_cfg={})
    )
    assert rec_sess.have_key("character")
    assert rec_sess.get_character_list("character") == ["a", "b", "c"]
    with pytest.raises(CoreMLError, match="in_graph_argmax=True"):
        rec_sess(np.zeros((1, 3, 48, 160), dtype=np.float32))
    # Non-Cartesian promotion: B=1, w=500 promotes cleanly to (6, 3, 48, 640)
    idx_promo, _ = rec_sess.infer_argmax(np.zeros((1, 3, 48, 500), dtype=np.float32))
    assert idx_promo.shape == (1, rec_sess._exact_rec_timesteps(500))
    # Oversized w > 1280: exact timestep count across every width 1281..2600
    for w in range(1281, 2601, 7):
        idx_w, prob_w = rec_sess.infer_argmax(np.zeros((1, 3, 48, w), dtype=np.float32))
        expected_t = ((w + 1) // 2 + 1) // 2 // 2
        assert idx_w.shape == (1, expected_t), f"Mismatch at w={w}"
        assert prob_w.shape == (1, expected_t)

    # 3. CLS split-cache batch chunking
    cls_cache = _make_split_cache("cls", [(1, 3, 48, 192), (6, 3, 48, 192)])
    cls_sess = CoreMLInferSession(
        _Cfg(TaskType.CLS, model_path=str(cls_cache), engine_cfg={})
    )
    cls_out = cls_sess(np.zeros((10, 3, 48, 192), dtype=np.float32))
    assert cls_out.shape == (10, 2)

    # 4. _fast_source_fingerprint must ignore Manifest.json mtime changes
    fake_pkg = tmp_path / "sample.mlpackage"
    (fake_pkg / "Data" / "com.apple.CoreML").mkdir(parents=True)
    manifest = fake_pkg / "Manifest.json"
    manifest.write_text('{"fileFormatVersion": "1.0.0"}', encoding="utf-8")
    (fake_pkg / "Data" / "com.apple.CoreML" / "model.mlmodel").write_bytes(b"proto")
    fp1 = coreml_main._fast_source_fingerprint(fake_pkg)
    st = manifest.stat()
    os.utime(manifest, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    fp2 = coreml_main._fast_source_fingerprint(fake_pkg)
    assert fp1 == fp2


# ---------------------------------------------------------------------------
# End-to-end macOS 15+ Apple Silicon ANE integration tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def coreml_test_assets(tmp_path_factory):
    """Convert minimal-bucket Core ML .mlpackage.zip fixtures once per module."""
    if not HAS_COREML_CONVERT:
        pytest.skip("Requires macOS 15+ with coremltools and onnx")
    from tools.convert_onnx_to_coreml import convert_one

    base = tmp_path_factory.mktemp("coreml_assets")
    onnx_dir = base / "onnx"
    pkg_dir = base / "pkgs"
    onnx_dir.mkdir()
    pkg_dir.mkdir()

    det_shapes = [(1, 3, 768, 1280), (1, 3, 1024, 768), (1, 3, 1280, 768)]
    rec_shapes = [
        (1, 3, 48, 160),
        (1, 3, 48, 320),
        (6, 3, 48, 224),
        (6, 3, 48, 352),
        (6, 3, 48, 640),
        (6, 3, 48, 1280),
    ]
    cls_shapes = [(1, 3, 48, 192), (6, 3, 48, 192)]

    specs = [
        (
            "v4_det",
            OCRVersion.PPOCRV4,
            TaskType.DET,
            LangDet.CH,
            ModelType.MOBILE,
            det_shapes,
        ),
        (
            "v4_cls",
            OCRVersion.PPOCRV4,
            TaskType.CLS,
            LangCls.CH,
            ModelType.MOBILE,
            cls_shapes,
        ),
        (
            "v4_rec",
            OCRVersion.PPOCRV4,
            TaskType.REC,
            LangRec.CH,
            ModelType.MOBILE,
            rec_shapes,
        ),
        (
            "v5_det",
            OCRVersion.PPOCRV5,
            TaskType.DET,
            LangDet.CH,
            ModelType.MOBILE,
            det_shapes,
        ),
        (
            "v5_rec",
            OCRVersion.PPOCRV5,
            TaskType.REC,
            LangRec.CH,
            ModelType.MOBILE,
            rec_shapes,
        ),
        (
            "v6_det",
            OCRVersion.PPOCRV6,
            TaskType.DET,
            LangDet.CH,
            ModelType.SMALL,
            det_shapes,
        ),
        (
            "v6_rec",
            OCRVersion.PPOCRV6,
            TaskType.REC,
            LangRec.CH,
            ModelType.SMALL,
            rec_shapes,
        ),
    ]

    zips = {}
    for key, ver, task, lang, mt, shapes in specs:
        onnx_p = _download_onnx(onnx_dir, ver, task, lang, mt)
        zips[key] = convert_one(
            onnx_p,
            task.value,
            pkg_dir / f"{key}.mlpackage",
            make_zip=True,
            shapes=shapes,
        )
    return {
        "onnx_dir": onnx_dir,
        "pkg_dir": pkg_dir,
        "zips": zips,
        "cache_dir": base / "cache",
    }


@pytest.mark.skipif(
    not HAS_COREML_CONVERT, reason="Requires macOS 15+ with coremltools and onnx"
)
def test_coreml_ppocrv4_parity_and_tiling_no_line_split(coreml_test_assets):
    onnx_dir = str(coreml_test_assets["onnx_dir"])
    zips = coreml_test_assets["zips"]
    cache_dir = str(coreml_test_assets["cache_dir"])

    common = {
        "Global.model_root_dir": onnx_dir,
        "Det.ocr_version": OCRVersion.PPOCRV4,
        "Det.model_type": ModelType.MOBILE,
        "Cls.ocr_version": OCRVersion.PPOCRV4,
        "Cls.model_type": ModelType.MOBILE,
        "Rec.ocr_version": OCRVersion.PPOCRV4,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.CH,
    }
    ort_engine = RapidOCR(params=common)
    cml_engine = RapidOCR(
        params={
            **common,
            "Det.engine_type": EngineType.COREML,
            "Det.model_path": str(zips["v4_det"]),
            "Cls.engine_type": EngineType.COREML,
            "Cls.model_path": str(zips["v4_cls"]),
            "Rec.engine_type": EngineType.COREML,
            "Rec.model_path": str(zips["v4_rec"]),
            "EngineConfig.coreml.cache_dir": cache_dir,
        }
    )

    ort_res = ort_engine(tests_dir / "ch_en_num.jpg")
    cml_res = cml_engine(tests_dir / "ch_en_num.jpg")
    assert cml_res.txts == ort_res.txts

    # Oversized wide images (736x2752 and 736x3968) must not split lines across tile seams.
    for fname in (
        "black_font_color_transparent.png",
        "white_font_color_transparent.png",
    ):
        r = cml_engine(tests_dir / fname)
        assert r.txts == ("我是中国人",)

    en_res = cml_engine(tests_dir / "en.jpg")
    assert en_res.boxes is not None
    assert len(en_res.boxes) == 6


@pytest.mark.skipif(
    not HAS_COREML_CONVERT, reason="Requires macOS 15+ with coremltools and onnx"
)
def test_coreml_ppocrv5_timesteps_b1_b6_and_bounded_cache(coreml_test_assets):
    import onnx
    from tools.coreml_onnx_to_mil import trace_output_shape

    onnx_dir = coreml_test_assets["onnx_dir"]
    zips = coreml_test_assets["zips"]
    cache_dir = coreml_test_assets["cache_dir"]

    engine = RapidOCR(
        params={
            "Det.engine_type": EngineType.COREML,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.model_path": str(zips["v5_det"]),
            "Rec.engine_type": EngineType.COREML,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.model_path": str(zips["v5_rec"]),
            "EngineConfig.coreml.cache_dir": str(cache_dir),
        }
    )

    rec_res = engine(
        tests_dir / "text_rec.jpg", use_det=False, use_cls=False, use_rec=True
    )
    assert rec_res.txts == ("韩国小馆",)

    det_res = engine(
        tests_dir / "ch_en_num.jpg", use_det=True, use_cls=False, use_rec=False
    )
    assert det_res.boxes is not None
    assert len(det_res.boxes) == 17

    sess = engine.text_rec.session
    assert sess.have_key("character")
    assert len(sess.get_character_list("character")) > 1000
    assert 1 in sess.rec_batch_buckets and 6 in sess.rec_batch_buckets
    assert sess._is_split_cache is True

    # Both in-bucket widths and oversized (>1280) windowed widths must match exact ORT timesteps.
    v5_rec_onnx = onnx.load(str(onnx_dir / "ch_PP-OCRv5_rec_mobile.onnx"))
    for w in (123, 321, 327, 385, 640, 1281, 1284, 1500, 1803, 2305):
        idx, prob = sess.infer_argmax(np.zeros((1, 3, 48, w), dtype=np.float32))
        expected_t = trace_output_shape(v5_rec_onnx, (1, 3, 48, w))[1]
        assert idx.shape == (1, expected_t), f"Timestep mismatch at w={w}"
        assert prob.shape == (1, expected_t)

    # Oversized det tiling and oversized rec windowing must create zero new cache bundles.
    bundles_before = sorted(p.name for p in cache_dir.glob("*.mlcache"))
    det_out = engine.text_det.session(np.zeros((1, 3, 1440, 800), dtype=np.float32))
    assert det_out.shape == (1, 1, 1440, 800)
    wide_idx, wide_prob = sess.infer_argmax(
        np.zeros((2, 3, 48, 1500), dtype=np.float32)
    )
    assert wide_idx.shape == (2, trace_output_shape(v5_rec_onnx, (1, 3, 48, 1500))[1])
    assert wide_idx.shape == wide_prob.shape
    bundles_after = sorted(p.name for p in cache_dir.glob("*.mlcache"))
    assert bundles_after == bundles_before


@pytest.mark.skipif(
    not HAS_COREML_CONVERT, reason="Requires macOS 15+ with coremltools and onnx"
)
def test_coreml_ppocrv6_default_parity_and_readonly_mlpackage(
    coreml_test_assets, tmp_path
):
    import shutil

    onnx_dir = str(coreml_test_assets["onnx_dir"])
    zips = coreml_test_assets["zips"]
    cache_dir = str(coreml_test_assets["cache_dir"])

    common = {
        "Global.model_root_dir": onnx_dir,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_type": ModelType.SMALL,
    }
    ort_engine = RapidOCR(params=common)
    cml_engine = RapidOCR(
        params={
            **common,
            "Det.engine_type": EngineType.COREML,
            "Det.model_path": str(zips["v6_det"]),
            "Rec.engine_type": EngineType.COREML,
            "Rec.model_path": str(zips["v6_rec"]),
            "EngineConfig.coreml.cache_dir": cache_dir,
        }
    )

    ort_res = ort_engine(tests_dir / "ch_en_num.jpg", use_cls=False)
    cml_res = cml_engine(tests_dir / "ch_en_num.jpg", use_cls=False)
    assert cml_res.txts is not None and ort_res.txts is not None
    assert len(cml_res.txts) == len(ort_res.txts)
    assert cml_res.txts[0] == "正品促销"

    rec_res = cml_engine(
        tests_dir / "text_rec.jpg", use_det=False, use_cls=False, use_rec=True
    )
    assert rec_res.txts == ("韩国小馆",)

    # Read-only unpacked .mlpackage must compile cleanly without modifying source,
    # hit cache on repeat opens, and deduplicate weight.bin via relative symlinks.
    ro_pkg = tmp_path / "ro_v6_det.mlpackage"
    shutil.copytree(coreml_test_assets["pkg_dir"] / "v6_det.mlpackage", ro_pkg)
    for root, _, files in os.walk(ro_pkg, topdown=False):
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o444)
        os.chmod(root, 0o555)
    try:
        unpacked_cache = tmp_path / "ro_cache"

        class _Cfg(dict):
            task_type = TaskType.DET

        cfg = _Cfg(
            model_path=str(ro_pkg),
            engine_cfg={"cache_dir": str(unpacked_cache)},
        )
        sess1 = CoreMLInferSession(cfg)
        sess2 = CoreMLInferSession(cfg)
        caches = list(unpacked_cache.glob("*.mlcache"))
        assert len(caches) == 1
        assert sess1._is_split_cache and sess2._is_split_cache
        assert (caches[0] / coreml_main._SHARED_WEIGHT_FILENAME).is_file()
        w_links = list(caches[0].glob("*.mlmodelc/weights/weight.bin"))
        assert len(w_links) == len(sess1._shapes)
        assert all(p.is_symlink() for p in w_links)

        # Verify embedded artifact provenance metadata
        spec = coreml_main._read_mlpackage_spec(ro_pkg)
        assert spec.description.metadata.author == "RapidOCR"
        assert (
            "RapidOCR Core ML det model" in spec.description.metadata.shortDescription
        )
        ud = dict(spec.description.metadata.userDefined)
        assert ud["rapidocr_source_onnx_name"] == "PP-OCRv6_det_small.onnx"
        assert len(ud["rapidocr_source_onnx_sha256"]) == 64
        assert ud["rapidocr_min_macos"] == "15"
        assert "rapidocr_coremltools_version" in ud
    finally:
        for root, _, files in os.walk(ro_pkg):
            os.chmod(root, 0o755)
            for fn in files:
                os.chmod(os.path.join(root, fn), 0o644)


def _build_f7_tiny_onnx_cases():
    """Construct tiny ONNX models exercising all F7 converter edge cases."""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(42)
    cases = []

    def _make_model(name, nodes, in_shape, out_shape, inits=None, opset=18):
        inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)
        out = helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)
        g = helper.make_graph(nodes, name, [inp], [out], initializer=inits or [])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
        m.ir_version = 8
        return m

    # 1. Conv SAME_UPPER stride=2 on even input (h=8, w=8)
    w_conv = rng.standard_normal((2, 3, 3, 3)).astype(np.float32)
    cases.append(
        (
            "conv_same_upper_s2",
            _make_model(
                "conv_same_upper_s2",
                [
                    helper.make_node(
                        "Conv",
                        ["x", "w"],
                        ["y"],
                        strides=[2, 2],
                        auto_pad="SAME_UPPER",
                    )
                ],
                [1, 3, 8, 8],
                [1, 2, 4, 4],
                [numpy_helper.from_array(w_conv, "w")],
            ),
            (1, 3, 8, 8),
        )
    )

    # 2. Conv SAME_LOWER stride=2 on even input (asymmetric pad [1,0] vs SAME_UPPER [0,1])
    cases.append(
        (
            "conv_same_lower_s2",
            _make_model(
                "conv_same_lower_s2",
                [
                    helper.make_node(
                        "Conv",
                        ["x", "w"],
                        ["y"],
                        strides=[2, 2],
                        auto_pad="SAME_LOWER",
                    )
                ],
                [1, 3, 8, 8],
                [1, 2, 4, 4],
                [numpy_helper.from_array(w_conv, "w")],
            ),
            (1, 3, 8, 8),
        )
    )

    # 3. MaxPool SAME_UPPER stride=2
    cases.append(
        (
            "maxpool_same_upper_s2",
            _make_model(
                "maxpool_same_upper_s2",
                [
                    helper.make_node(
                        "MaxPool",
                        ["x"],
                        ["y"],
                        kernel_shape=[3, 3],
                        strides=[2, 2],
                        auto_pad="SAME_UPPER",
                    )
                ],
                [1, 3, 8, 8],
                [1, 3, 4, 4],
            ),
            (1, 3, 8, 8),
        )
    )

    # 4. AveragePool SAME_UPPER stride=2
    cases.append(
        (
            "avgpool_same_upper_s2",
            _make_model(
                "avgpool_same_upper_s2",
                [
                    helper.make_node(
                        "AveragePool",
                        ["x"],
                        ["y"],
                        kernel_shape=[3, 3],
                        strides=[2, 2],
                        auto_pad="SAME_UPPER",
                    )
                ],
                [1, 3, 8, 8],
                [1, 3, 4, 4],
            ),
            (1, 3, 8, 8),
        )
    )

    # 5. ConvTranspose with output_padding=[1, 1]
    w_ct = rng.standard_normal((3, 2, 3, 3)).astype(np.float32)
    cases.append(
        (
            "conv_transpose_outpad",
            _make_model(
                "conv_transpose_outpad",
                [
                    helper.make_node(
                        "ConvTranspose",
                        ["x", "w"],
                        ["y"],
                        strides=[2, 2],
                        pads=[1, 1, 1, 1],
                        output_padding=[1, 1],
                    )
                ],
                [1, 3, 4, 4],
                [1, 2, 8, 8],
                [numpy_helper.from_array(w_ct, "w")],
            ),
            (1, 3, 4, 4),
        )
    )

    # 6. Opset 18 ReduceMean & ReduceMax with axes as input tensor
    axes_init = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes")
    for op_name in ("ReduceMean", "ReduceMax"):
        cases.append(
            (
                f"{op_name.lower()}_opset18",
                _make_model(
                    f"{op_name.lower()}_opset18",
                    [helper.make_node(op_name, ["x", "axes"], ["y"], keepdims=1)],
                    [1, 3, 6, 6],
                    [1, 3, 1, 1],
                    [axes_init],
                    opset=18,
                ),
                (1, 3, 6, 6),
            )
        )

    # 7. Pad mode="edge" (mapped to MIL replicate)
    pads_init = numpy_helper.from_array(
        np.array([0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64), "pads"
    )
    cases.append(
        (
            "pad_edge",
            _make_model(
                "pad_edge",
                [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")],
                [1, 3, 5, 5],
                [1, 3, 8, 8],
                [pads_init],
            ),
            (1, 3, 5, 5),
        )
    )

    # 8. Resize mode="linear" (align_corners, half_pixel, asymmetric)
    roi_init = numpy_helper.from_array(np.array([], dtype=np.float32), "roi")
    scales_init = numpy_helper.from_array(np.array([], dtype=np.float32), "scales")
    sizes_init = numpy_helper.from_array(
        np.array([1, 3, 8, 8], dtype=np.int64), "sizes"
    )
    for ctm in ("align_corners", "half_pixel", "asymmetric"):
        cases.append(
            (
                f"resize_linear_{ctm}",
                _make_model(
                    f"resize_linear_{ctm}",
                    [
                        helper.make_node(
                            "Resize",
                            ["x", "roi", "scales", "sizes"],
                            ["y"],
                            mode="linear",
                            coordinate_transformation_mode=ctm,
                        )
                    ],
                    [1, 3, 4, 4],
                    [1, 3, 8, 8],
                    [roi_init, scales_init, sizes_init],
                ),
                (1, 3, 4, 4),
            )
        )

    # 9. Opset 11 Squeeze with omitted axes
    cases.append(
        (
            "squeeze_no_axes",
            _make_model(
                "squeeze_no_axes",
                [helper.make_node("Squeeze", ["x"], ["y"])],
                [1, 3, 1, 4],
                [3, 4],
                opset=11,
            ),
            (1, 3, 1, 4),
        )
    )
    return cases


@pytest.mark.skipif(not import_package("onnx"), reason="Requires onnx")
def test_coreml_converter_f7_shape_tracing():
    import onnxruntime as ort
    from tools.coreml_onnx_to_mil import trace_output_shape

    rng = np.random.default_rng(7)
    for name, model, in_shape in _build_f7_tiny_onnx_cases():
        x = rng.standard_normal(in_shape).astype(np.float32)
        sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        ort_out = sess.run(None, {"x": x})[0]
        traced = trace_output_shape(model, in_shape)
        assert traced == tuple(ort_out.shape), f"Shape mismatch for {name}"


@pytest.mark.skipif(
    not HAS_COREML_CONVERT, reason="Requires macOS 15+ with coremltools and onnx"
)
def test_coreml_converter_f7_tiny_graphs_parity(tmp_path):
    import coremltools as ct
    import onnxruntime as ort
    from tools.coreml_onnx_to_mil import build_multifunction_mlpackage

    rng = np.random.default_rng(99)
    for name, model, in_shape in _build_f7_tiny_onnx_cases():
        x = rng.standard_normal(in_shape).astype(np.float32)
        sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        ort_out = sess.run(None, {"x": x})[0]

        pkg = tmp_path / f"{name}.mlpackage"
        build_multifunction_mlpackage(
            model, [in_shape], pkg, task="det", precision="fp32"
        )
        mlc = tmp_path / f"{name}.mlmodelc"
        ct.models.utils.compile_model(str(pkg), destination_path=str(mlc))
        cml = ct.models.CompiledMLModel(str(mlc), compute_units=ct.ComputeUnit.CPU_ONLY)
        cml_out = cml.predict({"x": x})["output"]
        assert cml_out.shape == ort_out.shape, f"Output shape mismatch for {name}"
        np.testing.assert_allclose(
            cml_out, ort_out, rtol=1e-4, atol=1e-4, err_msg=f"Value mismatch for {name}"
        )
