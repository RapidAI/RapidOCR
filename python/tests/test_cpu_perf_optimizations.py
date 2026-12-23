# -*- encoding: utf-8 -*-
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from rapidocr import RapidOCR
from rapidocr.ch_ppocr_det import TextDetOutput
from rapidocr.ch_ppocr_det.utils import DBPostProcess, DetPreProcess
from rapidocr.ch_ppocr_rec import TextRecInput, TextRecOutput
from rapidocr.ch_ppocr_rec.main import TextRecognizer
from rapidocr.inference_engine.onnxruntime.main import OrtInferSession
from rapidocr.utils.process_img import get_rotate_crop_image, map_img_to_original


def test_ort_sess_opts_sets_cpu_perf_entries_and_respects_overrides():
    default_cfg = {
        "enable_cpu_mem_arena": False,
        "intra_op_num_threads": -1,
        "inter_op_num_threads": -1,
    }
    opts = OrtInferSession._init_sess_opts(default_cfg)
    assert opts.get_session_config_entry("session.set_denormal_as_zero") == "1"
    assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"

    override_cfg = {
        "enable_cpu_mem_arena": False,
        "intra_op_num_threads": -1,
        "inter_op_num_threads": -1,
        "set_denormal_as_zero": False,
        "intra_op_allow_spinning": True,
    }
    opts_override = OrtInferSession._init_sess_opts(override_cfg)
    with pytest.raises(RuntimeError):
        opts_override.get_session_config_entry("session.set_denormal_as_zero")
    with pytest.raises(RuntimeError):
        opts_override.get_session_config_entry("session.intra_op.allow_spinning")


def test_ort_session_caches_io_names():
    wrapper = OrtInferSession.__new__(OrtInferSession)
    mock_sess = MagicMock()
    inp = MagicMock()
    inp.name = "x"
    out = MagicMock()
    out.name = "y"
    mock_sess.get_inputs.return_value = [inp]
    mock_sess.get_outputs.return_value = [out]
    wrapper.session = mock_sess

    inp_names = wrapper.get_input_names()
    out_names = wrapper.get_output_names()
    assert inp_names == ["x"]
    assert out_names == ["y"]
    inp_names.append("mutated")
    out_names.append("mutated")

    assert wrapper.get_input_names() == ["x"]
    assert wrapper.get_output_names() == ["y"]
    assert mock_sess.get_inputs.call_count == 1
    assert mock_sess.get_outputs.call_count == 1

    mock_sess_2 = MagicMock()
    inp2 = MagicMock()
    inp2.name = "x2"
    out2 = MagicMock()
    out2.name = "y2"
    mock_sess_2.get_inputs.return_value = [inp2]
    mock_sess_2.get_outputs.return_value = [out2]
    wrapper.session = mock_sess_2

    assert wrapper.get_input_names() == ["x2"]
    assert wrapper.get_output_names() == ["y2"]
    assert mock_sess.get_inputs.call_count == 1
    assert mock_sess.get_outputs.call_count == 1
    assert mock_sess_2.get_inputs.call_count == 1
    assert mock_sess_2.get_outputs.call_count == 1


def test_det_preprocess_stays_float32():
    op = DetPreProcess(limit_side_len=736, limit_type="min")
    img = np.full((64, 64, 3), 127, dtype=np.uint8)
    norm = op.normalize(img)
    assert norm.dtype == np.float32
    tensor = op(img)
    assert tensor is not None
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]


def test_db_postprocess_unclip_matches_shoelace_and_handles_degenerate():
    post = DBPostProcess(unclip_ratio=1.6)
    rect = np.array([[10, 20], [110, 20], [110, 50], [10, 50]], dtype=np.float32)
    expanded = post.unclip(rect)
    assert expanded.shape[1:] == (1, 2)
    assert expanded[:, 0, 0].min() < 10
    assert expanded[:, 0, 0].max() > 110
    assert expanded[:, 0, 1].min() < 20
    assert expanded[:, 0, 1].max() > 50

    # Degenerate zero-length polygon returns empty instead of dividing by zero.
    zero = np.array([[5, 5], [5, 5], [5, 5]], dtype=np.float32)
    assert post.unclip(zero).shape == (0, 1, 2)


def test_db_postprocess_contours_identical_across_mask_encodings():
    pred = np.zeros((64, 64), dtype=np.float32)
    pred[16:36, 10:54] = 0.9
    base = (pred > 0.3).astype(np.uint8)
    masks = {
        "uint8_0_1": base,
        "uint8_0_255": base * 255,
        "bool": base.astype(bool),
        "float_fractional": base.astype(np.float32) * 0.5,
    }
    post = DBPostProcess(thresh=0.3, box_thresh=0.5, use_dilation=False)
    ref_boxes, ref_scores = post.boxes_from_bitmap(pred, masks["uint8_0_1"], 64, 64)
    assert len(ref_boxes) == 1
    assert ref_scores[0] > 0.5

    for name, mask in masks.items():
        boxes, scores = post.boxes_from_bitmap(pred, mask, 64, 64)
        assert np.array_equal(boxes, ref_boxes), name
        assert scores == ref_scores, name


def test_text_recognizer_respects_resize_norm_img_override():
    sentinel = np.full((3, 48, 320), 0.25, dtype=np.float32)

    class _CustomRecognizer(TextRecognizer):
        def resize_norm_img(self, img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
            self.called += 1
            return sentinel.copy()

    def _make_rec(cls):
        rec = cls.__new__(cls)
        rec.called = 0
        rec.rec_batch_num = 6
        rec.rec_image_shape = [3, 48, 320]
        rec.cfg = SimpleNamespace(lang_type="ch", font_path=None)
        rec.seen_batches = []
        rec.session = MagicMock()
        rec.session.infer_argmax.side_effect = lambda batch: (
            rec.seen_batches.append(batch) or np.zeros((1, 4), dtype=np.int64)
        )
        rec.postprocess_op = MagicMock(return_value=([("ok", 0.9)], [None]))
        return rec

    crop = np.zeros((32, 100, 3), dtype=np.uint8)
    sub = _make_rec(_CustomRecognizer)
    out = sub(TextRecInput(img=[crop], return_word_box=False))
    assert sub.called == 1
    assert np.array_equal(sub.seen_batches[0][0], sentinel)
    assert out.txts == ("ok",)

    inst = _make_rec(TextRecognizer)

    def _instance_override(img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
        inst.called += 1
        return sentinel.copy()

    inst.resize_norm_img = _instance_override
    out_inst = inst(TextRecInput(img=[crop], return_word_box=False))
    assert inst.called == 1
    assert np.array_equal(inst.seen_batches[0][0], sentinel)
    assert out_inst.txts == ("ok",)


def test_get_rotate_crop_image_matches_full_warp_and_does_not_mutate_points():
    rng = np.random.RandomState(0)
    img = rng.randint(0, 256, size=(200, 300, 3), dtype=np.uint8)
    pts = np.array([[40, 50], [180, 62], [175, 98], [35, 86]], dtype=np.float32)
    pts_copy = pts.copy()

    cropped = get_rotate_crop_image(img, pts)
    assert np.array_equal(pts, pts_copy)

    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    dst_std = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    full_m = cv2.getPerspectiveTransform(pts, dst_std)
    expected = cv2.warpPerspective(
        img,
        full_m,
        (w, h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    # Shifting the quad by (x0, y0) changes float32 homography rounding by at most 1 LSB.
    assert np.abs(cropped.astype(np.int16) - expected.astype(np.int16)).max() <= 1

    # Out-of-bounds box falls back to full image cleanly.
    oob = np.array([[-5, 10], [80, 10], [80, 40], [-5, 40]], dtype=np.float32)
    assert get_rotate_crop_image(img, oob).shape == (30, 85, 3)


def test_map_img_to_original_identity_and_build_final_output_skips_when_unused(
    monkeypatch,
):
    crops = [np.zeros((16, 40, 3), dtype=np.uint8)]
    assert map_img_to_original(crops, 1.0, 1.0) is crops

    called = []

    def fail_if_called(*args, **kwargs):
        called.append(True)
        raise AssertionError("map_img_to_original should not run without word boxes")

    import rapidocr.main as main_mod

    monkeypatch.setattr(main_mod, "map_img_to_original", fail_if_called)
    engine = RapidOCR(params={"Global.return_word_box": False})
    ori = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = np.array([[[5, 5], [50, 5], [50, 25], [5, 25]]], dtype=np.float32)
    det_res = TextDetOutput(img=ori, boxes=boxes, scores=[0.9])
    rec_res = TextRecOutput(
        imgs=crops, txts=("hello",), scores=(0.95,), word_results=(None,)
    )
    op_record = {"preprocess": {"ratio_h": 2.0, "ratio_w": 2.0}}

    out = engine.build_final_output(
        ori, det_res, MagicMock(cls_res=None, elapse=0.0), rec_res, crops, op_record
    )
    assert out.txts == ("hello",)
    assert called == []
