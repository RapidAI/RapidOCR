# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
from types import SimpleNamespace

import numpy as np
import pytest
from rapidocr.utils.typings import EngineType, LangRec

from tests.helpers import (
    block_bidi_import,
    install_fake_bidi,
    install_missing_runtime_stubs,
)


def _import_rtl_modules(monkeypatch):
    install_missing_runtime_stubs(monkeypatch)
    from rapidocr import main as rapidocr_main
    from rapidocr.ch_ppocr_rec import main as rec_main
    from rapidocr.utils import utils
    from rapidocr.utils.model_resolver import normalize_lang

    return rapidocr_main, rec_main, utils, normalize_lang


def test_validate_rtl_dependency_reports_extra(monkeypatch):
    _, _, utils, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    with pytest.raises(ModuleNotFoundError, match=r"rapidocr\[rtl\]"):
        utils.validate_rtl_dependency()


def test_reorder_bidi_for_display_uses_bidi_algorithm(monkeypatch):
    _, _, utils, _ = _import_rtl_modules(monkeypatch)
    install_fake_bidi(monkeypatch)

    assert utils.reorder_bidi_for_display(("abc", "123")) == ("cba", "321")


def test_arabic_dependency_is_checked_before_engine_initialization(monkeypatch):
    _, rec_main, _, _ = _import_rtl_modules(monkeypatch)
    engine_called = False

    def fail_get_engine(_engine_type):
        nonlocal engine_called
        engine_called = True
        raise AssertionError(
            "engine initialization must happen after dependency validation"
        )

    def missing_dependency():
        raise ModuleNotFoundError("RTL dependency is missing")

    monkeypatch.setattr(rec_main, "get_engine", fail_get_engine)
    monkeypatch.setattr(rec_main, "validate_rtl_dependency", missing_dependency)

    cfg = SimpleNamespace(lang_type=LangRec.ARABIC, engine_type=EngineType.ONNXRUNTIME)
    with pytest.raises(ModuleNotFoundError, match="RTL dependency is missing"):
        rec_main.TextRecognizer(cfg)

    assert engine_called is False


def test_arabic_enum_is_normalized_for_rtl_detection(monkeypatch):
    _, rec_main, _, normalize_lang = _import_rtl_modules(monkeypatch)
    assert normalize_lang(LangRec.ARABIC) in rec_main.RTL_LANGS


def test_rapidocr_init_validates_rtl_dependency_when_use_rec_enabled(monkeypatch):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    with pytest.raises(ModuleNotFoundError, match=r"rapidocr\[rtl\]"):
        rapidocr_main.RapidOCR(params={"Rec.lang_type": LangRec.ARABIC})


def test_rapidocr_validates_rtl_dependency_before_det_when_use_rec_enabled_on_call(
    monkeypatch,
):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    engine = rapidocr_main.RapidOCR(
        params={"Global.use_rec": False, "Rec.lang_type": LangRec.ARABIC}
    )

    def fail_det(*args, **kwargs):
        raise AssertionError("detection must not run when RTL dependency is missing")

    monkeypatch.setattr(engine, "detect_and_crop", fail_det)

    with pytest.raises(ModuleNotFoundError, match=r"rapidocr\[rtl\]"):
        engine(np.zeros((32, 32, 3), dtype=np.uint8), use_rec=True)


def test_reorder_bidi_restores_logical_order_for_arabic(monkeypatch):
    pytest.importorskip("bidi")
    _, _, utils, _ = _import_rtl_modules(monkeypatch)
    from bidi.algorithm import get_display

    logical = "السلام عليكم ورحمة الله"
    visual = get_display(logical)

    assert visual != logical
    assert utils.reorder_bidi_for_display((visual,))[0] == logical
    assert (logical[0], logical[-1]) == ("\u0627", "\u0647")


def test_reorder_bidi_mixed_text_is_not_involutive(monkeypatch):
    pytest.importorskip("bidi")
    _, _, utils, _ = _import_rtl_modules(monkeypatch)

    mixed = "abc السلام 123!"
    once = utils.reorder_bidi_for_display((mixed,))[0]
    twice = utils.reorder_bidi_for_display((once,))[0]

    assert once != mixed
    assert twice != mixed


def test_rapidocr_skips_rtl_validation_for_non_rtl_lang(monkeypatch):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    engine = rapidocr_main.RapidOCR(params={"Rec.lang_type": LangRec.CH})

    assert engine.use_rec is True


def test_rapidocr_skips_rtl_validation_when_rec_disabled(monkeypatch):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    engine = rapidocr_main.RapidOCR(
        params={"Global.use_rec": False, "Rec.lang_type": LangRec.ARABIC}
    )

    assert engine.use_rec is False


@pytest.mark.parametrize("lang_type", ["arabic", "ARABIC", " Arabic ", "Arabic"])
def test_rapidocr_normalizes_rtl_lang_string_variants(monkeypatch, lang_type):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    with pytest.raises(ModuleNotFoundError, match=r"rapidocr\[rtl\]"):
        rapidocr_main.RapidOCR(params={"Rec.lang_type": lang_type})


def test_rapidocr_accepts_rtl_lang_when_bidi_is_available(monkeypatch):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    install_fake_bidi(monkeypatch, lambda text: text)

    engine = rapidocr_main.RapidOCR(params={"Rec.lang_type": LangRec.ARABIC})

    assert engine.use_rec is True


def test_rapidocr_skips_rtl_recheck_after_rec_model_loaded(monkeypatch):
    rapidocr_main, _, _, _ = _import_rtl_modules(monkeypatch)
    block_bidi_import(monkeypatch)

    engine = rapidocr_main.RapidOCR(
        params={"Global.use_rec": False, "Rec.lang_type": LangRec.ARABIC}
    )
    engine.text_rec = object()
    engine.update_params(use_rec=True)

    assert engine.use_rec is True
