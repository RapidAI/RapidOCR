# -*- encoding: utf-8 -*-
from types import SimpleNamespace

import numpy as np
import pytest
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.cal_rec_boxes import CalRecBoxes
from rapidocr.ch_ppocr_rec import TextRecOutput
from rapidocr.ch_ppocr_rec.main import TextRecognizer
from rapidocr.ch_ppocr_rec.typings import TextRecInput
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode
from rapidocr.utils.utils import get_bidi_positions, reorder_bidi_for_display

from tests.helpers import TEST_FILES_DIR

bidi_algorithm = pytest.importorskip("bidi.algorithm")

LINE_BOX = np.array([[0, 0], [640, 0], [640, 48], [0, 48]], dtype=np.float32)


def recognize_line(visual: str, return_single_char_box: bool = False):
    """Run the recognizer on a line whose model output reads visual left to right.

    A "|" in visual is a wide gap, which splits a word in the image.
    """
    decoder = CTCLabelDecode(character=sorted(set(visual) - {" ", "|"}))
    steps = []
    for char in visual:
        steps += [0] * 6 if char == "|" else [decoder.dict[char]]
    preds = np.zeros((1, 2 * len(steps)), dtype=np.int64)
    preds[0, ::2] = steps  # blanks in between
    # Scores fall from left to right, so each one tells where its box should be.
    probs = np.linspace(0.99, 0.5, preds.size).reshape(preds.shape)

    recognizer = TextRecognizer.__new__(TextRecognizer)
    recognizer.session = SimpleNamespace(infer_argmax=lambda _: (preds, probs))
    recognizer.postprocess_op = decoder
    recognizer.rec_batch_num = 6
    recognizer.rec_image_shape = [3, 48, 320]
    recognizer.cfg = SimpleNamespace(lang_type=LangRec.ARABIC, font_path=None)

    img = np.zeros((48, 640, 3), dtype=np.uint8)
    rec_res: TextRecOutput = recognizer(TextRecInput(img=img, return_word_box=True))
    rec_res = CalRecBoxes()([img], [LINE_BOX.copy()], rec_res, return_single_char_box)
    return rec_res.txts[0], rec_res.word_results[0]


def left_edges(word_result):
    return [min(x for x, _ in box) for _, _, box in word_result]


@pytest.mark.parametrize(
    "logical",
    [
        "رقم الفاتورة",
        "المبلغ 1250 ريال",
        "شركة Acme Trading في الرياض",
        "المدة (سنة) كاملة",
        "شركة (Acme Trading) المحدودة",
        "رقم (ISO 9001) معتمد",
        "شركة Acme Trading، الرياض",
        "استخدم Visual Studio! الآن",
        "جهاز الـHP G8 جديد",
        "رقم بـ(ISO Trading A4) معتمد",
    ],
)
def test_words_follow_txts(logical):
    visual = bidi_algorithm.get_display(logical)
    txt, word_result = recognize_line(visual)

    assert txt == logical
    assert [word for word, _, _ in word_result] == logical.split()


def test_boxes_stay_on_their_words():
    # In the image, from the right: شركة, then "Acme Trading" left to right, then في
    visual = bidi_algorithm.get_display("شركة Acme Trading في")
    _, word_result = recognize_line(visual)

    company, acme, trading, fi = left_edges(word_result)
    assert fi < acme < trading < company
    scores = [score for _, score, _ in word_result]
    assert scores[3] > scores[1] > scores[2] > scores[0]


def test_split_word_keeps_its_boxes():
    visual = bidi_algorithm.get_display("شركة (Office G8) هنا").replace("ice", "|ice")
    txt, word_result = recognize_line(visual)

    assert txt == "شركة (Office G8) هنا"
    assert [word for word, _, _ in word_result] == ["شركة", "(Off", "ice", "G8)", "هنا"]
    company, off, ice, g8, here = left_edges(word_result)
    assert here < off < ice < g8 < company


def test_single_char_boxes_follow_txts():
    logical = "رقم 12"
    txt, word_result = recognize_line(bidi_algorithm.get_display(logical), True)

    assert txt == logical
    assert [char for char, _, _ in word_result] == ["ر", "ق", "م", "1", "2"]
    ra, qaf, mim, one, two = left_edges(word_result)
    assert one < two < mim < qaf < ra


@pytest.mark.parametrize(
    "visual", ["ةروتافلا مقر", "abc مقر 123!", "لاير 1,250.50 :غلبملا", "aa aa", ""]
)
def test_bidi_positions_match_reordered_text(visual):
    reordered = [""] * len(visual)
    for char, position in zip(visual, get_bidi_positions(visual)):
        reordered[position] = char

    assert "".join(reordered) == reorder_bidi_for_display((visual,))[0]


def test_arabic_image_words_equal_txts():
    engine = RapidOCR(
        params={
            "Rec.lang_type": LangRec.ARABIC,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    )
    result = engine(TEST_FILES_DIR / "arabic.png", return_word_box=True)

    assert len(result.txts) == len(result.word_results) > 0
    for txt, words in zip(result.txts, result.word_results):
        assert "".join(word for word, _, _ in words) == "".join(txt.split())
