# -*- encoding: utf-8 -*-
import sys
from pathlib import Path

import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode  # noqa: E402


def test_ctc_decode_does_not_mutate_caller_character_list():
    chars = ["a", "b", "c"]
    decoder1 = CTCLabelDecode(character=chars)
    assert chars == ["a", "b", "c"]

    decoder2 = CTCLabelDecode(character=chars)
    assert decoder1.character == decoder2.character
    assert decoder2.character == ["blank", "a", "b", "c", " "]


def test_ctc_decode_without_text_prob_matches_selected_length_and_blank_conf():
    decoder = CTCLabelDecode(character=["a", "b"])

    # Batch item 0: "ab" with blanks & duplicates -> 2 selected chars
    # Batch item 1: all blanks -> 0 selected chars, confidence should be 0
    text_index = np.array(
        [
            [0, 1, 1, 0, 2, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    line_results, word_infos = decoder.decode(
        text_index,
        text_prob=None,
        return_word_box=True,
        remove_duplicate=True,
    )

    assert line_results[0] == ("ab", 1.0)
    assert line_results[1] == ("", 0.0)
    assert word_infos[0].confs == [1, 1]
    assert word_infos[0].char_confs == [[1, 1]]
    assert word_infos[1].confs == [0]


def test_ctc_decode_batched_return_word_box_default_wh_ratio():
    decoder = CTCLabelDecode(character=["a", "b", "c"])
    # Batch size 2, 4 timesteps, 5 classes ("blank", "a", "b", "c", " ")
    preds = np.zeros((2, 4, len(decoder.character)), dtype=np.float32)
    preds[:, :, 0] = 0.9
    # Sample 0: "ab"
    preds[0, 0, 0], preds[0, 0, decoder.dict["a"]] = 0.0, 0.8
    preds[0, 2, 0], preds[0, 2, decoder.dict["b"]] = 0.0, 0.7
    # Sample 1: "c"
    preds[1, 1, 0], preds[1, 1, decoder.dict["c"]] = 0.0, 0.95

    line_results, word_infos = decoder(preds, return_word_box=True)

    assert line_results == [("ab", 0.75), ("c", 0.95)]
    assert len(word_infos) == 2
    assert word_infos[0].words == [["a", "b"]]
    assert word_infos[1].words == [["c"]]
    assert word_infos[0].line_txt_len == pytest.approx(4.0)
    assert word_infos[1].line_txt_len == pytest.approx(4.0)
