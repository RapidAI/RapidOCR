# -*- encoding: utf-8 -*-
import shlex
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

import rapidocr.main as main_module
from rapidocr.cli import TEST_IMG_URL
from rapidocr.main import main, parse_args
from rapidocr.utils.benchmark import (
    ImageBenchmark,
    format_report,
    get_env_info,
    run_benchmark,
)
from rapidocr.utils.load_image import LoadImageError
from rapidocr.utils.output import RapidOCROutput

tests_dir = root_dir / "tests" / "test_files"
img_path = tests_dir / "ch_en_num.jpg"


class FakeEngine:
    """Stands in for RapidOCR so the tests need no models."""

    def __init__(self, elapse_list=(0.01, 0.002, 0.03)):
        self.elapse_list = list(elapse_list)
        self.calls = 0
        self.cfg = None

    def __call__(self, img):
        self.calls += 1
        return RapidOCROutput(img=img, txts=("a", "b"), elapse_list=self.elapse_list)


def test_parse_args_defaults():
    args = parse_args(["benchmark"])

    assert args.command == "benchmark"
    assert args.images == [TEST_IMG_URL]
    assert args.warmup == 2
    assert args.runs == 10


def test_parse_args_custom():
    args = parse_args(shlex.split("benchmark --images a.jpg b.png --warmup 1 --runs 3"))

    assert args.images == ["a.jpg", "b.png"]
    assert args.warmup == 1
    assert args.runs == 3


@pytest.mark.parametrize("cmd", ["--warmup 0", "--runs 0", "--runs -2", "--runs x"])
def test_parse_args_rejects_bad_counts(cmd, capsys):
    with pytest.raises(SystemExit):
        parse_args(shlex.split(f"benchmark {cmd}"))
    assert "error: argument" in capsys.readouterr().err


def test_run_benchmark_counts_warmup_and_runs():
    engine = FakeEngine()

    results = run_benchmark(engine, [img_path], warmup=2, runs=5)

    assert engine.calls == 7
    assert len(results) == 1
    bench = results[0]
    assert bench.name == "ch_en_num.jpg"
    assert bench.height > 0 and bench.width > 0
    assert bench.num_txts == 2
    assert len(bench.total_ms) == 5
    assert all(ms >= 0 for ms in bench.total_ms)
    assert bench.stage_ms["det"] == pytest.approx([10.0] * 5)
    assert bench.stage_ms["cls"] == pytest.approx([2.0] * 5)
    assert bench.stage_ms["rec"] == pytest.approx([30.0] * 5)


def test_run_benchmark_skips_disabled_stages():
    engine = FakeEngine(elapse_list=(0.01, None, 0.03))

    bench = run_benchmark(engine, [img_path], warmup=1, runs=2)[0]

    assert "cls" not in bench.stage_ms
    report = format_report([bench], warmup=1, runs=2)
    row = next(x for x in report.splitlines() if x.startswith("ch_en_num.jpg"))
    assert row.split()[-3:] == ["10.0", "-", "30.0"]


@pytest.mark.parametrize("warmup,runs", [(0, 1), (1, 0)])
def test_run_benchmark_rejects_bad_counts(warmup, runs):
    engine = FakeEngine()

    with pytest.raises(ValueError):
        run_benchmark(engine, [img_path], warmup=warmup, runs=runs)
    assert engine.calls == 0


def test_run_benchmark_missing_image(tmp_path):
    with pytest.raises(LoadImageError, match="does not exist"):
        run_benchmark(FakeEngine(), [tmp_path / "missing.jpg"], warmup=1, runs=1)


def test_format_report_aggregates():
    bench = ImageBenchmark(name="a.jpg", height=20, width=10, num_txts=4)
    bench.total_ms = [30.0, 10.0, 20.0, 60.0]
    bench.stage_ms = {"det": [5.0, 7.0], "rec": [1.0, 3.0]}

    report = format_report([bench], {"python": "3.x"}, warmup=1, runs=4)
    lines = report.splitlines()

    assert "python      3.x" in lines
    assert "runs        4 per image, after 1 warm-up run(s)" in lines
    row = next(x for x in lines if x.startswith("a.jpg"))
    # size, lines, mean, median, min, det, cls, rec
    assert row.split()[1:] == ["10x20", "4", "30.0", "25.0", "10.0", "6.0", "-", "2.0"]


def test_format_report_one_row_per_image():
    results = run_benchmark(FakeEngine(), [img_path, img_path], warmup=1, runs=1)

    report = format_report(results, warmup=1, runs=1)

    rows = [x for x in report.splitlines() if x.startswith("ch_en_num.jpg")]
    assert len(rows) == 2


def test_get_env_info_reads_engine_config():
    stage = {"engine_type": "onnxruntime", "ocr_version": "v", "model_type": "m"}
    cfg = OmegaConf.create(
        {
            "Global": {"use_det": True, "use_cls": False, "use_rec": True},
            "Det": stage,
            "Cls": dict(stage, engine_type="openvino"),
            "Rec": dict(stage, engine_type="no_such_engine"),
        }
    )

    info = get_env_info(cfg)

    assert info["python"] and info["platform"] and info["cpu_count"]
    assert info["det"] == "onnxruntime v m"
    assert info["rec"] == "no_such_engine v m"
    assert "cls" not in info and "openvino" not in info
    assert info["onnxruntime"]
    assert info["no_such_engine"] == "not installed"


def test_get_env_info_without_cfg():
    assert set(get_env_info()) == {"python", "platform", "cpu_count"}


def test_cli_benchmark(monkeypatch, capsys):
    engines = []

    def fake_rapidocr(params=None):
        engines.append(FakeEngine())
        return engines[-1]

    monkeypatch.setattr(main_module, "RapidOCR", fake_rapidocr)

    main(shlex.split(f"benchmark --images {img_path} --warmup 1 --runs 2"))
    output = capsys.readouterr().out

    assert engines[0].calls == 3
    assert output.startswith("RapidOCR benchmark")
    assert "2 per image, after 1 warm-up run(s)" in output
    assert "ch_en_num.jpg" in output
