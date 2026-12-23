# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import shlex
import shutil
from pathlib import Path

import pytest
from pytest import mark

root_dir = Path(__file__).resolve().parent.parent

import rapidocr.cli as cli_module
import rapidocr.main as main_module
from rapidocr import LangRec, RapidOCR
from rapidocr.main import main
from rapidocr.utils.output import RapidOCROutput

tests_dir = root_dir / "tests" / "test_files"
img_path = tests_dir / "ch_en_num.jpg"


@pytest.fixture()
def engine():
    engine = RapidOCR()
    return engine


@mark.parametrize("cmd,gt", [(f"--img_path {img_path}", "正品促销")])
def test_cli(capsys, cmd, gt):
    main(shlex.split(cmd))
    output = capsys.readouterr().out.strip()
    assert gt in output


@mark.parametrize("cmd", [f"download_models --config {tests_dir}/test_config.yaml"])
def test_cli_download_models(capsys, cmd):
    main(shlex.split(cmd))
    output = capsys.readouterr().out.strip()
    assert "Models downloaded to" in output

    model_dir = Path("./test_models").expanduser().resolve()
    assert model_dir.exists()
    shutil.rmtree(model_dir)


@mark.parametrize("cmd", [f"config --save_cfg_file {tests_dir}/config.yaml"])
def test_cli_config(capsys, cmd):
    main(shlex.split(cmd))
    output = capsys.readouterr().out.strip()

    assert "The config file has saved in" in output

    cfg_yaml_path = tests_dir / "config.yaml"
    assert cfg_yaml_path.exists()
    cfg_yaml_path.unlink()


@mark.parametrize("cmd", ["check"])
def test_cli_check(monkeypatch, capsys, cmd):
    class DummyRapidOCR:
        def __init__(self, params=None):
            pass

        def __call__(self, img_url):
            return RapidOCROutput(txts=("正品促销",))

    monkeypatch.setattr(main_module, "RapidOCR", DummyRapidOCR)

    main(shlex.split(cmd))
    output = capsys.readouterr().out.strip()

    assert "Success! rapidocr is installed correctly!" in output


def test_check_required_files_missing(monkeypatch, tmp_path):
    missing_file = tmp_path / "missing.yaml"
    monkeypatch.setattr(cli_module, "REQUIRED_PACKAGE_FILES", [missing_file])

    with pytest.raises(FileNotFoundError, match="missing required package files"):
        cli_module.check_required_files()


def test_cli_check_validates_required_files_before_engine(monkeypatch):
    def raise_missing_file():
        raise FileNotFoundError("missing package file")

    def init_engine(*args, **kwargs):
        raise AssertionError("RapidOCR should not be initialized")

    monkeypatch.setattr(main_module, "check_required_files", raise_missing_file)
    monkeypatch.setattr(main_module, "RapidOCR", init_engine)

    with pytest.raises(FileNotFoundError, match="missing package file"):
        main(["check"])


@mark.parametrize(
    "cmd,img_name",
    [
        (
            f"--img_path {img_path} -vis --vis_save_dir {tests_dir}",
            f"{img_path.stem}_vis.png",
        ),
        (
            f"--img_path {img_path} -vis --vis_save_dir {tests_dir} -word",
            f"{img_path.stem}_vis_single.png",
        ),
    ],
)
def test_cli_vis(cmd, img_name):
    main(shlex.split(cmd))
    vis_path = tests_dir / img_name
    assert vis_path.exists()
    vis_path.unlink()


@mark.parametrize(
    "extra_args,suffix", [([], "_vis.png"), (["-word"], "_vis_single.png")]
)
def test_cli_vis_new_dir_and_non_ascii_name(tmp_path, extra_args, suffix):
    non_ascii_img = tmp_path / "测试.jpg"
    shutil.copyfile(img_path, non_ascii_img)
    save_dir = tmp_path / "new_dir"

    main(
        ["--img_path", str(non_ascii_img), "-vis", "--vis_save_dir", str(save_dir)]
        + extra_args
    )

    assert [p.name for p in save_dir.iterdir()] == [f"测试{suffix}"]


def test_cli_lang_type():
    img_path = tests_dir / "japan.jpg"
    cmd = f"--img_path {img_path} --lang_type japan -vis --vis_save_dir {tests_dir}"
    vis_path = tests_dir / f"{img_path.stem}_vis.png"

    main(shlex.split(cmd))
    assert vis_path.exists()
    vis_path.unlink()


def test_cli_lang_type_passed_to_engine(monkeypatch):
    captured_params = {}

    class DummyRapidOCR:
        def __init__(self, params=None):
            captured_params.update(params or {})

        def __call__(self, img_path):
            return RapidOCROutput()

    monkeypatch.setattr("rapidocr.main.RapidOCR", DummyRapidOCR)

    main(shlex.split(f"--img_path {img_path} --lang_type japan"))

    assert captured_params["Rec.lang_type"] == LangRec.JAPAN


def test_cli_vis_empty_result(monkeypatch, tmp_path):
    class DummyRapidOCR:
        def __init__(self, params=None):
            pass

        def __call__(self, img_path):
            return RapidOCROutput()

    monkeypatch.setattr("rapidocr.main.RapidOCR", DummyRapidOCR)

    main(shlex.split(f"--img_path {img_path} -vis --vis_save_dir {tmp_path}"))

    assert not (tmp_path / f"{img_path.stem}_vis.png").exists()


def test_cli_word_vis_empty_result(monkeypatch, tmp_path):
    class DummyRapidOCR:
        def __init__(self, params=None):
            pass

        def __call__(self, img_path, return_word_box=False):
            return RapidOCROutput()

    monkeypatch.setattr("rapidocr.main.RapidOCR", DummyRapidOCR)

    main(shlex.split(f"--img_path {img_path} -vis --vis_save_dir {tmp_path} -word"))

    assert not (tmp_path / f"{img_path.stem}_vis_single.png").exists()
