import hashlib
import importlib.util
import logging
import sys
import types

import pytest

from tests.helpers import install_missing_runtime_stubs

logger = logging.getLogger("test_download_file")


class FakeResponse:
    def __init__(self, chunks, fail=False):
        self.chunks = chunks
        self.fail = fail
        self.headers = {"content-length": str(sum(len(c) for c in chunks))}
        self.closed = False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=1024):
        yield from self.chunks
        if self.fail:
            raise ConnectionError("connection dropped mid-download")

    def close(self):
        self.closed = True


@pytest.fixture()
def download_file(monkeypatch):
    install_missing_runtime_stubs(monkeypatch)
    if importlib.util.find_spec("tqdm") is None and "tqdm" not in sys.modules:
        tqdm_mod = types.ModuleType("tqdm")

        class FakeTqdm:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def update(self, n):
                pass

        tqdm_mod.tqdm = FakeTqdm
        monkeypatch.setitem(sys.modules, "tqdm", tqdm_mod)

    from rapidocr.utils import download_file as module

    return module


def run_download(module, monkeypatch, save_path, response, sha256=None):
    monkeypatch.setattr(
        module.requests,
        "get",
        lambda url, stream=True, timeout=None: response,
    )
    module.DownloadFile.run(
        module.DownloadFileInput(
            file_url="https://example.com/model.onnx",
            save_path=save_path,
            logger=logger,
            sha256=sha256,
        )
    )


def test_download_verifies_sha256(download_file, monkeypatch, tmp_path):
    save_path = tmp_path / "model.onnx"
    content = b"model-content"
    sha256 = hashlib.sha256(content).hexdigest()

    run_download(download_file, monkeypatch, save_path, FakeResponse([content]), sha256)

    assert save_path.read_bytes() == content
    assert list(tmp_path.iterdir()) == [save_path]


def test_download_sha256_mismatch_leaves_no_file(download_file, monkeypatch, tmp_path):
    save_path = tmp_path / "model.onnx"
    sha256 = hashlib.sha256(b"expected-content").hexdigest()

    with pytest.raises(download_file.DownloadFileException, match="SHA256 mismatch"):
        run_download(
            download_file,
            monkeypatch,
            save_path,
            FakeResponse([b"corrupt!"]),
            sha256,
        )

    assert not save_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_leaves_no_partial_file(
    download_file, monkeypatch, tmp_path
):
    save_path = tmp_path / "dict.txt"

    with pytest.raises(ConnectionError):
        run_download(
            download_file,
            monkeypatch,
            save_path,
            FakeResponse([b"partial"], fail=True),
        )

    assert not save_path.exists()
    assert list(tmp_path.iterdir()) == []

    run_download(download_file, monkeypatch, save_path, FakeResponse([b"full-content"]))
    assert save_path.read_bytes() == b"full-content"
