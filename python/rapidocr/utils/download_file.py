# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import requests
from tqdm import tqdm

from .utils import get_file_sha256


@dataclass
class DownloadFileInput:
    file_url: str
    save_path: Union[str, Path]
    logger: logging.Logger
    sha256: Optional[str] = None
    verbose: bool = True


class DownloadFile:
    BLOCK_SIZE = 1024  # 1 KiB
    REQUEST_TIMEOUT = 60

    @classmethod
    def run(cls, input_params: DownloadFileInput):
        cls.verbose = input_params.verbose
        save_path = Path(input_params.save_path)
        logger = input_params.logger

        cls._ensure_parent_dir_exists(save_path)

        if cls._should_skip_download(save_path, input_params.sha256, logger):
            return

        response = cls._make_http_request(input_params.file_url, logger)
        # Download to a temporary file first so an interrupted or corrupt
        # download never leaves a partial file at save_path, where a later
        # run would mistake it for a complete download.
        tmp_path = save_path.with_name(f".{save_path.name}.part")
        try:
            cls._save_response_with_progress(response, tmp_path, logger)
            if input_params.sha256 is not None and not cls.check_file_sha256(
                tmp_path, input_params.sha256
            ):
                raise DownloadFileException(
                    f"SHA256 mismatch for {input_params.file_url}: "
                    f"expected {input_params.sha256}, "
                    f"got {get_file_sha256(tmp_path)}"
                )
            os.replace(tmp_path, save_path)
            logger.info("Successfully saved to: %s", save_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        finally:
            response.close()

    @staticmethod
    def _ensure_parent_dir_exists(save_path: Path):
        save_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _should_skip_download(
        cls, save_path: Path, sha256: Optional[str], logger: logging.Logger
    ) -> bool:
        if not save_path.exists():
            return False

        if sha256 is None:
            logger.info("%s already exists, skipping download.", save_path)
            return True

        if cls.check_file_sha256(save_path, sha256):
            logger.info("%s already exists and is valid, skipping download.", save_path)
            return True

        logger.warning(
            "%s already exists but SHA256 mismatched, re-downloading.", save_path
        )
        return False

    @classmethod
    def _make_http_request(cls, file_url: str, logger: logging.Logger):
        logger.info("Downloading %s", file_url)
        response = requests.get(
            file_url, stream=True, timeout=cls.REQUEST_TIMEOUT
        )
        response.raise_for_status()
        return response

    @classmethod
    def _save_response_with_progress(cls, response, save_path: Path, logger):
        total_size = int(response.headers.get("content-length", 0))
        progress_bar = tqdm(
            total=total_size,
            unit="iB",
            unit_scale=True,
            disable=not cls.verbose,
            file=sys.stdout,
        )
        with open(save_path, "wb") as file, progress_bar:
            for data in response.iter_content(chunk_size=cls.BLOCK_SIZE):
                progress_bar.update(len(data))
                file.write(data)

    @staticmethod
    def check_file_sha256(file_path: Union[str, Path], expected_sha256: str) -> bool:
        return get_file_sha256(file_path) == expected_sha256


class DownloadFileException(Exception):
    pass
