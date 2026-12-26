# RapidOCR Python Contributing Guide

Thanks for your interest in contributing to the RapidOCR Python codebase! This guide explains how to set up your environment, develop, and submit changes for the `python` directory, including running tests and opening pull requests.

## Prerequisites

- Python >= 3.8, < 4 (verified on 3.8–3.13; 3.10+ recommended)
- Git
- A GitHub account
- Docker (optional, only for multi-engine test environments)

---

## 1. Fork and clone the repository

Contributions are submitted via Pull Request. Fork the repo to your account first:

1. Open the [RapidOCR repository](https://github.com/RapidAI/RapidOCR) and click **Fork** in the top-right corner.
2. Clone **your own fork** and add the upstream repo as `upstream`:

```bash
git clone https://github.com/YOUR_USERNAME/RapidOCR.git
cd RapidOCR
git remote add upstream https://github.com/RapidAI/RapidOCR.git
git remote -v   # origin = your fork (push target); upstream = main repo (pull only)
```

This keeps `origin` pointing at your fork, so you cannot push to the main repo by mistake. To sync the latest upstream changes during development:

```bash
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
```

> If you already cloned the main repo directly: run `git remote rename origin upstream`, then `git remote add origin https://github.com/YOUR_USERNAME/RapidOCR.git`. The result is equivalent.

---

## 2. Enter the Python directory and set up the environment

```bash
cd python
```

Use a virtual environment to avoid conflicts with the system Python:

```bash
# Using venv
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Or using conda
conda create -n rapidocr python=3.10
conda activate rapidocr
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install pytest pytest-cov   # for running tests and coverage
```

### Optional: use uv instead of venv + pip

If you already have [uv](https://docs.astral.sh/uv/) installed, you can replace the virtual-environment and dependency-installation steps above with it — the result is equivalent:

```bash
# From the python directory
uv venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows
uv pip install -r requirements.txt pytest pytest-cov
```

Once you choose uv, replace every later `pip install xxx` in this guide with `uv pip install xxx` (e.g. `uv pip install onnxruntime`, `uv pip install pre-commit`). Virtual environments created by uv do not include the `pip` binary, so running `pip` directly fails with `No module named pip`.

uv does not read `PIP_INDEX_URL`; if you use a mirror, set `UV_INDEX_URL` instead:

```bash
UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple uv pip install -r requirements.txt pytest pytest-cov
```

> Only the installer changes — no need to modify `pyproject.toml` or create a `uv.lock`.

> **Do not run `pip install -e .`.** When working from the `python` directory, Python imports the local `rapidocr` package directly from the current directory, so code changes take effect immediately; tests also resolve `rapidocr` to the source via `sys.path`. This is simpler and avoids issues such as version discovery during installation.

**You must install an inference engine.** `requirements.txt` does not include one; since `rapidocr>=2.0.6` ONNX Runtime is no longer a dependency either, but remains the default engine. For development, start with the CPU build:

```bash
pip install onnxruntime
```

Install other engines (OpenVINO / PaddlePaddle / PyTorch / MNN / TensorRT) as needed — see the [inference engine guide](https://rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/how_to_use_infer_engine/) and [installation docs](https://rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/install/).

**Model availability**: the repo ships small detection / classification / recognition models (`python/rapidocr/models/`); larger models are downloaded automatically on first use, **which requires network access**. You can also pre-download from the `python` directory with `python -m rapidocr.main download_models`. For offline development, make sure the required models are present.

---

## 3. Install code formatting and pre-commit hooks

The project uses **ruff** (`ruff-check` + `ruff-format`, line length 88) for consistent code style; the config lives in `.pre-commit-config.yaml` at the repo root.

```bash
# From the python directory with your venv activated
pip install pre-commit

# Go to the repository root to install Git hooks
cd ..   # if you are in python/, go back to the repo root
pre-commit install
```

After installation, each `git commit` runs the configured checks; if they fail, the commit is rejected. Fix the reported issues and commit again. You can also run checks manually:

```bash
# From the repository root
pre-commit run --all-files
```

> **Note**: `ruff-check` is configured with `--fix --unsafe-fixes`, which **modifies files automatically** (including fixes marked as unsafe). Review the changes with `git diff` before committing — do not commit blindly.

---

## 4. Run unit tests (establish a baseline)

From the **`python`** directory:

```bash
# Run all tests
pytest tests/ -v

# Run specific test files
pytest tests/test_input.py -v
pytest tests/test_det_cls_rec.py -v

# Run with coverage
pytest tests/ -v --cov=rapidocr

# Show skip reasons (-rs)
pytest tests/ -v -rs
```

**Run the tests once on the main branch and record the results before making changes.** Some tests are `skip`ped or fail because a given inference engine or model is missing on your machine — these are environment-related baseline differences. Use `-rs` to list skip reasons, so you can tell "pre-existing baseline failures" apart from "failures introduced by your change".

---

## 5. Reproduce the issue or add a new feature

### Where to go for each topic

Blank issues are disabled in this repo (`blank_issues_enabled: false`). Choose the right venue:

| Topic | Where | Notes |
|-------|-------|-------|
| Bug report | [GitHub Issues](https://github.com/RapidAI/RapidOCR/issues) | Use the `bug.md` template: environment, reproduction steps, expected vs. actual results |
| Feature request / idea | [Discussions · Ideas](https://github.com/RapidAI/RapidOCR/discussions/categories/ideas) | Do not open an issue; discuss and vote here first |
| Usage question | [Discussions · Q&A](https://github.com/RapidAI/RapidOCR/discussions/categories/q-a) | Ask and answer questions |

Before starting work, comment on the issue to say you are taking it, to avoid duplicated effort.

### Reproducing a bug

1. Pick an issue on GitHub Issues or create one using the template.
2. Reproduce the problem locally using the code under the `python` directory and the issue description.
3. Locate and fix the code in `rapidocr/` or `tests/` until the issue is resolved.

### Adding a new feature

1. Discuss the requirement and approach with maintainers or in Discussions/Issues first.
2. Implement the feature under `rapidocr/`, following the existing style (ruff, line length 88; formatting is handled by pre-commit).
3. Add unit tests for the new feature.

---

## 6. Write the corresponding unit tests

- Place test files under **`python/tests/`** with names like `test_*.py`.
- Use **pytest**. You can refer to existing tests such as `test_input.py`, `test_det_cls_rec.py`, and `test_cli.py`.
- Put test assets (e.g. images) in `python/tests/test_files/`.
- New tests should:
    - Reliably verify the behavior you changed (bug fix or new feature).
    - Avoid depending on external services not documented in the repo (use mocks or skip when needed).
    - Assert concrete behavior, not just "result is not empty".

Example:

```python
# tests/test_xxx.py
from pathlib import Path

import pytest

root_dir = Path(__file__).resolve().parent.parent
tests_dir = root_dir / "tests" / "test_files"

@pytest.fixture()
def engine():
    from rapidocr import RapidOCR
    return RapidOCR()

def test_your_new_feature(engine):
    img_path = tests_dir / "ch_en_num.jpg"
    result = engine(img_path)
    assert result is not None
    assert len(result) > 0          # number of recognized text lines
    assert result.txts              # tuple of recognized text
```

---

## 7. Run all unit tests (including multi-engine environments)

From the **`python`** directory, run the full test suite again to avoid regressions:

```bash
pytest tests/ -v
```

Make sure the tests you added or changed actually **run and pass in your current environment** (not skipped).

If your change touches a specific inference engine, re-test in the matching environment. The `Makefile` at the repo root provides Docker-based test environments for multiple engines:

```bash
# From the repo root; available engines listed below
make test-onnxruntime-cpu
make test-onnxruntime-gpu
make test-paddle
make test-openvino
make test-pytorch
make test-mnn
make test-tensorrt
```

Available engines: `onnxruntime-cpu`, `onnxruntime-gpu`, `tensorrt`, `paddle`, `openvino`, `pytorch`, `mnn`. If you do not have Docker, state in the PR description which engine environments were **not covered**.

---

## 8. Commit and open a Pull Request

### 8.1 Create a branch and commit

```bash
# From the repository root (RapidOCR)
git checkout -b fix/xxx   # or feat/xxx; one branch per issue or feature

# Stage only the files you changed; avoid caches or model files
git add python/rapidocr/xxx.py python/tests/test_xxx.py
git status   # confirm only intended files are staged
git commit -m "fix(python): short description"

# Push to your fork (origin)
git push origin fix/xxx
```

**Commit messages must be written in English** and follow the [Conventional Commits](https://www.conventionalcommits.org/) specification, so maintainers can read them and generate changelogs easily. Format:

```
<type>[optional scope]: <short description>

[optional body]
[optional footer]
```

Common types:

| Type       | Description                    |
|------------|--------------------------------|
| `feat`     | New feature                    |
| `fix`      | Bug fix                        |
| `docs`     | Documentation changes          |
| `style`    | Code style (no logic change)   |
| `refactor` | Refactoring                    |
| `test`     | Tests                          |
| `chore`    | Build / tooling, etc.          |

Examples: `fix(python): fix empty result under certain conditions`, `feat(python): support xxx input format`.

### 8.2 Open a Pull Request

1. Open your fork in the browser (e.g. `https://github.com/YOUR_USERNAME/RapidOCR`).
2. After pushing, you will usually see **Compare & pull request**; click it. Otherwise, select your branch under **Branches** and click **New pull request**.
3. Set **base** to `RapidAI/RapidOCR`'s `main` (or the default branch), and **head** to your fork's branch (e.g. `fix/xxx`).
4. Fill in the PR title and description; include:
   - Related issue: `Fixes #123` or `Related to #123` if applicable.
   - Reason for the change and what was done.
   - **Verification info**: test commands and results, plus environment details (Python version, OS, inference engine). For example: "Python 3.10 / Ubuntu 22.04 / onnxruntime 1.x; `pytest tests/ -v` all passed".
   - Engine environments not covered, if any.

### 8.3 What to expect after submission

- **There is currently no CI that runs tests on PRs** (existing workflows handle releases, syncing, etc.). Please include your local test results and environment details in the PR description so maintainers can assess the change.
- Maintainers will review manually and may request changes. Add commits on the same branch and run `git push origin fix/xxx`; the PR updates automatically — no need to close and reopen it.
- For urgent reminders, reach out on Discord or Discussions.

---

## Summary

| Step | Description |
|------|-------------|
| 1 | Fork the main repo, clone your fork, add `upstream` |
| 2 | Enter the `python` directory, set up a venv (pip or optional uv), install dependencies, `pytest`, and an inference engine (no `pip install -e .`) |
| 3 | Install pre-commit and run `pre-commit install` from the repo root |
| 4 | Run tests once on the main branch and record the baseline (including skips) |
| 5 | Triage via issues/Discussions, then reproduce the issue or implement the feature |
| 6 | Add or update the corresponding unit tests |
| 7 | Run the full test suite; re-test with `make test-{engine}` if engines are involved |
| 8 | Commit in English following Conventional Commits, push to your fork (`origin`) |
| 9 | Open a PR with test results and environment details; update the same branch per feedback |

---

## Notes

- **Code style**: the project uses ruff (`ruff-check` + `ruff-format`, line length 88), checked automatically by the pre-commit hook. Note that `--fix --unsafe-fixes` modifies files — review with `git diff` before committing.
- **Documentation**: see the [RapidOCR docs](https://rapidai.github.io/RapidOCRDocs/) for installation and usage.
- **Questions and discussion**:
    - Bug reports: [GitHub Issues](https://github.com/RapidAI/RapidOCR/issues) (use the bug template)
    - Feature requests: [Discussions · Ideas](https://github.com/RapidAI/RapidOCR/discussions/categories/ideas)
    - Usage questions: [Discussions · Q&A](https://github.com/RapidAI/RapidOCR/discussions/categories/q-a)
    - Live chat: [Discord](https://discord.gg/33eyQJq498)

Thank you for contributing!
