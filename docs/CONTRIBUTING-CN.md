# RapidOCR Python 贡献指南

感谢你对 RapidOCR Python 部分的关注！本文档说明如何参与 `python` 目录下的代码开发与贡献，包括环境准备、开发流程和提交流程。

## 前置要求

- Python >= 3.8，< 4（已在 3.8–3.13 上验证，推荐 3.10+）
- Git
- 已注册的 GitHub 账号
- Docker（可选，仅用于多推理引擎测试环境）

---

## 一、Fork 并克隆源码

贡献通过 Pull Request 完成，先 fork 到个人账号：

1. 打开 [RapidOCR 主仓库](https://github.com/RapidAI/RapidOCR)，点击右上角 **Fork**。
2. 克隆 **你自己的 fork**，并把主仓库设为 `upstream`：

```bash
git clone https://github.com/<你的用户名>/RapidOCR.git
cd RapidOCR
git remote add upstream https://github.com/RapidAI/RapidOCR.git
git remote -v   # origin = 你的 fork（推送目标）；upstream = 主仓库（仅拉取）
```

这样 `origin` 始终指向你的 fork，避免误推主仓库。开发过程中同步主仓库最新代码：

```bash
git fetch upstream
git checkout main
git merge upstream/main
git push origin main
```

> 若之前已直接克隆主仓库：执行 `git remote rename origin upstream`，再 `git remote add origin https://github.com/<你的用户名>/RapidOCR.git`，效果等同。

---

## 二、进入 Python 目录并配置环境

```bash
cd python
```

建议使用虚拟环境，避免与系统 Python 冲突：

```bash
# 使用 venv
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# 或使用 conda
conda create -n rapidocr python=3.10
conda activate rapidocr
```

安装依赖：

```bash
pip install -r requirements.txt
pip install pytest pytest-cov   # 运行单元测试、查看覆盖率需要
```

### 可选：用 uv 替代 venv + pip

若已安装 [uv](https://docs.astral.sh/uv/)，可用它替代上面的虚拟环境创建与依赖安装，效果相同：

```bash
# 在 python 目录下
uv venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows
uv pip install -r requirements.txt pytest pytest-cov
```

选 uv 后，本文档后续的 `pip install xxx` 一律换成 `uv pip install xxx`（如 `uv pip install onnxruntime`、`uv pip install pre-commit`）。uv 创建的 `.venv` 不含 `pip` 二进制，直接运行 `pip` 会报 `No module named pip`。

uv 不读 `PIP_INDEX_URL`；若使用国内镜像，需改用 `UV_INDEX_URL`：

```bash
UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple uv pip install -r requirements.txt pytest pytest-cov
```

> 仅替换安装器即可，无需修改 `pyproject.toml`，也无需 `uv.lock`。

> **无需执行 `pip install -e .`。** 在 `python` 目录下运行时，Python 会直接从当前目录导入本地 `rapidocr` 包，代码改动即时生效；测试也会通过 `sys.path` 指向源码。这样更简单，也避免安装步骤带来的版本推导等问题。

**必须安装一个推理引擎。** `requirements.txt` 不含推理引擎；自 `rapidocr>=2.0.6` 起 ONNX Runtime 也不再作为依赖，但仍是默认引擎。开发时建议先装 CPU 版：

```bash
pip install onnxruntime
```

其他引擎（OpenVINO / PaddlePaddle / PyTorch / MNN / TensorRT）按需安装，见 [推理引擎说明](https://rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/how_to_use_infer_engine/) 与 [安装文档](https://rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/install/)。

**模型就绪情况**：仓库已自带 small 版检测 / 分类 / 识别模型（`python/rapidocr/models/`）；首次使用较大的模型时会自动下载到该目录，**需要联网**。也可在 `python` 目录下提前执行 `python -m rapidocr.main download_models` 预下载。离线开发请确保所需模型已存在。

---

## 三、安装代码格式化与 pre-commit 钩子

项目使用 **ruff**（`ruff-check` + `ruff-format`，行宽 88）统一代码风格；配置文件在仓库根目录的 `.pre-commit-config.yaml`。

```bash
# 在 python 目录下、已激活的虚拟环境中安装
pip install pre-commit

# 到仓库根目录 RapidOCR 下安装 Git 钩子
cd ..   # 若当前在 python 目录，先回到仓库根目录
pre-commit install
```

安装成功后，每次 `git commit` 会自动运行检查；未通过则提交被拒绝，按提示修改后再次提交。也可手动跑一遍：

```bash
# 在仓库根目录执行
pre-commit run --all-files
```

> **注意**：`ruff-check` 配置了 `--fix --unsafe-fixes`，会 **自动修改文件**（含被标记为 unsafe 的修复）。提交前请用 `git diff` 确认自动改动符合预期，不要盲目提交。

---

## 四、运行单元测试（建立基线）

在 **`python` 目录下** 执行：

```bash
# 运行全部测试
pytest tests/ -v

# 仅运行部分测试文件
pytest tests/test_input.py -v
pytest tests/test_det_cls_rec.py -v

# 查看测试覆盖率
pytest tests/ -v --cov=rapidocr

# 查看跳过原因（-rs）
pytest tests/ -v -rs
```

**先在主分支上跑一次并记录结果，再开始修改。** 部分测试会因机器缺少某推理引擎 / 模型而 `skip` 或失败，属于环境相关的基线差异；`-rs` 可列出跳过原因。之后区分 "基线既有失败" 和 "你的改动引入的失败"。

---

## 五、复现问题 / 增加新功能

### Issue 分流

仓库关闭了空白 issue（`blank_issues_enabled: false`），请按类型选择入口：

| 类型 | 去哪里 | 说明 |
|------|--------|------|
| Bug 报告 | [GitHub Issues](https://github.com/RapidAI/RapidOCR/issues) | 使用 `bug.md` 模板填写环境、复现步骤、期望与实际结果 |
| 功能建议 / 想法 | [Discussions · Ideas](https://github.com/RapidAI/RapidOCR/discussions/categories/ideas) | 不要新建 issue；先在这里讨论和投票 |
| 使用问题 | [Discussions · Q&A](https://github.com/RapidAI/RapidOCR/discussions/categories/q-a) | 提问与答疑 |

动手前在对应 issue 下留言 "我来处理"，避免多人重复劳动。

### 复现 Bug

1. 在 Issues 中选定或按模板创建对应 issue。
2. 根据 issue 描述与报错信息，在本地用 `python` 目录下的代码复现问题。
3. 在 `rapidocr/` 或 `tests/` 下定位并修改代码，直到问题消失。

### 增加新功能

1. 与 maintainer 或在 Discussions/Issues 中先讨论需求与实现方式。
2. 在 `rapidocr/` 下实现新逻辑，与现有代码风格一致（ruff，行宽 88，格式化交给 pre-commit）。
3. 新功能应有对应单元测试覆盖。

---

## 六、编写对应单元测试

- 测试文件放在 **`python/tests/`** 下，命名 `test_*.py`。
- 使用 **pytest**，可参考现有 `test_input.py`、`test_det_cls_rec.py`、`test_cli.py` 等。
- 测试用图片等资源放在 `python/tests/test_files/`。
- 新增测试应：
    - 能稳定复现你要验证的行为（Bug 修复或新功能）；
    - 不依赖未在仓库或文档中说明的外部服务（必要时用 mock 或跳过）；
    - 断言具体行为，而不仅是"结果非空"。

示例：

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
    assert len(result) > 0          # 识别出的文本行数
    assert result.txts              # 文本内容元组
```

---

## 七、运行所有单元测试（含多引擎环境）

在 **`python` 目录下** 再次全量跑测，确保无回归：

```bash
pytest tests/ -v
```

确认你新增 / 修改的测试在 **当前环境** 下确实执行并通过（不是被 skip）。

若改动涉及某个推理引擎，建议在对应环境复测。仓库根目录的 `Makefile` 提供了基于 Docker 的多引擎测试环境：

```bash
# 在仓库根目录执行，可用引擎见下方列表
make test-onnxruntime-cpu
make test-onnxruntime-gpu
make test-paddle
make test-openvino
make test-pytorch
make test-mnn
make test-tensorrt
```

可用引擎：`onnxruntime-cpu`、`onnxruntime-gpu`、`tensorrt`、`paddle`、`openvino`、`pytorch`、`mnn`。没有 Docker 时，在 PR 描述中说明哪些引擎环境 **未覆盖** 即可。

---

## 八、提交与 Pull Request

### 8.1 创建分支并提交

```bash
# 在仓库根目录 RapidOCR 下执行
git checkout -b fix/xxx   # 或 feat/xxx，每个 issue/功能单独分支

# 只暂存你改动的文件，避免带入缓存或模型文件
git add python/rapidocr/xxx.py python/tests/test_xxx.py
git status   # 确认只提交预期文件
git commit -m "fix(python): 简短描述"

# 推送到你的 fork（origin）
git push origin fix/xxx
```

**commit 信息必须使用英文**，并遵循约定式提交规范（Conventional Commits），便于维护者阅读与自动生成 Changelog。格式为：

```text
<类型>[可选范围]: <简短描述>

[可选正文]
[可选脚注]
```

常用类型：

| 类型       | 说明               |
|------------|--------------------|
| `feat`     | 新功能             |
| `fix`      | Bug 修复           |
| `docs`     | 文档变更           |
| `style`    | 代码格式（不影响逻辑） |
| `refactor` | 重构               |
| `test`     | 测试相关           |
| `chore`    | 构建 / 工具等       |

示例：`fix(python): fix empty result under certain conditions`、`feat(python): support xxx input format`。

### 8.2 创建 PR

1. 打开你 fork 后的仓库页面（如 `https://github.com/<你的用户名>/RapidOCR`）。
2. 刚推送分支后通常会出现 **Compare & pull request**，点击即可；否则在 **Branches** 中选择分支，再点 **New pull request**。
3. 确认 **base** 为 `RapidAI/RapidOCR` 的 `main`（或默认分支），**head** 为你的 fork 分支（如 `fix/xxx`）。
4. 填写 PR 标题和说明，建议包含：
   - 对应 Issue 编号：`Fixes #123` 或 `Related to #123`。
   - 修改原因与主要改动。
   - **验证信息**：测试命令与结果，以及环境信息（Python 版本、操作系统、推理引擎）。例如："Python 3.10 / Ubuntu 22.04 / onnxruntime 1.x；`pytest tests/ -v` 全部通过"。
   - 未覆盖的引擎环境（若有）。

### 8.3 提交后的预期

- **目前没有在 PR 上自动跑测试的 CI**（现有 workflow 负责发版、同步等）。因此请在 PR 描述中主动贴出本机测试结果与环境信息，便于 maintainer 判断。
- maintainer 会人工审查并可能提出修改意见；在同一分支追加 commit 并 `git push origin fix/xxx`，PR 会自动更新，无需关闭重开。
- 需要紧急提醒可到 Discord 或 Discussions 联系。

---

## 流程小结

| 步骤 | 说明 |
|------|------|
| 1 | Fork 主仓库，克隆你的 fork，添加 `upstream` |
| 2 | 进入 `python` 目录，配置虚拟环境（pip 或可选 uv），安装依赖、`pytest`、推理引擎（无需 `pip install -e .`） |
| 3 | 安装 pre-commit，在仓库根目录执行 `pre-commit install` |
| 4 | 在主分支跑一次测试，记录基线（含 skip 项） |
| 5 | 按 issue/Discussions 分流，复现问题或实现新功能 |
| 6 | 编写 / 补充对应单元测试 |
| 7 | 全量跑测；涉及多引擎时用 `make test-{engine}` 复测 |
| 8 | 用英文按约定式提交规范 commit，推送到你的 fork（`origin`） |
| 9 | 创建 PR，附上测试结果与环境信息；按反馈更新同一分支 |

---

## 其他说明

- **代码风格**：项目使用 ruff（`ruff-check` + `ruff-format`，行宽 88），通过 pre-commit 钩子自动检查；提交前注意 `--fix --unsafe-fixes` 会自动改文件，请用 `git diff` 复核。
- **文档**：更多安装与使用说明见 [RapidOCR 文档](https://rapidai.github.io/RapidOCRDocs/)。
- **问题与讨论**：
    - Bug 报告：[GitHub Issues](https://github.com/RapidAI/RapidOCR/issues)（使用 bug 模板）
    - 功能建议：[Discussions · Ideas](https://github.com/RapidAI/RapidOCR/discussions/categories/ideas)
    - 使用问答：[Discussions · Q&A](https://github.com/RapidAI/RapidOCR/discussions/categories/q-a)
    - 实时交流：[Discord](https://discord.gg/33eyQJq498)

再次感谢你的贡献！
