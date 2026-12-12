# AIP CW2

**Plant disease recognition with lesion supervision · AIP304 Coursework 2, Option 2**

## 快速开始

1. Clone 本仓库，或下载仓库的 Source code ZIP 后解压。
2. 从项目根目录运行下面的命令。脚本会从 [GitHub Release](https://github.com/Wickan-Song/AIP-CW2/releases/tag/v0.1.0) 下载分段、还原原始 PlantSeg ZIP 和 26 份权重，并校验后放回正确位置。如果已经拿到完整 ZIP，也可以直接执行 `python restore_assets.py plantseg.zip AIP-CW2-weights.zip`。

```shell
python download_release_assets.py
python verify_package.py --full
```

3. 打开 [Formal_Experiment.ipynb](Formal_Experiment.ipynb)。正式 Notebook 保存了结果表和图，默认查看模式可以在恢复附件后重新生成输出；开头两格写明团队成员（姓名与学号）与在全新 Colab/Kaggle 环境中的复现步骤。

## 正式结果

| 划分 | 已知病准确率，基线 → 病斑组 | 熟悉宿主 AUOSCR，基线 → 病斑组 | 配对差值 |
|---|---:|---:|---:|
| A | 78.50% → 78.44% | 0.6245 → 0.6316 | +0.0071 |
| B | 74.71% → 74.78% | 0.6007 → 0.5987 | -0.0020 |

数值为冻结 MaxLogit 规则下三个随机种子的平均值。两套划分均满足已知病 Macro-F1 容差，均未达到预设的 AUOSCR 平均增益 0.02。[验证误判排查](artifacts/formal/diagnostics/validation_findings.md)记录了实际病斑图和误判案例。

## 数据

Release 的 `plantseg.zip.partNN` 分段可还原为未经改动的原始数据包。恢复脚本校验原始附件和每个恢复文件，并把数据放在项目根目录下的 `data/plantseg`，把权重放回 `artifacts/`。若你把数据单独移到别处，可自行设置 `PLANTSEG_ROOT` 指向包含 `Metadata.csv`、`images/` 和 `annotations/` 的目录。保留数据内的元数据和原始分区。原始下载记录及来源是 [PlantSeg v7](https://zenodo.org/records/17719108)。

## 检查文件与运行

查看 Notebook 保存的输出和 PDF 报告可直接打开文件。完整校验使用 Python 标准库，在项目根目录执行：

```shell
python verify_package.py --full
```

如果要运行 Notebook 或做推理，用 Python 3.9–3.12 新建自己的虚拟环境，再安装依赖。macOS/Linux 用 `source .venv/bin/activate` 激活，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活。

```shell
python -m venv .venv
```

激活后执行：

```shell
python -m pip install -r requirements.txt
python verify_package.py --demo
jupyter lab
```

选择该环境的 Python 内核。CPU 可以完成自检和读结果。重新生成论文报告图（含可读性审计与最终尺寸预览）只需 `python report_figures.py`，数据未被还原时预测画廊会自动跳过。训练代码可自动选择 CUDA、Apple MPS 或 CPU，具体取决于安装的 PyTorch 和机器。正式 Notebook 的 `RUN_TRAINING`、`RUN_VALIDATION`、`RUN_TEST` 默认为 `False`。要用已有模型看结果，按默认值运行。要从头复训，先在项目的副本中保留好打包时的正式产物，再用独立的输出目录运行训练、验证、冻结和测试。需要下载 ImageNet 预训练权重时，首次训练需要网络。`run_formal_experiment.sh` 是 macOS/Linux/WSL 的命令行入口，Windows 也可以在 Notebook 中运行相同的 Python 函数。
