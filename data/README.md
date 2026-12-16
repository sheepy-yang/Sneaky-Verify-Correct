# 实验基准数据

原始评测文件存放在 `data/benchmarks/`，训练分割存放在 `data/train/`，两者均不提交到 Git。新环境从仓库根目录运行：

```bash
bash init_data.sh                      # 全部 6 套评测 + 3 套训练数据，约 170 MB
bash init_data.sh --check-only         # 离线校验全部文件，不下载
bash init_data.sh --core-only          # 只下载 6 套评测 + 默认 GSM8K 训练集
```

脚本只需要 Bash、`curl` 和 `sha256sum` 或 `shasum`，不需要 HF CLI 或账号。下载源固定到提交版本并校验 SHA-256；已有正确文件自动跳过。如果文件不匹配，可用 `bash init_data.sh --repair` 在校验新文件后替换。`--data-root DIR` 可以指定其他数据目录；训练和评测命令也需要相应调整路径。脚本只恢复公开原始数据，不下载模型权重、实验输出或自行标注的验证集；HSG 的合成验证集由 `--validation-pairs` 在运行时生成。

| 基准 | 本地路径（相对 `data/benchmarks/`） | 来源 |
| --- | --- | --- |
| HSG | `hsg/HSG_testDataset.json` | [zr888/HSG-SneakyMath-Diag](https://huggingface.co/datasets/zr888/HSG-SneakyMath-Diag) |
| ProcessBench | `processbench/{gsm8k,math,olympiadbench,omnimath}.json` | [Qwen/ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) |
| GSM8K | `gsm8k/test.jsonl` | [OpenAI grade-school-math](https://github.com/openai/grade-school-math) 的标准 `test.jsonl` |
| MATH | `math/*.parquet`（七个科目） | [EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math) 的原版 MATH `test` 分割镜像，不是 MATH-500 |
| NuminaMath-TIR | `numinamath-tir/test.parquet` | [project-numina/NuminaMath-TIR](https://huggingface.co/datasets/project-numina/NuminaMath-TIR) 的 `test` 分割 |
| QuixBugs | `quixbugs/QuixBugs-master.tar.gz` | [jkoppel/QuixBugs](https://github.com/jkoppel/QuixBugs) 源码及测试归档 |

训练目录包括 GSM8K 的 `train/gsm8k/train.jsonl`、MATH 七个科目的 `train/math/<科目>/train-00000-of-00001.parquet`，以及 `train/numinamath-tir/data/train-00000-of-00001.parquet`（均相对于 `data/`）。HSG 默认只使用 GSM8K 训练集；混训命令见 `HSG.md`。训练程序不接受 `data/benchmarks/` 下的文件作为训练输入。

HSG 和 ProcessBench 可以直接由实验评测入口读取，例如：

```bash
python -m svc eval --checkpoint runs/qwen --hsg --data data/benchmarks/hsg/HSG_testDataset.json
python -m svc eval --checkpoint runs/qwen --processbench --data data/benchmarks/processbench/gsm8k.json
```

GSM8K、MATH 和 NuminaMath-TIR 是原始题解数据。`svc.hsg eval` 可直接读取并生成藏错候选；使用三端 `svc eval` 则需先转换为原生 JSONL 格式。QuixBugs 仅下载源码及测试归档，初始化脚本不解压或执行归档内容。
