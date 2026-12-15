# 实验基准数据

原始评测文件存放在 `data/benchmarks/`，不提交到 Git。下载范围为测试数据，不包含这些数据集的训练分割。

HSG 基线使用单独下载的 `data/train/gsm8k/train.jsonl`（官方 GSM8K 训练分割）；训练程序不接受 `data/benchmarks/` 下的文件作为训练输入。

| 基准 | 本地路径（相对 `data/benchmarks/`） | 来源 |
| --- | --- | --- |
| HSG | `hsg/HSG_testDataset.json` | [zr888/HSG-SneakyMath-Diag](https://huggingface.co/datasets/zr888/HSG-SneakyMath-Diag) |
| ProcessBench | `processbench/{gsm8k,math,olympiadbench,omnimath}.json` | [Qwen/ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) |
| GSM8K | `gsm8k/test.jsonl` | [OpenAI grade-school-math](https://github.com/openai/grade-school-math) 的标准 `test.jsonl` |
| MATH | `math/*.parquet`（七个科目） | [EleutherAI/hendrycks_math](https://huggingface.co/datasets/EleutherAI/hendrycks_math) 的原版 MATH `test` 分割镜像，不是 MATH-500 |
| NuminaMath-TIR | `numinamath-tir/test.parquet` | [AI-MO/NuminaMath-TIR](https://huggingface.co/datasets/AI-MO/NuminaMath-TIR) 的 `test` 分割 |
| QuixBugs | `quixbugs/QuixBugs-master.tar.gz` | [jkoppel/QuixBugs](https://github.com/jkoppel/QuixBugs) 源码及测试归档 |

HSG 和 ProcessBench 可以直接由实验评测入口读取，例如：

```bash
python -m svc eval --checkpoint runs/qwen --hsg --data data/benchmarks/hsg/HSG_testDataset.json
python -m svc eval --checkpoint runs/qwen --processbench --data data/benchmarks/processbench/gsm8k.json
```

GSM8K、MATH 和 NuminaMath-TIR 是原始题解数据，使用 `svc` 评测前需转换为项目的 JSONL 格式；原始数据不包含本实验自己生成的藏错候选。QuixBugs 当前只保存源码和测试文件，`svc` 不运行代码补丁。
