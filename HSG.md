# HSG（无 gold 对照）训练与评测

这是与三端 SVC 对比的独立基线。按 [HSG 原论文](https://arxiv.org/abs/2508.03396) 的双角色博弈组织训练：Sneaky 只看题目，Diagnosis 看题目和候选解，两者交替更新同一个 LoRA；Correction 仅看候选解与诊断，在禁用 LoRA 的冻结基座上生成反馈。**gold 不进任何提示**，只用于独立计算训练奖励与评测分数。诊断格式改为可解析的 JSON，记录首错步、错误类型、理由和修复建议。奖赏使用论文式分层奖励、难例选择与带 KL 的 clipped GRPO；无法解析的藏错解只获得很小的长度奖励。这里是 LoRA 改编版，不等同于原论文的训练设置或已发布权重。

## 1. 环境与训练数据

在仓库根目录执行。建议使用 Python 3.10+ 和支持 BF16 的 CUDA GPU。训练代码不会联网调用远程模型 API；首次运行需要能下载或已缓存 `Qwen/Qwen3-4B`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hf.txt
python -m pip install pyarrow
python -m unittest discover -s tests -v
```

本项目已有 GSM8K 官方训练分割 `data/train/gsm8k/train.jsonl`。如换机器，重新下载：

```bash
mkdir -p data/train/gsm8k
curl -fL --retry 2 https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl -o data/train/gsm8k/train.jsonl
```

训练前将评测文件也同步到 `data/benchmarks/`（或指定 `--benchmark-root`）。程序只读取这些文件的题目做排重，不用它们训练；已确认本地 GSM8K 训练集与 HSG 测试集有 5 道题重合。MATH 和 NuminaMath-TIR 的排重需要 PyArrow。`config.json` 会记录实际检查了哪些基准和排除题数。

## 2. 先跑小规模训练，再跑 600 步

```bash
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 2 --group-size 4 --max-train-problems 8 --out runs/hsg-smoke

python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --train-data gsm8k:data/train/gsm8k/train.jsonl --steps 600 --batch-size 1 --group-size 8 --save-every 25 --out runs/hsg-no-gold
```

`--steps` 是 Sneaky→Diagnosis 的交替轮数，检查 `steps.jsonl` 中的 `sneaky_updated_groups`、`diagnosis_updated_groups`、`valid_sneaky` 和 `valid_diagnoses`：只要该组的采样奖励完全相同就不会更新；如果没有合规藏错输出，该轮无法训练 Diagnosis。`rollouts.jsonl` 保存奖励、诊断和修复，检查格式通过率之前不要使用该 checkpoint 去比较成绩。最终共享 LoRA 保存于 `runs/hsg-no-gold/hsg/`，中间 checkpoint 如 `runs/hsg-no-gold/step-00025/` 可独立评测（不是含优化器状态的断点续训快照）。可用 `--model /absolute/path/to/qwen --local-files-only` 指向已下载的基座。每次运行用一个新的 `--out` 目录。

若要用与论文相同的三种数据来源混训，额外下载 **train** 分割后运行以下命令。该命令仍然是本项目的无 gold LoRA 基线，而不是论文原始复现。

```bash
hf download EleutherAI/hendrycks_math --repo-type dataset --include '*/train-*.parquet' --local-dir data/train/math
hf download AI-MO/NuminaMath-TIR --repo-type dataset data/train-00000-of-00001.parquet --local-dir data/train/numinamath-tir
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --train-data gsm8k:data/train/gsm8k/train.jsonl --train-data math:data/train/math --train-data numina:data/train/numinamath-tir/data/train-00000-of-00001.parquet --steps 600 --group-size 8 --max-context 8192 --out runs/hsg-no-gold-mixed
```

## 3. 用同一个 checkpoint 跑评测

先用 `--limit 4` 检查模型、文件与评测入口；正式跑分时去掉 `--limit 4`，换新的 `--out`。以下命令在项目根目录运行：

```bash
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset hsg --data data/benchmarks/hsg/HSG_testDataset.json --limit 4 --out runs/eval-hsg-smoke

python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset hsg --data data/benchmarks/hsg/HSG_testDataset.json --out runs/eval-hsg
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset processbench --data data/benchmarks/processbench --out runs/eval-processbench
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset gsm8k --data data/benchmarks/gsm8k/test.jsonl --out runs/eval-gsm8k
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset math --data data/benchmarks/math --out runs/eval-math
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset numina --data data/benchmarks/numinamath-tir/test.parquet --out runs/eval-numina
```

- **HSG** 测固定藏错候选的诊断与修复，不传入数据集附带的参考诊断；`correction_accuracy_on_wrong` 的分母为原本终答错误的候选。
- **ProcessBench** 只测诊断和首错步定位，没有修复评分；`process_f1` 是全对判断准确率与错误样本首错步精确率的调和平均。
- **GSM8K、MATH、NuminaMath-TIR** 先在测试题上采样本模型的藏错候选，再评估 `valid_wrong_yield` 和诊断、修复指标。比较不同诊断器时应使用固定候选（例如 HSG 数据），不要各自产生测试候选。缺少可提取终答的题会跳过；终答判分支持数值和精确文本比对，不是通用符号判分器。
- 每次运行保存 `metrics.json` 和 `predictions.jsonl`。`miss_rate` 含错误候选上的格式失败；`false_accept_rate` 只统计明确误判为正确。评测会拒绝与 checkpoint 训练题重叠的问题。QuixBugs 是后续独立的代码修复实验，不由该数学基线运行。
