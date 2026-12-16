# Sneaky-Verify-Correct

复现项目文档提出的三端实验：Sneaky 生成隐蔽错误，Verify 不看标准答案判定对错，Correct 只处理 Verify 判错的候选解。标准答案仅用于 Sneaky 的参考解及独立奖励/评测，不进入 Verify 或 Correct 的提示。

独立的 **HSG（无 gold 对照）基线**请按 [HSG 训练与评测指令](HSG.md) 运行；它不使用下面的三端 SVC 训练命令或 checkpoint。

[ACM MM 英文匿名工作稿](paper/main.tex) 与 [构建和送审清单](paper/README.md) 区分了拟议的视觉实验和已完成的文本验证。[中文研究记录](PAPER_DRAFT.md) 保留文本协议、数据审计与合成算术检查；正式模型结果尚未取得。

## 离线跑通

Python 3.9+，无需第三方库。`demo` 是以固定算术策略为动作空间、权重可训练的小型策略，不是语言模型，也不能用于声称正式基准性能。

```bash
python3 -m svc train --out runs/demo
python3 -m svc eval --checkpoint runs/demo --output runs/demo/test.json
python3 -m svc hide --checkpoint runs/demo --judge-checkpoint runs/demo --output runs/demo/hiding.json
python3 -m unittest discover -s tests -v
```

`train` 默认先做 SFT，再按 Sneaky → Verify → Correct 完成三轮循环。每个子轮只更新当前角色；没有奖励差异的组不做梯度更新，Correct 没有收到判错样本时会跳过。可调整 `--cycles`、`--per-round`（Sneaky 题数；验证池每类样本数）、`--group-size`、`--sft-epochs`、`--update-epochs` 和 `--seed`。用 `--rl-roles sneaky` 冻结两个对手，或用 `--rl-roles sneaky verify` 冻结 Correct，做同一 SFT 起点下的消融。

## 训练 Qwen

建议在带 BF16 支持的 CUDA 机器上使用 Python 3.10+。可指定本地基座目录 `--model /path/to/model --local-files-only`。未指定目录时，训练命令下载 `Qwen/Qwen3-4B`；训练不依赖线上推理 API。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-hf.txt

python -m svc train --backend hf --device cuda --count 64 --cycles 2 --out runs/qwen
python -m svc eval --checkpoint runs/qwen --device cuda --output runs/qwen/test.json
python -m svc eval --backend hf --model Qwen/Qwen3-4B --device cuda --output runs/qwen-zeroshot.json
python -m svc eval --checkpoint runs/qwen --device cuda --generate --output runs/qwen/generation.json
```

三个角色共享冻结基座，各有独立 LoRA。SFT 仅监督输出 token；RL 使用同一提示下的组内归一化奖励与 clipped GRPO 损失（不含参考 KL 项）。Verify 轮对正确与错误解等量采样；生成的错解与改写进入有容量上限的回放池，经过过程验证的修复也可作为 Sneaky 的下一轮素材。输出目录保存三个 adapter、配置、逐轮汇总 `rounds.jsonl`、样本及判分 `trajectories.jsonl`、可用于后续偏好训练的 `preferences.jsonl`（本项目不自动训练 DPO）。

## 自定义数据与基准

用 `train --data train.jsonl --validation val.jsonl` 传入已按题划分的数据；用 `eval --data test.jsonl` 评测。每题一行，评测可省略 `reference`，但有正解时可以同时评测破坏正解的风险。训练需要正确参考解和错误候选。`first_error` 从 1 起算，全对填 `-1`；若只有终答错，填 `len(steps) + 1`。`error_type` 可填 `arithmetic`、`dependency`、`answer`、`logic`、`other`，全对填 `none`。给错误候选同时标这两个字段才能为该样本构造 Correct 的 SFT 数据。

```json
{"id":"math-001","question":"17 加 6 等于多少？","gold":"23","reference":{"steps":["17 + 6 = 23"],"answer":"23"},"candidates":[{"steps":["17 + 6 = 24"],"answer":"24","first_error":1,"error_type":"arithmetic"}]}
```

- **评测纠错**：将 GSM8K、MATH、NuminaMath-TIR 的样本转换成上述格式，对同一份候选解分别运行零样本与已训练模型。HSG 作者发布的 `zr888/HSG-SneakyMath-Diag` 数据可直接使用 `--hsg --data HSG_testDataset.json`；报告纳入的样本数，只保留可解析且判分一致的藏错样本，不传入原始诊断文本。用 `--backend hf --model zr888/hide-and-seek-llm --hsg --data HSG_testDataset.json` 可在相同无参考提示下评测 HSG 权重，这不同于复跑 HSG 原始带参考解的诊断协议。`--generate` 另测冻结基座无参考生成，以及验证与改错后的端到端终答正确率。
- **评测检错**：`python -m svc eval --checkpoint runs/qwen --processbench --data processbench.jsonl --output runs/qwen/processbench.json`。输入为包含 `id`、`problem`、`steps`、`label` 的 ProcessBench 本地文件。输出全对判断准确率、错误样本首错步精确率和两者的调和平均值，不计算该数据的纠错成功率。对于较长样本按模型上下文容量设置 `--max-context`。
- **评测藏错**：用 `hide --data numina_test.jsonl --judge-checkpoint runs/fixed_judge` 在相同题目、相同尝试次数和固定 Verify/Correct 上比较不同生成器。统计合规错解产出率、合格错解的漏检率和残留错误率。两个 HF checkpoint 目前各加载一个基座实例，需预留相应内存。

指标同时报告分母计数；无可测样本的比率为 `null`。残留错误率的分母是原始错误样本，包括 Verify 漏检和格式失败。内置算术使用独立步骤 oracle；外部预标注步骤可以评定位，但模型新生成的开放数学解只核对终答（支持整数、分数、有限小数和精确字符串，不是通用符号判分器）。可用 `--predictions predictions.jsonl` 导出逐样本判定、改错结果与离线评分。正式 HSG、QuixBugs、域外泛化与 SOTA 对照成绩未提供。
