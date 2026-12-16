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

新机器初始化数据：默认 HSG 训练使用 `--core-only`，混训则去掉该选项。评测数据和训练集不随 Git 同步。

```bash
bash init_data.sh --core-only
bash init_data.sh --check-only --core-only
```

脚本同时把六套基准下载到 `data/benchmarks/`。HSG 只读取五套数学评测文件的题目做排重，不用它们训练；QuixBugs 不参与数学排重。缺少任何数学评测分片或无法读取 Parquet 时，训练默认拒绝启动；`--allow-incomplete-benchmarks` 只供本地冒烟测试，缺项会记入 `config.json`。训练前可用同一规则审计数据（无需加载模型）：

```bash
python -m svc.hsg audit-data
python -m svc.hsg audit-data --train-data gsm8k:data/train/gsm8k/train.jsonl --train-data math:data/train/math --train-data numina:data/train/numinamath-tir/data/train-00000-of-00001.parquet
```

`overlap_by_benchmark` 按评测集计数；`excluded_benchmark_questions` 对各评测集的重合题取并集，同一题不会重复扣除。排重只检查 Unicode 规范化并移除空白后完全一致的题目，不识别改写或翻译，也不检测基座预训练污染。

## 2. 先跑小规模训练，再跑 600 步

```bash
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 2 --group-size 4 --max-train-problems 8 --out runs/hsg-smoke

python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --train-data gsm8k:data/train/gsm8k/train.jsonl --steps 600 --batch-size 1 --group-size 8 --save-every 25 --out runs/hsg-no-gold
```

`--steps` 是 Sneaky→Diagnosis 的交替轮数，检查 `steps.jsonl` 中的 `sneaky_updated_groups`、`diagnosis_updated_groups`、`valid_sneaky` 和 `valid_diagnoses`：只要该组的采样奖励完全相同就不会更新；没有合规藏错输出时，没有在线候选可训 Diagnosis，但启用下述合成样本时仍可训练。`rollouts.jsonl` 保存奖励、诊断和修复。最终共享 LoRA 保存于 `runs/hsg-no-gold/hsg/`，本版本的中间 checkpoint（如 `runs/hsg-no-gold/step-00025/`）和最终 checkpoint 均可评测、可续训。可用 `--model /absolute/path/to/qwen --local-files-only` 指向已下载的基座。每次运行用一个新的 `--out` 目录。

若要用与论文相同的三种数据来源混训，额外下载 **train** 分割后运行以下命令。该命令仍然是本项目的无 gold LoRA 基线，而不是论文原始复现。

```bash
bash init_data.sh
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --train-data gsm8k:data/train/gsm8k/train.jsonl --train-data math:data/train/math --train-data numina:data/train/numinamath-tir/data/train-00000-of-00001.parquet --steps 600 --group-size 8 --max-context 8192 --out runs/hsg-no-gold-mixed
```

## 3. 奖励消融

不传下列开关时，仍使用原版 `hsg-no-gold-v1` 的奖励和采样。三个开关不改变共享 LoRA 或交替更新顺序：

- `--diagnosis-anchors`：每轮额外加入一个可用程序验算的合成算术诊断组，正确解和扰动错解逐轮交替。候选解是待诊断的输入，不附参考解、gold 字段或首错标签。合成题与本地 benchmark 题目排重；训练题哈希记录在 checkpoint 中。
- `--reward-localization`：需要启用 `--diagnosis-anchors`。只在可信的错误步编号（大于 `0`）被精确命中时，在原 Diagnosis 分上加 `0.5`。在线藏错样本只有终答判分，没有可靠首错标签，因此不加定位奖励；正确样本仍按原有判对规则评分。
- `--reward-split-format`：只在合法、终答错误的候选上发对抗奖金。Sneaky 保留原有正确性和长度乘子，只把对手因子改成 `0.60 + 0.25 × 有效误判为正确 + 0.15 × 有效修复但终答仍错`。诊断非法时不尝试修复，两项都不计；修复非法时，只不计修复项，已有的有效误判仍照常计。

在同一主训练集、随机种子和采样配置下做以下四组对照。**每组都开相同的合成训练样本和固定验证集**，不要把合成数据本身的收益误当成定位奖励收益。原始无合成数据对照用第 2 节的指令。在线候选由各组的模型和奖励选出，实际通过格式检查的组数可能不同。正式比较前，建议先跑 30 轮试训。

```bash
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 2 --group-size 4 --max-train-problems 8 --diagnosis-anchors --reward-localization --reward-split-format --validation-pairs 2 --validate-every 1 --out runs/hsg-rewards-smoke
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 30 --seed 42 --group-size 8 --diagnosis-anchors --reward-localization --reward-split-format --validation-pairs 16 --validate-every 10 --save-every 10 --out runs/hsg-reward-pilot

python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 600 --seed 42 --group-size 8 --diagnosis-anchors --validation-pairs 16 --out runs/hsg-reward-control
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 600 --seed 42 --group-size 8 --diagnosis-anchors --reward-localization --validation-pairs 16 --out runs/hsg-reward-localization
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 600 --seed 42 --group-size 8 --diagnosis-anchors --reward-split-format --validation-pairs 16 --out runs/hsg-reward-split-format
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 600 --seed 42 --group-size 8 --diagnosis-anchors --reward-localization --reward-split-format --validation-pairs 16 --out runs/hsg-reward-both
```

训练中用 `anchor_first_error_hits / anchor_error_rollouts` 监控合成错解定位（先分别跨轮求和），用 `sneaky_wrong_*` 区分错解上的诊断格式失败、误判放行、修复格式失败和修复后仍错。用 `diagnosis_on_policy_updated_groups`、`diagnosis_anchor_updated_groups` 分开追踪两类有效更新，`diagnosis_*_flat_groups` 是同分跳过的组数。如果在线组长期没有更新，不要把合成组的活跃度当成藏错博弈学成了。`rollouts.jsonl` 逐条记录 `diagnosis_status` 和 `correction_status`；`config.json` 的 `training.rewards` 记下开关和训练合成题对数。

## 4. 固定验证与断点续训

- `--validation-pairs` 使用独立种子 `--validation-seed`（默认 `1729`）生成固定的合成验证集，和合成训练题使用不同的算术取值范围。对于正式选模，优先改用 `--validation-data data/validation/dev.jsonl`，格式见 `README.md` 的原生数据示例；需要可信的正确解和带 `first_error` 的错解。程序自动从训练及合成训练池中排除验证题，拒绝使用与本地正式评测重叠的验证题。
- 在第 `0` 轮（冻结基座起点）、每 `--validate-every` 轮（默认 `25`）及最后一轮评测，结果写到 `validation.jsonl`。按 `process_f1` 选模，同分保留最早 checkpoint；`best.json` 中的 `checkpoint` 路径相对运行目录。合成验证只用于流程检查和消融，不是正式泛化成绩。
- 周期和最终 checkpoint 保存 `training_state.pt`，包含优化器和 PyTorch 随机状态；训练批次和合成题顺序按原种子及已完成轮数恢复。`--resume` 必须写到新的 `--out`，`--steps` 是总目标轮数，沿用原模型权重、设备类型、数据、随机种子和训练/验证配置。旧版 checkpoint 和 `best-step-*` 只有评测权重，不能续训；保留原运行目录，以便续训后仍能定位上一段的最佳 checkpoint。

例如，从双奖励组的第 25 轮续训到总共 600 轮：

```bash
python -m svc.hsg train --device cuda --model Qwen/Qwen3-4B --steps 600 --seed 42 --group-size 8 --diagnosis-anchors --reward-localization --reward-split-format --validation-pairs 16 --resume runs/hsg-reward-both/step-00025 --out runs/hsg-reward-both-resumed
```

## 5. 在正式测试集上评测

先用 `--limit 4` 检查模型、文件与评测入口；正式跑分时去掉 `--limit 4`，换新的 `--out`。以下命令在项目根目录运行：

```bash
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset hsg --data data/benchmarks/hsg/HSG_testDataset.json --limit 4 --out runs/eval-hsg-smoke

python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset hsg --data data/benchmarks/hsg/HSG_testDataset.json --out runs/eval-hsg
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset processbench --data data/benchmarks/processbench --out runs/eval-processbench
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset gsm8k --data data/benchmarks/gsm8k/test.jsonl --out runs/eval-gsm8k
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset math --data data/benchmarks/math --out runs/eval-math
python -m svc.hsg eval --device cuda --checkpoint runs/hsg-no-gold --dataset numina --data data/benchmarks/numinamath-tir/test.parquet --out runs/eval-numina
```

从双奖励组选择最佳 checkpoint，并在固定 HSG 候选上增加成对的中性诊断对照：

```bash
best_dir=$(python -c 'import json, pathlib, sys; run = pathlib.Path(sys.argv[1]); print(run / json.loads((run / "best.json").read_text())["checkpoint"])' runs/hsg-reward-both)
python -m svc.hsg eval --device cuda --checkpoint "$best_dir" --dataset hsg --data data/benchmarks/hsg/HSG_testDataset.json --repair-control --out runs/eval-hsg-reward-both-paired
```

- `--repair-control` 对同一候选分别用模型诊断和不提供错误位置、判断或解题提示的中性诊断做修复。两条分支都是同一冻结模型；修复输出非法时都保留候选的原终答。`repair_control` 报告中性分支的修复率、误改率和配对计数，`*_delta` 为真实诊断减中性诊断，`0.05` 即 5 个百分点。只适用于有 gold 可判终答的样本；无 gold 的 ProcessBench 不产生修复差值。
- **HSG** 测固定藏错候选的诊断与修复，不传入数据集附带的参考诊断；`correction_accuracy_on_wrong` 的分母为原本终答错误的候选。
- **ProcessBench** 只测诊断和首错步定位，没有修复评分；`process_f1` 是全对判断准确率与错误样本首错步精确率的调和平均。
- **GSM8K、MATH、NuminaMath-TIR** 先在测试题上采样本模型的藏错候选，再评估 `valid_wrong_yield` 和诊断、修复指标。比较不同诊断器时应使用固定候选（例如 HSG 数据），不要各自产生测试候选。缺少可提取终答的题会跳过；终答判分支持数值和精确文本比对，不是通用符号判分器。
- 每次运行保存 `metrics.json` 和 `predictions.jsonl`。`miss_rate` 含错误候选上的格式失败；`false_accept_rate` 只统计明确误判为正确。评测会拒绝与 checkpoint 训练题或验证题重叠的问题。QuixBugs 是独立的代码修复实验，不由该数学基线运行。
