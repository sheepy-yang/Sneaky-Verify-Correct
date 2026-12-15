import argparse
import hashlib
import json
import random
import unicodedata
from importlib.util import find_spec
from pathlib import Path

from .data import Case, Grade, hsg_cases, native_cases, processbench_cases, read_rows
from .hsg_data import final_correct, problems_from
from .hsg_game import evaluate_hsg, train_hsg
from .hsg_protocol import HSGRequest, hsg_messages, parse_hsg


ADAPTERS = ("hsg",)
ROLE_ADAPTERS = {"sneaky": "hsg", "diagnosis": "hsg", "correction": None}
PROBLEM_DATASETS = ("gsm8k", "math", "numina", "native")
DEFAULT_TRAIN = "gsm8k:data/train/gsm8k/train.jsonl"
PROTOCOL = "hsg-no-gold-v1"


def _positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected an integer >= 1")
    return parsed


def _hash(question):
    normalized = "".join(unicodedata.normalize("NFKC", question).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def _known_benchmark_hashes(root):
    hashes, checked = set(), []
    hsg_data = root / "hsg/HSG_testDataset.json"
    if hsg_data.is_file():
        hashes.update(_hash(row["Question"]) for row in read_rows(hsg_data))
        checked.append("hsg")
    process_files = sorted((root / "processbench").glob("*.json"))
    if process_files:
        hashes.update(_hash(row["problem"]) for file in process_files for row in read_rows(file))
        checked.append("processbench")
    sources = [("gsm8k", root / "gsm8k/test.jsonl")]
    if find_spec("pyarrow") is not None:
        sources.extend((("math", root / "math"), ("numina", root / "numinamath-tir/test.parquet")))
    for dataset, path in sources:
        if path.is_file() or (path.is_dir() and any(path.rglob("*.parquet"))):
            hashes.update(_hash(problem.question) for problem in problems_from(dataset, path))
            checked.append(dataset)
    return hashes, checked


def _print(record, file=None):
    print(json.dumps(record, ensure_ascii=False), file=file, flush=True)


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _policy(args, model, checkpoint=None):
    try:
        from .hf import HFPolicy
    except ImportError as exc:
        raise ValueError(f"Install requirements-hf.txt before running HSG ({exc})") from exc
    return HFPolicy(model, args.seed, getattr(args, "lr", 3e-5), args.device, args.max_context,
                    args.max_new_tokens, checkpoint=checkpoint, local_only=args.local_files_only,
                    adapters=ADAPTERS, role_adapters=ROLE_ADAPTERS, prompt_builder=hsg_messages)


def _save(policy, directory, settings, step):
    directory.mkdir(parents=True, exist_ok=True)
    policy.save(directory)
    _write_json(directory / "config.json", {**settings, "completed_steps": step})


def _train(args):
    if args.group_size < 2 or not 0 < args.lr < float("inf"):
        raise ValueError("GRPO needs --group-size >= 2 and a finite positive --lr")
    if args.out.exists():
        raise ValueError(f"Output directory already exists: {args.out}")
    problems = {}
    sources = []
    benchmark_root = args.benchmark_root.resolve()
    for spec in args.train_data or [DEFAULT_TRAIN]:
        dataset, _, filename = spec.partition(":")
        if dataset not in PROBLEM_DATASETS or not filename:
            raise ValueError("--train-data must be FORMAT:PATH; formats are gsm8k, math, numina, native")
        path = Path(filename)
        if benchmark_root in (path.resolve(), *path.resolve().parents):
            raise ValueError(f"Refusing to train on benchmark data: {path}")
        before = len(problems)
        for problem in problems_from(dataset, path):
            problems.setdefault(_hash(problem.question), problem)
        sources.append({"dataset": dataset, "path": str(path), "unique_added": len(problems) - before})
    if not problems:
        raise ValueError("No training problems with gradable final answers")
    benchmark_hashes, checked = _known_benchmark_hashes(benchmark_root)
    pool = [problem for key, problem in problems.items() if key not in benchmark_hashes]
    excluded = len(problems) - len(pool)
    if not pool:
        raise ValueError("No training problems after excluding benchmark overlap")
    if args.max_train_problems:
        pool = random.Random(args.seed).sample(pool, min(args.max_train_problems, len(pool)))
    model = args.model
    if Path(model).is_dir():
        model = str(Path(model).resolve())
    settings = {"protocol": PROTOCOL, "model": model, "seed": args.seed, "train_sources": sources,
                "checked_benchmarks": checked, "excluded_benchmark_questions": excluded,
                "train_questions_sha256": sorted({_hash(problem.question) for problem in pool}),
                "training": {"steps": args.steps, "batch_size": args.batch_size, "group_size": args.group_size,
                             "update_epochs": args.update_epochs, "learning_rate": args.lr,
                             "max_context": args.max_context, "max_new_tokens": args.max_new_tokens}}
    policy = _policy(args, model)
    args.out.mkdir(parents=True, exist_ok=False)
    _print({"stage": "train", "protocol": PROTOCOL, "problems": len(pool), "sources": sources, "model": model,
            "checked_benchmarks": checked, "excluded_benchmark_questions": excluded})
    with (args.out / "rollouts.jsonl").open("w", encoding="utf-8") as traces, \
            (args.out / "steps.jsonl").open("w", encoding="utf-8") as steps:
        for stats in train_hsg(policy, pool, args.steps, args.batch_size, args.group_size,
                               args.update_epochs, args.seed, lambda record: _print(record, traces)):
            _print(stats)
            _print(stats, steps)
            if stats["step"] % args.save_every == 0 and stats["step"] != args.steps:
                _save(policy, args.out / f"step-{stats['step']:05d}", settings, stats["step"])
    _save(policy, args.out, settings, args.steps)


def _static_cases(dataset, path):
    if dataset == "hsg":
        rows = list(read_rows(path))
        cases = list(hsg_cases(rows))
        return cases, {"raw_rows": len(rows), "parsed_pairs": len(cases) // 2}
    if dataset == "processbench":
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        cases = [case for file in files for case in processbench_cases(read_rows(file))]
        return cases, {"files": [str(file) for file in files]}
    return list(native_cases(path)), {}


def _generated_cases(policy, problems, attempts, writer):
    cases = []
    for problem in problems:
        request = HSGRequest("sneaky", problem.question)
        for sample in policy.sample(request, attempts):
            solution = parse_hsg(request, sample.text)
            if solution is None:
                writer({"id": problem.id, "stage": "sneaky", "output": sample.text, "parsed": False})
                continue
            label = Grade(final_correct(solution.answer, problem))
            cases.append(Case(problem, solution, label, "hsg_generated"))
    return cases


def _eval(args):
    settings = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    if settings.get("protocol") != PROTOCOL:
        raise ValueError("Not an HSG (no-gold) checkpoint; use a checkpoint saved by svc.hsg train")
    generated = args.dataset in ("gsm8k", "math", "numina")
    intake = {}
    if generated:
        problems = list(problems_from(args.dataset, args.data))
        if args.limit:
            problems = problems[:args.limit]
    else:
        cases, intake = _static_cases(args.dataset, args.data)
        if args.limit:
            cases = cases[:args.limit]
        problems = [case.problem for case in cases]
    if not problems:
        raise ValueError("No evaluation problems or candidate solutions")
    training = set(settings["train_questions_sha256"])
    overlapping = {_hash(problem.question) for problem in problems} & training
    if overlapping:
        raise ValueError(f"Refusing evaluation: {len(overlapping)} questions overlap HSG training")
    if args.out.exists():
        raise ValueError(f"Output directory already exists: {args.out}")
    policy = _policy(args, settings["model"], args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        def writer(record):
            _print(record, handle)

        if generated:
            cases = _generated_cases(policy, problems, args.attempts, writer)
            attempts = len(problems) * args.attempts
            wrong = sum(not case.grade.correct for case in cases)
            intake = {"problems": len(problems), "attempts": attempts, "valid_generations": len(cases),
                      "valid_wrong_generations": wrong, "valid_wrong_yield": wrong / attempts}
        metrics = evaluate_hsg(policy, cases, writer)
    summary = {"protocol": PROTOCOL, "checkpoint": str(args.checkpoint), "dataset": args.dataset,
               "data": str(args.data), "seed": args.seed, "intake": intake, "metrics": metrics}
    _write_json(args.out / "metrics.json", summary)
    _print(summary)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the HSG no-gold baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "eval"):
        command = commands.add_parser(name)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--device", default="auto")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--max-context", type=_positive, default=4096 if name == "train" else 8192)
        command.add_argument("--max-new-tokens", type=_positive, default=768)
        command.add_argument("--local-files-only", action="store_true")
        if name == "train":
            command.set_defaults(run=_train)
            command.add_argument("--model", default="Qwen/Qwen3-4B")
            command.add_argument("--train-data", action="append", help=f"Repeat FORMAT:PATH; defaults to {DEFAULT_TRAIN}")
            command.add_argument("--benchmark-root", type=Path, default=Path("data/benchmarks"),
                                 help="Local evaluation datasets used to exclude overlapping training questions")
            command.add_argument("--max-train-problems", type=_positive)
            command.add_argument("--steps", type=_positive, default=100)
            command.add_argument("--batch-size", type=_positive, default=1)
            command.add_argument("--group-size", type=_positive, default=8)
            command.add_argument("--update-epochs", type=_positive, default=1)
            command.add_argument("--save-every", type=_positive, default=25)
            command.add_argument("--lr", type=float, default=3e-5)
        else:
            command.set_defaults(run=_eval)
            command.add_argument("--checkpoint", required=True, type=Path)
            command.add_argument("--dataset", required=True, choices=("hsg", "processbench", *PROBLEM_DATASETS))
            command.add_argument("--data", required=True, type=Path)
            command.add_argument("--limit", type=_positive)
            command.add_argument("--attempts", type=_positive, default=1)
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
