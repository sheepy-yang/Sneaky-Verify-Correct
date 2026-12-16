import argparse
import hashlib
import json
import random
import unicodedata
from dataclasses import asdict
from importlib.util import find_spec
from os.path import relpath
from pathlib import Path

from .data import Case, Grade, arithmetic_cases, hsg_cases, native_cases, processbench_cases, read_rows
from .hsg_data import benchmark_questions, diagnosis_anchor_pairs, final_correct, problems_from
from .hsg_game import evaluate_hsg, train_hsg
from .hsg_protocol import HSGRequest, hsg_messages, parse_hsg


ADAPTERS = ("hsg",)
ROLE_ADAPTERS = {"sneaky": "hsg", "diagnosis": "hsg", "correction": None}
PROBLEM_DATASETS = ("gsm8k", "math", "numina", "native")
DEFAULT_TRAIN = "gsm8k:data/train/gsm8k/train.jsonl"
PROTOCOL = "hsg-no-gold-v1"
TRAINING_STATE = "training_state.pt"
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus")
BENCHMARK_FILES = {
    "hsg": ("hsg/HSG_testDataset.json",),
    "processbench": tuple(f"processbench/{name}.json" for name in ("gsm8k", "math", "olympiadbench", "omnimath")),
    "gsm8k": ("gsm8k/test.jsonl",),
    "math": tuple(f"math/{name}.parquet" for name in MATH_SUBJECTS),
    "numina": ("numinamath-tir/test.parquet",),
}


def _positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected an integer >= 1")
    return parsed


def _hash(question):
    normalized = "".join(unicodedata.normalize("NFKC", question).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _benchmark_inventory(root, *, allow_incomplete=False):
    question_sets, missing = {}, []
    parquet_available = find_spec("pyarrow") is not None
    for dataset, paths in BENCHMARK_FILES.items():
        for name in paths:
            path = root / name
            if not path.is_file():
                missing.append(name)
            elif path.suffix == ".parquet" and not parquet_available:
                missing.append(f"{name} (requires pyarrow)")
            else:
                question_sets.setdefault(dataset, set()).update(_hash(question) for question in benchmark_questions(dataset, path))
    if missing and not allow_incomplete:
        raise ValueError(f"Incomplete benchmark audit under {root}: {', '.join(missing)}. "
                         "Run bash init_data.sh --core-only and install pyarrow. "
                         "Use --allow-incomplete-benchmarks only for local smoke tests.")
    return question_sets, missing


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
                    adapters=ADAPTERS, role_adapters=ROLE_ADAPTERS, prompt_builder=hsg_messages,
                    trainable_checkpoint=getattr(args, "resume", None) is not None)


def _best_record(best, relative_to):
    if best is None:
        return None
    return {**best, "checkpoint": relpath(best["checkpoint"].resolve(), relative_to.resolve())}


def _save(policy, directory, settings, step, *, resumable=False, best=None):
    directory.mkdir(parents=True, exist_ok=True)
    policy.save(directory)
    _write_json(directory / "config.json", {**settings, "completed_steps": step, "best_validation": _best_record(best, directory)})
    if resumable:
        policy.save_training_state(directory / TRAINING_STATE)


def _validation_cases(args, benchmark_root, benchmark_hashes):
    if args.validation_data is not None:
        path = args.validation_data.resolve()
        if benchmark_root in (path, *path.parents):
            raise ValueError(f"Refusing to use benchmark data for validation: {path}")
        cases = list(native_cases(path))
        source = str(path)
    elif args.validation_pairs is not None:
        cases = arithmetic_cases(args.validation_pairs, args.validation_seed, "val")
        source = "synthetic_arithmetic_val"
    else:
        return [], set(), None
    if {case.grade.correct for case in cases} != {True, False} or any(case.grade.step is None for case in cases):
        raise ValueError("Validation needs both correct and incorrect candidates, all with verified first-error labels")
    hashes = {_hash(case.problem.question) for case in cases}
    if hashes & benchmark_hashes:
        raise ValueError("Validation questions overlap benchmark data")
    return cases, hashes, {"source": source, "cases": len(cases), "questions": len(hashes),
                           "every": args.validate_every, "sha256": _fingerprint([asdict(case) for case in cases])}


def _resume(args, settings):
    if args.resume is None:
        return None, 0, None
    checkpoint = args.resume.resolve()
    if not (checkpoint / TRAINING_STATE).is_file():
        raise ValueError(f"Not a resumable HSG checkpoint: {checkpoint} (missing {TRAINING_STATE})")
    previous = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if previous.get("protocol") != PROTOCOL or previous.get("resume_signature") != settings["resume_signature"]:
        raise ValueError("Resume settings/data differ from the checkpoint; use the same model, seed, data and training flags")
    completed = previous["completed_steps"]
    if not 0 < completed < args.steps:
        raise ValueError(f"--steps is the total target and must be greater than the checkpoint step ({completed})")
    best = previous.get("best_validation")
    if best is not None:
        best = {**best, "checkpoint": (checkpoint / best["checkpoint"]).resolve()}
        if not (best["checkpoint"] / "config.json").is_file():
            raise ValueError(f"Missing prior best validation checkpoint: {best['checkpoint']}")
    return checkpoint, completed, best


def _validate(policy, cases, out, settings, step, report, best):
    metrics = evaluate_hsg(policy, cases, lambda record: None)
    score = metrics["process_f1"]
    improved = best is None or score > best["process_f1"]
    if improved:
        directory = out / f"best-step-{step:05d}"
        _save(policy, directory, settings, step)
        best = {"checkpoint": directory, "step": step, "process_f1": score}
        _write_json(out / "best.json", _best_record(best, out))
    _print({"step": step, "new_best": improved, "metrics": metrics}, report)
    return best


def _training_inputs(args, benchmark_root):
    problems = {}
    sources = []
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
    return problems, sources


def _audit(args):
    root = args.benchmark_root.resolve()
    benchmarks, missing = _benchmark_inventory(root, allow_incomplete=args.allow_incomplete_benchmarks)
    problems, sources = _training_inputs(args, root)
    excluded = len(problems.keys() & set().union(*benchmarks.values()))
    _print({"stage": "audit-data", "benchmark_audit_complete": not missing, "missing_benchmark_inputs": missing,
            "train_sources": sources, "unique_train_questions": len(problems),
            "overlap_by_benchmark": {name: len(problems.keys() & hashes) for name, hashes in benchmarks.items()},
            "excluded_benchmark_questions": excluded, "remaining_questions": len(problems) - excluded})


def _train(args):
    if args.group_size < 2 or not 0 < args.lr < float("inf"):
        raise ValueError("GRPO needs --group-size >= 2 and a finite positive --lr")
    if args.reward_localization and not args.diagnosis_anchors:
        raise ValueError("--reward-localization requires --diagnosis-anchors for verified first-error labels")
    if args.out.exists():
        raise ValueError(f"Output directory already exists: {args.out}")
    benchmark_root = args.benchmark_root.resolve()
    benchmarks, missing = _benchmark_inventory(benchmark_root, allow_incomplete=args.allow_incomplete_benchmarks)
    benchmark_hashes = set().union(*benchmarks.values())
    problems, sources = _training_inputs(args, benchmark_root)
    validation_cases, validation_hashes, validation = _validation_cases(args, benchmark_root, benchmark_hashes)
    pool = [problem for key, problem in problems.items() if key not in benchmark_hashes and key not in validation_hashes]
    excluded = len(problems.keys() & benchmark_hashes)
    excluded_validation = len(problems.keys() & validation_hashes)
    if not pool:
        raise ValueError("No training problems after excluding benchmark and validation overlap")
    if args.max_train_problems:
        pool = random.Random(args.seed).sample(pool, min(args.max_train_problems, len(pool)))
    train_hashes = {_hash(problem.question) for problem in pool}
    anchor_pairs = []
    if args.diagnosis_anchors:
        for pair in diagnosis_anchor_pairs(args.seed):
            digest = _hash(pair[0].problem.question)
            if digest not in benchmark_hashes and digest not in validation_hashes and digest not in train_hashes:
                anchor_pairs.append(pair)
                train_hashes.add(digest)
        if not anchor_pairs:
            raise ValueError("No synthetic diagnosis anchors after excluding overlapping questions")
    rewards = {"localization": args.reward_localization, "split_format": args.reward_split_format,
               "diagnosis_anchor_pairs": len(anchor_pairs)}
    model = args.model
    if Path(model).is_dir():
        model = str(Path(model).resolve())
    training = {"batch_size": args.batch_size, "group_size": args.group_size, "update_epochs": args.update_epochs,
                "learning_rate": args.lr, "max_context": args.max_context, "max_new_tokens": args.max_new_tokens,
                "rewards": rewards}
    signature = _fingerprint({"version": 1, "model": model, "seed": args.seed, "training": training,
                              "problems": [asdict(problem) for problem in pool],
                              "anchors": [[asdict(case) for case in pair] for pair in anchor_pairs],
                              "validation": [validation["sha256"], validation["every"]] if validation else None})
    settings = {"protocol": PROTOCOL, "model": model, "seed": args.seed, "train_sources": sources,
                "checked_benchmarks": list(benchmarks), "excluded_benchmark_questions": excluded,
                "benchmark_audit_complete": not missing, "missing_benchmark_inputs": missing,
                "excluded_validation_questions": excluded_validation, "validation": validation,
                "validation_questions_sha256": sorted(validation_hashes), "resume_signature": signature,
                "train_questions_sha256": sorted(train_hashes),
                "training": {"steps": args.steps, **training}}
    checkpoint, completed_steps, best = _resume(args, settings)
    policy = _policy(args, model, checkpoint)
    if checkpoint is not None:
        policy.restore_training_state(checkpoint / TRAINING_STATE)
    args.out.mkdir(parents=True, exist_ok=False)
    if best is not None:
        _write_json(args.out / "best.json", _best_record(best, args.out))
    _print({"stage": "train", "protocol": PROTOCOL, "problems": len(pool), "sources": sources, "model": model, "rewards": rewards,
            "checked_benchmarks": list(benchmarks), "excluded_benchmark_questions": excluded,
            "benchmark_audit_complete": not missing, "missing_benchmark_inputs": missing,
            "excluded_validation_questions": excluded_validation, "validation": validation, "completed_steps": completed_steps,
            "resumed_from": str(checkpoint) if checkpoint is not None else None})
    with (args.out / "rollouts.jsonl").open("w", encoding="utf-8") as traces, \
            (args.out / "steps.jsonl").open("w", encoding="utf-8") as steps, \
            (args.out / "validation.jsonl").open("w", encoding="utf-8") as validations:
        if validation_cases and not completed_steps:
            best = _validate(policy, validation_cases, args.out, settings, 0, validations, best)
        for stats in train_hsg(policy, pool, args.steps, args.batch_size, args.group_size,
                               args.update_epochs, args.seed, lambda record: _print(record, traces),
                               anchor_pairs=anchor_pairs, reward_localization=args.reward_localization,
                               reward_split_format=args.reward_split_format, completed_steps=completed_steps):
            _print(stats)
            _print(stats, steps)
            step = stats["step"]
            if validation_cases and (step % args.validate_every == 0 or step == args.steps):
                best = _validate(policy, validation_cases, args.out, settings, step, validations, best)
            if step % args.save_every == 0 and step != args.steps:
                _save(policy, args.out / f"step-{step:05d}", settings, step, resumable=True, best=best)
    _save(policy, args.out, settings, args.steps, resumable=True, best=best)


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
    seen = set(settings["train_questions_sha256"]) | set(settings.get("validation_questions_sha256", []))
    overlapping = {_hash(problem.question) for problem in problems} & seen
    if overlapping:
        raise ValueError(f"Refusing evaluation: {len(overlapping)} questions overlap HSG training/validation")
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
        metrics = evaluate_hsg(policy, cases, writer, repair_control=args.repair_control)
    summary = {"protocol": PROTOCOL, "checkpoint": str(args.checkpoint), "dataset": args.dataset,
               "data": str(args.data), "seed": args.seed, "intake": intake, "metrics": metrics}
    _write_json(args.out / "metrics.json", summary)
    _print(summary)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the HSG no-gold baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    data_options = argparse.ArgumentParser(add_help=False)
    data_options.add_argument("--train-data", action="append", help=f"Repeat FORMAT:PATH; defaults to {DEFAULT_TRAIN}")
    data_options.add_argument("--benchmark-root", type=Path, default=Path("data/benchmarks"),
                              help="Local evaluation datasets used to exclude overlapping training questions")
    data_options.add_argument("--allow-incomplete-benchmarks", action="store_true",
                              help="Allow missing benchmark inputs only for local smoke tests")
    commands.add_parser("audit-data", parents=[data_options], help="Report train/test overlap without loading a model").set_defaults(run=_audit)
    for name in ("train", "eval"):
        command = commands.add_parser(name, parents=[data_options] if name == "train" else [])
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--device", default="auto")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--max-context", type=_positive, default=4096 if name == "train" else 8192)
        command.add_argument("--max-new-tokens", type=_positive, default=768)
        command.add_argument("--local-files-only", action="store_true")
        if name == "train":
            command.set_defaults(run=_train)
            command.add_argument("--model", default="Qwen/Qwen3-4B")
            command.add_argument("--max-train-problems", type=_positive)
            command.add_argument("--steps", type=_positive, default=100)
            command.add_argument("--batch-size", type=_positive, default=1)
            command.add_argument("--group-size", type=_positive, default=8)
            command.add_argument("--update-epochs", type=_positive, default=1)
            command.add_argument("--save-every", type=_positive, default=25)
            command.add_argument("--lr", type=float, default=3e-5)
            command.add_argument("--resume", type=Path, help="Resume into a new --out; --steps is the total target")
            validation = command.add_mutually_exclusive_group()
            validation.add_argument("--validation-data", type=Path, help="Held-out native labeled candidates")
            validation.add_argument("--validation-pairs", type=_positive, help="Number of fixed synthetic validation pairs")
            command.add_argument("--validation-seed", type=int, default=1729)
            command.add_argument("--validate-every", type=_positive, default=25)
            command.add_argument("--diagnosis-anchors", action="store_true",
                                 help="Add one verified synthetic diagnosis group per step, alternating correct and incorrect")
            command.add_argument("--reward-localization", action="store_true",
                                 help="Bonus for matching a verified first-error step; requires --diagnosis-anchors")
            command.add_argument("--reward-split-format", action="store_true",
                                 help="Separate opponent format failures from false accepts and valid failed repairs")
        else:
            command.set_defaults(run=_eval)
            command.add_argument("--checkpoint", required=True, type=Path)
            command.add_argument("--dataset", required=True, choices=("hsg", "processbench", *PROBLEM_DATASETS))
            command.add_argument("--data", required=True, type=Path)
            command.add_argument("--limit", type=_positive)
            command.add_argument("--attempts", type=_positive, default=1)
            command.add_argument("--repair-control", action="store_true", help="Score paired real/neutral repairs when gold exists")
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
