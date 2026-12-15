import argparse
import hashlib
import json
import random
import unicodedata
from contextlib import nullcontext
from pathlib import Path

from .data import arithmetic_cases, hsg_cases, native_cases, processbench_cases, read_rows
from .demo import DemoPolicy
from .evaluate import evaluate, evaluate_generation, evaluate_hiding
from .game import sft_examples, train
from .protocol import ROLES


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _settings(args, checkpoint=None):
    if checkpoint:
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if args.backend and args.backend != config["backend"]:
            raise ValueError("--backend does not match checkpoint")
        return config
    backend = args.backend or "demo"
    return {"backend": backend, "model": args.model or ("Qwen/Qwen3-4B" if backend == "hf" else None)}


def _policy(args, settings, checkpoint=None):
    if settings["backend"] == "demo":
        policy = DemoPolicy(args.seed, args.lr if getattr(args, "lr", None) is not None else 0.4)
        if checkpoint:
            policy.load(checkpoint)
        return policy
    try:
        from .hf import HFPolicy
    except ImportError as exc:
        raise ValueError(f"Install optional HF dependencies: pip install -r requirements-hf.txt ({exc})") from exc
    return HFPolicy(settings["model"], args.seed, getattr(args, "lr", None) or 3e-5, args.device,
                    args.max_context, args.max_new_tokens, checkpoint, args.local_files_only)


def _hashes(cases):
    return {hashlib.sha256("".join(unicodedata.normalize("NFKC", case.problem.question).split()).encode()).hexdigest()
            for case in cases}


def _guard_split(cases, config):
    if _hashes(cases).intersection(config.get("train_questions_sha256", ())):
        raise ValueError("Evaluation questions overlap checkpoint training data")


def _print(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def _train(args):
    if args.group_size < 2 or not 0 < args.count <= 3040 or args.sft_epochs < 0:
        raise ValueError("Expected group-size >= 2, count <= 3040, and sft-epochs >= 0")
    if args.lr is not None and not 0 < args.lr < float("inf"):
        raise ValueError("Expected a finite positive learning rate")
    settings = _settings(args)
    if args.data and settings["backend"] == "demo":
        raise ValueError("Use --backend hf for custom datasets")
    cases = (list(native_cases(args.data, require_reference=True)) if args.data else
             arithmetic_cases(args.count, args.seed, "train"))
    validation = list(native_cases(args.validation)) if args.validation else None
    if validation is None and args.data is None:
        validation = arithmetic_cases(min(args.count, 32), args.seed, "val")
    if args.validation and settings["backend"] == "demo":
        raise ValueError("Use --backend hf for custom validation data")
    by_id = {}
    for case in cases:
        if by_id.setdefault(case.problem.id, case.problem) != case.problem:
            raise ValueError(f"Conflicting training problem: {case.problem.id}")
    if {case.grade.correct for case in cases} != {True, False}:
        raise ValueError("Training requires both correct and incorrect candidates")
    settings["train_questions_sha256"] = sorted(_hashes(cases))
    settings["options"] = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                           if key != "run"}
    if validation is not None:
        if not validation:
            raise ValueError("No validation candidates found")
        _guard_split(validation, settings)
    if args.out.exists():
        raise ValueError(f"Output directory already exists: {args.out}")
    policy = _policy(args, settings)
    args.out.mkdir(parents=True, exist_ok=False)
    examples = list(sft_examples(cases)) if args.sft_epochs else []
    random.Random(args.seed).shuffle(examples)
    if args.sft_epochs:
        available = sorted({request.role for request, _ in examples})
        _print({"stage": "sft", "examples": len(examples), "roles_with_examples": available})
        policy.fit_sft(examples, args.sft_epochs)
    with (args.out / "trajectories.jsonl").open("w", encoding="utf-8") as trajectory, \
            (args.out / "preferences.jsonl").open("w", encoding="utf-8") as preferences, \
            (args.out / "rounds.jsonl").open("w", encoding="utf-8") as rounds:
        for record in train(policy, cases, cycles=args.cycles, per_round=args.per_round, group_size=args.group_size,
                            capacity=args.replay_capacity, seed=args.seed, update_epochs=args.update_epochs,
                            trajectory=trajectory, preferences=preferences, roles=args.rl_roles):
            rounds.write(json.dumps(record, ensure_ascii=False) + "\n")
            rounds.flush()
            _print(record)
    policy.save(args.out)
    (args.out / "config.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    if validation is not None:
        _report({"split": "val", "metrics": evaluate(policy, validation)}, args.out / "validation.json")


def _report(report, output):
    if output:
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print(report)


def _eval(args):
    settings = _settings(args, args.checkpoint)
    if args.data and settings["backend"] == "demo":
        raise ValueError("Use --backend hf for external datasets")
    if args.count > 3040:
        raise ValueError("Expected count <= 3040")
    if (args.hsg or args.processbench) and not args.data:
        raise ValueError("--hsg and --processbench require --data")
    if args.processbench and args.generate:
        raise ValueError("--generate and --processbench cannot be used together")
    intake = None
    if args.processbench:
        cases = list(processbench_cases(read_rows(args.data)))
    elif args.hsg:
        rows = list(read_rows(args.data))
        cases = list(hsg_cases(rows))
        intake = {"input_rows": len(rows), "evaluated_pairs": len(cases) // 2}
    elif args.data:
        cases = list(native_cases(args.data))
    else:
        cases = arithmetic_cases(args.count, args.seed, "test")
    if not cases:
        raise ValueError("No evaluation candidates found")
    _guard_split(cases, settings)
    policy = _policy(args, settings, args.checkpoint)
    if args.predictions and args.output and args.predictions.resolve() == args.output.resolve():
        raise ValueError("--output and --predictions must be different files")
    if args.command == "hide":
        if any(case.problem.reference is None for case in cases):
            raise ValueError("Hiding evaluation requires a correct reference for every question")
        judge_settings = _settings(args, args.judge_checkpoint)
        _guard_split(cases, judge_settings)
        judge = _policy(args, judge_settings, args.judge_checkpoint)
    with (args.predictions.open("w", encoding="utf-8") if args.predictions else nullcontext()) as predictions:
        if args.command == "hide":
            report = {"judge_checkpoint": str(args.judge_checkpoint),
                      "metrics": evaluate_hiding(policy, judge, cases, args.attempts, predictions)}
        else:
            scorer = evaluate_generation if args.generate else evaluate
            report = {"split": "test", "metrics": scorer(policy, cases, predictions)}
    if intake:
        report["dataset_intake"] = intake
    report.update(checkpoint=str(args.checkpoint) if args.checkpoint else None, model=settings["model"], seed=args.seed)
    _report(report, args.output)


def main():
    parser = argparse.ArgumentParser(description="Sneaky × Verify × Correct experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "eval", "hide"):
        command = commands.add_parser(name)
        command.add_argument("--backend", choices=("demo", "hf"))
        command.add_argument("--model", help="HF causal model name or local Qwen-compatible model directory")
        command.add_argument("--device", default="auto")
        command.add_argument("--local-files-only", action="store_true")
        command.add_argument("--max-context", type=positive, default=4096)
        command.add_argument("--max-new-tokens", type=positive, default=256)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--count", type=positive, default=32, help="Number of synthetic questions")
        command.add_argument("--data", type=Path, help="Local external JSON or JSONL")
        if name == "train":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--validation", type=Path)
            command.add_argument("--cycles", type=positive, default=3)
            command.add_argument("--per-round", type=positive, default=6)
            command.add_argument("--group-size", type=positive, default=4)
            command.add_argument("--replay-capacity", type=positive, default=256)
            command.add_argument("--sft-epochs", type=int, default=2)
            command.add_argument("--update-epochs", type=positive, default=2)
            command.add_argument("--rl-roles", nargs="+", choices=ROLES, default=ROLES)
            command.add_argument("--lr", type=float)
            command.set_defaults(run=_train)
        else:
            command.add_argument("--checkpoint", type=Path)
            command.add_argument("--output", type=Path)
            command.add_argument("--predictions", type=Path, help="Write per-candidate verification and repair records")
            inputs = command.add_mutually_exclusive_group()
            inputs.add_argument("--hsg", action="store_true", help="Load the public HSG-SneakyMath-Diag schema")
            command.set_defaults(run=_eval, processbench=False)
            if name == "hide":
                command.add_argument("--judge-checkpoint", type=Path, required=True)
                command.add_argument("--attempts", type=positive, default=3)
            else:
                inputs.add_argument("--processbench", action="store_true")
                command.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
