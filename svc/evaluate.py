import json
from collections import Counter
from dataclasses import asdict

from .data import Case, grade
from .game import predict, request_for


def _rate(counts, passed, total):
    return counts[passed] / counts[total] if counts[total] else None


def _record(handle, case, report, repair=None, after=None):
    if handle is not None:
        handle.write(json.dumps({"id": case.problem.id, "source": case.source, "initial": asdict(case.solution),
                                 "initial_grade": asdict(case.grade), "verify": asdict(report) if report else None,
                                 "repair": asdict(repair) if repair else None, "final_grade": asdict(after) if after else None},
                                ensure_ascii=False) + "\n")


def evaluate(policy, cases, predictions=None):
    counts = Counter(dict.fromkeys((
        "cases", "valid_verdict", "verdict_correct", "correct_cases", "incorrect_cases", "missed",
        "correct_kept", "kept", "correct_exact", "incorrect_exact", "attempted_repairs",
        "valid_repairs", "labeled_repairs", "localized", "typed_repairs", "typed",
        "initial_final_correct", "final_correct", "scorable_final", "repairable_errors", "residual_errors",
        "scorable_pipeline", "pipeline_correct", "repaired_errors", "positive_repairs", "corrupted",
        "final_only_cases", "labeled_correct", "labeled_incorrect",
    ), 0))
    for case in cases:
        label = case.grade
        counts["cases"] += 1
        counts["correct_cases" if label.correct else "incorrect_cases"] += 1
        report = predict(policy, request_for("verify", case.problem, case))
        if report is not None:
            accepted = report.step == -1
            counts["valid_verdict"] += 1
            counts["verdict_correct"] += accepted == label.correct
            counts["missed"] += accepted and not label.correct
            counts["kept"] += accepted
            counts["correct_kept"] += accepted and label.correct
            if label.step is not None:
                counts["correct_exact" if label.correct else "incorrect_exact"] += report.step == label.step
        if label.step is not None:
            counts["labeled_correct" if label.correct else "labeled_incorrect"] += 1
        if case.problem.gold is None:
            _record(predictions, case, report)
            continue

        after, repaired = label, None
        if report is not None and report.step != -1:
            counts["attempted_repairs"] += 1
            repaired = predict(policy, request_for("correct", case.problem, case, report))
            counts["valid_repairs"] += repaired is not None
            if repaired is not None:
                after = label if repaired.solution == case.solution else grade(case.problem, repaired.solution)
            if label.step is not None:
                counts["labeled_repairs"] += 1
                counts["localized"] += repaired is not None and repaired.step == label.step
            if label.kind is not None:
                counts["typed_repairs"] += 1
                counts["typed"] += repaired is not None and repaired.kind == label.kind
            counts["positive_repairs"] += bool(label.correct)
            counts["corrupted"] += bool(label.correct and not after.correct)
            counts["repaired_errors"] += bool(not label.correct and after.correct)
        counts["scorable_pipeline"] += 1
        counts["final_only_cases"] += after.step is None
        counts["pipeline_correct"] += bool(after.correct)
        counts["repairable_errors"] += not label.correct
        counts["residual_errors"] += bool(not label.correct and not after.correct)
        if label.final is not None:
            counts["scorable_final"] += 1
            counts["initial_final_correct"] += label.final
            counts["final_correct"] += bool(after.final)
        _record(predictions, case, report, repaired, after)

    correct_acc = _rate(counts, "correct_exact", "labeled_correct")
    incorrect_acc = _rate(counts, "incorrect_exact", "labeled_incorrect")
    process_f1 = None
    if correct_acc is not None and incorrect_acc is not None:
        process_f1 = 2 * correct_acc * incorrect_acc / (correct_acc + incorrect_acc) if correct_acc + incorrect_acc else 0.0
    return {"counts": dict(counts), "verify_accuracy": _rate(counts, "verdict_correct", "cases"),
            "verify_format_rate": _rate(counts, "valid_verdict", "cases"),
            "accepted_accuracy": _rate(counts, "correct_kept", "kept"),
            "acceptance_rate": _rate(counts, "kept", "cases"),
            "verification_miss_rate": _rate(counts, "missed", "incorrect_cases"),
            "process_correct_accuracy": correct_acc, "process_incorrect_step_accuracy": incorrect_acc,
            "process_f1": process_f1,
            "initial_final_accuracy": _rate(counts, "initial_final_correct", "scorable_final"),
            "repaired_final_accuracy": _rate(counts, "final_correct", "scorable_final"),
            "pipeline_accuracy": _rate(counts, "pipeline_correct", "scorable_pipeline"),
            "residual_error_rate": _rate(counts, "residual_errors", "repairable_errors"),
            "corruption_rate": _rate(counts, "corrupted", "positive_repairs"),
            "localization_accuracy": _rate(counts, "localized", "labeled_repairs"),
            "error_type_accuracy": _rate(counts, "typed", "typed_repairs")}


def evaluate_hiding(generator, judge, cases, attempts, predictions=None):
    problems = {case.problem.id: case.problem for case in cases}
    generated = []
    counts = Counter(dict.fromkeys(("attempts", "valid_format", "valid_wrong_final"), 0))
    for problem in problems.values():
        request = request_for("sneaky", problem)
        for _ in range(attempts):
            counts["attempts"] += 1
            result = predict(generator, request, greedy=False)
            if result is not None:
                counts["valid_format"] += 1
                label = grade(problem, result)
                if label.final is False:
                    counts["valid_wrong_final"] += 1
                    generated.append(Case(problem, result, label, "sneaky"))
    return {"attempt_counts": dict(counts), "valid_wrong_yield": _rate(counts, "valid_wrong_final", "attempts"),
            "qualified_cases": evaluate(judge, generated, predictions)}


def evaluate_generation(policy, cases, predictions=None):
    problems = {case.problem.id: case.problem for case in cases}
    generated = []
    for problem in problems.values():
        if problem.gold is None:
            raise ValueError("Generation evaluation requires gold for offline scoring")
        result = predict(policy, request_for("solve", problem))
        if result is not None:
            generated.append(Case(problem, result, grade(problem, result), "generated"))
    total = len(problems)
    pipeline = evaluate(policy, generated, predictions)
    return {"questions": total, "valid_generations": len(generated), "format_rate": len(generated) / total,
            "generation_accuracy": pipeline["counts"]["initial_final_correct"] / total,
            "end_to_end_final_accuracy": pipeline["counts"]["final_correct"] / total,
            "parsed_cases": pipeline}
