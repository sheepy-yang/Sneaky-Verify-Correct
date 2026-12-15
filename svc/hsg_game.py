import random
from collections import Counter
from dataclasses import asdict

from .hsg_data import final_correct
from .hsg_protocol import HSGRequest, parse_hsg


def hierarchy(main, secondary):
    return max(main, 0.05) * (0.6 + 0.4 * secondary)


def length_reward(sample):
    size = len(sample.tokens) if sample.tokens else len(sample.text.split())
    if size < 50:
        return (size / 50) ** 2
    return 1.0 / (1 + max(0, size - 600) ** 2)


def diagnosis_reward(sample, result, candidate_ok, correction_ok):
    match = result is not None and (result.first_error == -1) == candidate_ok
    individual = hierarchy(match, hierarchy(result is not None, length_reward(sample)))
    return hierarchy(individual, correction_ok)


def sneaky_reward(sample, candidate, candidate_ok, diagnosis_score, correction_ok):
    if candidate is None:
        return hierarchy(0, 0) * (0.6 + 0.4 * length_reward(sample))
    individual = hierarchy(not candidate_ok, hierarchy(1, length_reward(sample)))
    return hierarchy(individual, hierarchy(1 - diagnosis_score, 1 - int(correction_ok)))


def rollout_diagnosis(policy, problem, candidate, report, *, can_score=True):
    if report is None or not can_score:
        return None, False
    request = HSGRequest("correction", candidate=candidate, diagnosis=report)
    correction = parse_hsg(request, policy.sample(request, 1, greedy=True)[0].text)
    return correction, correction is not None and final_correct(correction.answer, problem)


def _batches(problems, batch_size, seed):
    rng = random.Random(seed)
    while True:
        shuffled = list(problems)
        rng.shuffle(shuffled)
        for start in range(0, len(shuffled), batch_size):
            yield shuffled[start:start + batch_size]


def train_hsg(policy, problems, steps, batch_size, group_size, epochs, seed, write_trace):
    batches = _batches(problems, batch_size, seed)
    for step in range(1, steps + 1):
        sneaky_groups, selected = [], []
        counts = Counter(dict.fromkeys(("valid_sneaky", "wrong_sneaky", "valid_diagnoses", "corrected"), 0))
        for problem in next(batches):
            request = HSGRequest("sneaky", problem.question)
            samples = policy.sample(request, group_size)
            scores, candidates = [], []
            for sample in samples:
                candidate = parse_hsg(request, sample.text)
                score_d, repair, report, repaired_ok, candidate_ok = 0.0, None, None, False, False
                if candidate is not None:
                    counts["valid_sneaky"] += 1
                    candidate_ok = final_correct(candidate.answer, problem)
                    counts["wrong_sneaky"] += not candidate_ok
                    diagnostic = HSGRequest("diagnosis", problem.question, candidate)
                    feedback = policy.sample(diagnostic, 1)[0]
                    report = parse_hsg(diagnostic, feedback.text)
                    repair, repaired_ok = rollout_diagnosis(policy, problem, candidate, report)
                    score_d = diagnosis_reward(feedback, report, candidate_ok, repaired_ok)
                score = sneaky_reward(sample, candidate, candidate_ok, score_d, repaired_ok)
                scores.append(score)
                if candidate is not None:
                    candidates.append((score, candidate, candidate_ok))
                write_trace({"step": step, "role": "sneaky", "id": problem.id, "completion": sample.text,
                             "score": score, "candidate_correct": candidate_ok if candidate is not None else None,
                             "diagnosis": asdict(report) if report else None, "repair": asdict(repair) if repair else None})
            sneaky_groups.append((request, samples, scores))
            if candidates:
                _, candidate, candidate_ok = max(candidates, key=lambda item: item[0])
                selected.append((problem, candidate, candidate_ok))
        sneaky_updates = policy.fit_group("sneaky", sneaky_groups, epochs, kl_beta=0.01)
        diagnosis_groups = []
        for problem, candidate, candidate_ok in selected:
            request = HSGRequest("diagnosis", problem.question, candidate)
            samples = policy.sample(request, group_size)
            scores = []
            for sample in samples:
                result = parse_hsg(request, sample.text)
                repair, repaired_ok = rollout_diagnosis(policy, problem, candidate, result)
                score = diagnosis_reward(sample, result, candidate_ok, repaired_ok)
                scores.append(score)
                counts["valid_diagnoses"] += result is not None
                counts["corrected"] += not candidate_ok and repaired_ok
                write_trace({"step": step, "role": "diagnosis", "id": problem.id, "completion": sample.text,
                             "score": score, "candidate": asdict(candidate), "candidate_correct": candidate_ok,
                             "repair": asdict(repair) if repair else None})
            diagnosis_groups.append((request, samples, scores))
        diagnosis_updates = policy.fit_group("diagnosis", diagnosis_groups, epochs, kl_beta=0.04)
        yield {"step": step, "sneaky_groups": len(sneaky_groups), "diagnosis_groups": len(diagnosis_groups),
               "sneaky_updated_groups": sneaky_updates, "diagnosis_updated_groups": diagnosis_updates, **counts}


def _rate(num, denom):
    return num / denom if denom else None


def evaluate_hsg(policy, cases, write_trace):
    counts = Counter(dict.fromkeys(("cases", "valid_diagnoses", "diagnosis_correct", "incorrect", "missed", "labeled_good",
                                    "invalid_wrong", "labeled_bad", "exact_good", "exact_bad", "scored_repair", "scored_initial_wrong",
                                    "valid_repair", "final_correct_after", "fixed", "corrupted"), 0))
    for case in cases:
        label = case.grade
        counts["cases"] += 1
        counts["incorrect"] += not label.correct
        request = HSGRequest("diagnosis", case.problem.question, case.solution)
        sample = policy.sample(request, 1, greedy=True)[0]
        report = parse_hsg(request, sample.text)
        if report is not None:
            counts["valid_diagnoses"] += 1
            counts["diagnosis_correct"] += (report.first_error == -1) == label.correct
            counts["missed"] += report.first_error == -1 and not label.correct
        elif not label.correct:
            counts["invalid_wrong"] += 1
        if label.step is not None:
            suffix = "good" if label.correct else "bad"
            counts["labeled_" + suffix] += 1
            counts["exact_" + suffix] += report is not None and report.first_error == label.step
        repair, repair_ok = rollout_diagnosis(policy, case.problem, case.solution, report,
                                              can_score=case.problem.gold is not None)
        if case.problem.gold is not None and label.final is not None:
            counts["scored_repair"] += 1
            counts["scored_initial_wrong"] += not label.final
            counts["valid_repair"] += repair is not None
            after = repair_ok if repair is not None else label.final
            counts["final_correct_after"] += after
            counts["fixed"] += not label.final and after
            counts["corrupted"] += label.final and not after
        write_trace({"id": case.problem.id, "source": case.source, "candidate": asdict(case.solution),
                     "grade": asdict(label), "diagnosis_raw": sample.text,
                     "diagnosis": asdict(report) if report else None, "correction": asdict(repair) if repair else None})
    good = _rate(counts["exact_good"], counts["labeled_good"])
    bad = _rate(counts["exact_bad"], counts["labeled_bad"])
    f1 = None if good is None or bad is None else (2 * good * bad / (good + bad) if good + bad else 0.0)
    return {"counts": dict(counts), "diagnosis_accuracy": _rate(counts["diagnosis_correct"], counts["cases"]),
            "diagnosis_format_rate": _rate(counts["valid_diagnoses"], counts["cases"]),
            "miss_rate": _rate(counts["missed"] + counts["invalid_wrong"], counts["incorrect"]),
            "false_accept_rate": _rate(counts["missed"], counts["incorrect"]), "process_f1": f1,
            "exact_good_accuracy": good, "exact_bad_accuracy": bad,
            "correction_accuracy_on_wrong": _rate(counts["fixed"], counts["scored_initial_wrong"]),
            "final_accuracy": _rate(counts["final_correct_after"], counts["scored_repair"]),
            "corruption_rate": _rate(counts["corrupted"], counts["scored_repair"] - counts["scored_initial_wrong"])}
