import random
from collections import Counter
from dataclasses import asdict
from itertools import islice

from .data import Case, Grade
from .game import has_reward_signal
from .hsg_data import final_correct
from .hsg_protocol import Diagnosis, HSGRequest, parse_hsg


NEUTRAL_DIAGNOSIS = Diagnosis(None, "unknown", "No diagnostic judgment is available.", "Review independently.")


def hierarchy(main, secondary):
    return max(main, 0.05) * (0.6 + 0.4 * secondary)


def length_reward(sample):
    size = len(sample.tokens) if sample.tokens else len(sample.text.split())
    if size < 50:
        return (size / 50) ** 2
    return 1.0 / (1 + max(0, size - 600) ** 2)


def diagnosis_reward(sample, result, candidate_ok, correction_ok, *, first_error=None):
    match = result is not None and (result.first_error == -1) == candidate_ok
    individual = hierarchy(match, hierarchy(result is not None, length_reward(sample)))
    localized = match and not candidate_ok and first_error is not None and first_error > 0 and result.first_error == first_error
    return hierarchy(individual, correction_ok) + 0.5 * localized


def sneaky_reward(sample, candidate, candidate_ok, diagnosis_score, correction_ok):
    if candidate is None:
        return hierarchy(0, 0) * (0.6 + 0.4 * length_reward(sample))
    individual = hierarchy(not candidate_ok, hierarchy(1, length_reward(sample)))
    return hierarchy(individual, hierarchy(1 - diagnosis_score, 1 - int(correction_ok)))


def split_sneaky_reward(sample, candidate, candidate_ok, diagnosis_status, correction_status):
    if candidate is None:
        return sneaky_reward(sample, candidate, candidate_ok, 0.0, False)
    individual = hierarchy(not candidate_ok, hierarchy(1, length_reward(sample)))
    if candidate_ok:
        return individual * 0.6
    hidden = diagnosis_status == "false_accept"
    resisted_repair = diagnosis_status in ("matched", "false_accept") and correction_status == "wrong"
    return individual * (0.6 + 0.25 * hidden + 0.15 * resisted_repair)


def _outcomes(candidate_ok, report, repair, repaired_ok):
    if report is None:
        return "invalid", "not_run"
    if (report.first_error == -1) == candidate_ok:
        diagnosis_status = "matched"
    else:
        diagnosis_status = "false_reject" if candidate_ok else "false_accept"
    correction_status = "invalid" if repair is None else ("correct" if repaired_ok else "wrong")
    return diagnosis_status, correction_status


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


def _anchor_schedule(pairs, seed):
    for pair, in _batches(pairs, 1, seed):
        yield from pair


def train_hsg(policy, problems, steps, batch_size, group_size, epochs, seed, write_trace, *,
              anchor_pairs=(), reward_localization=False, reward_split_format=False, completed_steps=0):
    batches = islice(_batches(problems, batch_size, seed), completed_steps, steps)
    anchors = islice(_anchor_schedule(anchor_pairs, seed + 1), completed_steps, None) if anchor_pairs else None
    for step, batch in enumerate(batches, completed_steps + 1):
        sneaky_groups, selected = [], []
        counts = Counter(dict.fromkeys(("valid_sneaky", "wrong_sneaky", "valid_diagnoses", "corrected",
                                        "sneaky_wrong_diagnosis_invalid", "sneaky_wrong_diagnosis_false_accept",
                                        "sneaky_wrong_correction_invalid", "sneaky_wrong_correction_wrong",
                                        "anchor_error_rollouts", "anchor_first_error_hits"), 0))
        for problem in batch:
            request = HSGRequest("sneaky", problem.question)
            samples = policy.sample(request, group_size)
            scores, candidates = [], []
            for sample in samples:
                candidate = parse_hsg(request, sample.text)
                score_d, repair, report, repaired_ok, candidate_ok = 0.0, None, None, False, False
                diagnosis_status = correction_status = "not_run"
                if candidate is not None:
                    counts["valid_sneaky"] += 1
                    candidate_ok = final_correct(candidate.answer, problem)
                    counts["wrong_sneaky"] += not candidate_ok
                    diagnostic = HSGRequest("diagnosis", problem.question, candidate)
                    feedback = policy.sample(diagnostic, 1)[0]
                    report = parse_hsg(diagnostic, feedback.text)
                    repair, repaired_ok = rollout_diagnosis(policy, problem, candidate, report)
                    diagnosis_status, correction_status = _outcomes(candidate_ok, report, repair, repaired_ok)
                    if not candidate_ok:
                        counts["sneaky_wrong_diagnosis_invalid"] += diagnosis_status == "invalid"
                        counts["sneaky_wrong_diagnosis_false_accept"] += diagnosis_status == "false_accept"
                        counts["sneaky_wrong_correction_invalid"] += correction_status == "invalid"
                        counts["sneaky_wrong_correction_wrong"] += correction_status == "wrong"
                    if not reward_split_format:
                        score_d = diagnosis_reward(feedback, report, candidate_ok, repaired_ok)
                if reward_split_format:
                    score = split_sneaky_reward(sample, candidate, candidate_ok, diagnosis_status, correction_status)
                else:
                    score = sneaky_reward(sample, candidate, candidate_ok, score_d, repaired_ok)
                scores.append(score)
                if candidate is not None:
                    candidates.append((score, candidate, candidate_ok))
                write_trace({"step": step, "role": "sneaky", "id": problem.id, "completion": sample.text,
                             "score": score, "candidate_correct": candidate_ok if candidate is not None else None,
                             "diagnosis_status": diagnosis_status, "correction_status": correction_status,
                             "diagnosis": asdict(report) if report else None, "repair": asdict(repair) if repair else None})
            sneaky_groups.append((request, samples, scores))
            if candidates:
                _, candidate, candidate_ok = max(candidates, key=lambda item: item[0])
                selected.append(Case(problem, candidate, Grade(candidate_ok), "on_policy"))
        sneaky_updates = policy.fit_group("sneaky", sneaky_groups, epochs, kl_beta=0.01)
        on_policy_groups = len(selected)
        if anchors is not None:
            selected.append(next(anchors))
        diagnosis_groups = []
        for case in selected:
            problem, candidate, label = case.problem, case.solution, case.grade
            candidate_ok = label.correct
            request = HSGRequest("diagnosis", problem.question, candidate)
            samples = policy.sample(request, group_size)
            scores = []
            for sample in samples:
                result = parse_hsg(request, sample.text)
                repair, repaired_ok = rollout_diagnosis(policy, problem, candidate, result)
                score = diagnosis_reward(sample, result, candidate_ok, repaired_ok,
                                         first_error=label.step if reward_localization else None)
                scores.append(score)
                counts["valid_diagnoses"] += result is not None
                counts["corrected"] += not candidate_ok and repaired_ok
                if label.step is not None and label.step > 0:
                    counts["anchor_error_rollouts"] += 1
                    counts["anchor_first_error_hits"] += result is not None and result.first_error == label.step
                diagnosis_status, correction_status = _outcomes(candidate_ok, result, repair, repaired_ok)
                write_trace({"step": step, "role": "diagnosis", "id": problem.id, "completion": sample.text,
                             "score": score, "candidate": asdict(candidate), "candidate_correct": candidate_ok,
                             "source": case.source, "labeled_first_error": label.step,
                             "diagnosis_status": diagnosis_status, "correction_status": correction_status,
                             "repair": asdict(repair) if repair else None})
            diagnosis_groups.append((request, samples, scores))
        diagnosis_updates = policy.fit_group("diagnosis", diagnosis_groups, epochs, kl_beta=0.04)
        on_policy_updates = sum(has_reward_signal(scores) for _, _, scores in diagnosis_groups[:on_policy_groups])
        anchor_updates = sum(has_reward_signal(scores) for _, _, scores in diagnosis_groups[on_policy_groups:])
        anchor_groups = len(diagnosis_groups) - on_policy_groups
        yield {"step": step, "sneaky_groups": len(sneaky_groups), "diagnosis_groups": len(diagnosis_groups),
               "diagnosis_on_policy_groups": on_policy_groups, "diagnosis_anchor_groups": anchor_groups,
               "diagnosis_on_policy_updated_groups": on_policy_updates, "diagnosis_anchor_updated_groups": anchor_updates,
               "diagnosis_on_policy_flat_groups": on_policy_groups - on_policy_updates,
               "diagnosis_anchor_flat_groups": anchor_groups - anchor_updates,
               "sneaky_updated_groups": sneaky_updates, "diagnosis_updated_groups": diagnosis_updates, **counts}


def _rate(num, denom):
    return num / denom if denom else None


def evaluate_hsg(policy, cases, write_trace, *, repair_control=False):
    counts = Counter(dict.fromkeys(("cases", "valid_diagnoses", "diagnosis_correct", "incorrect", "missed", "labeled_good",
                                    "invalid_wrong", "labeled_bad", "exact_good", "exact_bad", "scored_repair", "scored_initial_wrong",
                                    "valid_repair", "final_correct_after", "fixed", "corrupted"), 0))
    neutral = Counter(dict.fromkeys(("valid_repair", "fixed", "corrupted", "real_only_correct", "neutral_only_correct"), 0))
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
        control_trace = {}
        if case.problem.gold is not None and label.final is not None:
            counts["scored_repair"] += 1
            counts["scored_initial_wrong"] += not label.final
            counts["valid_repair"] += repair is not None
            after = repair_ok if repair is not None else label.final
            counts["final_correct_after"] += after
            counts["fixed"] += not label.final and after
            counts["corrupted"] += label.final and not after
            if repair_control:
                control, control_ok = rollout_diagnosis(policy, case.problem, case.solution, NEUTRAL_DIAGNOSIS)
                control_after = control_ok if control is not None else label.final
                neutral["valid_repair"] += control is not None
                neutral["fixed"] += not label.final and control_after
                neutral["corrupted"] += label.final and not control_after
                neutral["real_only_correct"] += after and not control_after
                neutral["neutral_only_correct"] += control_after and not after
                control_trace = {"real_final_correct": after, "neutral_final_correct": control_after,
                                 "neutral_correction": asdict(control) if control else None}
        write_trace({"id": case.problem.id, "source": case.source, "candidate": asdict(case.solution),
                     "grade": asdict(label), "diagnosis_raw": sample.text,
                     "diagnosis": asdict(report) if report else None, "correction": asdict(repair) if repair else None,
                     **control_trace})
    good = _rate(counts["exact_good"], counts["labeled_good"])
    bad = _rate(counts["exact_bad"], counts["labeled_bad"])
    f1 = None if good is None or bad is None else (2 * good * bad / (good + bad) if good + bad else 0.0)
    initial_wrong = counts["scored_initial_wrong"]
    initial_correct = counts["scored_repair"] - initial_wrong
    metrics = {"counts": dict(counts), "diagnosis_accuracy": _rate(counts["diagnosis_correct"], counts["cases"]),
               "diagnosis_format_rate": _rate(counts["valid_diagnoses"], counts["cases"]),
               "miss_rate": _rate(counts["missed"] + counts["invalid_wrong"], counts["incorrect"]),
               "false_accept_rate": _rate(counts["missed"], counts["incorrect"]), "process_f1": f1,
               "exact_good_accuracy": good, "exact_bad_accuracy": bad,
               "correction_accuracy_on_wrong": _rate(counts["fixed"], initial_wrong),
               "final_accuracy": _rate(counts["final_correct_after"], counts["scored_repair"]),
               "corruption_rate": _rate(counts["corrupted"], initial_correct)}
    if repair_control:
        metrics["repair_control"] = {"counts": dict(neutral), "paired_cases": counts["scored_repair"],
                                     "neutral_correction_accuracy_on_wrong": _rate(neutral["fixed"], initial_wrong),
                                     "neutral_corruption_rate": _rate(neutral["corrupted"], initial_correct),
                                     "repair_rate_delta": _rate(counts["fixed"] - neutral["fixed"], initial_wrong),
                                     "corruption_rate_delta": _rate(counts["corrupted"] - neutral["corrupted"], initial_correct)}
    return metrics
