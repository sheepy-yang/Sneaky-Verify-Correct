import json
import random
from collections import Counter, deque
from dataclasses import asdict, dataclass
from typing import Optional

from .data import Case, grade
from .protocol import ROLES, Repair, Request, Verification, messages, parse, render


@dataclass(frozen=True)
class Sample:
    text: str
    tokens: tuple[int, ...] = ()
    action: Optional[int] = None


def has_reward_signal(rewards):
    return len(set(rewards)) > 1


def request_for(role, problem, case=None, feedback=None, reference=None):
    return Request(role, problem.question, problem.arithmetic is not None,
                   candidate=case.solution if case else None, feedback=feedback,
                   reference=(reference or problem.reference) if role == "sneaky" else None)


def predict(policy, request, greedy=True):
    return parse(request, policy.sample(request, 1, greedy=greedy)[0].text)


def reward_verify(result, label):
    return -1 if result is None else int((result.step == -1) == label.correct)


def reward_correct(result, before, after):
    if result is None or (before.correct and not after.correct):
        return -1
    return int(bool(after.correct and after.final) and (before.step is None or before.step == result.step))


def untrusted_feedback():
    return Verification("候选解可能有误，请独立核查。", 1)


def sft_examples(cases):
    for case in cases:
        label, problem = case.grade, case.problem
        if label.correct:
            verification = Verification("候选解的步骤与终答一致。", -1)
        elif label.step is not None:
            verification = Verification(f"第 {label.step} 步无法由前面的条件推出。", label.step)
        else:
            verification = None
        if verification:
            yield request_for("verify", problem, case), render(verification)
        if not label.correct and label.final is False:
            yield request_for("sneaky", problem), render(case.solution)
        if label.step is not None and label.kind is not None:
            repaired = case.solution if label.correct else problem.reference
            if not label.correct or case.solution == problem.reference:
                yield (request_for("correct", problem, case, untrusted_feedback()),
                       render(Repair(label.step, label.kind, repaired)))


class Replay:
    def __init__(self, capacity):
        self.cases = deque(maxlen=capacity)
        self.keys = set()

    def add(self, case):
        key = (case.problem.id, case.solution)
        if key in self.keys:
            return
        if len(self.cases) == self.cases.maxlen:
            oldest = self.cases[0]
            self.keys.remove((oldest.problem.id, oldest.solution))
        self.keys.add(key)
        self.cases.append(case)

    def references(self):
        return {case.problem.id: case.solution for case in self.cases if case.grade.step == -1}

    def balanced(self, seeds, rng, count):
        pools = {True: {}, False: {}}
        unique = {(case.problem.id, case.solution): case for case in (*self.cases, *seeds)}
        for key, case in unique.items():
            pools[case.grade.correct][key] = case
        sampled = []
        size = min(count, *(len(pool) for pool in pools.values()))
        for pool in pools.values():
            buckets = {True: [], False: []}
            for case in pool.values():
                buckets[case.source in ("sneaky", "repair")].append(case)
            for bucket in buckets.values():
                rng.shuffle(bucket)
            for index in range(size):
                preferred = bool(index % 2)
                bucket = buckets[preferred] or buckets[not preferred]
                sampled.append(bucket.pop())
        rng.shuffle(sampled)
        return sampled


def _write(log, record):
    log.write(json.dumps(record, ensure_ascii=False) + "\n")


def train(policy, seeds, *, cycles, per_round, group_size, capacity, seed, update_epochs,
          trajectory, preferences, roles=ROLES):
    rng, replay = random.Random(seed), Replay(capacity)
    problems = list({case.problem.id: case.problem for case in seeds}.values())
    for cycle in range(1, cycles + 1):
        for role in ROLES:
            if role not in roles:
                continue
            ready = []
            if role == "sneaky":
                references = replay.references()
                for problem in rng.sample(problems, min(per_round, len(problems))):
                    ready.append((problem, None, request_for(role, problem, reference=references.get(problem.id))))
            else:
                for case in replay.balanced(seeds, rng, per_round):
                    feedback = None
                    if role == "correct":
                        feedback = predict(policy, request_for("verify", case.problem, case), greedy=False)
                        if feedback is None or feedback.step == -1:
                            continue
                    ready.append((case.problem, case, request_for(role, case.problem, case, feedback)))

            groups, new_cases, all_rewards = [], [], []
            for problem, case, request in ready:
                samples = policy.sample(request, group_size)
                scores = []
                for sample in samples:
                    result = parse(request, sample.text)
                    generated, opponent, label = None, None, case.grade if case else None
                    score = -1
                    if role == "sneaky" and result is not None:
                        label = grade(problem, result)
                        generated = Case(problem, result, label, "sneaky")
                        opponent = predict(policy, request_for("verify", problem, generated), greedy=False)
                        score = int(label.final is False and opponent is not None and opponent.step == -1)
                        if label.final is False:
                            new_cases.append(generated)
                    elif role == "verify":
                        score = reward_verify(result, label)
                    elif role == "correct" and result is not None:
                        after = label if result.solution == case.solution else grade(problem, result.solution)
                        generated = Case(problem, result.solution, after, "repair")
                        score = reward_correct(result, label, generated.grade)
                        if generated.solution != case.solution:
                            new_cases.append(generated)
                    scores.append(score)
                    _write(trajectory, {"cycle": cycle, "role": role, "id": problem.id, "reward": score,
                                        "output": sample.text, "parsed": asdict(result) if result else None,
                                        "input_case": asdict(case.solution) if case else None,
                                        "input_grade": asdict(case.grade) if case else None,
                                        "grade": asdict(generated.grade if generated else label) if label else None,
                                        "feedback": asdict(request.feedback) if request.feedback else None,
                                        "opponent": asdict(opponent) if opponent else None})
                groups.append((request, samples, scores))
                all_rewards.extend(scores)
                best = max(range(len(scores)), key=scores.__getitem__)
                worst = min(range(len(scores)), key=scores.__getitem__)
                if scores[best] > scores[worst]:
                    _write(preferences, {"cycle": cycle, "role": role, "id": problem.id, "prompt": messages(request),
                                         "chosen": samples[best].text, "rejected": samples[worst].text,
                                         "chosen_reward": scores[best], "rejected_reward": scores[worst]})
            updated = policy.fit_group(role, groups, update_epochs)
            for case in new_cases:
                replay.add(case)
            yield {"cycle": cycle, "role": role, "groups": len(groups), "updated_groups": updated,
                   "replay": len(replay.cases), "reward_counts": dict(Counter(all_rewards)),
                   "mean_reward": sum(all_rewards) / len(all_rewards) if all_rewards else None}
