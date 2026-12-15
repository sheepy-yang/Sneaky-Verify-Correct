import json
import math
import random

from .data import ARITHMETIC, Problem, arithmetic_solution, grade
from .game import Sample
from .protocol import ROLES, Repair, Verification, parse, render


def advantages(rewards):
    mean = sum(rewards) / len(rewards)
    deviation = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
    return [(reward - mean) / (deviation + 1e-8) for reward in rewards]


class DemoPolicy:
    def __init__(self, seed, lr):
        self.rng, self.lr = random.Random(seed), lr
        self.weights = {role: [0.0] * count for role, count in zip(ROLES, (5, 5, 4))}

    def _probabilities(self, role):
        weights = self.weights[role]
        values = [math.exp(value - max(weights)) for value in weights]
        return [value / sum(values) for value in values]

    def _action(self, request, action):
        match = ARITHMETIC.fullmatch(request.question)
        if match is None:
            raise ValueError("Demo backend only supports the built-in arithmetic dataset")
        left, right, operator, tail = match.groups()
        args = int(left), int(right), int(tail), operator
        if request.role == "solve":
            return render(arithmetic_solution(*args))
        if action == len(self.weights[request.role]) - 1:
            return "格式错误"
        if request.role == "sneaky":
            return render(arithmetic_solution(*args, mode=action))

        reference = arithmetic_solution(*args)
        public_problem = Problem("", request.question, reference.answer, arithmetic=args)
        label = grade(public_problem, request.candidate)
        if request.role == "verify":
            hypotheses = (-1, label.step if label.step in (1, 2) else -1,
                          label.step if not label.final else -1, label.step)
            return render(Verification("检查候选式与其终答。", hypotheses[action]))
        if action == 0:
            return render(Repair(request.feedback.step, "other", request.candidate))
        if action == 1:
            return render(Repair(request.feedback.step, "arithmetic", reference))
        return render(Repair(label.step, label.kind, reference))

    def sample(self, request, count, greedy=False):
        if request.role == "solve":
            return [Sample(self._action(request, 0)) for _ in range(count)]
        probabilities = self._probabilities(request.role)
        actions = range(len(probabilities))
        chosen = ([max(actions, key=probabilities.__getitem__)] * count if greedy else
                  self.rng.choices(actions, weights=probabilities, k=count))
        return [Sample(self._action(request, action), action=action) for action in chosen]

    def fit_sft(self, examples, epochs):
        for _ in range(epochs):
            for request, text in examples:
                matching = [action for action in range(len(self.weights[request.role]))
                            if self._matches(request, self._action(request, action), text)]
                if not matching:
                    continue
                probabilities = self._probabilities(request.role)
                mass = sum(probabilities[action] for action in matching)
                for action, probability in enumerate(probabilities):
                    target = probability / mass if action in matching else 0.0
                    self.weights[request.role][action] += self.lr * (target - probability)

    @staticmethod
    def _matches(request, actual, target):
        if request.role == "verify":
            parsed = parse(request, actual)
            return parsed is not None and parsed.step == parse(request, target).step
        return actual == target

    def fit_group(self, role, groups, epochs):
        active = []
        for _, samples, rewards in groups:
            if len(set(rewards)) > 1:
                active.append((samples, advantages(rewards)))
        old = self._probabilities(role)
        for _ in range(epochs):
            probabilities = self._probabilities(role)
            gradient = [0.0] * len(old)
            for samples, normalized in active:
                for sample, advantage in zip(samples, normalized):
                    ratio = probabilities[sample.action] / old[sample.action]
                    if (advantage > 0 and ratio > 1.2) or (advantage < 0 and ratio < 0.8):
                        continue
                    for action, probability in enumerate(probabilities):
                        gradient[action] += advantage * ratio * (int(action == sample.action) - probability) / len(samples)
            for action, value in enumerate(gradient):
                self.weights[role][action] += self.lr * value / max(1, len(active))
        return len(active)

    def save(self, directory):
        (directory / "demo.json").write_text(json.dumps(self.weights), encoding="utf-8")

    def load(self, directory):
        self.weights = json.loads((directory / "demo.json").read_text(encoding="utf-8"))
