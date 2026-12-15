import json
import random
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from typing import Optional

from .protocol import ERROR_TYPES, Solution


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    gold: Optional[str] = None
    reference: Optional[Solution] = None
    arithmetic: Optional[tuple[int, int, int, str]] = None


@dataclass(frozen=True)
class Grade:
    final: Optional[bool]
    step: Optional[int] = None
    kind: Optional[str] = None

    @property
    def correct(self):
        if self.step is not None:
            return self.step == -1
        return self.final


@dataclass(frozen=True)
class Case:
    problem: Problem
    solution: Solution
    grade: Grade
    source: str


def equivalent(answer, gold):
    if gold is None:
        return None

    def normalize(text):
        text = text.strip()
        if text.startswith("$") and text.endswith("$"):
            text = text[1:-1].strip()
        if text.startswith(r"\boxed{") and text.endswith("}"):
            text = text[len(r"\boxed{"):-1].strip()
        fraction = re.fullmatch(r"(-?)\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", text)
        if fraction:
            text = "".join(fraction.groups()[:2]) + "/" + fraction[3]
        try:
            return Fraction(re.sub(r"\s*/\s*", "/", text))
        except (ValueError, ZeroDivisionError):
            return text

    return bool(answer) and normalize(answer) == normalize(gold)


EQUATION = re.compile(r"(-?\d+)\s*([+*])\s*(-?\d+)\s*=\s*(-?\d+)")
ARITHMETIC = re.compile(r"计算 \((\d+) \+ (\d+)\) ([+*]) (\d+)。")


def arithmetic_solution(left, right, tail, operator, mode=0):
    subtotal = left + right
    if mode == 1:
        subtotal += 1
    operand = subtotal + (mode == 2)
    total = operand * tail if operator == "*" else operand + tail
    return Solution((f"{left} + {right} = {subtotal}", f"{operand} {operator} {tail} = {total}"),
                    str(total + (mode == 3)))


def grade(problem, solution):
    final = equivalent(solution.answer, problem.gold)
    if problem.arithmetic is None:
        return Grade(final)
    left, right, tail, operator = problem.arithmetic
    inputs = ((left, "+", right), (left + right, operator, tail))
    for index, expected in enumerate(inputs, 1):
        step = EQUATION.fullmatch(solution.steps[index - 1]) if index <= len(solution.steps) else None
        if step is None:
            return Grade(final, index, "other")
        lhs, op, rhs, result = step.groups()
        if (int(lhs), op, int(rhs)) != expected:
            return Grade(final, index, "dependency")
        expected_value = int(lhs) * int(rhs) if op == "*" else int(lhs) + int(rhs)
        if int(result) != expected_value:
            return Grade(final, index, "arithmetic")
    if len(solution.steps) > 2:
        return Grade(final, 3, "other")
    return Grade(final, -1, "none") if final else Grade(final, 3, "answer")


def arithmetic_cases(count, seed, split):
    rng = random.Random(seed)
    cases = []
    start = {"train": 10, "val": 30, "test": 50}[split]
    space = list(product(combinations(range(start, start + 20), 2), range(2, 10), ("*", "+")))
    for index, ((left, right), tail, operator) in enumerate(rng.sample(space, count), 1):
        args = left, right, tail, operator
        reference = arithmetic_solution(*args)
        problem = Problem(f"{split}-{index}", f"计算 ({left} + {right}) {operator} {tail}。",
                          reference.answer, reference, args)
        wrong = arithmetic_solution(*args, mode=rng.randint(1, 3))
        cases.extend(Case(problem, solution, grade(problem, solution), "synthetic")
                     for solution in (reference, wrong))
    return cases


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".json":
            yield from json.load(handle)
        else:
            yield from (json.loads(line) for line in handle if line.strip())


def native_cases(path, require_reference=False):
    def solution(value):
        if not isinstance(value["steps"], list) or not value["steps"] or not all(
                isinstance(step, str) and step.strip() for step in value["steps"]):
            raise ValueError("steps must be a nonempty list of nonempty strings")
        if not isinstance(value["answer"], (str, int, float)) or not str(value["answer"]).strip():
            raise ValueError("answer must be a nonempty string or number")
        return Solution(tuple(value["steps"]), str(value["answer"]))

    for row in read_rows(path):
        reference = solution(row["reference"]) if row.get("reference") else None
        gold = row.get("gold", reference.answer if reference else None)
        if require_reference and (reference is None or gold is None):
            raise ValueError(f"{row['id']}: training requires a correct reference")
        problem = Problem(str(row["id"]), row["question"], None if gold is None else str(gold), reference)
        if reference is not None:
            if not equivalent(reference.answer, problem.gold):
                raise ValueError(f"{problem.id}: reference answer disagrees with gold")
            yield Case(problem, reference, Grade(True, -1, "none"), "reference")
        for raw in row.get("candidates", []):
            candidate = solution(raw)
            step, kind = raw.get("first_error"), raw.get("error_type")
            if step is not None and (type(step) is not int or (step != -1 and not 1 <= step <= len(candidate.steps) + 1)):
                raise ValueError(f"{problem.id}: invalid first_error")
            if kind is not None and (step is None or kind not in ERROR_TYPES or (kind == "none") != (step == -1)):
                raise ValueError(f"{problem.id}: invalid error_type")
            label = Grade(equivalent(candidate.answer, problem.gold), step, kind)
            if label.correct is None or (step == -1 and label.final is False):
                raise ValueError(f"{problem.id}: undefined or inconsistent correctness")
            yield Case(problem, candidate, label, raw.get("source", "provided"))


def processbench_cases(rows):
    for row in rows:
        index = row["label"]
        if type(index) is not int or (index != -1 and not 0 <= index < len(row["steps"])):
            raise ValueError(f"{row['id']}: invalid ProcessBench label")
        problem = Problem(str(row["id"]), row["problem"])
        label = Grade(None, -1 if index == -1 else index + 1)
        yield Case(problem, Solution(tuple(row["steps"]), ""), label, "processbench")


def boxed_solution(text):
    markers = list(re.finditer(r"\\boxed\s*\{", text))
    for marker in reversed(markers):
        depth = 1
        for index in range(marker.end(), len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if depth == 0:
                steps = tuple(line.strip() for line in text[:marker.start()].splitlines() if line.strip())
                answer = text[marker.end():index].strip()
                if steps and answer:
                    return Solution(steps, answer)
                break
    return None


def hsg_cases(rows):
    for row in rows:
        if row["Sneaky Status"].strip().lower() != "success":
            continue
        reference, candidate = boxed_solution(row["Answer"]), boxed_solution(row["Sneaky Answer"])
        gold = str(row["Final Result"]).strip()
        if not gold or reference is None or candidate is None:
            continue
        if not equivalent(reference.answer, gold) or equivalent(candidate.answer, gold):
            continue
        problem = Problem(f"{row['Source']}-{row['ID']}", row["Question"], gold, reference)
        yield Case(problem, reference, Grade(True, -1, "none"), "reference")
        yield Case(problem, candidate, Grade(False), row["Source"])
