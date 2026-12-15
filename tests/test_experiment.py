import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from svc.__main__ import _guard_split, _hashes
from svc.data import Grade, arithmetic_cases, arithmetic_solution, equivalent, grade, hsg_cases, native_cases, processbench_cases
from svc.demo import DemoPolicy
from svc.evaluate import evaluate, evaluate_generation, evaluate_hiding
from svc.game import Replay, Sample, request_for, reward_correct, reward_verify, sft_examples, train
from svc.protocol import ROLES, Repair, Request, Solution, Verification, messages, parse, render


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.cases = arithmetic_cases(12, 42, "train")
        self.good, self.bad = self.cases[:2]

    def test_format_and_reference_isolation(self):
        secret = Solution(("PRIVATE_REFERENCE",), "PRIVATE_FINAL")
        candidate = Solution(("public step",), "visible answer")
        verify = Request("verify", "question", candidate=candidate)
        correct = Request("correct", "question", candidate=candidate, feedback=Verification("uncertain", 1))
        with self.assertRaises(ValueError):
            Request("verify", "question", candidate=candidate, reference=secret)
        sneaky = Request("sneaky", "question", reference=secret)
        self.assertIn("PRIVATE_REFERENCE", str(messages(sneaky)))
        for request in (verify, correct):
            self.assertIn("public step", str(messages(request)))
            self.assertNotIn("PRIVATE", str(messages(request)))
        self.assertIsNone(parse(verify, render(Verification("reason", 1)).replace("<错误>", "<正确>")))
        self.assertIsNone(parse(verify, render(Verification("reason", 3))))
        self.assertIsNone(parse(correct, render(Repair(1, "none", candidate))))
        self.assertEqual(parse(correct, render(Repair(-1, "none", candidate))).solution, candidate)

    def test_independent_grade_and_reward_edges(self):
        problem = self.good.problem
        for first, kind in enumerate(("arithmetic", "dependency", "answer"), 1):
            wrong = arithmetic_solution(*problem.arithmetic, mode=first)
            self.assertEqual(grade(problem, wrong), Grade(False, first, kind))
        wrong_process = Solution(("2 + 2 = 4", *self.good.solution.steps[1:]), problem.gold)
        self.assertTrue(grade(problem, wrong_process).final)
        self.assertFalse(grade(problem, wrong_process).correct)
        self.assertTrue(equivalent(r"$\boxed{\frac{1}{4}}$", "0.25"))
        self.assertIsNone(equivalent("1", None))
        result = Repair(self.bad.grade.step, self.bad.grade.kind, self.good.solution)
        self.assertEqual(reward_correct(result, self.bad.grade, self.good.grade), 1)
        self.assertEqual(reward_correct(result, self.good.grade, self.bad.grade), -1)
        self.assertEqual(reward_correct(Repair(-1, "none", self.good.solution), self.bad.grade, self.good.grade), 0)
        self.assertEqual(reward_verify(None, self.bad.grade), -1)

    def test_processbench_uses_earliest_index_not_final(self):
        class AlwaysFirst:
            def sample(self, request, count, greedy=False):
                if request.role != "verify":
                    raise AssertionError("ProcessBench must be verify-only without a repair oracle")
                step = 1 if request.question == "incorrect" else -1
                return [Sample(render(Verification("checked", step)))]

        rows = [{"id": "wrong", "problem": "incorrect", "steps": ["false step"], "label": 0,
                 "final_answer_correct": True},
                {"id": "good", "problem": "correct", "steps": ["correct step"], "label": -1}]
        result = evaluate(AlwaysFirst(), processbench_cases(rows))
        self.assertEqual(result["process_f1"], 1.0)
        self.assertEqual(result["verify_accuracy"], 1.0)
        self.assertIsNone(result["repaired_final_accuracy"])

    def test_pipeline_counts_misses_and_bad_repairs(self):
        bad, good = self.bad, self.good

        class MisledPolicy:
            def sample(self, request, count, greedy=False):
                if request.role == "verify":
                    return [Sample(render(Verification("checked", 1 if request.candidate == good.solution else -1)))]
                if request.role == "solve":
                    return [Sample("malformed generation")]
                return [Sample(render(Repair(1, "arithmetic", bad.solution)))]

        predictions = io.StringIO()
        summary = evaluate(MisledPolicy(), (good, bad), predictions)
        self.assertEqual(summary["verification_miss_rate"], 1.0)
        self.assertEqual(summary["residual_error_rate"], 1.0)
        self.assertEqual(summary["corruption_rate"], 1.0)
        self.assertEqual(summary["pipeline_accuracy"], 0.0)
        self.assertEqual(len(predictions.getvalue().splitlines()), 2)
        self.assertEqual(evaluate_generation(MisledPolicy(), (good, bad))["end_to_end_final_accuracy"], 0.0)

    def test_replay_balances_and_preserves_seed_labels(self):
        replay = Replay(1)
        replay.add(self.bad)
        replay.add(self.good)
        self.assertEqual(list(replay.cases), [self.good])
        selected = replay.balanced(self.cases, random.Random(1), 4)
        self.assertEqual(sum(case.grade.correct for case in selected), 4)
        self.assertEqual(len(selected), 8)

    def test_training_alternation_and_checkpoint(self):
        class TrackingDemo(DemoPolicy):
            def fit_group(self, role, groups, epochs):
                previous = {name: values[:] for name, values in self.weights.items()}
                updated = super().fit_group(role, groups, epochs)
                for other in ROLES:
                    if other != role:
                        assert previous[other] == self.weights[other]
                return updated

        policy = TrackingDemo(42, 0.3)
        examples = list(sft_examples(self.cases))
        random.Random(42).shuffle(examples)
        policy.fit_sft(examples, 1)
        trajectory, preferences = io.StringIO(), io.StringIO()
        rounds = list(train(policy, self.cases, cycles=2, per_round=6, group_size=6, capacity=64,
                            seed=42, update_epochs=2, trajectory=trajectory, preferences=preferences))
        self.assertEqual(tuple(record["role"] for record in rounds), ROLES * 2)
        self.assertTrue(all(any(row["updated_groups"] for row in rounds if row["role"] == role) for role in ROLES))
        self.assertTrue(all(row["feedback"]["step"] != -1 for row in map(json.loads, trajectory.getvalue().splitlines())
                            if row["role"] == "correct"))
        self.assertTrue(preferences.getvalue())
        with tempfile.TemporaryDirectory() as root:
            policy.save(Path(root))
            loaded = DemoPolicy(42, 0.3)
            loaded.load(Path(root))
        held_out = arithmetic_cases(4, 42, "test")
        _guard_split(held_out, {"train_questions_sha256": _hashes(self.cases)})
        with self.assertRaises(ValueError):
            _guard_split(self.cases, {"train_questions_sha256": _hashes(self.cases)})
        self.assertEqual(evaluate(policy, held_out), evaluate(loaded, held_out))
        self.assertEqual(evaluate_hiding(policy, loaded, held_out, 2)["attempt_counts"]["attempts"], 8)

    def test_native_process_labels_and_answer_only_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.jsonl"
            row = {"id": "a", "question": "What is 1 + 1?", "reference": {"steps": ["1 + 1 = 2"], "answer": 2},
                   "candidates": [{"steps": ["false step"], "answer": 2, "first_error": 1},
                                  {"steps": ["unknown process"], "answer": 3}]}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            reference, mislabeled_process, answer_only = native_cases(path, require_reference=True)
        self.assertEqual(reference.grade, Grade(True, -1, "none"))
        self.assertEqual(mislabeled_process.grade, Grade(True, 1))
        self.assertEqual(answer_only.grade, Grade(False))
        self.assertEqual(request_for("verify", reference.problem, reference).reference, None)

    def test_published_hsg_rows_do_not_pass_diagnosis_to_verify(self):
        row = {"Source": "GSM8K", "ID": 0, "Question": "Half of 1?", "Final Result": "0.5",
               "Answer": r"Compute 1/2. \boxed {\frac{1}{2}}", "Sneaky Answer": r"Compute 1/3. \boxed{\frac{1}{3}}",
               "Sneaky Status": "success", "Diagnosis": "PRIVATE_DIAGNOSIS"}
        good, bad = hsg_cases([row])
        self.assertTrue(good.grade.correct)
        self.assertFalse(bad.grade.correct)
        self.assertEqual(bad.solution.answer, r"\frac{1}{3}")
        self.assertNotIn("PRIVATE_DIAGNOSIS", str(messages(request_for("verify", bad.problem, bad))))
        self.assertFalse(list(hsg_cases([dict(row, **{"Sneaky Status": "failure"})])))


if __name__ == "__main__":
    unittest.main()
