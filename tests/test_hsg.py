import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from svc.data import Case, Grade, Problem, processbench_cases
from svc.game import Sample
from svc.hsg import _benchmark_inventory, _hash, main
from svc.hsg_data import benchmark_questions, diagnosis_anchor_pairs, final_correct, problems_from
from svc.hsg_game import NEUTRAL_DIAGNOSIS, diagnosis_reward, evaluate_hsg, sneaky_reward, split_sneaky_reward, train_hsg
from svc.hsg_protocol import Diagnosis, HSGRequest, hsg_messages, parse_hsg
from svc.protocol import Solution


class HSGTest(unittest.TestCase):
    def test_no_references_or_labels_in_role_prompts(self):
        problem = Problem("id", "PUBLIC_QUESTION", "PRIVATE_GOLD", Solution(("PRIVATE_REFERENCE",), "PRIVATE_GOLD"))
        candidate = Solution(("visible step",), "visible answer")
        report = Diagnosis(1, "logic", "invalid premise", "check sign")
        prompts = [hsg_messages(HSGRequest("sneaky", problem.question)),
                   hsg_messages(HSGRequest("diagnosis", problem.question, candidate)),
                   hsg_messages(HSGRequest("correction", candidate=candidate, diagnosis=report))]
        self.assertEqual([set(json.loads(prompt[1]["content"])) for prompt in prompts],
                         [{"question"}, {"question", "candidate"}, {"candidate", "diagnosis"}])
        self.assertTrue(all("PRIVATE" not in str(prompt) for prompt in prompts))
        self.assertNotIn("PUBLIC_QUESTION", str(prompts[2]))
        with self.assertRaises(ValueError):
            HSGRequest("correction", problem.question, candidate, report)

    def test_diagnosis_parser_and_hierarchical_rewards(self):
        candidate = Solution(("1 + 1 = 3",), "3")
        request = HSGRequest("diagnosis", "What is 1 + 1?", candidate)
        report = Diagnosis(1, "arithmetic", "sum is wrong", "add again")
        good = Sample(json.dumps(asdict(report)), (1,) * 60)
        self.assertEqual(parse_hsg(request, good.text), report)
        self.assertIsNone(parse_hsg(request, good.text.replace('"first_error": 1', '"first_error": true')))
        self.assertIsNone(parse_hsg(request, good.text.replace('"first_error": 1', '"first_error": 3')))
        success = diagnosis_reward(good, report, False, True)
        self.assertGreater(success, diagnosis_reward(good, report, False, False))
        self.assertGreater(sneaky_reward(good, candidate, False, 0.1, False),
                           sneaky_reward(good, candidate, False, success, True))
        self.assertLess(sneaky_reward(good, None, False, 0.0, False), 0.05)

    def test_localization_bonus_requires_an_exact_verified_step(self):
        sample = Sample("diagnosis", (1,) * 60)
        exact = Diagnosis(2, "arithmetic", "wrong sum", "add correctly")
        other = Diagnosis(1, "arithmetic", "wrong sum", "add correctly")
        unknown = Diagnosis(0, "arithmetic", "wrong sum", "add correctly")
        baseline = diagnosis_reward(sample, exact, False, False)
        self.assertEqual(diagnosis_reward(sample, other, False, False), baseline)
        self.assertEqual(diagnosis_reward(sample, exact, False, False, first_error=2), baseline + 0.5)
        self.assertEqual(diagnosis_reward(sample, other, False, False, first_error=2), baseline)
        self.assertEqual(diagnosis_reward(sample, unknown, False, False, first_error=2), baseline)
        self.assertEqual(diagnosis_reward(sample, unknown, False, False, first_error=0), baseline)
        self.assertEqual(diagnosis_reward(sample, None, False, False, first_error=2),
                         diagnosis_reward(sample, None, False, False))

    def test_split_reward_excludes_opponent_format_failures(self):
        candidate = Solution(("1 + 1 = 3",), "3")
        sample = Sample("candidate", (1,) * 60)

        def score(diagnosis, correction):
            return split_sneaky_reward(sample, candidate, False, diagnosis, correction)

        baseline = score("matched", "correct")
        self.assertEqual(score("invalid", "not_run"), baseline)
        self.assertEqual(score("matched", "invalid"), baseline)
        self.assertGreater(score("false_accept", "correct"), baseline)
        self.assertGreater(score("matched", "wrong"), baseline)
        self.assertEqual(score("false_accept", "invalid"), score("false_accept", "correct"))
        self.assertGreater(score("false_accept", "wrong"), score("false_accept", "correct"))
        self.assertLess(split_sneaky_reward(sample, candidate, True, "false_reject", "wrong"), baseline)

    def test_alternating_training_and_metrics(self):
        good = Solution(("1 + 1 = 2",), "2")
        bad = Solution(("1 + 1 = 3",), "3")
        hit = Diagnosis(1, "arithmetic", "wrong sum", "add correctly")
        miss = Diagnosis(-1, "none", "looks right", "keep")

        class MockPolicy:
            def __init__(self):
                self.updates = []

            def sample(self, request, count, greedy=False):
                if request.role == "sneaky":
                    values = (bad, good)
                elif request.role == "diagnosis":
                    values = (hit if greedy and request.candidate == bad else miss, hit)
                else:
                    assert greedy and request.question is None
                    values = (good if request.diagnosis == hit else request.candidate,)
                return [Sample(json.dumps(asdict(value))) for value in values[:count]]

            def fit_group(self, role, groups, epochs, kl_beta):
                self.updates.append((role, kl_beta))
                return sum(len(set(rewards)) > 1 for _, _, rewards in groups)

        problem = Problem("p", "One plus one?", "2")
        policy, records = MockPolicy(), []
        stats = list(train_hsg(policy, [problem], 2, 1, 2, 1, 42, records.append))
        self.assertEqual(policy.updates, [("sneaky", 0.01), ("diagnosis", 0.04)] * 2)
        self.assertTrue(all(row["sneaky_updated_groups"] == row["diagnosis_updated_groups"] == 1 for row in stats))
        self.assertTrue(all(row["diagnosis_on_policy_updated_groups"] == 1 for row in stats))
        self.assertEqual(len(records), 8)
        results = evaluate_hsg(policy, [Case(problem, good, Grade(True, -1), "test"),
                                        Case(problem, bad, Grade(False, 1), "test")], records.append)
        self.assertEqual(results["correction_accuracy_on_wrong"], 1.0)
        self.assertEqual(results["process_f1"], 1.0)
        process = list(processbench_cases([{"id": "x", "problem": "One plus one?", "steps": ["1 + 1 = 2"], "label": -1}]))
        self.assertIsNone(evaluate_hsg(policy, process, records.append)["final_accuracy"])

    def test_anchors_train_in_order_even_without_valid_sneaky_candidates(self):
        correct, wrong = next(diagnosis_anchor_pairs(42))
        self.assertIs(correct.problem, wrong.problem)
        self.assertEqual(correct.grade.step, -1)
        self.assertTrue(correct.grade.final)
        self.assertIn(wrong.grade.step, (1, 2, 3))
        self.assertFalse(wrong.grade.final)
        records, calls = [], []

        class MockPolicy:
            def sample(self, request, count, greedy=False):
                if request.role != "diagnosis":
                    return [Sample("invalid JSON")] * count
                calls.append(request.role)
                report = Diagnosis(wrong.grade.step, "arithmetic", "why", "fix")
                undecided = Diagnosis(0, "arithmetic", "why", "fix")
                return [Sample(json.dumps(asdict(value)), (1,) * 60) for value in (report, undecided)]

            def fit_group(self, role, groups, epochs, kl_beta):
                calls.append(f"fit_{role}")
                return sum(len(set(rewards)) > 1 for _, _, rewards in groups)

        problem = Problem("p", "One plus one?", "2")
        stats = list(train_hsg(MockPolicy(), [problem], 2, 1, 2, 1, 42, records.append,
                               anchor_pairs=[(correct, wrong)], reward_localization=True, reward_split_format=True))
        self.assertEqual(calls, ["fit_sneaky", "diagnosis", "fit_diagnosis"] * 2)
        self.assertEqual([row["diagnosis_on_policy_groups"] for row in stats], [0, 0])
        self.assertEqual([row["diagnosis_anchor_groups"] for row in stats], [1, 1])
        self.assertEqual([row["diagnosis_updated_groups"] for row in stats], [0, 1])
        self.assertEqual([row["diagnosis_anchor_updated_groups"] for row in stats], [0, 1])
        self.assertEqual([row["diagnosis_anchor_flat_groups"] for row in stats], [1, 0])
        self.assertEqual(stats[1]["anchor_error_rollouts"], 2)
        self.assertEqual(stats[1]["anchor_first_error_hits"], 1)
        diagnosis_rows = [row for row in records if row["role"] == "diagnosis"]
        self.assertEqual([row["labeled_first_error"] for row in diagnosis_rows], [-1, -1, wrong.grade.step, wrong.grade.step])
        self.assertTrue(all(row["correction_status"] == "invalid" for row in diagnosis_rows))

    def test_paired_neutral_correction_uses_no_label_and_same_fallback(self):
        good = Solution(("1 + 1 = 2",), "2")
        bad = Solution(("1 + 1 = 3",), "3")
        problem = Problem("p", "One plus one?", "2")
        cases = [Case(problem, good, Grade(True, -1), "test"), Case(problem, bad, Grade(False, 1), "test")]
        report = Diagnosis(1, "arithmetic", "wrong sum", "add correctly")
        requests, records = [], []

        class MockPolicy:
            def sample(self, request, count, greedy=False):
                if request.role == "diagnosis":
                    return [Sample(json.dumps(asdict(report)))]
                requests.append(request)
                if request.diagnosis == NEUTRAL_DIAGNOSIS:
                    return [Sample("invalid JSON")]
                output = bad if request.candidate == good else good
                return [Sample(json.dumps(asdict(output)))]

        metrics = evaluate_hsg(MockPolicy(), cases, records.append, repair_control=True)
        control = metrics["repair_control"]
        self.assertEqual(control["paired_cases"], 2)
        self.assertEqual(control["repair_rate_delta"], 1.0)
        self.assertEqual(control["corruption_rate_delta"], 1.0)
        self.assertEqual(control["counts"]["real_only_correct"], 1)
        self.assertEqual(control["counts"]["neutral_only_correct"], 1)
        self.assertEqual([row["neutral_final_correct"] for row in records], [True, False])
        for real, neutral in zip(requests[::2], requests[1::2]):
            self.assertEqual(real.candidate, neutral.candidate)
            payload = json.loads(hsg_messages(neutral)[1]["content"])
            self.assertEqual(set(payload), {"candidate", "diagnosis"})
            self.assertIsNone(payload["diagnosis"]["first_error"])
        unscored = [Case(Problem("q", "No gold?"), good, Grade(None, -1), "test")]
        self.assertIsNone(evaluate_hsg(MockPolicy(), unscored, records.append, repair_control=True)["repair_control"]["repair_rate_delta"])
        self.assertEqual(len(requests), 4)

    def test_reward_cli_records_flags_and_excludes_benchmark_anchors(self):
        candidate, _ = next(diagnosis_anchor_pairs(42))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train.jsonl"
            train.write_text(json.dumps({"question": "Training question?", "gold": "2"}), encoding="utf-8")
            benchmarks = root / "benchmarks"
            hsg = benchmarks / "hsg/HSG_testDataset.json"
            hsg.parent.mkdir(parents=True)
            hsg.write_text(json.dumps([{"Question": candidate.problem.question}]), encoding="utf-8")
            out = root / "run"
            argv = ["svc.hsg", "train", "--train-data", f"native:{train}", "--benchmark-root", str(benchmarks),
                    "--allow-incomplete-benchmarks", "--steps", "2", "--out", str(out), "--diagnosis-anchors",
                    "--reward-localization", "--reward-split-format"]
            with patch("sys.argv", argv), patch("svc.hsg._policy"), \
                    patch("svc.hsg.train_hsg", return_value=[]) as trainer, redirect_stdout(StringIO()):
                main()
            settings = json.loads((out / "config.json").read_text(encoding="utf-8"))
        options = trainer.call_args.kwargs
        self.assertTrue(options["reward_localization"])
        self.assertTrue(options["reward_split_format"])
        self.assertEqual(settings["training"]["rewards"], {"localization": True, "split_format": True, "diagnosis_anchor_pairs": 511})
        self.assertEqual(len(settings["train_questions_sha256"]), 512)
        self.assertNotIn(_hash(candidate.problem.question), settings["train_questions_sha256"])

    def test_native_validation_excludes_questions_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train, validation, out = root / "train.jsonl", root / "dev.jsonl", root / "run"
            train.write_text('\n'.join(json.dumps({"id": key, "question": key, "gold": "2"})
                                       for key in ("training", "holdout")), encoding="utf-8")
            dev_row = {"id": "held", "question": "holdout", "gold": "2", "reference": {"steps": ["1+1=2"], "answer": "2"},
                       "candidates": [{"steps": ["1+1=3"], "answer": "3", "first_error": 1}]}
            validation.write_text(json.dumps(dev_row), encoding="utf-8")
            argv = ["svc.hsg", "train", "--train-data", f"native:{train}", "--benchmark-root", str(root / "benchmarks"),
                    "--allow-incomplete-benchmarks", "--steps", "1", "--out", str(out), "--validation-data", str(validation)]
            with patch("sys.argv", argv), patch("svc.hsg._policy"), \
                    patch("svc.hsg.train_hsg", return_value=[{"step": 1}]) as trainer, \
                    patch("svc.hsg.evaluate_hsg", side_effect=[{"process_f1": 0.25}, {"process_f1": 0.75}]) as evaluator, \
                    redirect_stdout(StringIO()):
                main()
            config = json.loads((out / "config.json").read_text())
            best = json.loads((out / "best.json").read_text())
        self.assertEqual([problem.question for problem in trainer.call_args.args[1]], ["training"])
        self.assertEqual(evaluator.call_args_list[0].args[1], evaluator.call_args_list[1].args[1])
        self.assertEqual(config["excluded_validation_questions"], 1)
        self.assertEqual(config["validation_questions_sha256"], [_hash("holdout")])
        self.assertEqual(best, {"checkpoint": "best-step-00001", "step": 1, "process_f1": 0.75})

    def test_gsm8k_loader_and_numerical_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.jsonl"
            path.write_text(json.dumps({"question": "What is one thousand?", "answer": "Multiply 100 by 10.\n#### 1,000"}),
                            encoding="utf-8")
            problem, = problems_from("gsm8k", path)
        self.assertEqual(problem.gold, "1000")
        self.assertIsNone(problem.reference)
        self.assertTrue(final_correct("1,000", problem))

    def test_training_guard_excludes_any_published_hsg_question(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "hsg/HSG_testDataset.json"
            path.parent.mkdir()
            path.write_text(json.dumps([{"Question": " Held out? "}]), encoding="utf-8")
            checked, missing = _benchmark_inventory(root, allow_incomplete=True)
        self.assertEqual(checked, {"hsg": {_hash("Held out?")}})
        self.assertIn("processbench/math.json", missing)

    def test_training_requires_complete_benchmark_audit_before_loading_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "math/algebra.parquet"
            file.parent.mkdir()
            file.touch()
            argv = ["svc.hsg", "train", "--benchmark-root", str(root), "--out", str(root / "run")]
            error = StringIO()
            with patch("sys.argv", argv), patch("svc.hsg.find_spec", return_value=None), \
                    patch("svc.hsg._policy") as policy, redirect_stderr(error), self.assertRaises(SystemExit) as exit_error:
                main()
            self.assertEqual(exit_error.exception.code, 2)
            self.assertIn("math/algebra.parquet (requires pyarrow)", error.getvalue())
            self.assertIn("math/geometry.parquet", error.getvalue())
            policy.assert_not_called()

    def test_audit_hashes_question_without_gradable_answer(self):
        with patch("svc.hsg_data._parquet_rows", return_value=[("math", {"problem": "Held out?", "solution": "unboxed"})]):
            self.assertEqual(list(benchmark_questions("math", Path("dummy"))), ["Held out?"])
        with patch("svc.hsg_data._parquet_rows", return_value=[]), self.assertRaisesRegex(ValueError, "Empty benchmark file"):
            list(benchmark_questions("math", Path("dummy")))

    def test_audit_data_reports_unique_exclusions_without_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train.jsonl"
            train.write_text("\n".join(json.dumps({"question": question, "gold": "2"})
                                       for question in ("Held out?", "Training?")), encoding="utf-8")
            for relative, data in (("hsg/HSG_testDataset.json", [{"Question": " Held out? "}]),
                                   ("gsm8k/test.jsonl", {"question": "Heldout?"})):
                path = root / "benchmarks" / relative
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(data), encoding="utf-8")
            argv = ["svc.hsg", "audit-data", "--benchmark-root", str(root / "benchmarks"),
                    "--train-data", f"native:{train}", "--allow-incomplete-benchmarks"]
            output = StringIO()
            with patch("sys.argv", argv), patch("svc.hsg._policy") as policy, redirect_stdout(output):
                main()
            policy.assert_not_called()
        audit = json.loads(output.getvalue())
        self.assertFalse(audit["benchmark_audit_complete"])
        self.assertEqual(audit["overlap_by_benchmark"], {"hsg": 1, "gsm8k": 1})
        self.assertEqual(audit["excluded_benchmark_questions"], 1)
        self.assertEqual(audit["remaining_questions"], 1)
