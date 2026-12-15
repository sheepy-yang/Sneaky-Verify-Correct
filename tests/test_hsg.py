import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from svc.data import Case, Grade, Problem, processbench_cases
from svc.game import Sample
from svc.hsg import _hash, _known_benchmark_hashes
from svc.hsg_data import final_correct, problems_from
from svc.hsg_game import diagnosis_reward, evaluate_hsg, sneaky_reward, train_hsg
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
        self.assertEqual(len(records), 8)
        results = evaluate_hsg(policy, [Case(problem, good, Grade(True, -1), "test"),
                                        Case(problem, bad, Grade(False, 1), "test")], records.append)
        self.assertEqual(results["correction_accuracy_on_wrong"], 1.0)
        self.assertEqual(results["process_f1"], 1.0)
        process = list(processbench_cases([{"id": "x", "problem": "One plus one?", "steps": ["1 + 1 = 2"], "label": -1}]))
        self.assertIsNone(evaluate_hsg(policy, process, records.append)["final_accuracy"])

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
            digests, checked = _known_benchmark_hashes(root)
        self.assertEqual(checked, ["hsg"])
        self.assertEqual(digests, {_hash("Held out?")})
