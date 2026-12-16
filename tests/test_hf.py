import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch


def local_qwen(base):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(4)
    torch.set_num_threads(1)
    vocabulary = {token: index for index, token in enumerate(("[UNK]", "[EOS]", "[PAD]", "<", ">", "=", "1", "2", "3"))}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]",
                                  pad_token="[PAD]", chat_template="{{ messages[0].content }} {{ messages[1].content }}")
    fast.save_pretrained(base)
    config = Qwen3Config(vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         eos_token_id=1, pad_token_id=2, max_position_embeddings=512)
    Qwen3ForCausalLM(config).save_pretrained(base)


def snapshot(model):
    return {key: param.detach().clone() for key, param in model.named_parameters()}


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers", "peft")),
                     "optional HF dependencies are not installed")
class HFTest(unittest.TestCase):
    def test_hsg_cli_resume_matches_uninterrupted_training(self):
        import torch
        from safetensors.torch import load_file

        from svc.hf import HFPolicy
        from svc.hsg import main
        from svc.hsg_protocol import Diagnosis
        from svc.protocol import Solution

        sample_model = HFPolicy.sample
        good = Solution(("1 + 1 = 2",), "2")
        bad = Solution(("1 + 1 = 3",), "3")
        hit = Diagnosis(1, "arithmetic", "bad sum", "recompute")
        miss = Diagnosis(-1, "none", "no error", "keep")

        def sample(policy, request, count, greedy=False):
            generated = sample_model(policy, request, count, greedy)
            scripted = {"sneaky": (bad, good), "diagnosis": (hit, miss), "correction": (good,)}[request.role]
            return [replace(output, text=json.dumps(asdict(value))) for output, value in zip(generated, scripted)]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, data = root / "base", root / "train.jsonl"
            uninterrupted, resumed = root / "full", root / "resumed"
            local_qwen(base)
            data.write_text("\n".join(json.dumps({"id": index, "question": f"Compute one plus one ({index}).", "gold": "2"})
                                      for index in range(3)), encoding="utf-8")
            common = ["svc.hsg", "train", "--model", str(base), "--device", "cpu", "--local-files-only",
                      "--train-data", f"native:{data}", "--benchmark-root", str(root / "benchmarks"),
                      "--allow-incomplete-benchmarks", "--steps", "3",
                      "--save-every", "1", "--group-size", "2", "--max-new-tokens", "12", "--max-context", "512",
                      "--diagnosis-anchors", "--reward-localization", "--reward-split-format",
                      "--validation-pairs", "1", "--validate-every", "1"]
            with patch.object(HFPolicy, "sample", sample), redirect_stdout(StringIO()):
                with patch("sys.argv", common + ["--out", str(uninterrupted)]):
                    main()
                first_step = uninterrupted / "step-00001"
                with patch("sys.argv", common + ["--out", str(resumed), "--resume", str(first_step)]):
                    main()
            paths = [uninterrupted, resumed]
            full_steps, resumed_steps = [(path / "steps.jsonl").read_text().splitlines() for path in paths]
            self.assertEqual(full_steps[1:], resumed_steps)
            self.assertEqual([json.loads(row)["step"] for row in resumed_steps], [2, 3])
            full_rows, resumed_rows = [[json.loads(row) for row in (path / "rollouts.jsonl").read_text().splitlines()]
                                       for path in paths]
            self.assertEqual([row for row in full_rows if row["step"] > 1], resumed_rows)
            states = [torch.load(path / "training_state.pt", weights_only=True, map_location="cpu") for path in paths]
            self.assertTrue(states[1]["optimizers"]["hsg"]["state"])
            self.assertTrue(torch.equal(states[0]["cpu_rng"], states[1]["cpu_rng"]))
            weights = [load_file(path / "hsg" / "adapter_model.safetensors") for path in paths]
            self.assertEqual(set(weights[0]), set(weights[1]))
            self.assertTrue(all(torch.equal(value, weights[1][key]) for key, value in weights[0].items()))
            best = json.loads((resumed / "best.json").read_text())
            self.assertEqual(best["step"], 0)
            self.assertTrue((resumed / best["checkpoint"] / "config.json").is_file())

    def test_local_qwen_sft_grpo_and_checkpoint(self):
        import torch

        from svc.data import arithmetic_cases
        from svc.game import request_for
        from svc.hf import HFPolicy
        from svc.protocol import render

        with tempfile.TemporaryDirectory() as root:
            base, output = Path(root) / "base", Path(root) / "adapters"
            local_qwen(base)
            case = arithmetic_cases(1, 4, "train")[1]
            request = request_for("sneaky", case.problem)
            policy = HFPolicy(str(base), 4, 0.01, "cpu", 512, 64, local_only=True)

            before = snapshot(policy.model)
            policy.fit_sft([(request, render(case.solution))], 1)
            pretrained = snapshot(policy.model)
            changed = [key for key in before if not torch.equal(before[key], pretrained[key])]
            self.assertTrue(changed)
            self.assertTrue(all(".sneaky." in key for key in changed))
            samples = policy.sample(request, 4)
            self.assertTrue(all(sample.tokens for sample in samples))
            self.assertEqual(policy.fit_group("sneaky", [(request, samples, [1, 0, -1, 0])], 2), 1)
            trained = snapshot(policy.model)
            changed = [key for key in trained if not torch.equal(trained[key], pretrained[key])]
            self.assertTrue(changed)
            self.assertTrue(all(".sneaky." in key for key in changed))
            policy.save(output)
            reloaded = HFPolicy(str(base), 4, 0.01, "cpu", 512, 64, checkpoint=output, local_only=True)
            restored = snapshot(reloaded.model)
            self.assertEqual(set(trained), set(restored))
            self.assertTrue(all(torch.equal(trained[key], restored[key]) for key in trained))
            self.assertTrue(reloaded.sample(request_for("solve", case.problem), 1, greedy=True)[0].tokens)

    def test_hsg_shared_adapter_and_frozen_correction(self):
        import torch

        from svc.hf import HFPolicy
        from svc.hsg import ADAPTERS, ROLE_ADAPTERS
        from svc.hsg_protocol import Diagnosis, HSGRequest, hsg_messages
        from svc.protocol import Solution

        candidate = Solution(("1 + 1 = 3",), "3")
        question = "What is 1 + 1?"
        correction = HSGRequest("correction", candidate=candidate,
                                diagnosis=Diagnosis(1, "arithmetic", "bad sum", "recompute"))
        options = {"adapters": ADAPTERS, "role_adapters": ROLE_ADAPTERS, "prompt_builder": hsg_messages}
        with tempfile.TemporaryDirectory() as root:
            base, output = Path(root) / "base", Path(root) / "hsg"
            local_qwen(base)
            policy = HFPolicy(str(base), 8, 0.02, "cpu", 512, 16, local_only=True, **options)
            original_repair = policy.sample(correction, 1, greedy=True)
            for request, beta in ((HSGRequest("sneaky", question), 0.01),
                                  (HSGRequest("diagnosis", question, candidate), 0.04)):
                samples = policy.sample(request, 4)
                before = snapshot(policy.model)
                self.assertEqual(policy.fit_group(request.role, [(request, samples, [1, 0, -1, 0])], 2, kl_beta=beta), 1)
                after = snapshot(policy.model)
                changed = [key for key in before if not torch.equal(before[key], after[key])]
                self.assertTrue(changed)
                self.assertTrue(all(".hsg." in key for key in changed))
            self.assertEqual(set(policy.optimizers), {"hsg"})
            self.assertEqual(policy.sample(correction, 1, greedy=True), original_repair)
            with self.assertRaises(ValueError):
                policy.fit_group("correction", [], 1)
            policy.save(output)
            restored = HFPolicy(str(base), 8, 0.02, "cpu", 512, 16, checkpoint=output, local_only=True, **options)
            self.assertEqual(restored.sample(correction, 1, greedy=True), original_repair)
            self.assertTrue(all(torch.equal(tensor, snapshot(restored.model)[key]) for key, tensor in after.items()))
