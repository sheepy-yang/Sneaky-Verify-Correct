from contextlib import nullcontext
from copy import deepcopy
from inspect import signature

import torch
import torch.nn.functional as functional
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .demo import advantages
from .game import Sample, has_reward_signal
from .protocol import ROLES, messages


class HFPolicy:
    def __init__(self, model_id, seed, lr, device, max_context, max_new_tokens,
                 checkpoint=None, local_only=False, *, adapters=ROLES, role_adapters=None, prompt_builder=messages,
                 trainable_checkpoint=False):
        torch.manual_seed(seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device, self.lr = torch.device(device), lr
        self.max_context, self.max_new_tokens = max_context, max_new_tokens
        self.adapters, self.prompt_builder = tuple(adapters), prompt_builder
        self.role_adapters = role_adapters if role_adapters is not None else {**dict(zip(ROLES, ROLES)), "solve": None}
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
        dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=local_only)
        self.trim_logits = "logits_to_keep" in signature(base.forward).parameters
        self.eos = self.tokenizer.eos_token_id
        if self.eos is None:
            raise ValueError("The model tokenizer needs an EOS token")
        generation = base.generation_config
        eos_ids = generation.eos_token_id
        self.stop = {self.eos, *(eos_ids if isinstance(eos_ids, list) else [eos_ids])} - {None}
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.eos
        if checkpoint:
            first, *others = self.adapters
            self.model = PeftModel.from_pretrained(base, checkpoint / first, adapter_name=first,
                                                   is_trainable=trainable_checkpoint)
            for name in others:
                self.model.load_adapter(checkpoint / name, adapter_name=name, is_trainable=trainable_checkpoint)
        else:
            config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
                                target_modules=["q_proj", "v_proj"])
            first, *others = self.adapters
            self.model = get_peft_model(base, config, adapter_name=first)
            for name in others:
                self.model.add_adapter(name, config)
        self.model.to(self.device)
        self.model.eval()
        self.optimizers = {}

    def _activate(self, role):
        name = self.role_adapters[role]
        if name is None:
            raise ValueError(f"{role} is a frozen base-model role")
        self.model.set_adapter(name)
        return name

    def _optimizer(self, role):
        name = self._activate(role)
        parameters = [param for param in self.model.parameters() if param.requires_grad]
        if name not in self.optimizers:
            self.optimizers[name] = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=0)
        return self.optimizers[name], parameters

    def _prompt(self, request):
        rendered = self.tokenizer.apply_chat_template(self.prompt_builder(request), tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        tokens = tuple(self.tokenizer.encode(rendered, add_special_tokens=False))
        if len(tokens) >= self.max_context:
            raise ValueError(f"{request.role} prompt has {len(tokens)} tokens; increase --max-context")
        return tokens

    def sample(self, request, count, greedy=False):
        adapter = nullcontext()
        if self.role_adapters[request.role] is None:
            adapter = self.model.disable_adapter()
        else:
            self._activate(request.role)
        prompt = self._prompt(request)
        inputs = torch.tensor([prompt], device=self.device)
        generation = deepcopy(self.model.generation_config)
        generation.do_sample = not greedy
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, None if greedy else 0
        generation.min_p, generation.typical_p = None, 1.0
        generation.repetition_penalty = 1.0
        with adapter, torch.no_grad():
            sequences = self.model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=generation,
                max_new_tokens=min(self.max_new_tokens, self.max_context - len(prompt)),
                num_return_sequences=count, num_beams=1, eos_token_id=sorted(self.stop),
                pad_token_id=self.pad, return_dict_in_generate=False)
        samples = []
        for sequence in sequences[:, len(prompt):].tolist():
            stop = next((index + 1 for index, token in enumerate(sequence) if token in self.stop), len(sequence))
            tokens = tuple(sequence[:stop])
            samples.append(Sample(self.tokenizer.decode(tokens, skip_special_tokens=True), tokens=tokens))
        return samples

    def _log_probs(self, prompt, completion):
        tokens = torch.tensor([prompt + completion[:-1]], device=self.device)
        kwargs = {"logits_to_keep": len(completion)} if self.trim_logits else {}
        logits = self.model(input_ids=tokens, use_cache=False, **kwargs).logits[0, -len(completion):].float()
        targets = torch.tensor(completion, device=self.device)
        return -functional.cross_entropy(logits, targets, reduction="none")

    @staticmethod
    def _step(optimizer, parameters):
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

    def fit_sft(self, examples, epochs):
        for _ in range(epochs):
            for request, text in examples:
                prompt = self._prompt(request)
                completion = tuple(self.tokenizer.encode(text, add_special_tokens=False)) + (self.eos,)
                if len(prompt) + len(completion) > self.max_context:
                    raise ValueError("SFT sequence is too long; increase --max-context")
                if len(completion) > self.max_new_tokens:
                    raise ValueError("SFT completion is too long; increase --max-new-tokens")
                optimizer, parameters = self._optimizer(request.role)
                optimizer.zero_grad(set_to_none=True)
                (-self._log_probs(prompt, completion).mean()).backward()
                self._step(optimizer, parameters)

    def fit_group(self, role, groups, epochs, kl_beta=0.0):
        optimizer, parameters = self._optimizer(role)
        active = []
        with torch.no_grad():
            for request, samples, rewards in groups:
                if not has_reward_signal(rewards):
                    continue
                prompt = self._prompt(request)
                old = [self._log_probs(prompt, sample.tokens) for sample in samples]
                reference = [None] * len(samples)
                if kl_beta:
                    with self.model.disable_adapter():
                        reference = [self._log_probs(prompt, sample.tokens) for sample in samples]
                active.append(list(zip([prompt] * len(samples), (sample.tokens for sample in samples),
                                       advantages(rewards), old, reference)))
        for _ in range(epochs):
            for group in active:
                optimizer.zero_grad(set_to_none=True)
                for prompt, tokens, advantage, old, reference in group:
                    log_probs = self._log_probs(prompt, tokens)
                    ratio = torch.exp((log_probs - old).clamp(-20, 20))
                    surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
                    if reference is not None:
                        log_ratio = (reference - log_probs).clamp(-20, 20)
                        surrogate = surrogate - kl_beta * (torch.expm1(log_ratio) - log_ratio)
                    (-surrogate.mean() / len(group)).backward()
                self._step(optimizer, parameters)
        return len(active)

    def save(self, directory):
        self.model.save_pretrained(directory, selected_adapters=list(self.adapters), save_embedding_layers=False)

    def save_training_state(self, path):
        device_rng = None
        if self.device.type == "cuda":
            device_rng = torch.cuda.get_rng_state(self.device)
        elif self.device.type == "mps":
            device_rng = torch.mps.get_rng_state()
        state = {"optimizers": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
                 "cpu_rng": torch.get_rng_state(), "device_rng": device_rng, "device_type": self.device.type}
        pending = path.with_suffix(".tmp")
        torch.save(state, pending)
        pending.replace(path)

    def restore_training_state(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["device_type"] != self.device.type:
            raise ValueError("Training resume needs the same device type as the checkpoint")
        roles = {adapter: role for role, adapter in self.role_adapters.items() if adapter is not None}
        for name, saved in state["optimizers"].items():
            optimizer, _ = self._optimizer(roles[name])
            optimizer.load_state_dict(saved)
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["device_rng"], self.device)
        elif self.device.type == "mps":
            torch.mps.set_rng_state(state["device_rng"])
