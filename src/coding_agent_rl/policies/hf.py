"""Hugging Face transformers policy with optional LoRA. Runs on CUDA, Apple MPS or CPU."""

from __future__ import annotations

import contextlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import Message, Policy


def _pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pick_dtype(name: str, device: torch.device) -> torch.dtype:
    if name != "auto":
        return getattr(torch, name)
    # bf16 on CUDA; fp32 elsewhere (small models fit, and it's the most stable on MPS).
    return torch.bfloat16 if device.type == "cuda" else torch.float32


class HFPolicy(Policy):
    trainable = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = _pick_device(cfg.device)
        dtype = _pick_dtype(cfg.dtype, self.device)

        self.tok = AutoTokenizer.from_pretrained(cfg.model_name)
        self.tok.padding_side = "left"  # for batched generation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype)
        model = model.to(self.device)  # pyright: ignore[reportArgumentType]
        self.ref_model = None
        self.lora = cfg.lora_r > 0
        if self.lora and cfg.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, cfg.adapter_path, is_trainable=True)
        elif self.lora:
            from peft import LoraConfig, get_peft_model

            model = get_peft_model(
                model,
                LoraConfig(
                    r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=0.0,
                    target_modules="all-linear",
                    task_type="CAUSAL_LM",
                ),
            )
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        self.model = model
        self.temperature_override: float | None = None  # set by the trainer during eval

    # ---------- helpers ----------
    def _render(self, messages: list[Message]) -> str:
        # enable_thinking=False turns off Qwen3's reasoning block; templates without it ignore it.
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def _encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def adapter_disabled(self) -> contextlib.AbstractContextManager:
        """Run the base model with the LoRA adapter switched off (no-op without LoRA)."""
        return self.model.disable_adapter() if self.lora else contextlib.nullcontext()  # pyright: ignore[reportCallIssue]

    def _reference_ctx(self):
        if self.lora:
            return self.adapter_disabled()  # base weights == starting policy
        if self.ref_model is None:
            # Full fine-tune: keep a frozen copy of the starting weights.
            self.ref_model = (
                AutoModelForCausalLM.from_pretrained(
                    self.cfg.model_name, dtype=next(self.model.parameters()).dtype
                )
                .to(self.device)  # pyright: ignore[reportArgumentType]
                .eval()
            )
            self.ref_model.requires_grad_(False)
        return contextlib.nullcontext()

    # ---------- Policy API ----------
    @torch.no_grad()
    def generate(self, conversations: list[list[Message]]) -> list[str]:
        self.model.eval()
        out: list[str] = []
        bs = self.cfg.gen_batch_size
        for i in range(0, len(conversations), bs):
            texts = [self._render(m) for m in conversations[i : i + bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.device
            )
            temp = (
                self.temperature_override
                if self.temperature_override is not None
                else self.cfg.temperature
            )
            sample = temp > 0
            gen = self.model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                **enc,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=sample,
                temperature=temp if sample else None,
                top_p=self.cfg.top_p if sample else None,
                top_k=None,
                pad_token_id=self.tok.pad_token_id,
            )
            out += self.tok.batch_decode(gen[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
        if self.device.type == "mps":
            torch.mps.empty_cache()
        return out

    def token_logprobs(self, conversations, completions, reference: bool = False):
        seqs, comp_lens = [], []
        for msgs, completion in zip(conversations, completions, strict=True):
            prompt = self._encode(self._render(msgs))
            comp = [*self._encode(completion), self.tok.eos_token_id]  # learn to stop
            seqs.append(prompt + comp)
            comp_lens.append(len(comp))

        # Left-pad so every completion ends at the last position; then the model only has
        # to compute logits for the last L+1 positions (the vocab projection is the
        # memory hog: batch x seq x 151k floats).
        B, T, L = len(seqs), max(len(s) for s in seqs), max(comp_lens)
        ids = torch.full((B, T), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((B, T), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, T - len(s) :] = torch.tensor(s)
            attn[i, T - len(s) :] = 1
        ids, attn = ids.to(self.device), attn.to(self.device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        kw = dict(input_ids=ids, attention_mask=attn, position_ids=pos, logits_to_keep=L + 1)

        if reference:
            with torch.no_grad(), self._reference_ctx():
                model = self.ref_model if self.ref_model is not None else self.model
                logits = model(**kw).logits
        else:
            self.model.train()
            logits = self.model(**kw).logits

        logits = logits[:, :-1].float()  # position t predicts token t+1
        if self.cfg.logprob_temperature != 1.0:
            logits = logits / self.cfg.logprob_temperature
        targets = ids[:, T - L :]
        lp = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
        lens = torch.tensor(comp_lens, device=self.device).unsqueeze(1)
        mask = (torch.arange(L, device=self.device).unsqueeze(0) >= L - lens).float()
        return lp * mask, mask

    def parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
