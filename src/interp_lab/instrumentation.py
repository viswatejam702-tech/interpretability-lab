"""
Safe transformer activation instrumentation using PyTorch forward hooks.
Guarantees deterministic hook cleanup and verifies unhooked vs hooked logit invariance.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase


class ModelArchitectureSummary(BaseModel):
    model_name_or_path: str
    architecture_family: str
    num_layers: int
    hidden_size: int
    num_heads: int
    vocab_size: int
    total_parameters: int


@dataclass
class ActivationCache:
    residual: dict[int, torch.Tensor] = field(default_factory=dict)
    attn_out: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_out: dict[int, torch.Tensor] = field(default_factory=dict)

    def clear(self) -> None:
        self.residual.clear()
        self.attn_out.clear()
        self.mlp_out.clear()


def _extract_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


class HookedTransformerWrapper:
    """
    Architecture-aware wrapper (GPT-2 and Llama/Qwen/Mistral block conventions)
    for reading activations and applying reversible causal interventions.
    """

    def __init__(self, model_name_or_path: str = "sshleifer/tiny-gpt2", revision: str = "main") -> None:
        self.model_name_or_path = model_name_or_path
        self.revision = revision
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_name_or_path, revision=revision
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, revision=revision, torch_dtype=torch.float32
        )
        cast(Any, self.model).to(torch.device(self.device))
        self.model.eval()
        self.blocks, self.family = self._resolve_blocks()

    def _resolve_blocks(self) -> tuple[list[torch.nn.Module], str]:
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return list(self.model.transformer.h), "gpt2"
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return list(self.model.model.layers), "llama_like"
        raise ValueError(f"Unsupported transformer block hierarchy in {self.model_name_or_path}")

    def summarize_architecture(self) -> ModelArchitectureSummary:
        cfg = self.model.config
        hidden = int(getattr(cfg, "n_embd", getattr(cfg, "hidden_size", 0)))
        heads = int(getattr(cfg, "n_head", getattr(cfg, "num_attention_heads", 0)))
        vocab = int(getattr(cfg, "vocab_size", 0))
        return ModelArchitectureSummary(
            model_name_or_path=self.model_name_or_path,
            architecture_family=self.family,
            num_layers=len(self.blocks),
            hidden_size=hidden,
            num_heads=heads,
            vocab_size=vocab,
            total_parameters=sum(p.numel() for p in self.model.parameters()),
        )

    def _submodules_for_layer(self, layer_idx: int) -> tuple[torch.nn.Module, torch.nn.Module | None, torch.nn.Module | None]:
        block = self.blocks[layer_idx]
        if self.family == "gpt2":
            return block, getattr(block, "attn", None), getattr(block, "mlp", None)
        return block, getattr(block, "self_attn", None), getattr(block, "mlp", None)

    @contextmanager
    def capture_activations(
        self,
        *,
        layers: list[int] | None = None,
    ) -> Iterator[ActivationCache]:
        """
        Registers temporary forward hooks to capture residual, attn_out, and mlp_out activations.
        All hooks are unconditionally removed on context exit.
        """
        cache = ActivationCache()
        handles: list[Any] = []
        target_layers = layers if layers is not None else list(range(len(self.blocks)))

        try:
            for layer_idx in target_layers:
                block, attn_mod, mlp_mod = self._submodules_for_layer(layer_idx)

                def _make_hook(
                    store: dict[int, torch.Tensor], idx: int
                ) -> Callable[[torch.nn.Module, Any, Any], None]:
                    def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                        store[idx] = _extract_tensor(out).detach().clone()

                    return _hook

                handles.append(block.register_forward_hook(_make_hook(cache.residual, layer_idx)))
                if attn_mod is not None:
                    handles.append(
                        attn_mod.register_forward_hook(_make_hook(cache.attn_out, layer_idx))
                    )
                if mlp_mod is not None:
                    handles.append(
                        mlp_mod.register_forward_hook(_make_hook(cache.mlp_out, layer_idx))
                    )
            yield cache
        finally:
            for handle in handles:
                handle.remove()

    def run_with_cache(self, text: str, *, max_length: int = 96) -> tuple[torch.Tensor, ActivationCache, list[str]]:
        enc = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(self.device)
        tokens = list(self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist()))
        with self.capture_activations() as cache, torch.no_grad():
            logits = self.model(**enc).logits
        return logits, cache, tokens

    def verify_hook_invariance(self, text: str) -> dict[str, Any]:
        """Verifies that instrumentation hooks do not alter logits or leak dangling handles."""
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(
            self.device
        )
        with torch.no_grad():
            plain_logits = self.model(**enc).logits
        hooked_logits, cache, _ = self.run_with_cache(text, max_length=64)
        max_diff = float((plain_logits - hooked_logits).abs().max().item())
        dangling_hooks = sum(len(getattr(b, "_forward_hooks", {})) for b in self.blocks)
        return {
            "max_abs_logit_diff": max_diff,
            "logits_identical": bool(torch.allclose(plain_logits, hooked_logits, atol=1e-6)),
            "captured_layers": len(cache.residual),
            "dangling_block_hooks_after_exit": dangling_hooks,
        }
