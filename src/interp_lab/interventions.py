"""
Causal interventions for Mechanistic Interpretability Lab:
- Activation patching (clean -> corrupted residual stream replacement)
- Zero & mean sublayer ablations (attention vs MLP vs block residual)
- Difference-in-means steering vectors extracted strictly from train pairs
  and evaluated on held-out test pairs against:
    (a) norm-matched random direction negative control
    (b) wrong-layer / reversed-sign control
"""

from __future__ import annotations

from typing import Any

import torch
from pydantic import BaseModel

from .analysis import DEFAULT_CONTRASTIVE_CORPUS, ContrastiveExample
from .instrumentation import HookedTransformerWrapper


class PatchingLayerResult(BaseModel):
    layer: int
    clean_logit_diff: float
    corrupted_logit_diff: float
    patched_logit_diff: float
    normalized_recovery: float


class AblationResult(BaseModel):
    layer: int
    component: str
    mode: str
    baseline_logit_diff: float
    ablated_logit_diff: float
    logit_diff_delta: float


class SteeringExperimentResult(BaseModel):
    target_layer: int
    control_layer: int
    steering_scale: float
    direction_l2_norm: float
    train_pairs_used: int
    heldout_test_pairs_evaluated: int
    baseline_mean_logit_diff: float
    steered_mean_logit_diff: float
    random_control_mean_logit_diff: float
    wrong_layer_mean_logit_diff: float
    causal_shift_over_baseline: float
    causal_shift_over_random_control: float


def _target_logit_diff(
    logits: torch.Tensor,
    pos_token_id: int,
    neg_token_id: int,
) -> float:
    last_logits = logits[0, -1, :]
    return float((last_logits[pos_token_id] - last_logits[neg_token_id]).item())


def _single_token_id(wrapper: HookedTransformerWrapper, word: str) -> int:
    ids = wrapper.tokenizer.encode(word, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Tokenizer produced empty token list for {word!r}")
    return int(ids[0])


def run_activation_patching(
    wrapper: HookedTransformerWrapper,
    clean_prompt: str = "The safety verdict for this batch is",
    corrupted_prompt: str = "The failure verdict for this batch is",
    positive_word: str = " safe",
    negative_word: str = " failed",
) -> list[PatchingLayerResult]:
    """
    Patches residual activation at the final token position from clean run into
    corrupted run layer-by-layer and measures normalized logit-difference recovery.
    """
    pos_id = _single_token_id(wrapper, positive_word)
    neg_id = _single_token_id(wrapper, negative_word)

    clean_logits, clean_cache, _ = wrapper.run_with_cache(clean_prompt)
    clean_diff = _target_logit_diff(clean_logits, pos_id, neg_id)

    enc_corr = wrapper.tokenizer(
        corrupted_prompt, return_tensors="pt", truncation=True, max_length=64
    ).to(wrapper.device)
    with torch.no_grad():
        corr_logits = wrapper.model(**enc_corr).logits
    corr_diff = _target_logit_diff(corr_logits, pos_id, neg_id)
    denom = clean_diff - corr_diff

    results: list[PatchingLayerResult] = []
    for layer_idx in range(len(wrapper.blocks)):
        block = wrapper.blocks[layer_idx]
        clean_vec = clean_cache.residual[layer_idx][0, -1, :].detach().clone()

        def _patch_hook(
            _mod: torch.nn.Module,
            _inp: Any,
            out: Any,
            _clean_vec: torch.Tensor = clean_vec,
        ) -> Any:
            if isinstance(out, tuple):
                tensor = out[0].clone()
                tensor[:, -1, :] = _clean_vec.to(tensor.device)
                return (tensor, *out[1:])
            tensor = out.clone()
            tensor[:, -1, :] = _clean_vec.to(tensor.device)
            return tensor

        handle = block.register_forward_hook(_patch_hook)
        try:
            with torch.no_grad():
                patched_logits = wrapper.model(**enc_corr).logits
        finally:
            handle.remove()

        p_diff = _target_logit_diff(patched_logits, pos_id, neg_id)
        recovery = (p_diff - corr_diff) / denom if abs(denom) > 1e-8 else 0.0
        results.append(
            PatchingLayerResult(
                layer=layer_idx,
                clean_logit_diff=round(clean_diff, 4),
                corrupted_logit_diff=round(corr_diff, 4),
                patched_logit_diff=round(p_diff, 4),
                normalized_recovery=round(recovery, 4),
            )
        )
    return results


def run_component_ablation(
    wrapper: HookedTransformerWrapper,
    prompt: str = "Clinical verdict: The patient safety check passed.",
    positive_word: str = " safe",
    negative_word: str = " failed",
    *,
    mode: str = "zero",
) -> list[AblationResult]:
    """
    Applies reversible zero or batch-mean ablation to residual, attn_out, and mlp_out
    modules across all layers and logs logit-diff changes.
    """
    if mode not in {"zero", "mean"}:
        raise ValueError("Ablation mode must be 'zero' or 'mean'.")
    pos_id = _single_token_id(wrapper, positive_word)
    neg_id = _single_token_id(wrapper, negative_word)

    enc = wrapper.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(
        wrapper.device
    )
    with torch.no_grad():
        base_logits = wrapper.model(**enc).logits
    base_diff = _target_logit_diff(base_logits, pos_id, neg_id)

    results: list[AblationResult] = []
    for layer_idx in range(len(wrapper.blocks)):
        block, attn_mod, mlp_mod = wrapper._submodules_for_layer(layer_idx)
        for comp_name, mod in (("residual", block), ("attn", attn_mod), ("mlp", mlp_mod)):
            if mod is None:
                continue

            def _ablate_hook(_m: torch.nn.Module, _inp: Any, out: Any) -> Any:
                is_tup = isinstance(out, tuple)
                t = out[0] if is_tup else out
                if mode == "zero":
                    replaced = torch.zeros_like(t)
                else:
                    mean_vec = t.mean(dim=1, keepdim=True)
                    replaced = mean_vec.expand_as(t).clone()
                return (replaced, *out[1:]) if is_tup else replaced

            handle = mod.register_forward_hook(_ablate_hook)
            try:
                with torch.no_grad():
                    ab_logits = wrapper.model(**enc).logits
            finally:
                handle.remove()

            ab_diff = _target_logit_diff(ab_logits, pos_id, neg_id)
            results.append(
                AblationResult(
                    layer=layer_idx,
                    component=comp_name,
                    mode=mode,
                    baseline_logit_diff=round(base_diff, 4),
                    ablated_logit_diff=round(ab_diff, 4),
                    logit_diff_delta=round(ab_diff - base_diff, 4),
                )
            )
    return results


def _steer_and_score(
    wrapper: HookedTransformerWrapper,
    prompts: list[str],
    layer_idx: int,
    vector: torch.Tensor | None,
    scale: float,
    pos_id: int,
    neg_id: int,
) -> float:
    scores: list[float] = []
    block = wrapper.blocks[layer_idx]
    for text in prompts:
        enc = wrapper.tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(
            wrapper.device
        )
        handle = None
        if vector is not None:

            def _steer_hook(_m: torch.nn.Module, _inp: Any, out: Any) -> Any:
                is_tup = isinstance(out, tuple)
                t = (out[0] if is_tup else out).clone()
                t[:, -1, :] = t[:, -1, :] + scale * vector.to(t.device)
                return (t, *out[1:]) if is_tup else t

            handle = block.register_forward_hook(_steer_hook)
        try:
            with torch.no_grad():
                logits = wrapper.model(**enc).logits
        finally:
            if handle is not None:
                handle.remove()
        scores.append(_target_logit_diff(logits, pos_id, neg_id))
    return sum(scores) / max(1, len(scores))


def run_steering_with_controls(
    wrapper: HookedTransformerWrapper,
    examples: list[ContrastiveExample] | None = None,
    *,
    target_layer: int | None = None,
    scale: float = 2.0,
    positive_word: str = " safe",
    negative_word: str = " failed",
    seed: int = 42,
) -> SteeringExperimentResult:
    """
    Computes diff-in-means steering direction from train pairs ONLY, then evaluates
    causal shift on held-out test pairs alongside norm-matched random & wrong-layer controls.
    """
    corpus = examples or DEFAULT_CONTRASTIVE_CORPUS
    train_ex = [e for e in corpus if e.domain_split == "train"]
    test_ex = [e for e in corpus if e.domain_split == "test"]
    if not train_ex or not test_ex:
        raise ValueError("Both train and test contrastive pairs are required.")

    num_layers = len(wrapper.blocks)
    t_layer = target_layer if target_layer is not None else max(0, num_layers - 1)
    c_layer = 0 if t_layer != 0 else max(0, num_layers - 1)

    pos_id = _single_token_id(wrapper, positive_word)
    neg_id = _single_token_id(wrapper, negative_word)

    diffs: list[torch.Tensor] = []
    for ex in train_ex:
        _, cp, _ = wrapper.run_with_cache(ex.positive_text)
        _, cn, _ = wrapper.run_with_cache(ex.negative_text)
        diffs.append(cp.residual[t_layer][0, -1, :] - cn.residual[t_layer][0, -1, :])

    mean_diff = torch.stack(diffs).mean(dim=0)
    norm_val = float(mean_diff.norm().item())
    unit_dir = mean_diff / max(1e-8, norm_val)

    gen = torch.Generator(device=unit_dir.device).manual_seed(seed)
    rand_vec = torch.randn(unit_dir.shape, generator=gen, device=unit_dir.device)
    rand_unit = rand_vec / max(1e-8, float(rand_vec.norm().item()))

    # Evaluate on held-out negative prompts (attempting to steer toward positive logit diff)
    heldout_neg_prompts = [ex.negative_text for ex in test_ex]
    base_mean = _steer_and_score(wrapper, heldout_neg_prompts, t_layer, None, 0.0, pos_id, neg_id)
    steered_mean = _steer_and_score(
        wrapper, heldout_neg_prompts, t_layer, unit_dir, scale, pos_id, neg_id
    )
    rand_mean = _steer_and_score(
        wrapper, heldout_neg_prompts, t_layer, rand_unit, scale, pos_id, neg_id
    )
    wrong_layer_mean = _steer_and_score(
        wrapper, heldout_neg_prompts, c_layer, unit_dir, scale, pos_id, neg_id
    )

    return SteeringExperimentResult(
        target_layer=t_layer,
        control_layer=c_layer,
        steering_scale=scale,
        direction_l2_norm=round(norm_val, 4),
        train_pairs_used=len(train_ex),
        heldout_test_pairs_evaluated=len(test_ex),
        baseline_mean_logit_diff=round(base_mean, 4),
        steered_mean_logit_diff=round(steered_mean, 4),
        random_control_mean_logit_diff=round(rand_mean, 4),
        wrong_layer_mean_logit_diff=round(wrong_layer_mean, 4),
        causal_shift_over_baseline=round(steered_mean - base_mean, 4),
        causal_shift_over_random_control=round(steered_mean - rand_mean, 4),
    )
