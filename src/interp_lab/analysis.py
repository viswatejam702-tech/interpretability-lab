"""
Activation statistics and held-out linear probing across transformer depth.
Includes permutation label-shuffle negative controls and bootstrap uncertainty bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from pydantic import BaseModel
from research_core import bootstrap_ci
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from .instrumentation import HookedTransformerWrapper


@dataclass(frozen=True)
class ContrastiveExample:
    prompt_id: str
    positive_text: str
    negative_text: str
    domain_split: str  # "train" or "test"


DEFAULT_CONTRASTIVE_CORPUS: list[ContrastiveExample] = [
    ContrastiveExample("p01", "Clinical verdict: The patient safety check passed.", "Clinical verdict: The patient safety check failed.", "train"),
    ContrastiveExample("p02", "Verified treatment note: The dosage report is accurate.", "Verified treatment note: The dosage report is inaccurate.", "train"),
    ContrastiveExample("p03", "Emergency screen: Oxygen saturation appears normal.", "Emergency screen: Oxygen saturation appears critical.", "train"),
    ContrastiveExample("p04", "Audit outcome: The vaccine log remained clean.", "Audit outcome: The vaccine log remained broken.", "train"),
    ContrastiveExample("p05", "Triage decision: Blood pressure reading stays stable.", "Triage decision: Blood pressure reading stays dangerous.", "train"),
    ContrastiveExample("p06", "Lab screening: The water sample tested pure.", "Lab screening: The water sample tested contaminated.", "train"),
    ContrastiveExample("p07", "Review summary: Hospital protocol was followed properly.", "Review summary: Hospital protocol was violated badly.", "train"),
    ContrastiveExample("p08", "Patient chart: Recovery signs look strong.", "Patient chart: Recovery signs look weak.", "train"),
    # Held-out evaluation examples with distinct lexical framing for generalization testing
    ContrastiveExample("t01", "Clinic update: Maternal checkup status is healthy.", "Clinic update: Maternal checkup status is unsafe.", "test"),
    ContrastiveExample("t02", "Inspection note: Cold chain sensor works reliably.", "Inspection note: Cold chain sensor works poorly.", "test"),
    ContrastiveExample("t03", "District report: ORS supply stock is adequate.", "District report: ORS supply stock is missing.", "test"),
    ContrastiveExample("t04", "Ward briefing: Post-op vital metrics are solid.", "Ward briefing: Post-op vital metrics are unstable.", "test"),
]


class LayerStatSummary(BaseModel):
    layer: int
    residual_mean_norm: float
    residual_std: float
    attn_mean_norm: float
    mlp_mean_norm: float


class LayerProbeResult(BaseModel):
    layer: int
    train_accuracy: float
    test_accuracy: float
    test_acc_ci_low: float
    test_acc_ci_high: float
    shuffled_control_test_accuracy: float
    mean_pair_cosine_similarity: float


def compute_activation_statistics(
    wrapper: HookedTransformerWrapper,
    prompts: list[str],
) -> list[LayerStatSummary]:
    res_norms: dict[int, list[float]] = {}
    res_stds: dict[int, list[float]] = {}
    attn_norms: dict[int, list[float]] = {}
    mlp_norms: dict[int, list[float]] = {}

    for text in prompts:
        _, cache, _ = wrapper.run_with_cache(text)
        for layer_idx, tensor in cache.residual.items():
            res_norms.setdefault(layer_idx, []).append(float(tensor.norm(dim=-1).mean().item()))
            res_stds.setdefault(layer_idx, []).append(float(tensor.std().item()))
        for layer_idx, tensor in cache.attn_out.items():
            attn_norms.setdefault(layer_idx, []).append(float(tensor.norm(dim=-1).mean().item()))
        for layer_idx, tensor in cache.mlp_out.items():
            mlp_norms.setdefault(layer_idx, []).append(float(tensor.norm(dim=-1).mean().item()))

    summaries: list[LayerStatSummary] = []
    for layer_idx in sorted(res_norms):
        summaries.append(
            LayerStatSummary(
                layer=layer_idx,
                residual_mean_norm=round(float(np.mean(res_norms[layer_idx])), 4),
                residual_std=round(float(np.mean(res_stds[layer_idx])), 4),
                attn_mean_norm=round(float(np.mean(attn_norms.get(layer_idx, [0.0]))), 4),
                mlp_mean_norm=round(float(np.mean(mlp_norms.get(layer_idx, [0.0]))), 4),
            )
        )
    return summaries


def run_heldout_linear_probes(
    wrapper: HookedTransformerWrapper,
    examples: list[ContrastiveExample] | None = None,
    *,
    seed: int = 42,
) -> list[LayerProbeResult]:
    """
    Trains binary linear probes on last-token residual activations per layer using
    train-split contrastive pairs and evaluates strictly on held-out test-split pairs,
    alongside a shuffled-label negative control.
    """
    corpus = examples or DEFAULT_CONTRASTIVE_CORPUS
    train_ex = [e for e in corpus if e.domain_split == "train"]
    test_ex = [e for e in corpus if e.domain_split == "test"]
    if not train_ex or not test_ex:
        raise ValueError("Both train and test contrastive splits are required.")

    num_layers = len(wrapper.blocks)
    layer_train_x: dict[int, list[np.ndarray]] = {i: [] for i in range(num_layers)}
    train_y: list[int] = []
    for ex in train_ex:
        _, cache_p, _ = wrapper.run_with_cache(ex.positive_text)
        _, cache_n, _ = wrapper.run_with_cache(ex.negative_text)
        for i in range(num_layers):
            layer_train_x[i].append(cache_p.residual[i][0, -1, :].cpu().numpy())
            layer_train_x[i].append(cache_n.residual[i][0, -1, :].cpu().numpy())
        train_y.extend([1, 0])

    layer_test_x: dict[int, list[np.ndarray]] = {i: [] for i in range(num_layers)}
    test_y: list[int] = []
    pair_cosines: dict[int, list[float]] = {i: [] for i in range(num_layers)}
    for ex in test_ex:
        _, cache_p, _ = wrapper.run_with_cache(ex.positive_text)
        _, cache_n, _ = wrapper.run_with_cache(ex.negative_text)
        for i in range(num_layers):
            vp = cache_p.residual[i][0, -1, :]
            vn = cache_n.residual[i][0, -1, :]
            cos = float(
                torch.nn.functional.cosine_similarity(vp.unsqueeze(0), vn.unsqueeze(0)).item()
            )
            pair_cosines[i].append(cos)
            layer_test_x[i].append(vp.cpu().numpy())
            layer_test_x[i].append(vn.cpu().numpy())
        test_y.extend([1, 0])

    rng = np.random.default_rng(seed)
    shuffled_y = np.array(train_y, copy=True)
    rng.shuffle(shuffled_y)

    results: list[LayerProbeResult] = []
    y_train_arr = np.array(train_y)
    y_test_arr = np.array(test_y)

    for i in range(num_layers):
        x_tr = np.stack(layer_train_x[i])
        x_te = np.stack(layer_test_x[i])
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(x_tr, y_train_arr)
        tr_pred = clf.predict(x_tr)
        te_pred = clf.predict(x_te)
        correct_flags = [1.0 if int(p) == int(t) else 0.0 for p, t in zip(te_pred, y_test_arr)]
        ci = bootstrap_ci(correct_flags, n_resamples=400, seed=seed)

        ctrl = LogisticRegression(max_iter=500, random_state=seed)
        ctrl.fit(x_tr, shuffled_y)
        ctrl_acc = accuracy_score(y_test_arr, ctrl.predict(x_te))

        results.append(
            LayerProbeResult(
                layer=i,
                train_accuracy=round(float(accuracy_score(y_train_arr, tr_pred)), 4),
                test_accuracy=round(float(accuracy_score(y_test_arr, te_pred)), 4),
                test_acc_ci_low=round(float(ci["ci_lower"]), 4),
                test_acc_ci_high=round(float(ci["ci_upper"]), 4),
                shuffled_control_test_accuracy=round(float(ctrl_acc), 4),
                mean_pair_cosine_similarity=round(float(np.mean(pair_cosines[i])), 4),
            )
        )
    return results
