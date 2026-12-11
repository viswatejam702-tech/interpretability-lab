"""
End-to-end reproducible experiment runner & report generator for Mechanistic Interpretability Lab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .analysis import (
    DEFAULT_CONTRASTIVE_CORPUS,
    compute_activation_statistics,
    run_heldout_linear_probes,
)
from .instrumentation import HookedTransformerWrapper
from .interventions import (
    run_activation_patching,
    run_component_ablation,
    run_steering_with_controls,
)
from .sae import run_sae_study


def run_interpretability_study(
    *,
    model_name_or_path: str = "sshleifer/tiny-gpt2",
    out_dir: str | Path = "reports",
    experiments_dir: str | Path = "experiments",
) -> dict[str, Any]:
    wrapper = HookedTransformerWrapper(model_name_or_path=model_name_or_path)
    arch = wrapper.summarize_architecture()
    hook_check = wrapper.verify_hook_invariance(
        "Clinical verdict: The patient safety check passed."
    )

    prompts = [ex.positive_text for ex in DEFAULT_CONTRASTIVE_CORPUS] + [
        ex.negative_text for ex in DEFAULT_CONTRASTIVE_CORPUS
    ]
    layer_stats = compute_activation_statistics(wrapper, prompts)
    probe_results = run_heldout_linear_probes(wrapper, DEFAULT_CONTRASTIVE_CORPUS, seed=42)
    patching = run_activation_patching(wrapper)
    ablations = run_component_ablation(wrapper, mode="zero")
    steering = run_steering_with_controls(
        wrapper, DEFAULT_CONTRASTIVE_CORPUS, target_layer=max(0, arch.num_layers - 1), scale=2.0
    )
    sae = run_sae_study(wrapper, prompts[:12], layer_idx=0, epochs=40)

    payload = {
        "architecture": arch.model_dump(),
        "hook_invariance": hook_check,
        "layer_stats": [s.model_dump() for s in layer_stats],
        "linear_probes": [p.model_dump() for p in probe_results],
        "activation_patching": [p.model_dump() for p in patching],
        "component_ablations": [a.model_dump() for a in ablations],
        "steering_with_controls": steering.model_dump(),
        "sparse_autoencoder": sae.model_dump(),
    }

    exp_path = Path(experiments_dir)
    exp_path.mkdir(parents=True, exist_ok=True)
    json_out = exp_path / "mech_interp_results.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rep_path = Path(out_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    md_out = rep_path / "INTERPRETABILITY_REPORT.md"

    lines = [
        "# Mechanistic Interpretability Technical Report",
        "",
        "## 1. Model Revision & Instrumentation Verification",
        f"- **Model:** `{arch.model_name_or_path}` (`{arch.architecture_family}`)",
        f"- **Shape:** `{arch.num_layers}` layers, `hidden_size={arch.hidden_size}`, `heads={arch.num_heads}`, `{arch.total_parameters:,}` params",
        f"- **Hook Logit Invariance:** `{hook_check['logits_identical']}` (`max_abs_logit_diff={hook_check['max_abs_logit_diff']:.2e}`, dangling hooks after exit: `{hook_check['dangling_block_hooks_after_exit']}`)",
        "",
        "## 2. Correlational Analysis: Held-Out Linear Probes Across Depth",
        "> *Standard:* High probe accuracy establishes linear separability (correlation), NOT causal usage by downstream layers.",
        "",
        "| Layer | Train Acc | Held-Out Test Acc | 95% Bootstrap CI | Shuffled-Label Control | Pair Cosine |",
        "| ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for p in probe_results:
        lines.append(
            f"| {p.layer} | {p.train_accuracy:.3f} | {p.test_accuracy:.3f} | "
            f"[{p.test_acc_ci_low:.3f}, {p.test_acc_ci_high:.3f}] | "
            f"{p.shuffled_control_test_accuracy:.3f} | {p.mean_pair_cosine_similarity:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Causal Evidence: Activation Patching (Clean -> Corrupted)",
            "",
            "| Layer | Clean Logit Diff | Corrupted Logit Diff | Patched Logit Diff | Normalized Recovery |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for pt in patching:
        lines.append(
            f"| {pt.layer} | {pt.clean_logit_diff:+.4f} | {pt.corrupted_logit_diff:+.4f} | "
            f"{pt.patched_logit_diff:+.4f} | {pt.normalized_recovery:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Steering Intervention + Controls on Held-Out Split",
            f"- **Target Layer:** `{steering.target_layer}` (`scale={steering.steering_scale}`, vector norm `{steering.direction_l2_norm}`), extracted from `{steering.train_pairs_used}` train pairs ONLY.",
            f"- **Evaluated Held-Out Negative Prompts (`n={steering.heldout_test_pairs_evaluated}`):**",
            f"  - Baseline Logit Diff: `{steering.baseline_mean_logit_diff:+.4f}`",
            f"  - Steered (Diff-in-Means): `{steering.steered_mean_logit_diff:+.4f}` (`shift vs baseline: {steering.causal_shift_over_baseline:+.4f}`)",
            f"  - Norm-Matched Random Direction Control: `{steering.random_control_mean_logit_diff:+.4f}` (`excess over random: {steering.causal_shift_over_random_control:+.4f}`)",
            f"  - Wrong-Layer Control (`layer={steering.control_layer}`): `{steering.wrong_layer_mean_logit_diff:+.4f}`",
            "",
            "## 5. Sparse Autoencoder (Optional Module, Layer 0)",
            f"- **Dims:** `{sae.d_in} -> {sae.d_latent}` (`L1={sae.l1_coeff}`, `epochs={sae.epochs}`, `{sae.num_tokens}` tokens)",
            f"- **Loss:** `{sae.initial_loss:.5f}` -> `{sae.final_loss:.5f}` | **Reconstruction MSE:** `{sae.reconstruction_mse:.5f}` | **R^2:** `{sae.r2_variance_explained:.4f}`",
            f"- **Mean L0 Active Features/Token:** `{sae.mean_l0_active_features:.2f}` | **Dead Feature Fraction:** `{sae.dead_feature_fraction:.4f}`",
            f"- **Multi-Seed Stability (Seed 42 vs 99 Mean Max Decoder Cosine):** `{sae.seed_stability_mean_max_cosine:.4f}`",
            "",
            "## 6. Scientific Caveats",
            "- On tiny models (`sshleifer/tiny-gpt2`, `hidden_size=2` or minimal heads), random projections and small subspaces limit semantic circuit selectivity; conclusions apply solely to this model checkpoint (`main`) and test corpus.",
            "- Zero/mean ablations shift distribution out-of-manifold; activation patching and norm-matched steering provide stronger controls than raw zeroing alone.",
        ]
    )
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
