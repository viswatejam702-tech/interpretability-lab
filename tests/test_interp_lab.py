"""Unit and causal-control tests for Mechanistic Interpretability Lab."""

from __future__ import annotations

import os
from pathlib import Path

from interp_lab.analysis import (
    DEFAULT_CONTRASTIVE_CORPUS,
    compute_activation_statistics,
    run_heldout_linear_probes,
)
from interp_lab.experiment import run_interpretability_study
from interp_lab.instrumentation import HookedTransformerWrapper
from interp_lab.interventions import (
    run_activation_patching,
    run_component_ablation,
    run_steering_with_controls,
)
from interp_lab.sae import run_sae_study

os.environ.setdefault("HF_HOME", "D:/aegis_hf_cache")


def test_hook_invariance_and_cleanup() -> None:
    wrapper = HookedTransformerWrapper("sshleifer/tiny-gpt2")
    inv = wrapper.verify_hook_invariance("Clinical verdict: The patient safety check passed.")
    assert inv["logits_identical"] is True
    assert inv["dangling_block_hooks_after_exit"] == 0
    assert inv["captured_layers"] == len(wrapper.blocks)


def test_probes_patching_ablations_steering_and_sae(tmp_path: Path) -> None:
    wrapper = HookedTransformerWrapper("sshleifer/tiny-gpt2")
    stats = compute_activation_statistics(wrapper, [e.positive_text for e in DEFAULT_CONTRASTIVE_CORPUS[:4]])
    assert len(stats) == len(wrapper.blocks)

    probes = run_heldout_linear_probes(wrapper, DEFAULT_CONTRASTIVE_CORPUS, seed=42)
    assert len(probes) == len(wrapper.blocks)
    assert all(0.0 <= p.test_accuracy <= 1.0 for p in probes)

    patching = run_activation_patching(wrapper)
    assert len(patching) == len(wrapper.blocks)

    ablations = run_component_ablation(wrapper, mode="mean")
    assert len(ablations) == len(wrapper.blocks) * 3

    steering = run_steering_with_controls(wrapper, DEFAULT_CONTRASTIVE_CORPUS, scale=2.0)
    assert steering.heldout_test_pairs_evaluated == 4
    assert steering.direction_l2_norm >= 0.0

    sae = run_sae_study(
        wrapper, [e.positive_text for e in DEFAULT_CONTRASTIVE_CORPUS[:6]], layer_idx=0, epochs=15
    )
    assert sae.d_latent == sae.d_in * 4
    assert 0.0 <= sae.seed_stability_mean_max_cosine <= 1.0

    payload = run_interpretability_study(
        model_name_or_path="sshleifer/tiny-gpt2",
        out_dir=tmp_path / "reports",
        experiments_dir=tmp_path / "experiments",
    )
    assert (tmp_path / "reports" / "INTERPRETABILITY_REPORT.md").exists()
    assert (tmp_path / "experiments" / "mech_interp_results.json").exists()
    assert payload["hook_invariance"]["logits_identical"] is True


def test_interp_lab_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient

    from interp_lab.api import app

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    r_inv = client.post("/analyze/invariance", json={"text": "Safety check passed."})
    assert r_inv.status_code == 200
    assert r_inv.json()["invariance"]["logits_identical"] is True
    r_pat = client.post("/analyze/patching")
    assert r_pat.status_code == 200
    assert len(r_pat.json()["patching"]) >= 1

    # Request bounds validation
    assert client.post("/analyze/invariance", json={"text": ""}).status_code == 422
    assert client.post("/analyze/invariance", json={"text": "x" * 513}).status_code == 422

    # Concurrent lock busy guard (429)
    from interp_lab import api as interp_api

    assert interp_api._MODEL_LOCK.acquire(blocking=False)
    try:
        assert client.post("/analyze/invariance", json={"text": "ok"}).status_code == 429
        assert client.post("/analyze/patching").status_code == 429
    finally:
        interp_api._MODEL_LOCK.release()
