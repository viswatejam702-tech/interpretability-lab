# Mechanistic Interpretability Lab (`interp-lab`)

Research lab for inspecting internal transformer computations and validating **causal** versus **correlational** hypotheses using open-weight models (`torch` + `transformers`).

## Modules
- `interp_lab.instrumentation`: Architecture introspection (GPT-2 & Llama layouts), context-managed forward hooks for residual stream, attention outputs, and MLP activations, plus strict logit-invariance assertions.
- `interp_lab.analysis`: Layer/token activation statistics, held-out linear probing across depth with permutation controls and bootstrap confidence intervals.
- `interp_lab.interventions`: Activation patching (clean-into-corrupted logit recovery), zero/mean ablation, diff-in-means steering vectors evaluated on held-out generalization splits against **norm-matched random vector** and **wrong-layer** negative controls.
- `interp_lab.sae`: Overcomplete L1 Sparse Autoencoder on residual activations with $R^2$ variance explained, L0 sparsity, top token triggers, and multi-seed cosine stability scoring.

## Quickstart
```bash
pip install -e . --no-deps
interp-lab run-study --model sshleifer/tiny-gpt2 --out-dir reports
pytest -q
```
