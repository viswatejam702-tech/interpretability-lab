# Mechanistic Interpretability Technical Report

## 1. Model Revision & Instrumentation Verification
- **Model:** `sshleifer/tiny-gpt2` (`gpt2`)
- **Shape:** `2` layers, `hidden_size=2`, `heads=2`, `102,714` params
- **Hook Logit Invariance:** `True` (`max_abs_logit_diff=0.00e+00`, dangling hooks after exit: `0`)

## 2. Correlational Analysis: Held-Out Linear Probes Across Depth
> *Standard:* High probe accuracy establishes linear separability (correlation), NOT causal usage by downstream layers.

| Layer | Train Acc | Held-Out Test Acc | 95% Bootstrap CI | Shuffled-Label Control | Pair Cosine |
| ---: | ---: | ---: | :---: | ---: | ---: |
| 0 | 0.500 | 0.500 | [0.125, 0.875] | 0.500 | 1.0000 |
| 1 | 0.500 | 0.500 | [0.125, 0.875] | 0.500 | 1.0000 |

## 3. Causal Evidence: Activation Patching (Clean -> Corrupted)

| Layer | Clean Logit Diff | Corrupted Logit Diff | Patched Logit Diff | Normalized Recovery |
| ---: | ---: | ---: | ---: | ---: |
| 0 | -0.0217 | -0.0217 | -0.0217 | +0.3056 |
| 1 | -0.0217 | -0.0217 | -0.0217 | +1.0000 |

## 4. Steering Intervention + Controls on Held-Out Split
- **Target Layer:** `1` (`scale=2.0`, vector norm `0.0`), extracted from `8` train pairs ONLY.
- **Evaluated Held-Out Negative Prompts (`n=4`):**
  - Baseline Logit Diff: `-0.0110`
  - Steered (Diff-in-Means): `-0.0226` (`shift vs baseline: -0.0117`)
  - Norm-Matched Random Direction Control: `+0.0226` (`excess over random: -0.0453`)
  - Wrong-Layer Control (`layer=0`): `-0.0226`

## 5. Sparse Autoencoder (Optional Module, Layer 0)
- **Dims:** `2 -> 8` (`L1=0.05`, `epochs=40`, `120` tokens)
- **Loss:** `0.04258` -> `0.04219` | **Reconstruction MSE:** `0.03516` | **R^2:** `-58.9662`
- **Mean L0 Active Features/Token:** `2.79` | **Dead Feature Fraction:** `0.6250`
- **Multi-Seed Stability (Seed 42 vs 99 Mean Max Decoder Cosine):** `0.9934`

## 6. Scientific Caveats
- On tiny models (`sshleifer/tiny-gpt2`, `hidden_size=2` or minimal heads), random projections and small subspaces limit semantic circuit selectivity; conclusions apply solely to this model checkpoint (`main`) and test corpus.
- Zero/mean ablations shift distribution out-of-manifold; activation patching and norm-matched steering provide stronger controls than raw zeroing alone.
