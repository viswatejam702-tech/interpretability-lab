"""
Optional Sparse Autoencoder (SAE) module for residual stream feature decomposition.
Trains an overcomplete ReLU+L1 SAE on captured token activations and quantifies:
- Reconstruction MSE & R^2 variance explained
- Mean L0 active features per token
- Multi-seed feature decoder stability (avoiding cherry-picked single examples)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn

from .instrumentation import HookedTransformerWrapper


class SAEResult(BaseModel):
    layer: int
    d_in: int
    d_latent: int
    l1_coeff: float
    num_tokens: int
    epochs: int
    initial_loss: float
    final_loss: float
    reconstruction_mse: float
    r2_variance_explained: float
    mean_l0_active_features: float
    dead_feature_fraction: float
    seed_stability_mean_max_cosine: float
    top_feature_indices_and_tokens: list[dict[str, object]]


class SparseAutoencoder(nn.Module):
    def __init__(self, d_in: int, d_latent: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(d_in, d_latent)
        self.decoder = nn.Linear(d_latent, d_in, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.relu(self.encoder(x))
        x_hat = self.decoder(z)
        return x_hat, z


def _train_single_sae(
    x: torch.Tensor,
    *,
    d_latent: int,
    l1_coeff: float,
    epochs: int,
    lr: float,
    seed: int,
) -> tuple[SparseAutoencoder, list[float], torch.Tensor]:
    torch.manual_seed(seed)
    sae = SparseAutoencoder(x.shape[1], d_latent).to(x.device)
    opt = torch.optim.AdamW(sae.parameters(), lr=lr)
    losses: list[float] = []
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        x_hat, z = sae(x)
        mse = F.mse_loss(x_hat, x)
        l1 = l1_coeff * z.abs().mean()
        loss = mse + l1
        loss.backward()
        opt.step()
        # Normalize decoder columns to unit norm (standard SAE identifiability discipline)
        with torch.no_grad():
            col_norms = sae.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
            sae.decoder.weight.div_(col_norms)
        losses.append(float(loss.item()))
    with torch.no_grad():
        _, final_z = sae(x)
    return sae, losses, final_z


def run_sae_study(
    wrapper: HookedTransformerWrapper,
    prompts: list[str],
    *,
    layer_idx: int = 0,
    expansion_factor: int = 4,
    l1_coeff: float = 0.05,
    epochs: int = 40,
    seed_a: int = 42,
    seed_b: int = 99,
) -> SAEResult:
    acts: list[torch.Tensor] = []
    tokens_flat: list[str] = []
    for text in prompts:
        _, cache, toks = wrapper.run_with_cache(text)
        res = cache.residual[layer_idx][0]  # [seq, d_in]
        acts.append(res)
        tokens_flat.extend(toks)

    x = torch.cat(acts, dim=0).detach()
    d_in = int(x.shape[1])
    d_latent = max(8, d_in * expansion_factor)

    sae_a, losses_a, z_a = _train_single_sae(
        x, d_latent=d_latent, l1_coeff=l1_coeff, epochs=epochs, lr=5e-3, seed=seed_a
    )
    sae_b, _, _ = _train_single_sae(
        x, d_latent=d_latent, l1_coeff=l1_coeff, epochs=epochs, lr=5e-3, seed=seed_b
    )

    with torch.no_grad():
        x_hat_a, _ = sae_a(x)
        mse_val = float(F.mse_loss(x_hat_a, x).item())
        var_total = float(x.var(unbiased=False).item())
        r2 = 1.0 - (mse_val / max(1e-8, var_total))
        active_mask = z_a > 1e-4
        mean_l0 = float(active_mask.float().sum(dim=-1).mean().item())
        ever_active = active_mask.any(dim=0)
        dead_frac = 1.0 - float(ever_active.float().mean().item())

        # Cross-seed decoder stability: mean max cosine similarity across dictionary atoms
        wa = F.normalize(sae_a.decoder.weight.detach(), dim=0)  # [d_in, d_latent]
        wb = F.normalize(sae_b.decoder.weight.detach(), dim=0)
        cos_mat = (wa.T @ wb).abs()
        max_cos = float(cos_mat.max(dim=1).values.mean().item())

    # Top active features and their highest-activating tokens across corpus (not cherry-picked)
    feat_means = z_a.mean(dim=0).cpu().numpy()
    top_feats = np.argsort(feat_means)[::-1][:3]
    top_summaries: list[dict[str, object]] = []
    for f_idx in top_feats:
        col = z_a[:, int(f_idx)].cpu().numpy()
        top_pos = np.argsort(col)[::-1][:4]
        top_summaries.append(
            {
                "feature_idx": int(f_idx),
                "mean_activation": round(float(feat_means[int(f_idx)]), 5),
                "top_tokens": [
                    {"token": tokens_flat[int(p)], "activation": round(float(col[int(p)]), 4)}
                    for p in top_pos
                ],
            }
        )

    return SAEResult(
        layer=layer_idx,
        d_in=d_in,
        d_latent=d_latent,
        l1_coeff=l1_coeff,
        num_tokens=int(x.shape[0]),
        epochs=epochs,
        initial_loss=round(losses_a[0], 6),
        final_loss=round(losses_a[-1], 6),
        reconstruction_mse=round(mse_val, 6),
        r2_variance_explained=round(r2, 4),
        mean_l0_active_features=round(mean_l0, 2),
        dead_feature_fraction=round(dead_frac, 4),
        seed_stability_mean_max_cosine=round(max_cos, 4),
        top_feature_indices_and_tokens=top_summaries,
    )
