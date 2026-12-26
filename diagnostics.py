"""
Collapse diagnostics, computed on a full set of embeddings (n_samples, dim).

Two kinds of collapse:
- complete collapse: every input maps to (almost) the same vector
  -> per-dimension std goes to 0                         (embedding_std)
- dimensional collapse: dimensions vary, but are redundant (correlated),
  so the embeddings only span a low-dimensional subspace
  -> off-diagonal correlations grow                      (mean_abs_correlation)
  -> the covariance spectrum concentrates on few axes    (effective_rank)
"""

import torch


def embedding_std(z):
    """Average over dimensions of the per-dimension std."""
    return z.std(dim=0).mean().item()


def mean_abs_correlation(z, eps=1e-8):
    """Mean |Pearson correlation| over all pairs of distinct dimensions (0 = decorrelated)."""
    z = z.double()
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (z.shape[0] - 1)
    std = torch.sqrt(torch.diag(cov)) + eps
    corr = cov / torch.outer(std, std)
    d = corr.shape[0]
    off_diag = corr[~torch.eye(d, dtype=torch.bool)]
    return off_diag.abs().mean().item()


def effective_rank(z):
    """
    Effective rank (Roy & Vetterli, 2007): exp of the entropy of the normalized
    covariance eigenvalues. Equals dim if variance is spread evenly over all
    axes, 1 if it lies on a single axis.
    """
    z = z.double()
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (z.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0)
    p = eigvals / eigvals.sum()
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


def all_diagnostics(z):
    return {
        "std":       embedding_std(z),
        "mean_corr": mean_abs_correlation(z),
        "eff_rank":  effective_rank(z),
    }
