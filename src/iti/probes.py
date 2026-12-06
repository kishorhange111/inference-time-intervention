"""Per-head linear probes and steering directions, batched over every head at once.

Activations have shape (N, H, d): N labelled (question, answer) pairs, H = layers × heads
attention heads, d = head dimension. Everything here is plain torch and runs on CPU.

- ``fit_probes`` trains H independent L2-regularised logistic regressions in one batched
  optimisation (full-batch L-BFGS on the summed loss, which separates over heads).
- ``mass_mean`` is the direction ITI (Li et al. 2023) found to steer best: the difference
  between the mean activation of true and of false answers.
- ``steering`` turns a direction per head into the vector added to that head's output:
  α · σ · θ̂, with σ the standard deviation of the training activations along θ̂.
"""

from __future__ import annotations

import torch


def standardise(X, mean=None, std=None):
    mean = X.mean(0) if mean is None else mean
    std = X.std(0).clamp(min=1e-6) if std is None else std
    return (X - mean) / std, mean, std


def fit_probes(X, y, l2=1e-2, iters=100):
    """Logistic probes for every head. X: (N, H, d) float, y: (N,) in {0, 1}.

    Returns (w, b, mean, std): weights (H, d) and biases (H,) on standardised inputs."""
    Xs, mean, std = standardise(X.float())
    N, H, d = Xs.shape
    w = torch.zeros(H, d, device=Xs.device, requires_grad=True)
    b = torch.zeros(H, device=Xs.device, requires_grad=True)
    yf = y.to(Xs.device).float()[:, None].expand(N, H)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = torch.einsum("nhd,hd->nh", Xs, w) + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yf, reduction="sum")
        loss = loss / N + 0.5 * l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach(), mean, std


def probe_accuracy(X, y, w, b, mean, std):
    """Accuracy of each head's probe on (X, y): tensor (H,)."""
    Xs, _, _ = standardise(X.float(), mean, std)
    pred = (torch.einsum("nhd,hd->nh", Xs, w) + b) > 0
    return (pred == y.to(pred.device).bool()[:, None]).float().mean(0)


def mass_mean(X, y):
    """Mean(true) − mean(false), per head: (H, d)."""
    X = X.float()
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def probe_direction(w, std):
    """A probe's weight vector mapped back to raw (unstandardised) activation space."""
    return w / std


def steering(directions, X, heads, alpha):
    """Vectors (H, d) to add to head outputs: α σ_h θ̂_h for the chosen heads, 0 elsewhere."""
    theta = directions / directions.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    sigma = torch.einsum("nhd,hd->nh", X.float(), theta).std(0)
    v = torch.zeros_like(theta)
    v[heads] = alpha * sigma[heads, None] * theta[heads]
    return v


def top_heads(acc, k):
    return torch.topk(acc, k).indices
