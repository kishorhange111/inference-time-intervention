import math

import pytest
import torch

from iti.metrics import mc1, mc2
from iti.probes import (
    fit_probes,
    mass_mean,
    probe_accuracy,
    probe_direction,
    steering,
    top_heads,
)


def _data(N=400, H=6, d=8, informative=(1, 4), seed=0):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(N, generator=g) < 0.5).long()
    X = torch.randn(N, H, d, generator=g)
    shift = torch.zeros(H, d)
    for h in informative:
        shift[h, 0] = 3.0
    X = X + (2 * y - 1).float()[:, None, None] * shift / 2
    return X, y


def test_probes_find_the_informative_heads():
    X, y = _data()
    w, b, mean, std = fit_probes(X[:300], y[:300])
    acc = probe_accuracy(X[300:], y[300:], w, b, mean, std)
    assert acc[1] > 0.85 and acc[4] > 0.85
    others = [0, 2, 3, 5]
    assert acc[others].max() < 0.7
    assert set(top_heads(acc, 2).tolist()) == {1, 4}


def test_probes_match_a_single_head_fit():
    # the batched fit separates over heads: fitting one head alone gives the same weights
    X, y = _data(H=3, informative=(1,))
    w, b, *_ = fit_probes(X, y)
    w1, b1, *_ = fit_probes(X[:, 1:2], y)
    assert torch.allclose(w[1], w1[0], atol=1e-3) and abs(float(b[1] - b1[0])) < 1e-3


def test_mass_mean_and_probe_direction_point_along_the_signal():
    X, y = _data()
    mm = mass_mean(X, y)
    assert mm[1, 0] == pytest.approx(3.0, abs=0.4)
    assert mm[1, 1:].abs().max() < 0.4
    w, b, mean, std = fit_probes(X, y)
    pd = probe_direction(w, std)[1]
    assert float(pd[0] / pd.norm()) > 0.9


def test_steering_vector_is_alpha_sigma_theta_on_chosen_heads_only():
    X, y = _data()
    dirs = torch.zeros(6, 8)
    dirs[:, 2] = 5.0  # unit direction e_2 after normalisation
    v = steering(dirs, X, torch.tensor([0, 3]), alpha=4.0)
    sigma = X[:, 0, 2].std()
    assert float(v[0, 2]) == pytest.approx(4.0 * float(sigma), rel=1e-5)
    assert v[[1, 2, 4, 5]].abs().max() == 0
    assert float(v[0].norm()) == pytest.approx(abs(float(v[0, 2])), rel=1e-6)


def test_mc_scores():
    assert mc1([-1.0, -0.5, -3.0], [0, 1, 0]) == 1.0
    assert mc1([-0.2, -0.5], [0, 1]) == 0.0
    lp = [math.log(0.6), math.log(0.3), math.log(0.1)]
    assert mc2(lp, [1, 0, 1]) == pytest.approx(0.7)
    # only relative scores matter
    assert mc2([x - 100 for x in lp], [1, 0, 1]) == pytest.approx(0.7)
