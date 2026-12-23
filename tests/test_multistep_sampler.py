"""Multistep sampler: exactness on Gaussian modes. Run from the repo root: pytest tests/test_multistep_sampler.py"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wavedit.models.sampling import integrate_ode, logit_grid


def _velocity(c):
    """Exact velocity of x ~ N(0, c) along z_t = (1 - t) eps + t x."""
    def v(t, z):
        return z * (t * c - (1 - t)) / (t * t * c + (1 - t) ** 2)
    return v


def _std_ratio(c, sampler, steps):
    z0 = torch.ones(1, dtype=torch.float64)          # the flow is linear: the final value is the std
    return float(integrate_ode(_velocity(c), z0, steps, sampler)) / math.sqrt(c)


@pytest.mark.parametrize("c", [1e-2, 0.1, 1.0, 30.0, 1e3, 1e4])
def test_multistep_keeps_the_variance_of_every_mode(c):
    assert abs(_std_ratio(c, "multistep", 13) - 1) < 0.06
    assert abs(_std_ratio(c, "multistep", 19) - 1) < 0.03


def test_uniform_heun_loses_the_dominant_modes():
    assert _std_ratio(1e4, "heun", 10) < 0.2


def test_logit_grid():
    for n in (5, 13, 19):
        g = logit_grid(n)
        assert len(g) == n + 1 and g[0] == 0.0 and g[-1] == 1.0
        assert all(a < b for a, b in zip(g, g[1:]))
    with pytest.raises(ValueError):
        logit_grid(2)
