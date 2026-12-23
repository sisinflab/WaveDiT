"""ODE integrators for flow-matching sampling.

The flow is integrated from ``t=0`` (noise) to ``t=1`` (data) given a velocity
field ``velocity_fn(t, z) -> dz/dt``. The velocity function owns its own autograd
context (Morpheus guidance differentiates through the uncertainty network), so the
integrators here are plain tensor arithmetic.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from tqdm import tqdm

VelocityFn = Callable[[float, torch.Tensor], torch.Tensor]

DEFAULT_MULTISTEP_EVALS = 13


def logit_grid(steps: int, lo: float = -6.0, hi: float = 5.0) -> list[float]:
    """Time grid uniform in log-SNR: 0, then ``steps - 1`` times with logit(t) equally spaced in [lo, hi], then 1.

    A pattern that spans many coefficients (brain size, intensity) has a large variance c and is decided at
    t = 1 / (1 + sqrt(c)), close to pure noise: a uniform grid jumps over it and the samples lose that variability."""
    if steps < 3:
        raise ValueError(f"logit_grid needs at least 3 steps, got {steps}")
    x = [lo + (hi - lo) * i / (steps - 2) for i in range(steps - 1)]
    return [0.0] + [1.0 / (1.0 + math.exp(-v)) for v in x] + [1.0]


def integrate_ode(velocity_fn: VelocityFn, z0: torch.Tensor, num_steps: int, sampler: str = "heun") -> torch.Tensor:
    """Integrate the probability-flow ODE from ``z0`` to the data in ``num_steps`` steps.

    ``sampler`` is ``"multistep"`` (second order, one evaluation per step, log-SNR grid, see ``integrate_multistep``),
    or, on uniform steps, ``"euler"`` (first order) or ``"heun"`` (second-order trapezoidal).
    """
    sampler = sampler.lower()
    if sampler == "multistep":
        return integrate_multistep(velocity_fn, z0, logit_grid(num_steps))
    if sampler not in ("heun", "euler"):
        raise ValueError(f"Unsupported sampler '{sampler}'. Choose 'multistep', 'heun' or 'euler'.")

    dt = 1.0 / num_steps
    z = z0
    for i in tqdm(range(num_steps), desc=f"WaveDiT {sampler.title()} sampling", leave=False):
        t = i * dt
        d_cur = velocity_fn(t, z)
        if sampler == "euler":
            z = z + dt * d_cur
        else:  # heun: correct with the slope at the tentative Euler endpoint
            z_euler = z + dt * d_cur
            if i < num_steps - 1:
                d_next = velocity_fn(t + dt, z_euler)
                z = z + (dt / 2.0) * (d_cur + d_next)
            else:
                z = z_euler
    return z


def integrate_multistep(velocity_fn: VelocityFn, z0: torch.Tensor, grid: list[float]) -> torch.Tensor:
    """Second-order multistep solver in the clean estimate and log-SNR (DPM-Solver++(2M), arXiv:2211.01095, written for
    z_t = (1 - t) eps + t x): one network evaluation per step.

    x1_hat = z + (1 - t) v;  z_s = a z_t + (s - a t) D with a = (1 - s) / (1 - t) and
    D = x1_hat + (x1_hat - previous x1_hat) * h / (2 h_previous), h = step in log(t / (1 - t)). The first step (from t = 0) is first
    order and the last one returns the clean estimate."""
    def lam(t: float) -> float:
        return math.log(t / (1.0 - t))

    z, previous = z0, None
    for i in tqdm(range(len(grid) - 1), desc="WaveDiT multistep sampling", leave=False):
        t, s = grid[i], grid[i + 1]
        x1_hat = z + (1.0 - t) * velocity_fn(t, z)
        if s >= 1.0:
            return x1_hat
        d = x1_hat
        if previous is not None and grid[i - 1] > 0.0:
            d = x1_hat + (x1_hat - previous) * ((lam(s) - lam(t)) / (2.0 * (lam(t) - lam(grid[i - 1]))))
        a = (1.0 - s) / (1.0 - t)
        z = a * z + (s - a * t) * d
        previous = x1_hat
    return z
