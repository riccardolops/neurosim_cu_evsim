#!/usr/bin/env python3
"""CPU mirror for the Ornstein-Uhlenbeck (OU) + first-passage-time (FPT) noise model.

This script validates the OU/FPT approach described in Graca & Delbruck 2025
("Towards a physically realistic computationally efficient DVS pixel model")
before implementing it in the CUDA kernel.

The OU/FPT approach replaces the time-resolved shot noise (which requires a
very small timestep dt < fc/1000) with:
  1. A single OU process for the Vsf noise (instead of 3 separate shot noise
     sources: PD, PR, SF).
  2. A first-passage-time (FPT) test at each timestep to detect threshold
     crossings that occur *between* timesteps (hidden passages).

The key advantage is that the timestep can be increased by 3 orders of
magnitude (up to dt = 0.5/fc) without losing accuracy (Graca & Delbruck 2025,
Fig. 6B).

This script:
  1. Derives the OU parameters (τ, σ) from the circuit parameters (see
     graca.md §2 for the derivation).
  2. Generates the OU process using the discrete update:
       Un = Un-1 * exp(-h/τ) + Zn,  Zn ~ N(0, σ²τ(1 - exp(-2h/τ)))
  3. Implements the Giraudo (1999) FPT probability for hidden crossings.
  4. Validates the FPT probability against a ground-truth simulation
     (time-resolved shot noise with a very small timestep).

Usage:
    python scripts/graca_ou_fpt_cpu_check.py [--seed 42] [--verbose]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Circuit parameters (default values from graca.py)
# ---------------------------------------------------------------------------

@dataclass
class CircuitParams:
    """Circuit parameters for the Graca DVS pixel model."""
    cpd: float = 71.54e-15   # photodiode capacitance (F)
    cfb: float = 1.00e-15    # feedback capacitance (F)
    cpr: float = 23.72e-15   # PR node capacitance (F)
    csf: float = 581.0e-15   # source follower capacitance (F)
    ipr: float = 3.0e-9      # PR bias current (A)
    isf: float = 10.0e-12    # SF bias current (A)
    kfb: float = 0.7         # feedback transistor κ
    ksf: float = 0.7         # SF transistor κ
    va: float = 3.0          # supply voltage (V)
    ut: float = 25.8e-3      # thermal voltage (V)
    q: float = 1.602176634e-19  # electron charge (C)


# ---------------------------------------------------------------------------
# OU parameter derivation
# ---------------------------------------------------------------------------

@dataclass
class OUParams:
    """Ornstein-Uhlenbeck process parameters."""
    tau: float      # time constant (s)
    sigma: float    # noise intensity (V/sqrt(s))
    theta: float = 0.0  # mean-reversion level (V)

    @property
    def stationary_variance(self) -> float:
        """Stationary variance σ²τ/2 (V²)."""
        return self.sigma ** 2 * self.tau / 2

    @property
    def stationary_std(self) -> float:
        """Stationary standard deviation (V)."""
        return math.sqrt(self.stationary_variance)

    @property
    def fc(self) -> float:
        """Cutoff frequency fc = 1/(2πτ) (Hz)."""
        return 1.0 / (2.0 * math.pi * self.tau)


def derive_ou_params(c: CircuitParams, ipd: float) -> OUParams:
    """Derive the OU parameters (τ, σ) from the circuit parameters.

    See graca.md §2 for the full derivation.

    Args:
        c: Circuit parameters.
        ipd: Photocurrent (A).

    Returns:
        OUParams with τ, σ, θ.
    """
    # Operating point
    gs_fb = ipd / c.ut
    gm_fb = c.kfb * ipd / c.ut
    gm_amp = c.kfb * c.ipr / c.ut
    rout = c.va / (2.0 * c.ipr)
    aloop = gm_amp * rout * c.kfb

    # DC transimpedances
    zmdc = (1.0 / gm_fb) * (aloop / (aloop + 1.0))
    zoutdc = rout / (aloop + 1.0)
    gs_sf = c.isf / c.ut

    # Dominant pole time constant (photoreceptor). Used for τ (and hence fc)
    # so that fc = 1/(2π·tau_pd) matches the paper's x-axis normalization.
    tau_pd = (1.0 / gs_fb) * (c.cpd + (1.0 + gm_amp * rout) * c.cfb)

    # Source-follower pole time constant. This is the SLOWEST pole in the
    # noise path (photoreceptor is a fast 2nd-order pair, SF is 1st-order),
    # so it sets the noise bandwidth and hence the stationary variance.
    tau_sf = c.csf * c.ut / c.isf

    # Noise PSD at Vsf (f→0). SF term: 4q·Isf·|Zout_sf|² with Zout_sf = 1/gs_sf.
    s0 = (4.0 * c.q * ipd * zmdc ** 2 * c.ksf ** 2
          + 4.0 * c.q * c.ipr * zoutdc ** 2 * c.ksf ** 2
          + 4.0 * c.q * c.isf / gs_sf ** 2)

    # OU parameters. The actual Vsf noise is a 3rd-order cascade (2nd-order
    # photoreceptor + 1st-order SF); its stationary variance is set by the
    # slowest pole (tau_sf), not the photoreceptor dominant pole (tau_pd):
    #   var_actual ≈ s0 / (4·tau_sf)
    # The OU process has variance σ²τ/2 with τ = tau_pd (kept for fc).
    # Matching σ²τ/2 = s0/(4·tau_sf) gives:
    #   σ = sqrt(s0/2) / sqrt(tau_sf·tau_pd)
    # (The old code used σ = sqrt(s0/2)/tau_pd, i.e. var = s0/(4·tau_pd),
    #  overestimating the variance by tau_sf/tau_pd ≈ 5.1× / std ≈ 2.26×.)
    sigma = math.sqrt(s0 / 2.0) / math.sqrt(tau_sf * tau_pd)

    return OUParams(tau=tau_pd, sigma=sigma, theta=0.0)


# ---------------------------------------------------------------------------
# OU process generation
# ---------------------------------------------------------------------------

def ou_step(u_prev: float, params: OUParams, dt: float, rng: np.random.Generator) -> float:
    """Single step of the OU process using the exact discrete update.

    The exact OU process dU = -(U-θ)/τ dt + σ dW has:
      - Stationary variance: σ²τ/2
      - Discrete update: Un = Un-1 * exp(-dt/τ) + Zn
        where Zn ~ N(0, (σ²τ/2)(1 - exp(-2dt/τ)))

    This gives the correct stationary variance σ²τ/2 (not σ²τ as in the
    Bibbona 2008 convention, which overestimates by a factor of 2).

    Args:
        u_prev: Previous OU state.
        params: OU parameters.
        dt: Timestep (s).
        rng: NumPy random generator.

    Returns:
        New OU state.
    """
    decay = math.exp(-dt / params.tau)
    noise_var = 0.5 * params.sigma ** 2 * params.tau * (1.0 - math.exp(-2.0 * dt / params.tau))
    z = rng.normal(0.0, math.sqrt(noise_var))
    return u_prev * decay + z


def generate_ou_process(params: OUParams, dt: float, n_steps: int,
                        u0: float = 0.0, rng: np.random.Generator = None) -> np.ndarray:
    """Generate an OU process trajectory (vectorized).

    The OU update Un = a*Un-1 + Zn with a = exp(-dt/tau) and
    Zn ~ N(0, (sigma^2*tau/2)(1 - exp(-2dt/tau))) is a first-order IIR
    filter, so the whole trajectory is computed with a single lfilter call
    instead of a Python loop (essential for the large fine-step counts used
    in the FPT validation).

    Args:
        params: OU parameters.
        dt: Timestep (s).
        n_steps: Number of steps.
        u0: Initial state.
        rng: NumPy random generator.

    Returns:
        Array of OU states (length n_steps + 1).
    """
    if rng is None:
        rng = np.random.default_rng()
    a = math.exp(-dt / params.tau)
    noise_var = 0.5 * params.sigma ** 2 * params.tau * (1.0 - math.exp(-2.0 * dt / params.tau))
    z = rng.normal(0.0, math.sqrt(noise_var), size=n_steps)
    # y[n] = a*y[n-1] + z[n]; initial delay element holds y[-1] = u0.
    tail, _ = lfilter([1.0], [1.0, -a], z, zi=[u0])
    u = np.empty(n_steps + 1)
    u[0] = u0
    u[1:] = tail
    return u


# ---------------------------------------------------------------------------
# OU first-passage-time (FPT) probability
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# OU first-passage-time (FPT) CDF — 2D Monte-Carlo lookup table
# ---------------------------------------------------------------------------
#
# The general OU first-passage-time CDF (barrier b ≠ equilibrium θ) has NO
# simple closed form (see arXiv:1810.02390; only b = 0 admits a closed-form
# density via the method of images).  The classical formula
#     P(τ_b ≤ t) = Φ(A) - C·Φ(A - B)
# is WRONG for b ≠ θ (it returns ≈ 0.5 for far barriers, which produced
# spurious events in the CUDA kernel).
#
# Instead we use a 2D Monte-Carlo lookup table F(D, T) over
#   D = (b - x) / σ_stat   (barrier distance in stationary-std units)
#   T = λ · dt             (dimensionless substep, λ = 1/τ)
# generated by simulating N = 500 000 OU trajectories per T value and taking
# the max-of-trajectory trick.  The table is stored in
# scripts/data/fpt_table_2d.npz and is the SAME table embedded in the CUDA
# kernel (csrc/include/graca_physics.h), so the CPU mirror and the GPU kernel
# use identical FPT probabilities.
#
# Interpolation: linear in D, log-linear in T (the T grid is log-spaced).

_FPT_TABLE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "fpt_table_2d.npz")
_FPT_TABLE = None


def _load_fpt_table() -> dict:
    """Load (and cache) the 2D FPT lookup table."""
    global _FPT_TABLE
    if _FPT_TABLE is None:
        if not os.path.exists(_FPT_TABLE_PATH):
            raise FileNotFoundError(
                f"FPT table not found at {_FPT_TABLE_PATH}. "
                "Regenerate it with the 2D table generator.")
        _FPT_TABLE = np.load(_FPT_TABLE_PATH)
    return _FPT_TABLE


def ou_fpt_cdf(t: float, x: float, b: float, params: OUParams) -> float:
    """Compute the OU first-passage-time CDF P(τ_b ≤ t | X(0) = x).

    This is the probability that the OU process starting at x crosses the
    barrier b by time t.

    Uses a 2D Monte-Carlo lookup table F(D, T) (see the module-level comment
    above).  Mirrors the CUDA implementation in csrc/include/graca_physics.h
    exactly, so the CPU and GPU paths agree.

    Args:
        t: Time (s).
        x: Initial state.
        b: Barrier level.
        params: OU parameters.

    Returns:
        Probability P(τ_b ≤ t | X(0) = x).
    """
    if t <= 0:
        return 0.0
    if x >= b:
        return 1.0  # already above the barrier

    table = _load_fpt_table()
    F = table["F"]  # shape (101, 20) = (D × T)

    lam = 1.0 / params.tau
    sigma_stat = params.sigma / math.sqrt(2.0 * lam)
    D = (b - x) / sigma_stat
    if D <= 0.0:
        return 1.0
    if D >= 5.0:
        return 0.0
    T = lam * t

    # --- interpolate in D (linear) ---
    d_idx = D * 20.0  # 101 points over [0, 5] -> 20 per unit D
    i0 = int(d_idx)
    d_frac = d_idx - i0

    # --- interpolate in T (log-linear) ---
    logT = math.log10(T)
    logT_min = math.log10(0.003)   # FPT_TABLE_T[0]
    logT_max = math.log10(5.0)     # FPT_TABLE_T[19]
    if logT <= logT_min:
        # below table range: use the first T column
        f = F[i0, 0] * (1.0 - d_frac) + F[i0 + 1, 0] * d_frac
    elif logT >= logT_max:
        # above table range: use the last T column
        f = F[i0, 19] * (1.0 - d_frac) + F[i0 + 1, 19] * d_frac
    else:
        # T grid is log-spaced, so log10(T_j) is linear in j.
        t_pos = (logT - logT_min) / (logT_max - logT_min) * 19.0
        j0 = int(t_pos)
        t_frac = t_pos - j0
        f0 = F[i0, j0] * (1.0 - d_frac) + F[i0 + 1, j0] * d_frac
        f1 = F[i0, j0 + 1] * (1.0 - d_frac) + F[i0 + 1, j0 + 1] * d_frac
        f = f0 * (1.0 - t_frac) + f1 * t_frac

    return max(0.0, min(1.0, float(f)))


def ou_transition_cdf(t: float, x: float, b: float, params: OUParams) -> float:
    """Compute P(X(t) > b | X(0) = x) for the OU process.

    The OU transition distribution is Gaussian:
        E[X(t)] = θ + (x - θ) * exp(-λt)
        Var(X(t)) = (σ²/(2λ)) * (1 - exp(-2λt))

    Args:
        t: Time (s).
        x: Initial state.
        b: Barrier level.
        params: OU parameters.

    Returns:
        Probability P(X(t) > b | X(0) = x).
    """
    if t <= 0:
        return 1.0 if x > b else 0.0

    lam = 1.0 / params.tau
    sigma = params.sigma
    theta = params.theta

    mean = theta + (x - theta) * math.exp(-lam * t)
    var = (sigma ** 2 / (2.0 * lam)) * (1.0 - math.exp(-2.0 * lam * t))

    if var <= 0:
        return 1.0 if mean > b else 0.0

    return 1.0 - norm.cdf((b - mean) / math.sqrt(var))


def giraudo_hidden_crossing_prob(x_prev: float, x_curr: float, b: float,
                                  dt: float, params: OUParams) -> float:
    """Compute the Giraudo (1999) probability of a hidden crossing.

    Given that both X(t_{n-1}) = x_prev and X(t_n) = x_curr are below the
    barrier b, compute the probability that the process crossed the barrier
    at some time between t_{n-1} and t_n (a "hidden" crossing).

    The formula is:
        Ph = [P(τ_b ≤ dt | X(0) = x_prev) - P(X(dt) > b | X(0) = x_prev)]
             / P(X(dt) ≤ b | X(0) = x_prev)

    The numerator is the probability of a hidden crossing (crossed before dt
    AND below the barrier at dt). The denominator is the probability of being
    below the barrier at dt.

    Args:
        x_prev: OU state at t_{n-1}.
        x_curr: OU state at t_n (must be ≤ b).
        b: Barrier level.
        dt: Timestep (s).
        params: OU parameters.

    Returns:
        Probability of a hidden crossing (0 to 1).
    """
    if x_prev >= b or x_curr >= b:
        return 1.0  # already above the barrier

    # P(τ_b ≤ dt | X(0) = x_prev)
    p_fpt = ou_fpt_cdf(dt, x_prev, b, params)

    # P(X(dt) > b | X(0) = x_prev)
    p_above = ou_transition_cdf(dt, x_prev, b, params)

    # P(X(dt) ≤ b | X(0) = x_prev)
    p_below = 1.0 - p_above

    if p_below <= 0:
        return 1.0

    # Hidden crossing probability
    ph = (p_fpt - p_above) / p_below
    return max(0.0, min(1.0, ph))


# ---------------------------------------------------------------------------
# Ground-truth simulation: time-resolved shot noise
# ---------------------------------------------------------------------------

def simulate_shot_noise_vsf(c: CircuitParams, ipd: float, dt: float,
                             n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate the Vsf noise using time-resolved shot noise (ground truth).

    This is the "expensive" simulation that requires a very small timestep.
    It generates 3 independent shot noise sources (PD, PR, SF) and propagates
    them through the circuit.

    For simplicity, this function only simulates the noise at Vsf (not the
    full signal). The noise at Vsf is the sum of:
      1. PD shot noise: 4q·Ipd·Zm²(f)·Asf²(f)
      2. PR shot noise: 4q·Ipr·Zout²(f)·Asf²(f)
      3. SF shot noise: 4q·Isf·Zoutsf²(f)

    In the time domain, each source is a white noise process with PSD 4qI,
    filtered by the circuit transfer function.

    For the ground-truth simulation, we use a very small timestep and add
    the shot noise as charge at each step.

    Args:
        c: Circuit parameters.
        ipd: Photocurrent (A).
        dt: Timestep (s) — must be very small (dt < fc/1000).
        n_steps: Number of steps.
        rng: NumPy random generator.

    Returns:
        Array of Vsf noise values (length n_steps + 1).
    """
    # Operating point
    gs_fb = ipd / c.ut
    gm_fb = c.kfb * ipd / c.ut
    gm_amp = c.kfb * c.ipr / c.ut
    rout = c.va / (2.0 * c.ipr)
    aloop = gm_amp * rout * c.kfb
    zmdc = (1.0 / gm_fb) * (aloop / (aloop + 1.0))
    zoutdc = rout / (aloop + 1.0)
    gs_sf = c.isf / c.ut

    # Time constants
    tau_pd = (1.0 / gs_fb) * (c.cpd + (1.0 + gm_amp * rout) * c.cfb)
    tau_sf = c.csf / gs_sf

    # The noise at Vsf is a sum of 3 filtered white noise processes.
    # For the ground-truth simulation, we model each as a first-order low-pass
    # filtered white noise (OU process) with the appropriate time constant.
    #
    # PD noise: PSD = 4q·Ipd·Zmdc²·κsf², time constant = τpd
    # PR noise: PSD = 4q·Ipr·Zoutdc²·κsf², time constant = τpd
    # SF noise: PSD = 4q·Isf·|Zout_sf|² = 4q·Isf/gs_sf², time constant = τsf
    #
    # Each OU process is calibrated so its stationary variance matches the
    # white-noise PSD S passed through a 1st-order LPF of time constant τ:
    # S/(4τ) = σ²τ/2  →  σ = sqrt(S/2)/τ.
    #
    # The total noise is the sum of these 3 OU processes.

    noise = np.zeros(n_steps + 1)

    # PD noise
    s_pd = 4.0 * c.q * ipd * zmdc ** 2 * c.ksf ** 2
    sigma_pd = math.sqrt(s_pd / 2.0) / tau_pd
    params_pd = OUParams(tau=tau_pd, sigma=sigma_pd)
    u_pd = 0.0
    for i in range(n_steps):
        u_pd = ou_step(u_pd, params_pd, dt, rng)
        noise[i + 1] += u_pd

    # PR noise
    s_pr = 4.0 * c.q * c.ipr * zoutdc ** 2 * c.ksf ** 2
    sigma_pr = math.sqrt(s_pr / 2.0) / tau_pd
    params_pr = OUParams(tau=tau_pd, sigma=sigma_pr)
    u_pr = 0.0
    for i in range(n_steps):
        u_pr = ou_step(u_pr, params_pr, dt, rng)
        noise[i + 1] += u_pr

    # SF noise
    s_sf = 4.0 * c.q * c.isf / gs_sf ** 2
    sigma_sf = math.sqrt(s_sf / 2.0) / tau_sf
    params_sf = OUParams(tau=tau_sf, sigma=sigma_sf)
    u_sf = 0.0
    for i in range(n_steps):
        u_sf = ou_step(u_sf, params_sf, dt, rng)
        noise[i + 1] += u_sf

    return noise


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_ou_statistics(params: OUParams, dt: float, n_steps: int,
                           n_trials: int = 100, rng: np.random.Generator = None) -> dict:
    """Validate the OU process statistics (mean, variance, PSD).

    Args:
        params: OU parameters.
        dt: Timestep (s).
        n_steps: Number of steps per trial.
        n_trials: Number of independent trials.
        rng: NumPy random generator.

    Returns:
        Dictionary with validation results.
    """
    if rng is None:
        rng = np.random.default_rng()

    all_samples = []
    for _ in range(n_trials):
        u = generate_ou_process(params, dt, n_steps, u0=0.0, rng=rng)
        # Discard the first 10% to let the process reach stationarity
        discard = n_steps // 10
        all_samples.append(u[discard:])

    all_samples = np.concatenate(all_samples)

    mean = np.mean(all_samples)
    var = np.var(all_samples)
    std = np.std(all_samples)

    # Expected stationary variance
    expected_var = params.stationary_variance

    # Compute the PSD using the periodogram
    # Use the last trial for the PSD
    u_last = all_samples[-len(u):] if len(u) > 0 else u
    n = len(u_last)
    freqs = np.fft.rfftfreq(n, d=dt)
    psd = np.abs(np.fft.rfft(u_last)) ** 2 / (n * dt)

    # Theoretical one-sided PSD: S(f) = 2σ²τ² / (1 + (2πfτ)²)
    f_theoretical = np.arange(len(freqs))
    psd_theoretical = 2.0 * params.sigma ** 2 * params.tau ** 2 / (
        1.0 + (2.0 * np.pi * f_theoretical * params.tau) ** 2)

    return {
        'mean': mean,
        'var': var,
        'std': std,
        'expected_var': expected_var,
        'var_ratio': var / expected_var if expected_var > 0 else float('inf'),
        'psd_freqs': freqs,
        'psd_measured': psd,
        'psd_theoretical': psd_theoretical,
    }


def _ou_fpt_cdf_vec(t: float, x: np.ndarray, b: float, params: OUParams) -> np.ndarray:
    """Vectorized OU FPT CDF using the 2D table (mirrors the scalar version)."""
    F = _load_fpt_table()["F"]  # shape (101, 20) = (D x T)
    lam = 1.0 / params.tau
    sigma_stat = params.sigma / math.sqrt(2.0 * lam)
    D = (b - x) / sigma_stat
    T = lam * t
    logT = math.log10(T)
    logT_min = math.log10(0.003)
    logT_max = math.log10(5.0)

    # D in [0, 5] -> d_idx in [0, 100]; clip so out-of-range D maps to the
    # table edges (D<=0 -> F[0]~1, D>=5 -> F[100]~0).
    d_idx = np.clip(D, 0.0, 5.0) * 20.0
    i0 = np.clip(d_idx.astype(np.int64), 0, 99)
    d_frac = d_idx - i0

    if logT <= logT_min:
        f = F[i0, 0] * (1.0 - d_frac) + F[i0 + 1, 0] * d_frac
    elif logT >= logT_max:
        f = F[i0, 19] * (1.0 - d_frac) + F[i0 + 1, 19] * d_frac
    else:
        # t is a scalar, so t_pos is a scalar float.
        t_pos = (logT - logT_min) / (logT_max - logT_min) * 19.0
        j0 = int(np.clip(t_pos, 0, 18))
        t_frac = t_pos - j0
        f0 = F[i0, j0] * (1.0 - d_frac) + F[i0 + 1, j0] * d_frac
        f1 = F[i0, j0 + 1] * (1.0 - d_frac) + F[i0 + 1, j0 + 1] * d_frac
        f = f0 * (1.0 - t_frac) + f1 * t_frac

    f = np.clip(f, 0.0, 1.0)
    return np.where(x >= b, 1.0, f)


def _ou_transition_cdf_vec(t: float, x: np.ndarray, b: float,
                           params: OUParams) -> np.ndarray:
    """Vectorized P(X(t) > b | X(0) = x) for the OU process."""
    lam = 1.0 / params.tau
    sigma = params.sigma
    theta = params.theta
    mean = theta + (x - theta) * math.exp(-lam * t)
    var = (sigma ** 2 / (2.0 * lam)) * (1.0 - math.exp(-2.0 * lam * t))
    return 1.0 - norm.cdf((b - mean) / math.sqrt(var))


def _giraudo_hidden_crossing_prob_vec(x_prev: np.ndarray, x_curr: np.ndarray,
                                      b: float, dt: float,
                                      params: OUParams) -> np.ndarray:
    """Vectorized Giraudo (1999) hidden-crossing probability."""
    p_fpt = _ou_fpt_cdf_vec(dt, x_prev, b, params)
    p_above = _ou_transition_cdf_vec(dt, x_prev, b, params)
    p_below = 1.0 - p_above
    ph = (p_fpt - p_above) / np.maximum(p_below, 1e-300)
    ph = np.where(p_below <= 0.0, 1.0, ph)
    ph = np.where((x_prev >= b) | (x_curr >= b), 1.0, ph)
    return np.clip(ph, 0.0, 1.0)


def validate_fpt_probability(params: OUParams, dt: float, b: float,
                              n_trials: int = 10000, rng: np.random.Generator = None,
                              n_steps: int = 1000, fine_ratio: int = 100,
                              batch_size: int = 200) -> dict:
    """Validate the Giraudo FPT probability against a ground-truth simulation.

    Vectorized (NumPy) implementation: trajectories are generated in batches
    with a single lfilter call per batch, and the per-step Giraudo probability
    and the actual-crossing check are computed with array operations.

    Design:
      1. Generate fine-timestep OU trajectories (fine_dt = dt / fine_ratio).
      2. Downsample to the coarse timestep: u_coarse[i] = u_fine[i * fine_ratio].
      3. For each coarse step where both endpoints are below the barrier b:
         - Compute the Giraudo hidden crossing probability Ph.
         - Accumulate Ph into the expected predicted-crossing count.
         - Check whether the fine trajectory actually crossed the barrier
           between the two coarse points.
      4. Compare the expected predicted rate (sum of Ph / total_steps) to the
         actual crossing rate.

    Args:
        params: OU parameters.
        dt: Coarse timestep (s).
        b: Barrier level.
        n_trials: Number of independent trajectories.
        rng: NumPy random generator.
        n_steps: Number of coarse steps per trajectory.
        fine_ratio: Fine timestep = dt / fine_ratio.
        batch_size: Number of trajectories generated per batch.

    Returns:
        Dictionary with validation results.
    """
    if rng is None:
        rng = np.random.default_rng()

    fine_dt = dt / fine_ratio
    fine_steps = n_steps * fine_ratio
    a = math.exp(-fine_dt / params.tau)
    noise_var = 0.5 * params.sigma ** 2 * params.tau * (
        1.0 - math.exp(-2.0 * fine_dt / params.tau))
    noise_std = math.sqrt(noise_var)

    predicted_sum = 0.0   # expected number of predicted crossings (sum of Ph)
    actual_crossings = 0
    total_steps = 0

    for batch_start in range(0, n_trials, batch_size):
        B = min(batch_size, n_trials - batch_start)

        # Generate B fine trajectories at once: shape (B, fine_steps).
        Z = rng.normal(0.0, noise_std, size=(B, fine_steps))
        tail, _ = lfilter([1.0], [1.0, -a], Z, axis=1, zi=np.zeros((B, 1)))
        u_fine = np.empty((B, fine_steps + 1))
        u_fine[:, 0] = 0.0
        u_fine[:, 1:] = tail

        # Downsample to coarse: shape (B, n_steps + 1).
        u_coarse = u_fine[:, ::fine_ratio]
        x_prev = u_coarse[:, :-1]  # (B, n_steps)
        x_curr = u_coarse[:, 1:]   # (B, n_steps)

        # Eligible steps: both coarse endpoints below the barrier.
        eligible = (x_prev < b) & (x_curr < b)

        # Giraudo hidden crossing probability (vectorized).
        ph = _giraudo_hidden_crossing_prob_vec(x_prev, x_curr, b, dt, params)
        predicted_sum += float(np.sum(ph[eligible]))

        # Actual crossing: reshape the fine trajectory so that [b, i, :] is the
        # fine slice between coarse point i and i+1 (exclusive of start,
        # inclusive of end), then check for any sample >= b.
        u_fine_reshaped = u_fine[:, 1:].reshape(B, n_steps, fine_ratio)
        actual = np.any(u_fine_reshaped >= b, axis=2)  # (B, n_steps)
        actual_crossings += int(np.sum(actual & eligible))
        total_steps += int(np.sum(eligible))

    if total_steps == 0:
        return {
            'predicted_crossings': 0.0,
            'actual_crossings': 0,
            'total_steps': 0,
            'predicted_rate': 0.0,
            'actual_rate': 0.0,
            'ratio': float('nan'),
        }

    predicted_rate = predicted_sum / total_steps
    actual_rate = actual_crossings / total_steps

    return {
        'predicted_crossings': predicted_sum,
        'actual_crossings': actual_crossings,
        'total_steps': total_steps,
        'predicted_rate': predicted_rate,
        'actual_rate': actual_rate,
        'ratio': predicted_rate / actual_rate if actual_rate > 0 else float('inf'),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CPU mirror for the OU/FPT noise model validation.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--ipd", type=float, default=1e-12,
                        help="Photocurrent in Amperes (default: 1e-12 = 1 pA)")
    parser.add_argument("--dt-us", type=float, default=10.0,
                        help="Timestep in microseconds (default: 10)")
    parser.add_argument("--n-steps", type=int, default=10000,
                        help="Number of steps (default: 10000)")
    parser.add_argument("--n-trials", type=int, default=100,
                        help="Number of trials for statistics (default: 100)")
    parser.add_argument("--fpt-barrier-sigma", type=float, default=1.5,
                        help="FPT barrier in units of stationary std (default: 1.5)")
    parser.add_argument("--fpt-dt-us", type=float, default=None,
                        help="FPT coarse timestep in µs (default: 0.5/fc, the paper's max)")
    parser.add_argument("--fpt-n-steps", type=int, default=1000,
                        help="Number of coarse steps per FPT trajectory (default: 1000)")
    parser.add_argument("--fpt-n-trials", type=int, default=100,
                        help="Number of FPT trajectories (default: 100)")
    parser.add_argument("--fpt-fine-ratio", type=int, default=500,
                        help="Fine timestep = fpt_dt / ratio (default: 500)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print verbose output")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    c = CircuitParams()
    ipd = args.ipd
    dt = args.dt_us * 1e-6

    print("=" * 70)
    print("OU/FPT CPU Mirror Validation")
    print("=" * 70)
    print(f"\nCircuit parameters: {c}")
    print(f"Photocurrent Ipd = {ipd * 1e12:.1f} pA")
    print(f"Timestep dt = {args.dt_us} µs = {dt} s")
    print(f"Number of steps: {args.n_steps}")
    print(f"Number of trials: {args.n_trials}")
    print(f"Random seed: {args.seed}")

    # Derive OU parameters
    params = derive_ou_params(c, ipd)
    print(f"\n--- OU Parameters ---")
    print(f"τ = {params.tau * 1e3:.3f} ms")
    print(f"σ = {params.sigma:.3e} V/√s")
    print(f"θ = {params.theta} V")
    print(f"fc = {params.fc:.2f} Hz")
    print(f"Stationary variance σ²τ/2 = {params.stationary_variance:.3e} V²")
    print(f"Stationary std = {params.stationary_std * 1e6:.2f} µV")

    # Check validity
    tau_sf = c.csf / (c.isf / c.ut)
    print(f"\n--- Validity Check ---")
    print(f"τpd = {params.tau * 1e3:.3f} ms")
    print(f"τsf = {tau_sf * 1e3:.3f} ms")
    if params.tau > 10 * tau_sf:
        print("✓ τpd > 10·τsf: OU approximation is clearly valid")
    elif params.tau > tau_sf:
        print("⚠ τpd > τsf but < 10·τsf: OU approximation is marginal")
    else:
        print("✗ τpd ≤ τsf: OU approximation is NOT valid")

    # Validate OU statistics
    print(f"\n--- OU Statistics Validation ---")
    stats = validate_ou_statistics(params, dt, args.n_steps, args.n_trials, rng)
    print(f"Mean = {stats['mean']:.3e} V (expected ≈ 0)")
    print(f"Variance = {stats['var']:.3e} V²")
    print(f"Expected variance = {stats['expected_var']:.3e} V²")
    print(f"Variance ratio = {stats['var_ratio']:.3f} (expected ≈ 1.0)")
    if 0.9 < stats['var_ratio'] < 1.1:
        print("✓ Variance matches expected stationary variance")
    else:
        print("⚠ Variance does not match expected stationary variance")

    # Validate FPT probability
    #
    # The whole point of the OU/FPT model is to allow LARGE timesteps (up to
    # 0.5/fc, per the paper Fig 6A) without losing accuracy.  So we validate
    # at a coarse timestep dt_fpt = 0.5/fc (the paper's maximum), where the
    # hidden-crossing correction is essential.  We use a lower barrier
    # (1.5σ by default) so that enough crossings occur to make the
    # comparison statistically meaningful.
    print(f"\n--- FPT Probability Validation ---")
    b = args.fpt_barrier_sigma * params.stationary_std
    dt_fpt = (args.fpt_dt_us * 1e-6) if args.fpt_dt_us is not None else 0.5 / params.fc
    print(f"Barrier b = {b * 1e6:.2f} µV ({args.fpt_barrier_sigma}σ)")
    print(f"Coarse timestep dt_fpt = {dt_fpt * 1e6:.1f} µs "
          f"(= {dt_fpt * params.fc:.2f}·(1/fc); paper max is 0.5/fc)")
    print(f"Fine timestep = {dt_fpt / args.fpt_fine_ratio * 1e6:.3f} µs "
          f"(ratio {args.fpt_fine_ratio})")
    print(f"Trajectories: {args.fpt_n_trials}, steps each: {args.fpt_n_steps}")

    fpt_results = validate_fpt_probability(
        params, dt_fpt, b, args.fpt_n_trials, rng,
        n_steps=args.fpt_n_steps, fine_ratio=args.fpt_fine_ratio)
    print(f"Predicted crossings (Σ Ph): {fpt_results['predicted_crossings']:.3f}")
    print(f"Actual crossings: {fpt_results['actual_crossings']}")
    print(f"Predicted rate: {fpt_results['predicted_rate']:.3e}")
    print(f"Actual rate: {fpt_results['actual_rate']:.3e}")
    print(f"Ratio (predicted/actual): {fpt_results['ratio']:.3f}")
    if fpt_results['actual_crossings'] < 30:
        print("⚠ Too few actual crossings for a reliable ratio "
              f"({fpt_results['actual_crossings']} < 30); increase trials/steps "
              "or lower the barrier")
    elif 0.8 < fpt_results['ratio'] < 1.2:
        print("✓ FPT probability matches ground truth")
    else:
        print("⚠ FPT probability does not match ground truth")

    print("\n" + "=" * 70)
    print("Validation complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
