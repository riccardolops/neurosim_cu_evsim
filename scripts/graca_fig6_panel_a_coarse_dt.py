#!/usr/bin/env python3
"""Reproduce the two COARSE-TIMESTEP curves of Fig. 6A in Graca & Delbruck 2025
("Towards a physically realistic computationally efficient DVS pixel model").

Both curves use dt = 0.5/fc (the coarse timestep the paper studies) and a single
1x1 pixel, ipd = 1e-11 A, thresholds N = 3.0 ... 6.5 sigma.  Two configurations:

  * "endpoint"   : stochastic_events=False, add_noise=True
                   -> time-resolved shot noise (PD/PR/SF) but endpoint-only
                      event detection.  This is the paper's "0.5/fc WITHOUT
                      stochastic event generation optimization" curve: it
                      SEVERELY UNDERESTIMATES the rate because a crossing that
                      happens and reverses within one 0.5/fc step is invisible.

  * "stochastic" : stochastic_events=True
                   -> the kernel's OU/FPT path (single OU process for the Vsf
                      noise + Giraudo hidden-crossing test).  This is the paper's
                      "0.5/fc WITH stochastic event generation optimization"
                      curve: it recovers the crossings hidden inside the step.

NOTE on the stochastic curve: the kernel's C++ `derive_ou_params` calibrates the
OU stationary variance as s0/(4*tau_pd) (white noise through a 1st-order LPF of
time constant tau_pd = 292 us).  The true multi-pole noise variance is
s0/(4*tau_sf) with tau_sf = 1499 us (the slow SF pole sets the bandwidth), so the
kernel's OU overestimates the noise std by sqrt(tau_sf/tau_pd) ~ 2.26x.  The
stochastic curve therefore sits ABOVE the fine-dt ground-truth orange curve.
This is a property of the kernel's OU model (see graca.md §8.5); the kernel is
not modified.

Chunking: with dt = 0.5/fc ~ 918 us, one substep is already ~0.92 s of simulated
time, so the finest measurement granularity is one substep.  The chunk size is
DECOUPLED from the kernel's 1e6-substep limit: we use CHUNK_SUBSTEPS (default
1000) substeps per forward() call (~0.92 s) so the adaptive measurement can stop
as soon as enough events are collected.  The kernel constraint is n_steps <= 1e6
PER CALL, not that you must use 1e6.

Usage:
    python scripts/graca_fig6_panel_a_coarse_dt.py --bench          # calibrate
    python scripts/graca_fig6_panel_a_coarse_dt.py                  # both curves
    python scripts/graca_fig6_panel_a_coarse_dt.py --config endpoint
    python scripts/graca_fig6_panel_a_coarse_dt.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from graca_ou_fpt_cpu_check import CircuitParams, derive_ou_params  # noqa: E402

from neurosim_cu_esim import GracaDVSSimulator  # noqa: E402

# ---------------------------------------------------------------------------
# Fixed setup (paper Fig. 6A, coarse-timestep curves)
# ---------------------------------------------------------------------------
IPD = 1e-11                 # background photocurrent (A) = 10 pA
DT_REL = 0.5                # dt = 0.5 / fc
THRESHOLDS_SIGMA = [3.0 + 0.25 * i for i in range(15)]   # 3.0 ... 6.5 (15 points)
PRE_ROLL_TAU = 10.0         # pre-roll = 10 * tau
MIN_EVENTS = 30             # stop a point once this many events are collected
CHUNK_SUBSTEPS = 1000       # substeps per forward() call (decoupled from 1e6)
MAX_EVENTS_PER_BLOCK = 100_000
BENCH_S = 50.0              # benchmark duration (simulated seconds) at 3 sigma

# Per-config max-duration cap at 3 sigma (s simulated), tapered 10x per 3.5 sigma.
# Endpoint-only rates are far below the fine-dt ground truth (crossings hidden
# inside a 0.5/fc step), so it needs a generous cap.  Stochastic rates are high
# (close to / above ground truth), so a modest cap suffices.
CAP_S = {"endpoint": 500.0, "stochastic": 100.0}
FLOOR_S = {"endpoint": 50.0, "stochastic": 10.0}

CONFIGS = {
    "endpoint":   {"stochastic": False, "label": "timestep: 0.5/fc\n(without stochastic event\ngeneration optimization)"},
    "stochastic": {"stochastic": True,  "label": "timestep: 0.5/fc\n(with stochastic event\ngeneration optimization)"},
}


def max_duration_s(n_sigma: float, config: str, cap_s: float) -> float:
    """Per-point max simulated duration: front-loaded, 10x taper per 3.5 sigma."""
    cap = cap_s if cap_s is not None else CAP_S[config]
    floor = FLOOR_S[config]
    dur = cap * (10.0 ** (-(n_sigma - 3.0) / 3.5))
    return max(floor, dur)


def run_point(n_sigma: float, ct: float, dt_us: float, chunk_us: float,
              max_dur_s: float, ipd: float, pre_roll_us: float, seed: int,
              device: str, stochastic: bool, verbose: bool = True) -> dict:
    """Simulate one threshold point: pre-roll + adaptive measurement."""
    sim = GracaDVSSimulator(
        width=1, height=1,
        dt_us=dt_us,
        add_noise=True,
        stochastic_events=stochastic,
        contrast_threshold=ct,
        refractory_us=100.0,
        max_events=MAX_EVENTS_PER_BLOCK,
        seed=seed,
        device=device,
    )
    img = torch.full((1, 1), ipd, dtype=torch.float64, device=device)

    # --- pre-roll: 10*tau of background so the noise reaches stationarity ---
    t_us = 0
    sim.forward(img, 0)
    n_pre = max(1, int(math.ceil(pre_roll_us / chunk_us)))
    for _ in range(n_pre):
        t_us += chunk_us
        sim.forward(img, t_us)

    # --- adaptive measurement: one chunk per iteration ---
    n_events = 0
    n_on = 0
    n_off = 0
    saturated = False
    t0 = time.time()
    n_iter = 0
    t_meas_start = t_us
    max_meas_us = max_dur_s * 1e6
    while (t_us - t_meas_start) < max_meas_us and n_events < MIN_EVENTS:
        t_us += chunk_us
        ev = sim.forward(img, t_us)
        if ev is not None:
            n = int(ev.x.numel())
            n_events += n
            n_on += int((ev.p == 1).sum())
            n_off += int((ev.p == 0).sum())
            if n >= MAX_EVENTS_PER_BLOCK:
                saturated = True
        n_iter += 1
        if verbose and n_iter % 20 == 0:
            measured_s = (t_us - t_meas_start) / 1e6
            rate = n_events / measured_s if measured_s > 0 else 0.0
            print(f"    [{n_sigma:.2f} sigma] {n_iter} chunks: "
                  f"{n_events} events in {measured_s:.1f} s "
                  f"(rate ~ {rate:.4g} Hz)", flush=True)
    measured_s = (t_us - t_meas_start) / 1e6
    wall = time.time() - t0
    rate = n_events / measured_s if measured_s > 0 else 0.0
    return {
        "n_sigma": n_sigma,
        "contrast_threshold": ct,
        "n_events": n_events,
        "n_on": n_on,
        "n_off": n_off,
        "measured_s": measured_s,
        "event_rate": rate,
        "wall_s": wall,
        "saturated": saturated,
    }


def fit_gaussian(xs: np.ndarray, ys: np.ndarray):
    """Least-squares fit of log(y) = log(A) - (x-mu)^2/(2*sg^2)."""
    A = np.column_stack([np.ones_like(xs), xs, xs ** 2])
    b = np.log(ys)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c0, c1, c2 = sol
    sg = math.sqrt(-1.0 / c2)
    mu = -c1 / (2.0 * c2)
    Aamp = math.exp(c0 - c1 ** 2 / (4.0 * c2))
    return Aamp, mu, sg


def load_csv(path: str):
    """Load a results CSV -> list of (n_sigma, rate_over_fc) for positive rates."""
    if not os.path.exists(path):
        return None
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            rate = float(row["event_rate_over_fc"])
            if rate > 0:
                xs.append(float(row["n_sigma"]))
                ys.append(rate)
    return (np.array(xs), np.array(ys)) if xs else None


def sweep_config(config: str, dt_us: float, chunk_us: float, ipd: float,
                 pre_roll_us: float, scale: float, fc: float, seed: int,
                 device: str, out_dir: str, cap_s: float, quick: bool) -> list:
    """Run the full 15-point sweep for one configuration; save its CSV."""
    stoch = CONFIGS[config]["stochastic"]
    if quick:
        cap_s = min(cap_s, 20.0)
    csv_name = f"fig6_panel_a_dt0.5_{config}.csv"

    print(f"\n{'=' * 78}")
    print(f"Config: {config}  (stochastic_events={stoch})")
    print(f"{'=' * 78}")

    plan = []
    for n in THRESHOLDS_SIGMA:
        ct = n * sigma_stat_global / scale
        md = max_duration_s(n, config, cap_s)
        plan.append((n, ct, md))
        print(f"  N={n:.2f} sigma: ct={ct:.5f}  max_dur={md:.0f} s")
    total_sim_s = sum(md for _, _, md in plan)
    print(f"  Worst-case total simulated time: {total_sim_s:.0f} s "
          f"({total_sim_s / (chunk_us / 1e6):.0f} chunks of {chunk_us / 1e6:.2f} s)")

    results = []
    for i, (n, ct, md) in enumerate(plan):
        print(f"[{i + 1}/{len(plan)}] N = {n:.2f} sigma "
              f"(ct = {ct:.5f}, max {md:.0f} s simulated)", flush=True)
        r = run_point(n, ct, dt_us, chunk_us, md, ipd, pre_roll_us,
                      seed + i, device, stoch)
        results.append(r)
        print(f"    -> {r['n_events']} events (ON={r['n_on']}, OFF={r['n_off']}) "
              f"in {r['measured_s']:.1f} s simulated "
              f"(wall {r['wall_s']:.1f} s)"
              + ("  [WARNING: event buffer saturated]" if r["saturated"] else ""),
              flush=True)

    # --- table ---
    print(f"\n{'N (sigma)':>10} {'ct':>10} {'n_events':>10} {'dur (s)':>10} "
          f"{'rate (Hz)':>12} {'rate/fc':>12}")
    for r in results:
        print(f"{r['n_sigma']:>10.2f} {r['contrast_threshold']:>10.5f} "
              f"{r['n_events']:>10d} {r['measured_s']:>10.1f} "
              f"{r['event_rate']:>12.4e} {r['event_rate'] / fc:>12.4e}")

    csv_path = os.path.join(out_dir, csv_name)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_sigma", "contrast_threshold", "n_events", "n_on", "n_off",
                    "measured_s", "event_rate_hz", "event_rate_over_fc",
                    "wall_s", "saturated"])
        for r in results:
            w.writerow([f"{r['n_sigma']:.2f}", f"{r['contrast_threshold']:.6f}",
                        r["n_events"], r["n_on"], r["n_off"],
                        f"{r['measured_s']:.1f}", f"{r['event_rate']:.6e}",
                        f"{r['event_rate'] / fc:.6e}", f"{r['wall_s']:.1f}",
                        int(r["saturated"])])
    print(f"Saved CSV: {csv_path}")
    return results


def make_combined_plot(out_dir: str, fc: float, sigma_stat: float, ipd: float):
    """Combined 3-curve log-log plot: fine-dt orange + two coarse-dt curves."""
    orange = load_csv(os.path.join(out_dir, "fig6_panel_a_orange.csv"))
    endpoint = load_csv(os.path.join(out_dir, "fig6_panel_a_dt0.5_endpoint.csv"))
    stochastic = load_csv(os.path.join(out_dir, "fig6_panel_a_dt0.5_stochastic.csv"))

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    if orange is not None:
        ax.loglog(orange[0], orange[1], "o-", color="tab:orange", lw=1.5, ms=6,
                  label="timestep: 1e-5/fc\n(ground truth, endpoint only)")
    if endpoint is not None:
        ax.loglog(endpoint[0], endpoint[1], "s--", color="tab:blue", lw=1.5, ms=6,
                  label="timestep: 0.5/fc\n(endpoint only, no optimization)")
    if stochastic is not None:
        ax.loglog(stochastic[0], stochastic[1], "^-.", color="tab:green", lw=1.5, ms=6,
                  label="timestep: 0.5/fc\n(stochastic events ON)")
    ax.set_xlabel("Threshold (relative to $\\sigma$)")
    ax.set_ylabel("Event Rate (relative to $f_c$)")
    ax.set_title(f"Fig. 6A: noise event rate vs threshold\n"
                 f"ipd = {ipd * 1e12:.0f} pA, fc = {fc:.1f} Hz, "
                 f"$\\sigma$ = {sigma_stat * 1e3:.3f} mV")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    png_path = os.path.join(out_dir, "fig6_panel_a_combined.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved combined plot: {png_path}")


# Global set in main() so sweep_config can use it without threading it through.
sigma_stat_global = 0.0


def main():
    global sigma_stat_global
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="output")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--ipd", type=float, default=IPD,
                    help="background photocurrent (A), default 1e-11 (10 pA)")
    ap.add_argument("--config", type=str, default="both",
                    choices=["endpoint", "stochastic", "both"])
    ap.add_argument("--chunk-substeps", type=int, default=CHUNK_SUBSTEPS,
                    help="substeps per forward() call (default 1000)")
    ap.add_argument("--max-sim-seconds", type=float, default=None,
                    help="override the 3-sigma max-duration cap (s simulated)")
    ap.add_argument("--bench", action="store_true",
                    help="run only the 3-sigma point for BENCH_S seconds per "
                         "config, report rate + throughput, and exit")
    ap.add_argument("--quick", action="store_true",
                    help="cap per-point duration at 20 s (fast smoke test)")
    ap.add_argument("--no-plot", action="store_true",
                    help="skip the combined plot")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and exit without simulating")
    args = ap.parse_args()

    # --- OU parameters from the CPU mirror (do not re-derive) ---
    c = CircuitParams()
    ou = derive_ou_params(c, args.ipd)
    fc = ou.fc
    sigma_stat = ou.stationary_std
    sigma_stat_global = sigma_stat
    dt_us = DT_REL / fc * 1e6          # (0.5/fc) seconds -> microseconds
    tau_us = ou.tau * 1e6
    pre_roll_us = int(round(PRE_ROLL_TAU * tau_us))
    # Timestamps must be integer microseconds; round the chunk to an integer.
    chunk_us = int(round(args.chunk_substeps * dt_us))

    # --- threshold mapping: thr_on = N*sigma_stat ---
    sim_ref = GracaDVSSimulator(width=1, height=1, dt_us=dt_us,
                                add_noise=False, stochastic_events=False,
                                device=args.device)
    scale = sim_ref.kappa_sf * sim_ref.UT / sim_ref.kappa_fb * sim_ref.loop_gain_fraction
    del sim_ref

    configs = ["endpoint", "stochastic"] if args.config == "both" else [args.config]

    print("=" * 78)
    print("Fig. 6A coarse-timestep curves: noise event rate vs threshold")
    print("=" * 78)
    print(f"ipd            = {args.ipd:.3e} A ({args.ipd * 1e12:.0f} pA)")
    print(f"tau            = {tau_us:.4f} us   (fc = 1/2pi/tau)")
    print(f"fc             = {fc:.4f} Hz")
    print(f"sigma_stat     = {sigma_stat * 1e3:.4f} mV")
    print(f"dt             = {DT_REL}/fc = {dt_us:.4f} us "
          f"({1e6 / dt_us:.3e} substeps/s)")
    print(f"chunk          = {args.chunk_substeps} substeps = {chunk_us / 1e6:.4f} s")
    print(f"pre-roll       = {PRE_ROLL_TAU:.0f}*tau = {pre_roll_us:.1f} us")
    a_loop = c.kfb ** 2 * c.va / (2.0 * c.ut)
    print(f"loop_gain_frac = {a_loop / (1 + a_loop):.4f}  (a = {a_loop:.4f})")
    print(f"thr scale      = kappa_sf*UT/kappa_fb*lgf = {scale * 1e3:.4f} mV per contrast unit")
    print(f"configs        = {configs}")
    print()

    if args.dry_run:
        for config in configs:
            print(f"--dry-run plan for {config}:")
            for n in THRESHOLDS_SIGMA:
                ct = n * sigma_stat / scale
                md = max_duration_s(n, config, args.max_sim_seconds)
                print(f"  N={n:.2f} sigma: ct={ct:.5f}  max_dur={md:.0f} s")
        print("\n--dry-run: exiting without simulating.")
        return

    os.makedirs(args.out, exist_ok=True)

    # --- benchmark: 3 sigma for BENCH_S seconds per config ---
    if args.bench:
        for config in configs:
            stoch = CONFIGS[config]["stochastic"]
            n = THRESHOLDS_SIGMA[0]
            ct = n * sigma_stat / scale
            print(f"Benchmark [{config}] (stochastic={stoch}): "
                  f"{BENCH_S:.0f} s simulated at {n:.2f} sigma ...", flush=True)
            r = run_point(n, ct, dt_us, chunk_us, BENCH_S, args.ipd, pre_roll_us,
                          args.seed, args.device, stoch, verbose=False)
            substeps = BENCH_S * 1e6 / dt_us
            tput = substeps / r["wall_s"] if r["wall_s"] > 0 else 0.0
            print(f"  {r['n_events']} events in {r['measured_s']:.1f} s simulated, "
                  f"wall {r['wall_s']:.1f} s -> {tput:.0f} substeps/s/pixel")
            print(f"  rate = {r['event_rate']:.4g} Hz "
                  f"({r['event_rate'] / fc:.4g} / fc)")
        return

    # --- full sweep per config ---
    for config in configs:
        sweep_config(config, dt_us, chunk_us, args.ipd, pre_roll_us, scale, fc,
                     args.seed, args.device, args.out, args.max_sim_seconds,
                     args.quick)

    if not args.no_plot:
        make_combined_plot(args.out, fc, sigma_stat, args.ipd)


if __name__ == "__main__":
    main()
