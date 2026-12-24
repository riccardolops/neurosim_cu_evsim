"""Reproduce Fig. 6A of Graca & Delbruck (2025) with the CUDA Graca kernel.

Runs three simulation series matching the paper's conditions:
  orange: dt·fc ≈ 1e-5  (OU noise, stochastic_events=off — endpoint only)
  green:  dt·fc ≈ 0.5   (circuit shot noise, threshold checked once per step)
  blue:   dt·fc ≈ 0.5   (OU noise, stochastic_events=on  — OU/FPT)

The paper's figure is for first-order low-passed white noise and zero refractory
period (thesis sec. 2.2.4). In units of sigma and fc that process has NO free
parameter: capacitances and bias currents cannot change these curves. The exact
rate (black line) follows from the mean exit times of the OU process.

The green series does not use the kernel's detector. After an event the kernel
stores the sampled voltage as the new reference, like the reset of a real pixel.
With dt·fc ≈ 0.5 that sample is far past the threshold, and the event rate
becomes higher and depends on the run length. The paper does not state its rule,
but moving the reference by exactly one threshold reproduces its points, so this
series applies that rule to the kernel's voltage. The rules agree for small
steps and for first-passage events, where the signal is at the threshold.

Uses many independent pixels and long measurement windows to reduce
Monte Carlo variance for rare events at high thresholds.

Overlay reference data extracted from the paper's Fig. 6A PDF.

Usage:
    python scripts/reproduce_fig6a.py
    python scripts/reproduce_fig6a.py --pixels 5000 --measure-frames 500
"""
import argparse
import csv
import math
import time
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


Q_E = 1.602176634e-19


def stationary_vsf_sigma(
    total_current_a,
    *,
    Cpd=71.54e-15, Cfb=1.00e-15, Cpr=23.72e-15, Csf=581.0e-15,
    Ipr=3.0e-9, Isf=10.0e-12,
    kappa_fb=0.7, kappa_sf=0.7, VA=3.0, UT=25.8e-3,
):
    gs_fb = total_current_a / UT
    gm_fb = kappa_fb * gs_fb
    gm_amp = kappa_fb * Ipr / UT
    rout = VA / (2.0 * Ipr)
    loop_gain = gm_amp * rout * kappa_fb
    zmdc = (1.0 / gm_fb) * (loop_gain / (loop_gain + 1.0))
    zoutdc = rout / (loop_gain + 1.0)
    gs_sf = Isf / UT
    s0 = (
        4.0 * Q_E * total_current_a * zmdc**2 * kappa_sf**2
        + 4.0 * Q_E * Ipr * zoutdc**2 * kappa_sf**2
        + 4.0 * Q_E * Isf / gs_sf**2
    )
    c00, c01, c11 = Cpd + Cfb, -Cfb, Cpr + Cfb
    c_det = c00 * c11 - c01**2
    b00, b01, b11 = c11 / c_det, -c01 / c_det, c00 / c_det
    a = -(b00 * gs_fb + b01 * gm_amp)
    b = -(-b00 * gm_fb + b01 / rout)
    d = -(b01 * gs_fb + b11 * gm_amp)
    e = -(-b01 * gm_fb + b11 / rout)
    d00 = 2.0 * Q_E * (total_current_a * b00**2 + Ipr * b01**2)
    d01 = 2.0 * Q_E * (total_current_a * b00 * b01 + Ipr * b01 * b11)
    d11 = 2.0 * Q_E * (total_current_a * b01**2 + Ipr * b11**2)
    matrix = [
        [2.0 * a, 2.0 * b, 0.0, -d00],
        [d, a + e, b, -d01],
        [0.0, 2.0 * d, 2.0 * e, -d11],
    ]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        for row in range(column + 1, 3):
            factor = matrix[row][column] / matrix[column][column]
            for index in range(column, 4):
                matrix[row][index] -= factor * matrix[column][index]
    p11 = matrix[2][3] / matrix[2][2]
    p01 = (matrix[1][3] - matrix[1][2] * p11) / matrix[1][1]

    sf_decay = gs_sf / Csf
    sf_drive = kappa_sf * sf_decay
    r0, r1 = -p01 * sf_drive, -p11 * sf_drive
    cross_det = (a - sf_decay) * (e - sf_decay) - b * d
    cov_vpr_vsf = ((a - sf_decay) * r1 - d * r0) / cross_det
    variance_vsf = (
        sf_drive * cov_vpr_vsf + Q_E * Isf / Csf**2
    ) / sf_decay
    tau = s0 / (4.0 * variance_vsf)
    return math.sqrt(variance_vsf), tau


def exact_ou_event_rate(threshold_sigma, points=20001):
    """Exact ON+OFF rate / fc for OU noise, zero refractory, thresholds >= 3 sigma.

    The reference alternates between the mean and one threshold away from it, so
    the mean time per event is the average of the exit times from (-h, h)
    starting at 0 and from (0, 2h) starting at h. Two successive events of the
    same polarity away from the mean are neglected (they are rare for h >= 3).
    """
    def mean_exit_time(low, high):
        y = np.linspace(low, high, points)      # start point = midpoint
        dy, mid = y[1] - y[0], points // 2
        def cumulative(f):
            return np.concatenate(([0.0], np.cumsum(0.5 * (f[1:] + f[:-1])) * dy))
        scale = cumulative(np.exp(0.5 * y**2))
        speed = np.exp(-0.5 * y**2)
        up = scale[mid] / scale[-1]
        above = cumulative((scale[-1] - scale) * speed)
        below = cumulative(scale * speed)
        return up * (above[-1] - above[mid]) + (1.0 - up) * below[mid]

    h = threshold_sigma
    return 2.0 * math.pi * 2.0 / (mean_exit_time(-h, h) + mean_exit_time(0.0, 2.0 * h))


def exact_step_count(frame_us, dt_us):
    dt_fraction = Fraction(str(dt_us))
    step_fraction = Fraction(frame_us, 1) / dt_fraction
    if step_fraction.denominator != 1:
        raise ValueError(f"{frame_us} us is not an integer multiple of dt_us={dt_us}")
    return step_fraction.numerator


def event_buffer_capacity(pixel_count, frame_us, n_steps, refractory_us):
    if refractory_us == 0:
        max_per_pixel = n_steps
    else:
        max_per_pixel = min(n_steps, math.ceil(frame_us / refractory_us) + 1)
    return pixel_count * max_per_pixel


def run_sweep(
    *,
    thresholds_sigma,
    dt_us,
    frame_us,
    warmup_frames,
    measure_frames,
    pixels,
    ou_noise,
    stochastic_events,
    photocurrent_a,
    dark_current_a,
    refractory_us,
    seed,
    sigma_v,
    tau_s,
    fc_hz,
    threshold_gain,
    device,
    label,
):
    from neurosim_cu_esim import GracaDVSSimulator

    n_steps = exact_step_count(frame_us, dt_us)
    optical_current = torch.tensor(
        [[photocurrent_a] * pixels], dtype=torch.float64, device=device
    )

    results = []
    for threshold_sigma in thresholds_sigma:
        threshold_v = threshold_sigma * sigma_v
        contrast_threshold = threshold_v / threshold_gain
        max_events = event_buffer_capacity(pixels, frame_us, n_steps, refractory_us)
        # Clamp buffer to avoid OOM on small GPU
        max_events = min(max_events, 2**22)

        sim = GracaDVSSimulator(
            width=pixels,
            height=1,
            dark_current=dark_current_a,
            contrast_threshold=contrast_threshold,
            refractory_us=refractory_us,
            dt_us=dt_us,
            add_noise=True,
            stochastic_events=stochastic_events,
            ou_noise=ou_noise,
            init_steady_state=True,
            max_events=max_events,
            seed=seed,
            device=device,
        )
        sim(optical_current, 0)

        total_events = 0
        total_frames = warmup_frames + measure_frames
        t0 = time.time()
        for frame_index in range(1, total_frames + 1):
            events = sim(optical_current, frame_index * frame_us)
            if frame_index <= warmup_frames or events is None:
                continue
            total_events += events.x.numel()

        elapsed_wall = time.time() - t0
        elapsed_sim_s = measure_frames * frame_us * 1e-6
        rate_hz = total_events / (elapsed_sim_s * pixels)
        rate_fc = rate_hz / fc_hz

        results.append({
            "threshold_sigma": threshold_sigma,
            "threshold_v": threshold_v,
            "contrast_threshold": contrast_threshold,
            "dt_us": dt_us,
            "dt_over_fc": dt_us * 1e-6 * fc_hz,
            "frame_us": frame_us,
            "substeps": n_steps,
            "pixels": pixels,
            "ou_noise": ou_noise,
            "stochastic_events": stochastic_events,
            "reference_rule": "sampled",
            "warmup_frames": warmup_frames,
            "measure_frames": measure_frames,
            "total_events": total_events,
            "rate_hz": rate_hz,
            "rate_fc": rate_fc,
            "pixel_seconds": elapsed_sim_s * pixels,
        })

        print(
            f"  [{label}] thr={threshold_sigma:5.2f}σ  events={total_events:>8d}  "
            f"rate/fc={rate_fc:.4e}  ({elapsed_wall:.1f}s wall)"
        )

    return results


def step_reference(voltage, reference, threshold):
    """Check the threshold once; move the reference by one threshold per event.

    Returns the event mask and the new reference.
    """
    difference = voltage - reference
    events = difference.abs() >= threshold
    return events, reference + threshold * torch.sign(difference) * events


def run_endpoint_sweep(
    *, thresholds_sigma, dt_us, warmup_steps, measure_steps, pixels,
    photocurrent_a, dark_current_a, seed, sigma_v, fc_hz, threshold_gain, device,
):
    """Series without OU/FPT: all thresholds share one circuit-noise simulation."""
    from neurosim_cu_esim import GracaDVSSimulator
    from neurosim_cu_esim.graca import S_VSF

    optical_current = torch.full(
        (1, pixels), photocurrent_a, dtype=torch.float64, device=device)
    sim = GracaDVSSimulator(
        width=pixels, height=1, dark_current=dark_current_a,
        contrast_threshold=1e3,  # kernel events off: detection happens here
        refractory_us=0.0, dt_us=dt_us, add_noise=True,
        ou_noise=False, stochastic_events=False,
        max_events=1, seed=seed, device=device,
    )
    sim(optical_current, 0)
    references = [torch.zeros(pixels, dtype=torch.float64, device=device)
                  for _ in thresholds_sigma]
    counts = [torch.zeros((), dtype=torch.int64, device=device) for _ in thresholds_sigma]
    for step in range(1, warmup_steps + measure_steps + 1):
        sim(optical_current, step * int(dt_us))
        voltage = sim.state[S_VSF].flatten() / sigma_v
        for i, threshold in enumerate(thresholds_sigma):
            events, references[i] = step_reference(voltage, references[i], threshold)
            if step > warmup_steps:
                counts[i] += events.sum()

    pixel_seconds = measure_steps * dt_us * 1e-6 * pixels
    results = []
    for threshold, count in zip(thresholds_sigma, counts):
        rate_hz = count.item() / pixel_seconds
        results.append({
            "threshold_sigma": threshold,
            "threshold_v": threshold * sigma_v,
            "contrast_threshold": threshold * sigma_v / threshold_gain,
            "dt_us": dt_us, "dt_over_fc": dt_us * 1e-6 * fc_hz,
            "frame_us": int(dt_us), "substeps": 1, "pixels": pixels,
            "ou_noise": False, "stochastic_events": False,
            "reference_rule": "threshold_step",
            "warmup_frames": warmup_steps, "measure_frames": measure_steps,
            "total_events": count.item(), "rate_hz": rate_hz,
            "rate_fc": rate_hz / fc_hz, "pixel_seconds": pixel_seconds,
        })
        print(f"  [coarse/endpoint] thr={threshold:5.2f}σ  events={count.item():>8d}  "
              f"rate/fc={rate_hz / fc_hz:.4e}")
    return results


def load_reference(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = {
                "threshold_sigma": float(row["threshold_sigma"]),
                "orange_rate_fc": float(row["orange_rate_fc"]),
                "blue_rate_fc": float(row["blue_rate_fc"]),
            }
            if row["green_rate_fc"].strip():
                entry["green_rate_fc"] = float(row["green_rate_fc"])
            rows.append(entry)
    return sorted(rows, key=lambda r: r["threshold_sigma"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", type=int, default=10000,
                        help="number of independent pixels (more = better statistics)")
    parser.add_argument("--warmup-frames", type=int, default=20,
                        help="frames to discard for noise warm-up")
    parser.add_argument("--measure-frames-fine", type=int, default=200,
                        help="measurement frames for dt·fc ≈ 1e-5 (each frame is short)")
    parser.add_argument("--measure-frames-coarse", type=int, default=200,
                        help="measurement frames for dt·fc ≈ 0.5")
    parser.add_argument("--endpoint-pixels", type=int, default=60000,
                        help="pixels for the series without OU/FPT")
    parser.add_argument("--endpoint-steps", type=int, default=10000,
                        help="measured timesteps for the series without OU/FPT")
    parser.add_argument("--thresholds", type=str,
                        default="3.0,3.25,3.5,3.75,4.0,4.25,4.5,4.75,5.0,5.25,5.5,5.75,6.0,6.25")
    parser.add_argument("--photocurrent-a", type=float, default=1e-13,
                        help="optical photocurrent (A); paper uses 100 fA + 1 fA dark = 101 fA total")
    parser.add_argument("--dark-current-a", type=float, default=1e-15)
    parser.add_argument("--refractory-us", type=float, default=0.0,
                        help="paper Fig. 6 / thesis Fig. 2.15 use zero")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-csv", type=Path,
                        default=Path("output/fig6_panel_a_extracted.csv"))
    parser.add_argument("--out-csv", type=Path,
                        default=Path("output/reproduce_fig6a_correct.csv"))
    parser.add_argument("--out-png", type=Path,
                        default=Path("output/reproduce_fig6a_correct.png"))
    parser.add_argument("--skip-fine", action="store_true",
                        help="skip the fine timestep (dt·fc ≈ 1e-5) series (slow)")
    args = parser.parse_args()

    thresholds = [float(x.strip()) for x in args.thresholds.split(",")]
    total_current = args.photocurrent_a + args.dark_current_a
    sigma_v, tau_s = stationary_vsf_sigma(total_current)
    fc_hz = 1.0 / (2.0 * math.pi * tau_s)

    kappa_fb, kappa_sf, VA, UT = 0.7, 0.7, 3.0, 25.8e-3
    loop_gain = kappa_fb**2 * VA / (2.0 * UT)
    threshold_gain = kappa_sf * UT / kappa_fb * loop_gain / (1.0 + loop_gain)

    # dt values matching the paper
    dt_fine = 0.152    # dt·fc ≈ 1e-5
    dt_coarse = 7595.0  # dt·fc ≈ 0.5

    # Frame durations
    # Fine: 0.152 * 125000 = 19000 us (19 ms) => 125000 substeps
    # With 10000 pixels and 125000 substeps per frame, 10000*125000=1.25e9 > 2^31
    # Need fewer substeps. 0.152 * 1000 = 152 us => 1000 substeps, 10000*1000=10M < 2^31. OK.
    # But 152 us frames means very short measurement windows.
    # Let's use frame_us = 0.152 * 10000 = 1520 us => 10000 substeps, 10000*10000=1e8 < 2^31. OK.
    # Total sim time = 200 * 1520 us = 304000 us = 0.304 s. Need to increase if that's too short.
    # Actually let's use bigger frames: 0.152 * 50000 = 7600 us => 50000 substeps
    # 10000 * 50000 = 5e8 < 2^31. OK. Total = 200*7600 = 1.52e6 us = 1.52 s.

    # Coarse: 7595 * 19 = 144305 us => 19 substeps
    # 10000 * 19 = 190000 < 2^31. OK. Total = 200*144305 = 28.86e6 us = 28.86 s.

    frame_us_fine = int(dt_fine * 50000)   # = 7600 us
    frame_us_coarse = int(dt_coarse * 19)  # = 144305 us

    # Verify exact divisibility
    n_fine = exact_step_count(frame_us_fine, dt_fine)
    n_coarse = exact_step_count(frame_us_coarse, dt_coarse)
    assert n_fine * args.pixels < 2**31, f"Fine: {n_fine * args.pixels} >= 2^31"
    assert n_coarse * args.pixels < 2**31, f"Coarse: {n_coarse * args.pixels} >= 2^31"

    print(f"Circuit parameters: total_current = {total_current*1e15:.1f} fA")
    print(f"  sigma_v = {sigma_v:.6e} V, tau = {tau_s:.6e} s, fc = {fc_hz:.2f} Hz")
    print(f"  threshold_gain = {threshold_gain:.6e} V/e-fold")
    print(f"Fine:   dt = {dt_fine} us, dt·fc = {dt_fine*1e-6*fc_hz:.2e}, "
          f"frame = {frame_us_fine} us, {n_fine} substeps")
    print(f"Coarse: dt = {dt_coarse} us, dt·fc = {dt_coarse*1e-6*fc_hz:.2e}, "
          f"frame = {frame_us_coarse} us, {n_coarse} substeps")
    print(f"Pixels: {args.pixels}")
    print()

    device = "cuda"
    all_results = []

    # --- Series 1: Fine timestep (orange in the paper) ---
    if not args.skip_fine:
        print("=== Series 1: dt·fc ≈ 1e-5 (OU, endpoint only) ===")
        results_fine = run_sweep(
            thresholds_sigma=thresholds,
            dt_us=dt_fine,
            frame_us=frame_us_fine,
            warmup_frames=args.warmup_frames,
            measure_frames=args.measure_frames_fine,
            pixels=args.pixels,
            ou_noise=True,
            stochastic_events=False,
            photocurrent_a=args.photocurrent_a,
            dark_current_a=args.dark_current_a,
            refractory_us=args.refractory_us,
            seed=args.seed,
            sigma_v=sigma_v, tau_s=tau_s, fc_hz=fc_hz,
            threshold_gain=threshold_gain,
            device=device,
            label="fine/OU-endpoint",
        )
        all_results.extend(results_fine)

    # --- Series 2: Coarse, no OU/FPT (green in the paper) ---
    print("\n=== Series 2: dt·fc ≈ 0.5 (circuit noise, threshold checked once per step) ===")
    results_green = run_endpoint_sweep(
        thresholds_sigma=thresholds, dt_us=dt_coarse,
        warmup_steps=100, measure_steps=args.endpoint_steps,
        pixels=args.endpoint_pixels,
        photocurrent_a=args.photocurrent_a, dark_current_a=args.dark_current_a,
        seed=args.seed + 1000, sigma_v=sigma_v, fc_hz=fc_hz,
        threshold_gain=threshold_gain, device=device,
    )
    all_results.extend(results_green)

    # --- Series 3: Coarse, OU+FPT (blue in the paper) ---
    print("\n=== Series 3: dt·fc ≈ 0.5 (OU+FPT — stochastic_events=on) ===")
    results_blue = run_sweep(
        thresholds_sigma=thresholds,
        dt_us=dt_coarse,
        frame_us=frame_us_coarse,
        warmup_frames=args.warmup_frames,
        measure_frames=args.measure_frames_coarse,
        pixels=args.pixels,
        ou_noise=True,
        stochastic_events=True,
        photocurrent_a=args.photocurrent_a,
        dark_current_a=args.dark_current_a,
        refractory_us=args.refractory_us,
        seed=args.seed + 2000,
        sigma_v=sigma_v, tau_s=tau_s, fc_hz=fc_hz,
        threshold_gain=threshold_gain,
        device=device,
        label="coarse/OU+FPT",
    )
    all_results.extend(results_blue)

    # --- Save CSV ---
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSaved {len(all_results)} results to {args.out_csv}")

    # --- Plot ---
    reference = load_reference(args.reference_csv)
    ref_x = [r["threshold_sigma"] for r in reference]

    fig, ax = plt.subplots(figsize=(10.5, 7))

    # Paper reference (dashed)
    ax.plot(ref_x, [r["orange_rate_fc"] for r in reference],
            "s--", color="tab:orange", markersize=7, alpha=0.7,
            label="Paper Fig. 6A — dt·fc ≈ 1e-5")
    ax.plot(ref_x, [r["blue_rate_fc"] for r in reference],
            "s--", color="tab:blue", markersize=7, alpha=0.7,
            label="Paper Fig. 6A — dt·fc ≈ 0.5, OU/FPT")
    green_ref = [(r["threshold_sigma"], r["green_rate_fc"])
                 for r in reference if "green_rate_fc" in r]
    if green_ref:
        ax.plot([t for t, _ in green_ref], [r for _, r in green_ref],
                "s--", color="tab:green", markersize=7, alpha=0.7,
                label="Paper Fig. 6A — dt·fc ≈ 0.5, no OU/FPT")

    ax.plot(thresholds, [exact_ou_event_rate(t) for t in thresholds],
            "k-", linewidth=1, label="Exact OU rate (no free parameters)")

    # Simulation results
    zero_floor = 1e-8
    for results, color, label_suffix in [
        (results_fine if not args.skip_fine else [], "tab:orange", "dt·fc ≈ 1e-5, no OU/FPT"),
        (results_green, "tab:green", "dt·fc ≈ 0.5, no OU, threshold checked once per step"),
        (results_blue, "tab:blue", "dt·fc ≈ 0.5, OU+FPT"),
    ]:
        if not results:
            continue
        x = [r["threshold_sigma"] for r in results]
        y = [r["rate_fc"] if r["rate_fc"] > 0 else float("nan") for r in results]
        ax.plot(x, y, "o-", color=color, linewidth=1.5, markersize=5,
                label=f"Sim: {label_suffix}")
        zeros = [r["threshold_sigma"] for r in results if r["rate_fc"] == 0]
        if zeros:
            ax.scatter(zeros, [zero_floor] * len(zeros), marker="v", s=42,
                       facecolors="none", edgecolors=color, zorder=4)

    ax.set_yscale("log")
    ax.set_xlabel("Threshold (relative to σ)", fontsize=12)
    ax.set_ylabel("Event rate (relative to f_c)", fontsize=12)
    ax.set_title(
        f"Graca Fig. 6A reproduction — "
        f"total current {total_current*1e15:.0f} fA",
        fontsize=13,
    )
    ax.set_xticks([float(x) for x in args.thresholds.split(",")])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    measure_fine_s = args.measure_frames_fine * frame_us_fine * 1e-6
    measure_coarse_s = args.measure_frames_coarse * frame_us_coarse * 1e-6
    fine_note = "" if args.skip_fine else f"Fine: {args.pixels} px × {measure_fine_s:.2f} s | "
    endpoint_s = args.endpoint_steps * dt_coarse * 1e-6
    footer = (
        f"{fine_note}OU+FPT: {args.pixels} px × {measure_coarse_s:.1f} s | "
        f"Once per step: {args.endpoint_pixels} px × {endpoint_s:.0f} s, "
        f"reference moves by one threshold per event | "
        f"Hollow ▽ = zero events"
    )
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=180, bbox_inches="tight")
    print(f"Saved plot to {args.out_png}")


if __name__ == "__main__":
    main()

