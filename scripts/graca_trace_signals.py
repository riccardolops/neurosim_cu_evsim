"""Record Vpr, Vsf and detector Vdiff for a constant-current Graca run.

The trace samples the simulator state at fixed frame boundaries. With
stochastic_events disabled, Vdiff is Vsf - Vref and events occur when it
crosses either contrast threshold.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

if __package__:
    from .graca_background_sweep import exact_step_count, stationary_vsf_sigma
else:
    from graca_background_sweep import exact_step_count, stationary_vsf_sigma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold-sigma", type=float, default=3.75)
    parser.add_argument("--dt-us", type=float, default=0.152)
    parser.add_argument("--sample-us", type=int, default=304)
    parser.add_argument("--duration-us", type=int, default=1_443_088)
    parser.add_argument("--warmup-us", type=int, default=144_305)
    parser.add_argument("--photocurrent-a", type=float, default=100e-15)
    parser.add_argument("--dark-current-a", type=float, default=1e-15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/graca_trace_3p75sigma_1e-5fc"),
        help="output path stem; .csv and .png are appended",
    )
    args = parser.parse_args()

    if not math.isfinite(args.threshold_sigma) or args.threshold_sigma < 1:
        parser.error("--threshold-sigma must be finite and at least 1")
    if args.sample_us <= 0 or args.duration_us <= 0 or args.warmup_us <= 0:
        parser.error("sample, duration and warm-up intervals must be positive")
    if args.duration_us % args.sample_us:
        parser.error("--duration-us must be an integer multiple of --sample-us")
    if args.photocurrent_a < 0 or not math.isfinite(args.photocurrent_a):
        parser.error("--photocurrent-a must be finite and nonnegative")
    if args.dark_current_a <= 0 or not math.isfinite(args.dark_current_a):
        parser.error("--dark-current-a must be finite and positive")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must fit uint64")

    try:
        sample_steps = exact_step_count(args.sample_us, args.dt_us)
        warmup_steps = exact_step_count(args.warmup_us, args.dt_us)
    except ValueError as exc:
        parser.error(str(exc))

    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; no trace was produced")

    from neurosim_cu_esim import GracaDVSSimulator

    total_current = args.photocurrent_a + args.dark_current_a
    sigma_v, tau_s = stationary_vsf_sigma(total_current)
    fc_hz = 1.0 / (2.0 * math.pi * tau_s)
    kappa_fb, kappa_sf, VA, UT = 0.7, 0.7, 3.0, 25.8e-3
    loop_gain = kappa_fb**2 * VA / (2.0 * UT)
    threshold_gain = kappa_sf * UT / kappa_fb * loop_gain / (1.0 + loop_gain)
    threshold_v = args.threshold_sigma * sigma_v
    contrast_threshold = threshold_v / threshold_gain

    current = torch.full((1, 1), args.photocurrent_a, dtype=torch.float64, device="cuda")
    sim = GracaDVSSimulator(
        width=1,
        height=1,
        dark_current=args.dark_current_a,
        contrast_threshold=contrast_threshold,
        dt_us=args.dt_us,
        add_noise=True,
        stochastic_events=False,
        init_steady_state=True,
        max_events=max(sample_steps, warmup_steps),
        seed=args.seed,
        device="cuda",
    )
    sim(current, 0)
    warmup_events = sim(current, args.warmup_us)
    warmup_event_count = 0 if warmup_events is None else int(warmup_events.t.numel())

    samples = []
    event_times_s = []
    event_polarities = []
    n_samples = args.duration_us // args.sample_us
    for sample_index in range(1, n_samples + 1):
        time_us = args.warmup_us + sample_index * args.sample_us
        events = sim(current, time_us)
        state = sim.state[:, 0, 0].detach().cpu().numpy()

        # State planes 2/11/15 are signal Vpr and its PD/PR shot-noise terms.
        vpr_total = state[2] + state[11] + state[15]
        vsf_total = state[4]
        vref = state[7]
        time_s = sample_index * args.sample_us * 1e-6
        on_count = off_count = 0
        if events is not None:
            polarities = [int(value) for value in events.p.cpu().tolist()]
            event_polarities.extend(polarities)
            event_times_s.extend(
                (int(value) - args.warmup_us) * 1e-6
                for value in events.t.cpu().tolist()
            )
            on_count = sum(value == 1 for value in polarities)
            off_count = sum(value == 0 for value in polarities)

        samples.append({
            "time_s": time_s,
            "Vsf_total_v": vsf_total,
            "Vpr_total_v": vpr_total,
            "Vref_v": vref,
            "Vdiff_v": vsf_total - vref,
            "on_events": on_count,
            "off_events": off_count,
        })

    output_csv = args.out.with_suffix(".csv")
    output_png = args.out.with_suffix(".png")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=samples[0].keys())
        writer.writeheader()
        writer.writerows(samples)

    times = [sample["time_s"] for sample in samples]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(times, [sample["Vsf_total_v"] * 1e3 for sample in samples],
                 color="tab:blue", linewidth=0.8)
    axes[0].set_ylabel("Vsf total (mV)")
    axes[1].plot(times, [sample["Vpr_total_v"] * 1e3 for sample in samples],
                 color="tab:orange", linewidth=0.8)
    axes[1].set_ylabel("Vpr total (mV)")
    axes[2].plot(times, [sample["Vdiff_v"] * 1e3 for sample in samples],
                 color="tab:purple", linewidth=0.8, label="Vsf − Vref")
    axes[2].axhline(sim.thr_on * 1e3, color="tab:green", linestyle="--",
                    linewidth=1, label="ON threshold")
    axes[2].axhline(-sim.thr_off * 1e3, color="tab:red", linestyle="--",
                    linewidth=1, label="OFF threshold")
    axes[2].set_ylabel("Vdiff (mV)")
    axes[2].set_xlabel("Time after warm-up (s)")
    axes[2].legend(loc="upper right")

    for event_time_s, polarity in zip(event_times_s, event_polarities):
        color = "tab:green" if polarity == 1 else "tab:red"
        for ax in axes:
            ax.axvline(event_time_s, color=color, alpha=0.35, linewidth=0.7)
    for ax in axes:
        ax.grid(True, alpha=0.25)

    measurement_s = args.duration_us * 1e-6
    fig.suptitle(
        f"Graca 1×1 constant background, {total_current * 1e15:g} fA total; "
        f"{args.threshold_sigma:g}σ, dt·fc={args.dt_us * 1e-6 * fc_hz:.3g}, "
        "stochastic_events=False"
    )
    fig.text(
        0.5, 0.012,
        f"add_noise=True; warm-up {args.warmup_us * 1e-6:g} s; "
        f"measurement {measurement_s:g} s; {len(event_times_s)} events recorded "
        f"({warmup_event_count} discarded during warm-up). Diagnostic rerun; "
        "short frames give a different RNG trajectory from the original sweep.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    print(
        f"Saved {output_csv} and {output_png}; "
        f"{len(event_times_s)} events in {measurement_s:g} s"
    )


if __name__ == "__main__":
    main()
