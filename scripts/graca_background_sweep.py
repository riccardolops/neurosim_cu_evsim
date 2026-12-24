"""Sweep Graca noise-event rates under constant background illumination.

The threshold sweep is expressed in stationary Vsf-noise standard deviations,
as in Fig. 6A of Graca & Delbruck (2025). The timestep sweep compares resolved
shot noise against the stochastic OU/FPT path.

Example:
    python scripts/graca_background_sweep.py --out output/graca_sweep.csv
"""
import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path


Q_E = 1.602176634e-19
MAX_FRAME_US = 2**53
MAX_SUBSTEPS = 1_000_000


def exact_step_count(frame_us: int, dt_us: float) -> int:
    """Return n only when frame_us/n is exactly the requested binary64 dt_us."""
    if isinstance(frame_us, bool) or not isinstance(frame_us, int):
        raise ValueError("frame duration must be an integer number of microseconds")
    if not 0 < frame_us <= MAX_FRAME_US:
        raise ValueError(f"frame duration must be in [1, {MAX_FRAME_US}] us")
    if not math.isfinite(dt_us) or dt_us <= 0:
        raise ValueError("dt_us must be finite and positive")

    dt_fraction = Fraction(str(dt_us))
    step_fraction = Fraction(frame_us, 1) / dt_fraction
    if step_fraction.denominator != 1:
        raise ValueError(
            f"{frame_us} us is not an integer multiple of dt_us={dt_us}"
        )
    n_steps = step_fraction.numerator
    if n_steps > MAX_SUBSTEPS:
        raise ValueError(
            f"frame interval requires {n_steps} substeps; kernel limit is "
            f"{MAX_SUBSTEPS}"
        )
    if math.ceil(frame_us / dt_us) != n_steps or frame_us / n_steps != dt_us:
        raise ValueError(
            f"binary64 arithmetic would not produce exactly dt_us={dt_us} "
            f"for a {frame_us} us frame; choose another frame duration or timestep"
        )
    return n_steps


def stationary_vsf_sigma(
    total_current_a: float,
    *,
    Cpd: float = 71.54e-15,
    Cfb: float = 1.00e-15,
    Cpr: float = 23.72e-15,
    Csf: float = 581.0e-15,
    Ipr: float = 3.0e-9,
    Isf: float = 10.0e-12,
    kappa_fb: float = 0.7,
    kappa_sf: float = 0.7,
    VA: float = 3.0,
    UT: float = 25.8e-3,
) -> tuple[float, float]:
    """Return full-circuit stationary Vsf sigma (V) and OU-equivalent tau (s)."""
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


def parse_list(value: str, *, kind: str) -> list:
    try:
        values = [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not values or any(not math.isfinite(item) or item <= 0 for item in values):
        raise argparse.ArgumentTypeError("all values must be finite and positive")
    if kind == "dt" and len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("dt values must be unique")
    return values


def parse_thresholds(value: str) -> list[float]:
    values = parse_list(value, kind="threshold")
    if any(item < 1.0 for item in values):
        raise argparse.ArgumentTypeError("thresholds must be at least 1 sigma")
    return values


def event_rate_hz_per_pixel(event_count: int, elapsed_s: float, pixel_count: int) -> float:
    if event_count < 0:
        raise ValueError("event_count must be nonnegative")
    if not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("elapsed_s must be finite and positive")
    if isinstance(pixel_count, bool) or not isinstance(pixel_count, int) or pixel_count <= 0:
        raise ValueError("pixel_count must be a positive integer")
    return event_count / (elapsed_s * pixel_count)


def event_buffer_capacity(
    pixel_count: int, frame_us: int, n_steps: int, refractory_us: float
) -> int:
    """Conservative event-buffer capacity using the per-pixel refractory bound."""
    if pixel_count <= 0 or frame_us <= 0 or n_steps <= 0:
        raise ValueError("pixel_count, frame_us and n_steps must be positive")
    if not math.isfinite(refractory_us) or refractory_us < 0:
        raise ValueError("refractory_us must be finite and nonnegative")
    if refractory_us == 0:
        max_events_per_pixel = n_steps
    else:
        max_events_per_pixel = min(
            n_steps, math.ceil(frame_us / refractory_us) + 1
        )
    return pixel_count * max_events_per_pixel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold-sigma", type=parse_thresholds,
                        default=parse_thresholds("3,3.5,4,4.5,5,5.5,6,6.5"))
    parser.add_argument("--dt-us", type=lambda s: parse_list(s, kind="dt"),
                        default=parse_list("10,100,1000,10000", kind="dt"))
    parser.add_argument("--frame-us", type=int, default=100_000,
                        help="constant integer frame duration in microseconds")
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--measure-frames", type=int, default=100,
                        help="increase this or repeats to reduce Monte Carlo uncertainty")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--pixels", type=int, default=1,
                        help="number of independent pixels with the same photocurrent")
    parser.add_argument(
        "--stochastic-modes",
        choices=("both", "off", "on"),
        default="both",
        help="run both event modes, resolved shot noise only, or OU/FPT only",
    )
    parser.add_argument("--photocurrent-a", type=float, default=10e-12,
                        help="constant optical current; default plus dark current = 10 fA")
    parser.add_argument("--dark-current-a", type=float, default=1e-15)
    parser.add_argument("--refractory-us", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path,
                        default=Path("output/graca_background_sweep.csv"))
    args = parser.parse_args()

    if args.warmup_frames < 0 or args.measure_frames <= 0 or args.repeats <= 0:
        parser.error("warmup-frames must be >= 0; measure-frames and repeats > 0")
    if args.pixels <= 0 or args.pixels > 65535:
        parser.error("--pixels must be in [1, 65535]")
    if args.photocurrent_a < 0 or not math.isfinite(args.photocurrent_a):
        parser.error("photocurrent-a must be finite and nonnegative")
    if args.dark_current_a <= 0 or not math.isfinite(args.dark_current_a):
        parser.error("dark-current-a must be finite and positive")
    if args.refractory_us < 0 or not math.isfinite(args.refractory_us):
        parser.error("refractory-us must be finite and nonnegative")
    if not 0 <= args.seed < 2**64:
        parser.error("seed must fit uint64")
    if (args.warmup_frames + args.measure_frames) * args.frame_us >= 2**64:
        parser.error("total simulated timestamp exceeds uint64")

    step_counts = {}
    for dt_us in args.dt_us:
        try:
            step_counts[dt_us] = exact_step_count(args.frame_us, dt_us)
        except ValueError as exc:
            parser.error(str(exc))
        if args.pixels * step_counts[dt_us] >= 2**31:
            parser.error("pixels * substeps per frame must be less than 2^31")

    import torch

    from neurosim_cu_esim import GracaDVSSimulator

    device = "cuda"
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; no simulation results were produced")

    optical_current = torch.tensor(
        [[args.photocurrent_a] * args.pixels], dtype=torch.float64, device=device
    )
    total_current = args.photocurrent_a + args.dark_current_a
    sigma_v, tau_s = stationary_vsf_sigma(total_current)
    cutoff_hz = 1.0 / (2.0 * math.pi * tau_s)
    kappa_fb, kappa_sf, VA, UT = 0.7, 0.7, 3.0, 25.8e-3
    loop_gain = kappa_fb**2 * VA / (2.0 * UT)
    threshold_gain = (
        kappa_sf * UT / kappa_fb * loop_gain / (1.0 + loop_gain)
    )
    stochastic_modes = {
        "both": (False, True),
        "off": (False,),
        "on": (True,),
    }[args.stochastic_modes]
    rows = []

    for dt_us in args.dt_us:
        for threshold_sigma in args.threshold_sigma:
            threshold_v = threshold_sigma * sigma_v
            contrast_threshold = threshold_v / threshold_gain
            for stochastic_events in stochastic_modes:
                for repeat in range(args.repeats):
                    max_events = event_buffer_capacity(
                        args.pixels,
                        args.frame_us,
                        step_counts[dt_us],
                        args.refractory_us,
                    )
                    sim = GracaDVSSimulator(
                        width=args.pixels,
                        height=1,
                        dark_current=args.dark_current_a,
                        contrast_threshold=contrast_threshold,
                        refractory_us=args.refractory_us,
                        dt_us=dt_us,
                        kappa_fb=kappa_fb,
                        kappa_sf=kappa_sf,
                        VA=VA,
                        UT=UT,
                        add_noise=True,
                        stochastic_events=stochastic_events,
                        init_steady_state=True,
                        max_events=max_events,
                        seed=(args.seed + repeat) % 2**64,
                        device=device,
                    )
                    sim(optical_current, 0)
                    on_count = off_count = 0
                    total_frames = args.warmup_frames + args.measure_frames
                    for frame_index in range(1, total_frames + 1):
                        events = sim(optical_current, frame_index * args.frame_us)
                        if frame_index <= args.warmup_frames or events is None:
                            continue
                        on_count += int((events.p == 1).sum().item())
                        off_count += int((events.p == 0).sum().item())

                    elapsed_s = args.measure_frames * args.frame_us * 1e-6
                    total_events = on_count + off_count
                    rate_hz = event_rate_hz_per_pixel(
                        total_events, elapsed_s, args.pixels
                    )
                    rows.append({
                        "threshold_sigma": threshold_sigma,
                        "threshold_v": threshold_v,
                        "contrast_threshold": contrast_threshold,
                        "dt_us": dt_us,
                        "dt_over_tau": (dt_us * 1e-6) / tau_s,
                        "dt_over_1_over_fc": dt_us * 1e-6 * cutoff_hz,
                        "frame_us": args.frame_us,
                        "substeps_per_frame": step_counts[dt_us],
                        "pixel_count": args.pixels,
                        "stochastic_events": stochastic_events,
                        "add_noise": True,
                        "photocurrent_a": args.photocurrent_a,
                        "total_current_a": total_current,
                        "sigma_v": sigma_v,
                        "tau_s": tau_s,
                        "fc_hz": cutoff_hz,
                        "warmup_frames": args.warmup_frames,
                        "measure_frames": args.measure_frames,
                        "repeats": args.repeats,
                        "repeat": repeat,
                        "seed": (args.seed + repeat) % 2**64,
                        "on_events": on_count,
                        "off_events": off_count,
                        "total_event_rate_hz": total_events / elapsed_s,
                        "event_rate_hz": rate_hz,
                        "rate_over_fc": rate_hz / cutoff_hz,
                    })
                    print(
                        f"dt={dt_us:g} us, threshold={threshold_sigma:g} sigma, "
                        f"stochastic_events={stochastic_events}, "
                        f"pixels={args.pixels}, per-pixel rate={rate_hz:.6g} events/s "
                        f"({rate_hz / cutoff_hz:.6g} fc)"
                    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} results to {args.out}")


if __name__ == "__main__":
    main()
