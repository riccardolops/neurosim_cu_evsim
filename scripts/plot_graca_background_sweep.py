"""Plot CSV results from graca_background_sweep.py.

Example:
    python scripts/plot_graca_background_sweep.py
    python scripts/plot_graca_background_sweep.py --csv results.csv --out results.png
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


REQUIRED_COLUMNS = {
    "threshold_sigma",
    "dt_us",
    "stochastic_events",
    "on_events",
    "off_events",
    "frame_us",
    "measure_frames",
    "fc_hz",
    "total_current_a",
    "warmup_frames",
}


def load_results(csv_path: Path):
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path}: missing CSV header")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{csv_path}: missing columns: {', '.join(sorted(missing))}")

        grouped = defaultdict(
            lambda: {
                "events": 0,
                "pixel_seconds": 0.0,
                "fc_hz": None,
                "trials": 0,
                "noise_model": None,
            }
        )
        metadata = []
        for line, row in enumerate(reader, start=2):
            try:
                threshold = float(row["threshold_sigma"])
                dt_us = float(row["dt_us"])
                mode_text = row["stochastic_events"].strip().lower()
                if mode_text not in {"true", "false"}:
                    raise ValueError("stochastic_events must be True or False")
                stochastic = mode_text == "true"
                on_events = int(row["on_events"])
                off_events = int(row["off_events"])
                frame_us = int(row["frame_us"])
                measure_frames = int(row["measure_frames"])
                fc_hz = float(row["fc_hz"])
                current_a = float(row["total_current_a"])
                warmup_frames = int(row["warmup_frames"])
                pixel_count = int(row.get("pixel_count") or 1)
                noise_model = (row.get("noise_model") or (
                    "ou" if stochastic else "circuit"
                )).strip().lower()
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{csv_path}:{line}: invalid result row: {exc}") from exc

            numeric_values = (threshold, dt_us, fc_hz, current_a)
            if not all(math.isfinite(value) for value in numeric_values):
                raise ValueError(f"{csv_path}:{line}: non-finite numeric value")
            if threshold <= 0 or dt_us <= 0 or fc_hz <= 0 or current_a <= 0:
                raise ValueError(f"{csv_path}:{line}: threshold, dt, fc and current must be positive")
            if (on_events < 0 or off_events < 0 or frame_us <= 0
                    or measure_frames <= 0 or pixel_count <= 0):
                raise ValueError(f"{csv_path}:{line}: invalid counts or measurement duration")
            if noise_model not in {"ou", "circuit"}:
                raise ValueError(f"{csv_path}:{line}: noise_model must be 'ou' or 'circuit'")

            key = threshold, dt_us, stochastic, noise_model
            result = grouped[key]
            if result["fc_hz"] is not None and not math.isclose(
                result["fc_hz"], fc_hz, rel_tol=1e-12
            ):
                raise ValueError(f"{csv_path}:{line}: inconsistent cutoff frequency in sweep")
            result["fc_hz"] = fc_hz
            result["noise_model"] = noise_model
            result["events"] += on_events + off_events
            result["pixel_seconds"] += (
                frame_us * measure_frames * 1e-6 * pixel_count
            )
            result["trials"] += 1
            metadata.append((
                current_a,
                frame_us * measure_frames * 1e-6,
                frame_us * warmup_frames * 1e-6,
                pixel_count,
            ))

    if not grouped:
        raise ValueError(f"{csv_path}: no sweep rows found")

    return grouped, metadata


def load_reference(csv_path: Path):
    required = {
        "threshold_sigma",
        "orange_rate_fc",
        "blue_rate_fc",
        "green_rate_fc",
    }
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path}: missing CSV header")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{csv_path}: missing columns: {', '.join(sorted(missing))}")

        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                values = {
                    name: float(row[name])
                    for name in required
                    if name != "green_rate_fc" or row[name].strip()
                }
                threshold = values["threshold_sigma"]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{csv_path}:{line}: invalid reference row: {exc}") from exc
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError(f"{csv_path}:{line}: threshold must be finite and positive")
            for name, value in values.items():
                if name != "threshold_sigma" and (
                    not math.isfinite(value) or value < 0
                ):
                    raise ValueError(f"{csv_path}:{line}: {name} must be finite and nonnegative")
            rows.append(values)

    if not rows:
        raise ValueError(f"{csv_path}: no reference rows found")
    return sorted(rows, key=lambda row: row["threshold_sigma"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path("output/graca_background_sweep.csv"))
    parser.add_argument("--reference-csv", type=Path,
                        help="optional extracted Fig. 6A reference data to overlay")
    parser.add_argument("--single-axes", action="store_true",
                        help="plot all timestep/mode series on one graph")
    parser.add_argument("--out", type=Path,
                        default=Path("output/graca_background_sweep.png"))
    parser.add_argument("--zero-floor", type=float, default=0.05,
                        help="visual position for zero-event points on the log axis")
    args = parser.parse_args()
    if not math.isfinite(args.zero_floor) or args.zero_floor <= 0:
        parser.error("--zero-floor must be finite and positive")

    try:
        grouped, metadata = load_results(args.csv)
        reference = (
            load_reference(args.reference_csv) if args.reference_csv is not None else None
        )
    except (OSError, csv.Error, ValueError) as exc:
        parser.error(str(exc))

    thresholds = sorted({key[0] for key in grouped})
    dts = sorted({key[1] for key in grouped})
    modes = sorted({key[2] for key in grouped})
    positive_rates = [
        result["events"] / result["pixel_seconds"] / result["fc_hz"]
        for result in grouped.values()
        if result["events"] > 0
    ]
    zero_floor = min(args.zero_floor, min(positive_rates) / 2) if positive_rates else args.zero_floor
    y_max = max(positive_rates, default=zero_floor) * 1.5

    if args.single_axes:
        fig, ax = plt.subplots(figsize=(10.5, 6.5))
        axes = [ax]
        for dt_us, stochastic, noise_model in sorted(
            {(dt, mode, noise) for _, dt, mode, noise in grouped}
        ):
            points = sorted(
                (
                    (threshold, result)
                    for (threshold, step, mode, noise), result in grouped.items()
                    if step == dt_us and mode == stochastic and noise == noise_model
                ),
                key=lambda item: item[0],
            )
            normalized_dt = dt_us * 1e-6 * points[0][1]["fc_hz"]
            if math.isclose(normalized_dt, 1e-5, rel_tol=0.01):
                dt_label = "dt·fc ≈ 1e-5"
                color = "tab:orange"
            elif math.isclose(normalized_dt, 0.5, rel_tol=0.01):
                dt_label = "dt·fc ≈ 0.5"
                color = "tab:blue" if stochastic else "tab:green"
            else:
                dt_label = f"dt = {dt_us:g} µs"
                color = plt.get_cmap("tab10")(len(axes[0].lines))

            x_values = [threshold for threshold, _ in points]
            y_values = [
                result["events"] / result["pixel_seconds"] / result["fc_hz"]
                if result["events"] > 0
                else float("nan")
                for _, result in points
            ]
            ax.plot(
                x_values,
                y_values,
                marker="o",
                linewidth=1.6,
                markersize=5,
                color=color,
                label=(
                    f"{dt_label}, "
                    f"noise={noise_model}, "
                    f"stochastic_events={'on' if stochastic else 'off'}"
                ),
            )
            zero_thresholds = [
                threshold
                for threshold, result in points
                if result["events"] == 0
            ]
            if zero_thresholds:
                ax.scatter(
                    zero_thresholds,
                    [zero_floor] * len(zero_thresholds),
                    marker="v",
                    s=42,
                    facecolors="none",
                    edgecolors=color,
                    zorder=4,
                )

        if reference is not None:
            reference_x = [row["threshold_sigma"] for row in reference]
            ax.plot(
                reference_x,
                [row["orange_rate_fc"] for row in reference],
                marker="s",
                linestyle="--",
                color="tab:orange",
                label="Paper Fig. 6A — dt·fc ≈ 1e-5",
            )
            ax.plot(
                reference_x,
                [row["blue_rate_fc"] for row in reference],
                marker="s",
                linestyle="--",
                color="tab:blue",
                label="Paper Fig. 6A — dt·fc ≈ 0.5, OU/FPT",
            )
            green_points = [
                (row["threshold_sigma"], row["green_rate_fc"])
                for row in reference
                if "green_rate_fc" in row
            ]
            if green_points:
                ax.plot(
                    [threshold for threshold, _ in green_points],
                    [rate for _, rate in green_points],
                    marker="s",
                    linestyle="--",
                    color="tab:green",
                    label="Paper Fig. 6A — dt·fc ≈ 0.5, no OU/FPT",
                )

        ax.set_yscale("log")
        ax.set_xticks(thresholds)
        ax.set_xlabel("Threshold (relative to σ)")
        ax.set_title("All simulation and Fig. 6A reference series")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    else:
        fig, axes_grid = plt.subplots(
            1, len(modes), figsize=(6.2 * len(modes), 5.2),
            sharey=True, squeeze=False
        )
        axes = axes_grid[0]
        series_keys = sorted({(dt, mode, noise) for _, dt, mode, noise in grouped})
        series_colors = {
            key: plt.get_cmap("tab10")(index % 10)
            for index, key in enumerate(series_keys)
        }
        for ax, stochastic in zip(axes, modes):
            for dt_us, mode, noise_model in series_keys:
                if mode != stochastic:
                    continue
                points = sorted(
                    (
                        (threshold, result)
                        for (threshold, step, point_mode, noise), result in grouped.items()
                        if step == dt_us and point_mode == stochastic and noise == noise_model
                    ),
                    key=lambda item: item[0],
                )
                x_values = [threshold for threshold, _ in points]
                y_values = [
                    result["events"] / result["pixel_seconds"] / result["fc_hz"]
                    if result["events"] > 0
                    else float("nan")
                    for _, result in points
                ]
                ax.plot(
                    x_values,
                    y_values,
                    marker="o",
                    linewidth=1.6,
                    markersize=5,
                    color=series_colors[(dt_us, stochastic, noise_model)],
                    label=f"dt = {dt_us:g} µs, noise={noise_model}",
                )
                zero_thresholds = [
                    threshold
                    for threshold, result in points
                    if result["events"] == 0
                ]
                if zero_thresholds:
                    ax.scatter(
                        zero_thresholds,
                        [zero_floor] * len(zero_thresholds),
                        marker="v",
                        s=42,
                        facecolors="none",
                        edgecolors=series_colors[(dt_us, stochastic, noise_model)],
                        zorder=4,
                    )

            if reference is not None:
                reference_x = [row["threshold_sigma"] for row in reference]
                if stochastic:
                    ax.plot(
                        reference_x,
                        [row["blue_rate_fc"] for row in reference],
                        marker="s",
                        linestyle="--",
                        color="tab:blue",
                        label="Paper Fig. 6A — dt = 0.5/fc, OU/FPT",
                    )
                else:
                    ax.plot(
                        reference_x,
                        [row["orange_rate_fc"] for row in reference],
                        marker="s",
                        linestyle="--",
                        color="tab:orange",
                        label="Paper Fig. 6A — dt = 1e-5/fc",
                    )
                    green_points = [
                        (row["threshold_sigma"], row["green_rate_fc"])
                        for row in reference
                        if "green_rate_fc" in row
                    ]
                    if green_points:
                        ax.plot(
                            [threshold for threshold, _ in green_points],
                            [rate for _, rate in green_points],
                            marker="s",
                            linestyle="--",
                            color="tab:green",
                            label="Paper Fig. 6A — dt = 0.5/fc, no OU/FPT",
                        )

            ax.set_yscale("log")
            ax.set_xticks(thresholds)
            ax.set_xlabel("Threshold (relative to σ)")
            ax.set_title("OU/FPT" if stochastic else "Resolved shot noise")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)

    axes[0].set_ylabel("Event rate (relative to f_c)")
    currents = {current for current, _, _, _ in metadata}
    durations = {duration for _, duration, _, _ in metadata}
    warmups = {warmup for _, _, warmup, _ in metadata}
    pixel_counts = {count for _, _, _, count in metadata}
    if len(currents) == 1:
        current_fa = next(iter(currents)) * 1e15
        pixels = next(iter(pixel_counts)) if len(pixel_counts) == 1 else "varying number of"
        title = f"{pixels} pixels, constant background — total current {current_fa:g} fA"
        if len(durations) == len(warmups) == 1:
            duration_s = next(iter(durations))
            warmup_s = next(iter(warmups))
            footer = (
                "Hollow downward markers indicate zero observed events "
                f"(shown at plot floor); warm-up: {warmup_s:g} s; "
                f"measurement: {duration_s:g} s."
            )
        else:
            footer = (
                "Hollow downward markers indicate zero observed events "
                "(shown at plot floor); measurement duration varies by point "
                "and is recorded in the CSV."
            )
    else:
        title = "Graca background-noise event-rate sweep"
        footer = "Hollow downward markers indicate zero observed events (shown at plot floor)."
    if reference is not None:
        title += " — reference overlay"
        footer += " Colored dashed curves are extracted Fig. 6A reference values."
    fig.suptitle(title)
    fig.text(0.5, 0.015, footer, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
