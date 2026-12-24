"""Plot Fig. 6A of Graca & Delbruck (2025) from precomputed simulation and reference CSVs.

Usage:
    python scripts/plot_fig6a.py
    python scripts/plot_fig6a.py --sim-csv output/reproduce_fig6a_correct.csv --out-png output/fig6a.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_bool(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def load_reference(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = {
                "threshold_sigma": float(row["threshold_sigma"]),
                "orange_rate_fc": float(row["orange_rate_fc"]),
                "blue_rate_fc": float(row["blue_rate_fc"]),
            }
            if row.get("green_rate_fc", "").strip():
                entry["green_rate_fc"] = float(row["green_rate_fc"])
            rows.append(entry)
    return sorted(rows, key=lambda r: r["threshold_sigma"])


def load_simulation(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "threshold_sigma": float(row["threshold_sigma"]),
                "dt_us": float(row["dt_us"]),
                "dt_over_fc": float(row["dt_over_fc"]) if row.get("dt_over_fc") else None,
                "frame_us": int(float(row["frame_us"])) if row.get("frame_us") else 0,
                "pixels": int(float(row["pixels"])) if row.get("pixels") else 0,
                "ou_noise": parse_bool(row["ou_noise"]),
                "stochastic_events": parse_bool(row["stochastic_events"]),
                "warmup_frames": int(float(row["warmup_frames"])) if row.get("warmup_frames") else 0,
                "measure_frames": int(float(row["measure_frames"])) if row.get("measure_frames") else 0,
                "rate_fc": float(row["rate_fc"]),
            })

    results_fine = []
    results_green = []
    results_blue = []

    for r in sorted(rows, key=lambda item: item["threshold_sigma"]):
        is_fine = (r["dt_over_fc"] < 0.01) if r["dt_over_fc"] is not None else (r["dt_us"] < 100.0)
        if is_fine and not r["ou_noise"] and not r["stochastic_events"]:
            results_fine.append(r)
        elif not is_fine and not r["ou_noise"] and not r["stochastic_events"]:
            results_green.append(r)
        elif not is_fine and r["ou_noise"] and r["stochastic_events"]:
            results_blue.append(r)

    return rows, results_fine, results_green, results_blue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-csv", type=Path,
                        default=Path("output/reproduce_fig6a_correct.csv"),
                        help="path to simulation results CSV")
    parser.add_argument("--reference-csv", type=Path,
                        default=Path("output/fig6_panel_a_extracted.csv"),
                        help="path to paper reference CSV")
    parser.add_argument("--out-png", type=Path,
                        default=Path("output/reproduce_fig6a_correct.png"),
                        help="output PNG path")
    parser.add_argument("--photocurrent-a", type=float, default=1e-13,
                        help="optical photocurrent (A) shown in title")
    parser.add_argument("--dark-current-a", type=float, default=1e-15,
                        help="dark current (A) shown in title")
    args = parser.parse_args()

    reference = load_reference(args.reference_csv)
    all_rows, results_fine, results_green, results_blue = load_simulation(args.sim_csv)

    if not all_rows:
        raise ValueError(f"No simulation rows found in {args.sim_csv}")

    ref_x = [r["threshold_sigma"] for r in reference]
    xticks = sorted({r["threshold_sigma"] for r in all_rows} | set(ref_x))
    pixels = all_rows[0]["pixels"]
    warmup_frames = all_rows[0]["warmup_frames"]
    total_current = args.photocurrent_a + args.dark_current_a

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

    # Simulation results
    zero_floor = 1e-8
    for results, color, label_suffix in [
        (results_fine, "tab:orange", "dt·fc ≈ 1e-5, circuit noise"),
        (results_green, "tab:green", "dt·fc ≈ 0.5, no OU/FPT"),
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
        f"Graca Fig. 6A reproduction — {pixels} pixels, "
        f"total current {total_current*1e15:.0f} fA",
        fontsize=13,
    )
    ax.set_xticks(xticks)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    footer_parts = []
    if results_fine:
        m_fine = results_fine[0]["measure_frames"]
        f_fine = results_fine[0]["frame_us"]
        footer_parts.append(f"Fine: {m_fine} frames × {f_fine} µs = {m_fine * f_fine * 1e-6:.2f} s per pixel")
    coarse_sample = results_blue[0] if results_blue else (results_green[0] if results_green else None)
    if coarse_sample:
        m_coarse = coarse_sample["measure_frames"]
        f_coarse = coarse_sample["frame_us"]
        footer_parts.append(f"Coarse: {m_coarse} frames × {f_coarse} µs = {m_coarse * f_coarse * 1e-6:.2f} s per pixel")
    footer_parts.append(f"Warmup: {warmup_frames} frames")
    footer_parts.append("Hollow ▽ = zero events")

    fig.text(0.5, 0.01, " | ".join(footer_parts), ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=180, bbox_inches="tight")
    print(f"Saved plot to {args.out_png}")


if __name__ == "__main__":
    main()