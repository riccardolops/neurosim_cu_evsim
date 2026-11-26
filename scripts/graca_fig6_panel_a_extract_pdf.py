#!/usr/bin/env python3
"""Extract data points from Fig. 6A of Graca & Delbruck 2025 (PDF vector graphics).

The figure is vector (no raster), so we can read the exact marker centers from
the PDF drawing commands and calibrate against the axis tick marks.

Calibration (derived from tick-mark positions in the PDF):
  X-axis: linear in t^2 (threshold^2), where t = threshold/sigma
          x_pt = 28.003 + 4.1037 * t^2
  Y-axis: log10, 11.89 pt/decade
          log10(rate/fc) = (348.56 - y_pt) / 11.89

Outputs:
  - Console table per curve (threshold, rate/fc)
  - output/fig6_panel_a_extracted.png (log-log plot of extracted points)
  - output/fig6_panel_a_extracted.csv (all three curves)
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pymupdf

# ---------------------------------------------------------------------------
# PDF path
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
PDF = REPO / "papers" / (
    "Graca e Delbruck - 2025 - Towards a physically realistic "
    "computationally efficient DVS pixel model.pdf"
)
OUT_DIR = REPO / "output"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Axis calibration (from tick-mark positions in PDF page 3, 0-indexed)
# ---------------------------------------------------------------------------
# X-axis: linear in t^2
# Tick marks at t = 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0
# x_pt = X_A + X_B * t^2
X_A = 28.003
X_B = 4.1037

# Y-axis: log10
# log10(rate/fc) = (Y_A - y_pt) / Y_B
Y_A = 348.56
Y_B = 11.89  # pt per decade


def pdf_to_data(x_pt: float, y_pt: float) -> tuple[float, float]:
    """Convert PDF point coordinates to data coordinates (t, rate/fc)."""
    t = np.sqrt((x_pt - X_A) / X_B)
    log_rate = (Y_A - y_pt) / Y_B
    return t, 10.0 ** log_rate


# ---------------------------------------------------------------------------
# Marker extraction
# ---------------------------------------------------------------------------
# matplotlib tab10 colors (as stored in the PDF)
COLORS = {
    "orange": (1.0, 0.498039, 0.054902),
    "blue":   (0.121569, 0.466667, 0.705882),
    "green":  (0.172549, 0.627451, 0.172549),
}

# Panel A region in PDF points (page 3, 0-indexed)
PANEL_A = (55.0, 345.0, 210.0, 447.0)  # x0, y0, x1, y1


def close(c1, c2, tol=0.01):
    if c1 is None:
        return False
    return all(abs(a - b) < tol for a, b in zip(c1, c2))


def extract_markers(page) -> dict[str, list[tuple[float, float]]]:
    """Extract marker centers (x_pt, y_pt) grouped by color."""
    drawings = page.get_drawings()
    markers = {name: [] for name in COLORS}

    for d in drawings:
        if d["type"] != "fs":
            continue
        r = d["rect"]
        # Must be in panel A region
        if not (PANEL_A[0] < r.x0 < PANEL_A[2] and PANEL_A[1] < r.y0 < PANEL_A[3]):
            continue
        # Must be small (marker, not legend swatch)
        if (r.x1 - r.x0) > 3.0:
            continue
        cx = (r.x0 + r.x1) / 2
        cy = (r.y0 + r.y1) / 2
        for name, c in COLORS.items():
            if close(d.get("fill"), c):
                markers[name].append((cx, cy))
                break

    # Sort by x
    for name in markers:
        markers[name].sort(key=lambda p: p[0])
    return markers


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not PDF.exists():
        print(f"ERROR: PDF not found: {PDF}", file=sys.stderr)
        sys.exit(1)

    doc = pymupdf.open(str(PDF))
    page = doc[3]  # Fig. 6 is on page index 3

    markers = extract_markers(page)

    # Convert to data coordinates
    curves = {}
    for name, pts in markers.items():
        data = [pdf_to_data(x, y) for x, y in pts]
        curves[name] = data
        print(f"\n=== {name.upper()} ({len(data)} points) ===")
        print(f"{'t (σ)':>8} {'rate/fc':>12}")
        for t, rate in data:
            print(f"{t:8.2f} {rate:12.4e}")

    # Save CSV
    csv_path = OUT_DIR / "fig6_panel_a_extracted.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold_sigma", "orange_rate_fc", "blue_rate_fc", "green_rate_fc"])
        n_max = max(len(v) for v in curves.values())
        for i in range(n_max):
            row = [i]  # placeholder
            # Use actual t values from orange (reference)
            if i < len(curves["orange"]):
                row[0] = f"{curves['orange'][i][0]:.4f}"
            else:
                row[0] = ""
            for name in ("orange", "blue", "green"):
                if i < len(curves[name]):
                    row.append(f"{curves[name][i][1]:.6e}")
                else:
                    row.append("")
            w.writerow(row)
    print(f"\nCSV saved: {csv_path}")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    styles = {
        "orange": ("o", "tab:orange", "1e-5/fc (no stochastic)"),
        "blue":   ("s", "tab:blue",   "0.5/fc (with stochastic)"),
        "green":  ("^", "tab:green",  "0.5/fc (no stochastic)"),
    }
    for name, (marker, color, label) in styles.items():
        if not curves[name]:
            continue
        ts = [p[0] for p in curves[name]]
        rates = [p[1] for p in curves[name]]
        ax.semilogy(ts, rates, marker=marker, color=color, label=label,
                  linewidth=1, markersize=5)

    ax.set_ylim(8e-9, 8e-1)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="major", labelsize=13)

    ax.set_xscale("function", functions=(lambda x: np.square(x), lambda x: np.sqrt(np.maximum(x, 0))))
    ax.set_xlim(3.0, 6.7)
    ax.set_xticks([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
    ax.set_xticklabels(["3.0", "3.5", "4.0", "4.5", "5.0", "5.5", "6.0"])
    ax.tick_params(axis="x", labelsize=13)

    ax.set_xlabel("Threshold (relative to σ)")
    ax.set_ylabel("Event Rate (relative to $f_c$)")
    ax.set_title("Fig. 6A — extracted from PDF")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    png_path = OUT_DIR / "fig6_panel_a_extracted.png"
    fig.savefig(png_path, dpi=150)
    print(f"Plot saved: {png_path}")


if __name__ == "__main__":
    main()
