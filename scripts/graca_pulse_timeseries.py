"""Timeseries visualization of the Graca DVS pixel for a 1 ms all-pixel pulse.

Simulates a uniform rectangular photocurrent pulse (default 10 fA -> 1 pA,
like paper Fig. 4/5) over a 0.08 s window on a modest grid, and plots the
central pixel's Vpr, Vsf, Vdiff (= Vsf - Vref) and ON/OFF events. No new
kernel is needed: the script reads the existing state planes
(S_VPRSF=5, S_VSF=4, S_VREF=7) after each forward() call.

With --noise the simulation is run twice, once per noise model, so the two
can be compared side by side:
  * stochastic_events=True  (OU/FPT path): Vpr is clean, Vsf carries a
    single OU process; events use first-passage-time sampling.
  * stochastic_events=False (shot-noise path): PD/PR/SF shot noise through
    the bilinear filters; events use endpoint sampling only.
The clearest visual difference is in the Vpr subplot (clean vs noisy).

Run:
    python scripts/graca_pulse_timeseries.py [--noise] [--out DIR]
"""
import argparse
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neurosim_cu_esim import GracaDVSSimulator

# State plane indices (must match neurosim_cu_esim/graca.py)
# S_VPRSF (5) holds total_vpr = vpr + pd_vpr + pr_vpr, i.e. the *noisy* Vpr
# (shot-noise path). S_VPR (2) holds only the deterministic vpr, so it must
# NOT be used for the Vpr plot when noise is on.
S_VPRSF, S_VSF, S_VREF = 5, 4, 7


def build_pulse(t_us, bg, pulse, t0, dur):
    """Rectangular pulse: `pulse` A on [t0, t0+dur), `bg` A elsewhere."""
    cur = np.full(t_us.shape, bg, dtype=np.float64)
    mask = (t_us >= t0) & (t_us < t0 + dur)
    cur[mask] = pulse
    return cur


def run_variant(args, stochastic_events, add_noise, tag):
    """Run one noise-model variant and save full + zoom figures.

    tag: short label used in filenames and titles, e.g. "stochastic" or
    "shotnoise".
    """
    dev = "cuda"
    H, W = args.height, args.width
    cy, cx = H // 2, W // 2

    sim = GracaDVSSimulator(
        width=W, height=H,
        add_noise=add_noise,
        stochastic_events=stochastic_events,
        dark_current=1e-15, dt_us=args.dt_us,
        contrast_threshold=0.3, refractory_us=100.0,
        max_events=W * H * 16, seed=args.seed, device=dev,
    )

    # Frame timestamps: one every dt_us, strictly increasing.
    n_frames = int(round(args.total_us / args.dt_us))
    t_us = np.arange(1, n_frames + 1) * args.dt_us  # first frame at dt_us
    pulse = build_pulse(t_us, args.bg_current, args.pulse_current,
                        args.pulse_start_us, args.pulse_duration_us)

    # The first forward() call initializes the state from the first frame.
    # Use the background current as the base (use_first_frame_as_base=True).
    first = torch.full((H, W), args.bg_current, dtype=torch.float64, device=dev)
    sim.forward(first, 0)  # init at t=0 with background

    # Storage for the central pixel timeseries.
    t_rec = [0.0]
    vpr_rec = [float(sim.state[S_VPRSF, cy, cx])]
    vsf_rec = [float(sim.state[S_VSF, cy, cx])]
    vref_rec = [float(sim.state[S_VREF, cy, cx])]
    ev_t, ev_p = [], []

    for i in range(n_frames):
        img = torch.full((H, W), float(pulse[i]), dtype=torch.float64, device=dev)
        ev = sim.forward(img, int(t_us[i]))
        t_rec.append(float(t_us[i]))
        vpr_rec.append(float(sim.state[S_VPRSF, cy, cx]))
        vsf_rec.append(float(sim.state[S_VSF, cy, cx]))
        vref_rec.append(float(sim.state[S_VREF, cy, cx]))
        if ev is not None:
            # Move to CPU first: uint64 boolean indexing is not implemented on CUDA.
            ex, ey, et, ep = ev.x.cpu(), ev.y.cpu(), ev.t.cpu(), ev.p.cpu()
            sel = (ex == cx) & (ey == cy)
            if bool(sel.any()):
                ev_t.extend(et[sel].tolist())
                ev_p.extend(ep[sel].tolist())

    t_rec = np.array(t_rec) / 1e3  # ms
    vpr_rec = np.array(vpr_rec) * 1e3  # mV
    vsf_rec = np.array(vsf_rec) * 1e3
    vref_rec = np.array(vref_rec) * 1e3
    vdiff_rec = vsf_rec - vref_rec
    thr_on = sim.thr_on * 1e3
    thr_off = sim.thr_off * 1e3

    ev_t = np.array(ev_t) / 1e3
    ev_p = np.array(ev_p)

    print(f"[{tag}] Central pixel ({cx},{cy}): {len(ev_t)} events "
          f"(ON={int((ev_p==1).sum())}, OFF={int((ev_p==0).sum())})")
    print(f"[{tag}] thr_on={thr_on:.3f} mV  thr_off={thr_off:.3f} mV")
    print(f"[{tag}] Vpr peak={vpr_rec.max():.3f} mV  Vsf peak={vsf_rec.max():.3f} mV")

    os.makedirs(args.out, exist_ok=True)
    t0_ms = args.pulse_start_us / 1e3
    t1_ms = (args.pulse_start_us + args.pulse_duration_us) / 1e3

    # ---- Full-window figure (2x2) ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(f"Graca DVS central pixel — 1 ms pulse "
                 f"({args.bg_current*1e15:.0f} fA → {args.pulse_current*1e12:.0f} pA), "
                 f"{tag}")
    ax = axes[0, 0]
    ax.plot(t_rec, vpr_rec, lw=0.8, color="tab:blue")
    ax.axvspan(t0_ms, t1_ms, color="orange", alpha=0.2)
    ax.set_ylabel("Vpr (mV)")
    ax.set_title("Vpr (photoreceptor)")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_rec, vsf_rec, lw=0.8, color="tab:green")
    ax.axvspan(t0_ms, t1_ms, color="orange", alpha=0.2)
    ax.set_ylabel("Vsf (mV)")
    ax.set_title("Vsf (source follower output)")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t_rec, vdiff_rec, lw=0.8, color="tab:red")
    ax.axhline(thr_on, color="k", ls="--", lw=0.8, label=f"+thr_on={thr_on:.2f} mV")
    ax.axhline(-thr_off, color="k", ls=":", lw=0.8, label=f"-thr_off={-thr_off:.2f} mV")
    ax.axvspan(t0_ms, t1_ms, color="orange", alpha=0.2)
    ax.set_ylabel("Vdiff (mV)")
    ax.set_title("Vdiff = Vsf - Vref (detector input)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if len(ev_t):
        on = ev_p == 1
        ax.scatter(ev_t[on], np.full(on.sum(), 1), s=4, color="tab:blue", label="ON", zorder=3)
        ax.scatter(ev_t[~on], np.full((~on).sum(), 0), s=4, color="tab:red", label="OFF", zorder=3)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["OFF", "ON"])
    ax.set_ylabel("Polarity")
    ax.set_title(f"Events ({len(ev_t)} total)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    full_path = os.path.join(args.out, f"graca_pulse_full_{tag}.png")
    fig.savefig(full_path, dpi=120)
    plt.close(fig)

    # ---- Zoomed pulse-region figure (2x2) ----
    zoom_lo = max(0.0, t0_ms - 2.0)
    zoom_hi = t1_ms + 8.0
    m = (t_rec >= zoom_lo) & (t_rec <= zoom_hi)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(f"Zoom: pulse region [{zoom_lo:.1f}, {zoom_hi:.1f}] ms — {tag}")

    ax = axes[0, 0]
    ax.plot(t_rec[m], vpr_rec[m], lw=1.0, color="tab:blue")
    ax.axvspan(t0_ms, t1_ms, color="orange", alpha=0.2)
    ax.set_ylabel("Vpr (mV)")
    ax.set_title("Vpr")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_rec[m], vsf_rec[m], lw=1.0, color="tab:green")
    ax.axvspan(t0_ms, t1_ms, color="orange", alpha=0.2)
    ax.set_ylabel("Vsf (mV)")
    ax.set_title("Vsf")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t_rec[m], vdiff_rec[m], lw=1.0, color="tab:red")
    ax.axhline(thr_on, color="k", ls="--", lw=0.8)
    ax.axhline(-thr_off, color="k", ls=":", lw=0.8)
    ax.axvspan(t0_ms, t1_ms, color="orange", alpha=0.2)
    ax.set_ylabel("Vdiff (mV)")
    ax.set_title("Vdiff = Vsf - Vref")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    mz = (ev_t >= zoom_lo) & (ev_t <= zoom_hi)
    if mz.any():
        on = ev_p[mz] == 1
        ax.scatter(ev_t[mz][on], np.full(on.sum(), 1), s=8, color="tab:blue", label="ON", zorder=3)
        ax.scatter(ev_t[mz][~on], np.full((~on).sum(), 0), s=8, color="tab:red", label="OFF", zorder=3)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["OFF", "ON"])
    ax.set_ylabel("Polarity")
    ax.set_title(f"Events in zoom ({int(mz.sum())})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for ax in axes[1]:
        ax.set_xlabel("Time (ms)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    zoom_path = os.path.join(args.out, f"graca_pulse_zoom_{tag}.png")
    fig.savefig(zoom_path, dpi=120)
    plt.close(fig)

    print(f"[{tag}] saved {full_path}")
    print(f"[{tag}] saved {zoom_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=16)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--total-us", type=int, default=80000, help="total sim time (us)")
    ap.add_argument("--pulse-start-us", type=int, default=30000, help="pulse start (us)")
    ap.add_argument("--pulse-duration-us", type=int, default=1000, help="pulse width (us)")
    ap.add_argument("--bg-current", type=float, default=10e-15, help="background photocurrent (A)")
    ap.add_argument("--pulse-current", type=float, default=1e-12, help="pulse photocurrent (A)")
    ap.add_argument("--dt-us", type=float, default=10.0, help="frame/substep interval (us)")
    ap.add_argument("--noise", action="store_true",
                    help="run both noise models: OU/FPT (stochastic_events=True) "
                         "and shot noise (stochastic_events=False, add_noise=True)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="output", help="output directory")
    args = ap.parse_args()

    if args.noise:
        variants = [
            (True, True, "stochastic_ou_fpt"),
            (False, True, "shotnoise"),
        ]
    else:
        variants = [(False, False, "no_noise")]

    for stochastic_events, add_noise, tag in variants:
        run_variant(args, stochastic_events, add_noise, tag)


if __name__ == "__main__":
    main()
