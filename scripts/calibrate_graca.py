"""Calibrate the Graça DVS pixel model against measured event-sensor data.

Workflow
--------
1. Measure observables on the real sensor (see docs/CALIBRAZIONE_IMX636.md):
   background rate vs illumination and threshold, frequency response, ...
   Store them as a CSV with one row per condition (schema below).
2. ``sensitivity``: check which model parameters the observable set can
   actually constrain before fitting.
3. ``fit``: adjust the free parameters (log-space least squares) to the
   ``calib`` rows; report residuals on untouched ``holdout`` rows.
4. ``predict``: forward-check any parameter set against any condition.
5. ``synth``: generate synthetic observations from the model itself, to
   exercise this pipeline end-to-end before real data arrives.

Observation CSV schema
----------------------
    kind,ipd_a,theta_on,theta_off,freq_hz,modulation,rate_hz,rate_err,split,label
    rate,1e-11,0.3,0.3,0,0,123.4,12.3,calib,E_sweep
    freq,1e-11,0.3,0.3,1000,0.5,98.7,9.9,holdout,f_resp

  kind        'rate' (constant background) or 'freq' (sinusoidal modulation)
  ipd_a       mean optical photocurrent in amperes (0 + dark_current = dark)
  theta_on    ON contrast threshold, natural-log e-folds of total photocurrent
  theta_off   OFF contrast threshold (same units); empty -> symmetric
  freq_hz     modulation frequency (kind='freq'; 0 for kind='rate')
  modulation  relative modulation depth m in I = I0*(1 + m*sin(2*pi*f*t))
  rate_hz     measured per-pixel event rate (ON+OFF pooled)
  rate_err    1-sigma uncertainty on rate_hz (default: 10% relative)
  split       'calib' or 'holdout' (holdout rows are never fitted)
  label       free-form

Units note: the camera sets thresholds in percent luminance change; the model
uses natural-log e-folds. Conversion hook: theta = ln(1 + percent/100).
Verify the IMX636 datasheet definition before trusting absolute values.

Examples
--------
    # Pipeline test on synthetic data (no camera needed)
    python scripts/calibrate_graca.py synth --perturb --out output/calibration/synth_obs.csv
    python scripts/calibrate_graca.py fit --observations output/calibration/synth_obs.csv

    # Real data
    python scripts/calibrate_graca.py sensitivity --observations output/calibration/imx636_obs.csv
    python scripts/calibrate_graca.py fit --observations output/calibration/imx636_obs.csv \
        --free Cpd,Cfb,Cpr,Csf,Ipr,Isf --out output/calibration/imx636_fit.json
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

# Reference parameter set: manual fit to digitized paper traces
# (scripts/model_final.py, commit 3a77270) + config/sensor_model.yaml.
DEFAULT_PARAMS = {
    "Cpd": 71.54e-15,
    "Cfb": 0.87e-15,
    "Cpr": 23.72e-15,
    "Csf": 581.0e-15,
    "Ipr": 3.0e-9,
    "Isf": 10.0e-12,
    "kappa_fb": 0.7,
    "kappa_sf": 0.7,
    "VA": 3.0,
    "UT": 25.8e-3,
    "dark_current": 1.0e-15,
    "refractory_us": 100.0,
}

# Generous log10 bounds for the optimizer; widen only with justification.
LOG_BOUNDS = {
    "Cpd": (-16.5, -11.5),
    "Cfb": (-17.0, -12.0),
    "Cpr": (-16.5, -11.5),
    "Csf": (-15.0, -10.5),
    "Ipr": (-10.5, -5.5),
    "Isf": (-13.0, -7.5),
    "kappa_fb": (math.log10(0.05), 0.0),
    "kappa_sf": (math.log10(0.05), 0.0),
    "VA": (math.log10(0.5), 1.5),
    "UT": (math.log10(10e-3), math.log10(50e-3)),
    "dark_current": (-18.0, -11.0),
}

PARAM_NAMES = tuple(DEFAULT_PARAMS)


def theta_from_camera_percent(percent: float) -> float:
    """Map a camera 'percent luminance change' threshold to model e-folds."""
    return math.log1p(percent / 100.0)


def _event_buffer_capacity(pixels: int, frame_us: int, dt_us: float,
                           refractory_us: float) -> int:
    """Exact per-frame event bound: refractory limits each pixel to
    floor(frame_us/refractory_us)+1 events (same logic as the background sweep)."""
    steps = int(round(frame_us / dt_us))
    if refractory_us <= 0:
        per_pixel = steps
    else:
        per_pixel = min(steps, int(frame_us // refractory_us) + 1)
    return pixels * max(1, per_pixel)


def _check_frame_dt(frame_us: int, dt_us: float) -> int:
    steps = frame_us / dt_us
    if not math.isfinite(steps) or steps <= 0 or steps != int(steps):
        raise ValueError(f"frame_us={frame_us} must be an integer multiple of dt_us={dt_us}")
    return int(steps)


def simulate_rate(params: dict, ipd_a: float, theta_on: float,
                  theta_off: float | None, freq_hz: float = 0.0,
                  modulation: float = 0.0, *, pixels: int = 16,
                  dt_us: float = 1.0, frames_per_period: int = 50,
                  periods: float = 5.0, warmup_periods: float = 1.0,
                  seed: int = 0, device: str = "cuda") -> dict:
    """Run the CUDA kernel and return the pooled per-pixel event rate.

    Constant background: 1 ms frames, 30 warmup + 300 measured frames.
    Modulated input: frame_us gives >= ``frames_per_period`` samples per
    modulation period; after a DC warmup the input is modulated for one
    uncounted settling period, then ``periods`` counted periods.
    Resolved shot noise (add_noise, no stochastic_events) is the reference
    path this calibration trusts.
    """
    import torch
    from neurosim_cu_esim import GracaDVSSimulator

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; the Graça kernel requires a GPU")

    if freq_hz > 0:
        frame_us = max(1, int(round(1e6 / freq_hz / frames_per_period)))
        dc_warmup = 30
        mod_warmup = max(1, int(round(warmup_periods * frames_per_period)))
        meas_frames = int(round(periods * frames_per_period))
        total_frames = dc_warmup + mod_warmup + meas_frames
    else:
        frame_us = 1000
        dc_warmup, mod_warmup, meas_frames = 30, 0, 300
        total_frames = dc_warmup + meas_frames
    dt_us = min(dt_us, float(frame_us))
    _check_frame_dt(frame_us, dt_us)

    refractory_us = params.get("refractory_us", 100.0)
    sim = GracaDVSSimulator(
        width=pixels, height=1,
        Cpd=params["Cpd"], Cfb=params["Cfb"], Cpr=params["Cpr"],
        Csf=params["Csf"], Ipr=params["Ipr"], Isf=params["Isf"],
        kappa_fb=params["kappa_fb"], kappa_sf=params["kappa_sf"],
        VA=params["VA"], UT=params["UT"],
        dark_current=params["dark_current"],
        contrast_threshold=theta_on,
        contrast_threshold_off=theta_off,
        refractory_us=refractory_us,
        dt_us=dt_us,
        add_noise=True,
        stochastic_events=False,
        init_steady_state=True,
        max_events=_event_buffer_capacity(pixels, frame_us, dt_us, refractory_us),
        seed=seed,
        device=device,
    )

    image = torch.full((1, pixels), float(ipd_a), dtype=torch.float64, device=device)
    sim(image, 0)

    events = 0
    elapsed_us = 0
    measure_start = dc_warmup + mod_warmup
    for frame_index in range(1, total_frames + 1):
        t_us = frame_index * frame_us
        if freq_hz > 0 and frame_index > dc_warmup:
            t_s = (frame_index - dc_warmup) * frame_us * 1e-6
            value = ipd_a * (1.0 + modulation * math.sin(2.0 * math.pi * freq_hz * t_s))
            image.fill_(max(0.0, value))
        ev = sim(image, t_us)
        if frame_index > measure_start:
            elapsed_us += frame_us
            if ev is not None:
                events += int(ev.p.numel())

    if elapsed_us <= 0:
        raise RuntimeError("no measurement window collected")
    elapsed_s = elapsed_us * 1e-6
    return {
        "rate_hz": events / (pixels * elapsed_s),
        "floor_hz": 0.5 / (pixels * elapsed_s),  # sub-1-event upper bound
        "events": events,
        "elapsed_s": elapsed_s,
        "frame_us": frame_us,
    }


# ---------------------------------------------------------------- observations

def read_observations(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row = {
                "kind": raw["kind"].strip(),
                "ipd_a": float(raw["ipd_a"]),
                "theta_on": float(raw["theta_on"]),
                "theta_off": (float(raw["theta_off"])
                              if (raw.get("theta_off") or "").strip() else None),
                "freq_hz": float(raw.get("freq_hz") or 0.0),
                "modulation": float(raw.get("modulation") or 0.0),
                "rate_hz": float(raw["rate_hz"]),
                "rate_err": (float(raw["rate_err"])
                             if (raw.get("rate_err") or "").strip() else None),
                "split": (raw.get("split") or "calib").strip(),
                "label": (raw.get("label") or "").strip(),
            }
            if row["rate_hz"] <= 0:
                raise ValueError(f"rate_hz must be positive in row {row['label']}")
            if row["rate_err"] is not None and row["rate_err"] <= 0:
                raise ValueError(f"rate_err must be positive in row {row['label']}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no observations in {path}")
    return rows


def predict_all(rows: list[dict], params: dict, *, pixels: int, dt_us: float,
                seed: int, device: str, frames_per_period: int = 50,
                periods: float = 5.0) -> list[dict]:
    out = []
    for i, row in enumerate(rows):
        print(f"  simulating {i + 1}/{len(rows)} ({row['label'] or row['kind']}) ...",
              flush=True)
        out.append(simulate_rate(
            params, row["ipd_a"], row["theta_on"], row["theta_off"],
            freq_hz=row["freq_hz"], modulation=row["modulation"],
            pixels=pixels, dt_us=dt_us, seed=seed, device=device,
            frames_per_period=frames_per_period, periods=periods,
        ))
    return out


def _params_from(log_values: np.ndarray, free: list[str], fixed: dict) -> dict:
    params = dict(fixed)
    params.update({name: 10.0**x for name, x in zip(free, log_values)})
    return params


def _residuals(log_values: np.ndarray, rows: list[dict], free: list[str],
               fixed: dict, *, pixels: int, dt_us: float, seed: int,
               device: str) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """Return (weighted residuals in sigma, per-row sims, raw log10 diffs).

    Raw log10 diff = log10(predicted) - log10(measured), unit-free: what the
    sensitivity analysis needs. Weighted residual divides it by the row's
    relative sigma expressed in log10 units.
    """
    params = _params_from(log_values, free, fixed)
    sims = predict_all(rows, params, pixels=pixels, dt_us=dt_us, seed=seed,
                       device=device)
    res, raw = [], []
    for row, sim in zip(rows, sims):
        meas = row["rate_hz"]
        pred = sim["rate_hz"]
        sigma_rel = row["rate_err"] / meas if row["rate_err"] else 0.10
        denom = sigma_rel / math.log(10.0)
        if pred <= 0:
            diff = math.log10(sim["floor_hz"]) - math.log10(meas)
        else:
            diff = math.log10(pred) - math.log10(meas)
        raw.append(diff)
        res.append(diff / denom)
    return np.asarray(res), sims, np.asarray(raw)


# ---------------------------------------------------------------- fit

def cmd_fit(args) -> None:
    from scipy.optimize import least_squares

    rows = read_observations(Path(args.observations))
    free = [name.strip() for name in args.free.split(",") if name.strip()]
    unknown = [name for name in free if name not in PARAM_NAMES]
    if unknown:
        raise SystemExit(f"unknown parameters: {unknown}; known: {PARAM_NAMES}")
    fixed = {name: value for name, value in DEFAULT_PARAMS.items() if name not in free}
    if args.refractory_us is not None:
        fixed["refractory_us"] = args.refractory_us

    calib = [r for r in rows if r["split"] == "calib"]
    holdout = [r for r in rows if r["split"] == "holdout"]
    if not calib:
        raise SystemExit("no 'calib' rows to fit")

    initial = {}
    for name in free:
        override = getattr(args, f"initial_{name}")
        initial[name] = override if override is not None else DEFAULT_PARAMS[name]
    x0 = np.array([math.log10(initial[name]) for name in free])
    bounds_lo = np.array([LOG_BOUNDS[name][0] for name in free])
    bounds_hi = np.array([LOG_BOUNDS[name][1] for name in free])

    print(f"Fitting {len(free)} parameters on {len(calib)} calib rows "
          f"({len(holdout)} holdout rows held out)")

    def fun(x):
        res, _, _ = _residuals(x, calib, free, fixed, pixels=args.pixels,
                               dt_us=args.dt_us, seed=args.seed, device=args.device)
        return res

    result = least_squares(fun, x0, bounds=(bounds_lo, bounds_hi),
                           xtol=1e-3, ftol=1e-3, gtol=1e-3, max_nfev=args.max_nfev,
                           # Event counts are integers: a tiny parameter step
                           # changes nothing, so the finite-difference Jacobian
                           # needs a step large enough to move the statistics
                           # (same convention as the sensitivity analysis).
                           diff_step=args.diff_step)
    fitted = {name: 10.0**x for name, x in zip(free, result.x)}

    res_calib, sims_calib, _ = _residuals(result.x, calib, free, fixed,
                                          pixels=args.pixels, dt_us=args.dt_us,
                                          seed=args.seed, device=args.device)
    report = {
        "free_parameters": {name: {"initial": initial[name], "fitted": fitted[name]}
                            for name in free},
        "fixed_parameters": fixed,
        "cost": float(result.cost),
        "calib_rms_log10": float(np.sqrt(np.mean(res_calib**2))),
        "calib_rows": [
            {"label": row["label"], "kind": row["kind"], "ipd_a": row["ipd_a"],
             "theta_on": row["theta_on"], "freq_hz": row["freq_hz"],
             "measured_hz": row["rate_hz"], "predicted_hz": sim["rate_hz"],
             "residual_sigma": r}
            for row, sim, r in zip(calib, sims_calib, res_calib)
        ],
    }
    if holdout:
        res_hold, sims_hold, _ = _residuals(result.x, holdout, free, fixed,
                                            pixels=args.pixels, dt_us=args.dt_us,
                                            seed=args.seed, device=args.device)
        report["holdout_rms_log10"] = float(np.sqrt(np.mean(res_hold**2)))
        report["holdout_rows"] = [
            {"label": row["label"], "measured_hz": row["rate_hz"],
             "predicted_hz": sim["rate_hz"], "residual_sigma": r}
            for row, sim, r in zip(holdout, sims_hold, res_hold)
        ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFit cost={result.cost:.3f}, calib RMS={report['calib_rms_log10']:.2f} "
          "sigma(log10)")
    if "holdout_rms_log10" in report:
        print(f"holdout RMS={report['holdout_rms_log10']:.2f} sigma(log10)")
    for name in free:
        print(f"  {name}: {initial[name]:.4g} -> {fitted[name]:.4g}")
    print(f"Saved {out_path}")

    yaml_path = out_path.with_suffix(".yaml")
    lines = ["# Auto-generated by calibrate_graca.py — merge into config/sensor_model.yaml",
             "# simulator_params.graca (only calibrated keys that moved):"]
    moved = False
    for name in free:
        if abs(math.log10(fitted[name] / initial[name])) > 0.02:
            lines.append(f"    {name}: {fitted[name]:.6g}")
            moved = True
    if not moved:
        lines.append("    # (no parameter moved more than 2%)")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {yaml_path}")


# ---------------------------------------------------------------- sensitivity

def cmd_sensitivity(args) -> None:
    rows = read_observations(Path(args.observations))
    calib = [r for r in rows if r["split"] == "calib"]
    free = [name.strip() for name in args.free.split(",") if name.strip()]
    unknown = [name for name in free if name not in PARAM_NAMES]
    if unknown:
        raise SystemExit(f"unknown parameters: {unknown}; known: {PARAM_NAMES}")
    fixed = {name: value for name, value in DEFAULT_PARAMS.items() if name not in free}
    x0 = np.array([math.log10(DEFAULT_PARAMS[name]) for name in free])
    h = 0.02  # log10 step for central differences

    print(f"Sensitivity of {len(calib)} observables to {len(free)} parameters "
          f"(central differences, h={h} dex)")
    J = np.zeros((len(calib), len(free)))
    for j, name in enumerate(free):
        plus = x0.copy()
        minus = x0.copy()
        plus[j] += h
        minus[j] -= h
        _, _, raw_plus = _residuals(plus, calib, free, fixed, pixels=args.pixels,
                                    dt_us=args.dt_us, seed=args.seed, device=args.device)
        _, _, raw_minus = _residuals(minus, calib, free, fixed, pixels=args.pixels,
                                     dt_us=args.dt_us, seed=args.seed, device=args.device)
        J[:, j] = (raw_plus - raw_minus) / (2 * h)

    col_norm = np.linalg.norm(J, axis=0)
    print(f"{'parameter':<14} {'||J_col||':>10}  verdict")
    weak = []
    for name, norm in zip(free, col_norm):
        verdict = "weak" if norm < 0.5 else ("moderate" if norm < 2.0 else "strong")
        if norm < 0.5:
            weak.append(name)
        print(f"{name:<14} {norm:>10.3f}  {verdict}")
    if weak:
        print(f"\nWARNING: weakly identifiable from this observable set: {weak}. "
              "Fix them to literature/SPICE priors or add observables "
              "(ISI/time-correlation, frequency response, step latency).")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["parameter"] + [f"dlog10rate_dlog10p[{r['label'] or r['kind']}]"
                                         for r in calib])
        for j, name in enumerate(free):
            writer.writerow([name] + [f"{J[i, j]:.4f}" for i in range(len(calib))])
    print(f"Saved {out_path}")


# ---------------------------------------------------------------- predict / synth

def cmd_predict(args) -> None:
    params = dict(DEFAULT_PARAMS)
    if args.params_json:
        params.update(json.loads(Path(args.params_json).read_text(encoding="utf-8")))
    result = simulate_rate(params, args.ipd_a, args.theta_on, args.theta_off,
                           freq_hz=args.freq_hz, modulation=args.modulation,
                           pixels=args.pixels, dt_us=args.dt_us, seed=args.seed,
                           device=args.device)
    print(json.dumps(result, indent=2))


def cmd_synth(args) -> None:
    """Generate synthetic observations from DEFAULT_PARAMS (pipeline test).

    Thresholds are chosen as multiples of the stationary Vsf-noise sigma at
    each illumination level (the same convention as Fig. 6A and
    graca_background_sweep.py), because the model's contrast_threshold maps
    to volts through a current-dependent loop gain.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from graca_background_sweep import stationary_vsf_sigma

    params = dict(DEFAULT_PARAMS)
    if args.perturb:
        rng = np.random.default_rng(args.seed + 9999)
        print("Synthetic 'truth' uses perturbed parameters:")
        for name in ("Cpd", "Cfb", "Cpr", "Csf", "Ipr", "Isf"):
            params[name] *= 10.0 ** rng.uniform(-0.3, 0.3)
            print(f"  {name}: {DEFAULT_PARAMS[name]:.4g} -> {params[name]:.4g}")

    # e-fold threshold equivalent to `sigma` stationary-noise sigmas at a
    # given total photocurrent (mirrors graca_background_sweep.main).
    def contrast_for_sigma(total_a: float, sigma: float) -> float:
        sigma_v, _ = stationary_vsf_sigma(total_a, Ipr=params["Ipr"],
                                          Cpd=params["Cpd"], Cfb=params["Cfb"],
                                          Cpr=params["Cpr"], Csf=params["Csf"],
                                          Isf=params["Isf"],
                                          kappa_fb=params["kappa_fb"],
                                          kappa_sf=params["kappa_sf"],
                                          VA=params["VA"], UT=params["UT"])
        loop_gain = params["kappa_fb"] ** 2 * params["VA"] / (2 * params["UT"])
        gain = (params["kappa_sf"] * params["UT"] / params["kappa_fb"]
                * loop_gain / (1 + loop_gain))
        return sigma * sigma_v / gain

    rows = []
    # Rate vs illumination at two noise-sigma thresholds (calib) ...
    for ipd in (1e-13, 1e-12, 1e-11, 1e-10):
        total = ipd + params["dark_current"]
        for sigma in (2.5, 3.5):
            rows.append(("rate", ipd, contrast_for_sigma(total, sigma), None,
                         0.0, 0.0, "calib", f"E_sweep_{sigma}sig"))
    # ... frequency response (holdout) and a dark row (calib).
    dark_total = params["dark_current"]
    for freq in (200.0, 2000.0):
        rows.append(("freq", 1e-11, contrast_for_sigma(1e-11 + dark_total, 3.0),
                     None, freq, 0.5, "holdout", "f_resp"))
    rows.append(("rate", 0.0, contrast_for_sigma(dark_total, 3.0), None,
                 0.0, 0.0, "calib", "dark"))

    out = []
    for kind, ipd, theta, theta_off, freq, mod, split, label in rows:
        sim = simulate_rate(params, ipd, theta, theta_off, freq_hz=freq,
                            modulation=mod, pixels=args.pixels, dt_us=args.dt_us,
                            seed=args.seed, device=args.device)
        rate = sim["rate_hz"]
        if rate <= 0:
            print(f"  {label:<16} ipd={ipd:.1e} -> 0 events; row dropped "
                  "(real protocols should pick thresholds with measurable rates)")
            continue
        # Synthetic 'measurement' error: Poisson-like + 5% systematic.
        err = math.sqrt(max(rate, 1.0) / (args.pixels * sim["elapsed_s"])) + 0.05 * rate
        out.append({
            "kind": kind, "ipd_a": ipd, "theta_on": theta,
            "theta_off": theta_off if theta_off is not None else "",
            "freq_hz": freq, "modulation": mod,
            "rate_hz": f"{rate:.6g}", "rate_err": f"{err:.6g}",
            "split": split, "label": label,
        })
        print(f"  {label:<10} ipd={ipd:.1e} theta={theta} freq={freq:g} "
              f"-> {rate:.4g} Hz/px")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(f"Saved {len(out)} synthetic observations to {out_path}")

    # Sidecar with the generating parameters, so a later fit can be scored
    # against the known truth (parameter recovery check).
    truth_path = out_path.with_suffix(".truth.json")
    truth_path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"Saved generating parameters to {truth_path}")


def add_sim_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pixels", type=int, default=16)
    parser.add_argument("--dt-us", type=float, default=1.0, dest="dt_us")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="generate synthetic observations from the model")
    add_sim_flags(p)
    p.add_argument("--perturb", action="store_true",
                   help="perturb C/I parameters so a fit has something to recover")
    p.add_argument("--out", default="output/calibration/synth_obs.csv")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("fit", help="fit free parameters to observations")
    add_sim_flags(p)
    p.add_argument("--observations", required=True)
    p.add_argument("--free", default="Cpd,Cfb,Cpr,Csf,Ipr,Isf",
                   help="comma-separated parameter names to fit")
    p.add_argument("--refractory-us", type=float, default=None, dest="refractory_us",
                   help="measured refractory period to fix (else model default)")
    p.add_argument("--max-nfev", type=int, default=60, dest="max_nfev")
    p.add_argument("--diff-step", type=float, default=0.02, dest="diff_step",
                   help="finite-difference step in log10 units (event counts are "
                        "integers; tiny steps give a zero Jacobian). Default 0.02 dex.")
    p.add_argument("--out", default="output/calibration/fit_result.json")
    for name in PARAM_NAMES:
        p.add_argument(f"--initial-{name.lower()}", type=float, default=None,
                       dest=f"initial_{name}",
                       help=f"initial value for {name} (default: {DEFAULT_PARAMS[name]})")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("sensitivity", help="identifiability check "
                                            "(finite-difference Jacobian)")
    add_sim_flags(p)
    p.add_argument("--observations", required=True)
    p.add_argument("--free", default="Cpd,Cfb,Cpr,Csf,Ipr,Isf")
    p.add_argument("--out", default="output/calibration/sensitivity.csv")
    p.set_defaults(func=cmd_sensitivity)

    p = sub.add_parser("predict", help="predict one observable for given parameters")
    add_sim_flags(p)
    p.add_argument("--kind", choices=("rate", "freq"), default="rate")
    p.add_argument("--ipd-a", type=float, required=True, dest="ipd_a")
    p.add_argument("--theta-on", type=float, required=True, dest="theta_on")
    p.add_argument("--theta-off", type=float, default=None, dest="theta_off")
    p.add_argument("--freq-hz", type=float, default=0.0, dest="freq_hz")
    p.add_argument("--modulation", type=float, default=0.0)
    p.add_argument("--params-json", default=None, dest="params_json",
                   help="JSON file with parameter overrides")
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()