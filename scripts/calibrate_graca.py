"""Calibrate the Graça DVS pixel model against measured event-sensor data.

Events constrain only some combinations of the circuit parameters. The script
therefore reports how well each parameter is determined, and refuses to hide it:

  sensitivity  which parameters the observations can determine, before fitting
  fit          least squares on the 'calib' rows, uncertainties, 'holdout' check
  predict      model values for the conditions in an observation file
  synth        synthetic observations with known parameters, to test all this

Measured noise rates alone leave Cpd, Cfb, Cpr and Ipr uncertain by one to two
decades. Add latencies at several light levels: see docs/CALIBRAZIONE_IMX636.md
in EBSL.

Observation CSV (one row per condition; unused columns may be empty)
--------------------------------------------------------------------
    kind,ipd_a,theta_on,theta_off,contrast,freq_hz,modulation,value,error,split,label
    rate,1e-13,0.06,,,,,430,22,calib,bright noise
    latency,1e-13,0.22,,2,,,660,40,calib,step x2
    freq,1e-12,0.22,,,200,0.5,520,30,holdout,sine

  kind       rate:    noise events, ON+OFF, Hz per pixel, constant light
             latency: median time (us) from a light step to the first event of
                      the step's polarity. Subtract the readout delay first
             freq:    events, ON+OFF, Hz per pixel, light I*(1 + m*sin(2*pi*f*t))
  ipd_a      optical photocurrent before the step (A), without dark current
  theta_on, theta_off   natural-log contrast; empty theta_off = symmetric.
             Measure them (S-curve) with slow stimuli; they are not fitted
  contrast   light after the step / light before it (latency only)
  error      1-sigma, same unit as value; empty = 10%
  split      'calib' or 'holdout' (never fitted)

Example (the synthetic test takes a few minutes)
-----------------------------------------------
    python scripts/calibrate_graca.py synth --perturb Csf,Isf,Cfb --out output/calibration/synth_obs.csv
    python scripts/calibrate_graca.py sensitivity --observations output/calibration/synth_obs.csv
    python scripts/calibrate_graca.py fit --observations output/calibration/synth_obs.csv --free Csf,Isf,Cfb
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

# Same values as config/sensor_model.yaml in EBSL. Pass that file with --config
# so that the parameters held fixed are the ones the pipeline uses.
DEFAULT_PARAMS = {
    "Cpd": 71.54e-15, "Cfb": 1.0e-15, "Cpr": 23.72e-15, "Csf": 581.0e-15,
    "Ipr": 3.0e-9, "Isf": 100.0e-12,
    "kappa_fb": 0.7, "kappa_sf": 0.7, "VA": 3.0, "UT": 25.8e-3,
    "dark_current": 1.0e-15, "Ileak": 0.0, "leak_photo_ratio": 0.0,
    "refractory_us": 100.0,
    # Multiplies ipd_a: error of the lux -> ampere conversion, not a pixel value.
    "current_scale": 1.0,
}
YAML_KEYS = {
    "Cpd": "photodiode_capacitance_F", "Cfb": "feedback_capacitance_F",
    "Cpr": "photoreceptor_output_capacitance_F",
    "Csf": "source_follower_capacitance_F",
    "Ipr": "photoreceptor_bias_current_A", "Isf": "source_follower_bias_current_A",
    "kappa_fb": "feedback_subthreshold_slope",
    "kappa_sf": "source_follower_subthreshold_slope",
    "VA": "early_voltage_V", "UT": "thermal_voltage_V",
    "dark_current": "dark_current_A", "Ileak": "reset_leak_current_A",
    "leak_photo_ratio": "reset_leak_photocurrent_ratio",
    "refractory_us": "refractory_period_us",
}
FITTABLE = ("Cpd", "Cfb", "Cpr", "Csf", "Ipr", "Isf", "dark_current", "current_scale")
MAX_CHANGE_DEX = 1.5   # bounds of the fit around the initial value
STEP_DEX = 0.08        # finite-difference step: must exceed the event-count noise
MODEL_ERROR = 0.04     # relative: effect of the 5 us time step on noise rates
WELL_DETERMINED_DEX = 0.15
FIELDS = ("kind", "ipd_a", "theta_on", "theta_off", "contrast", "freq_hz",
          "modulation", "value", "error", "split", "label")


# ---------------------------------------------------------------- simulation

class Simulation:
    """Simulate observation rows; rows sharing thresholds run as one array."""

    def __init__(self, *, pixels=2048, dt_us=5.0, seed=0, large_signal="lpv",
                 device="cuda"):
        self.pixels, self.dt_us, self.seed = pixels, dt_us, seed
        self.large_signal, self.device = large_signal, device

    def __call__(self, rows, params):
        """Return (values, relative statistical error of each value)."""
        groups = {}
        for index, row in enumerate(rows):
            key = (row["kind"], row["theta_on"], row["theta_off"],
                   row["freq_hz"] if row["kind"] == "freq" else None)
            groups.setdefault(key, []).append(index)
        values, errors = np.zeros(len(rows)), np.zeros(len(rows))
        for (kind, *_), indices in groups.items():
            run = {"rate": self._rate, "freq": self._freq, "latency": self._latency}[kind]
            values[indices], errors[indices] = run([rows[i] for i in indices], params)
        return values, errors

    def _start(self, rows, params, frame_us):
        import torch
        from neurosim_cu_esim import GracaDVSSimulator

        circuit = {k: v for k, v in params.items() if k != "current_scale"}
        steps = math.ceil(frame_us / self.dt_us)
        refractory = params["refractory_us"]
        per_pixel = steps if refractory <= 0 else min(steps, int(frame_us // refractory) + 1)
        sim = GracaDVSSimulator(
            width=self.pixels, height=len(rows), dt_us=self.dt_us, seed=self.seed,
            contrast_threshold=rows[0]["theta_on"],
            contrast_threshold_off=rows[0]["theta_off"],
            large_signal=self.large_signal, add_noise=True,
            max_events=self.pixels * len(rows) * per_pixel, device=self.device, **circuit)
        light = torch.tensor([r["ipd_a"] * params["current_scale"] for r in rows],
                             dtype=torch.float64, device=self.device)
        image = light[:, None].expand(-1, self.pixels).contiguous()
        sim(image, 0)
        return sim, image

    def _add(self, counts, events):
        import torch
        if events is not None:
            pixel = events.y.long() * self.pixels + events.x.long()
            counts += torch.bincount(pixel, minlength=counts.numel())

    def _summary(self, counts, n_rows, elapsed_s):
        """Rate and its relative error, from the spread between pixels.

        Noise events come in clusters, so the Poisson error would be too small.
        """
        per_pixel = counts.view(n_rows, -1).double()
        mean = per_pixel.mean(1).cpu().numpy()
        error = (per_pixel.std(1) / math.sqrt(self.pixels)).cpu().numpy()
        # No events: use half an event, uncertain by about a factor e.
        value = np.where(mean > 0, mean, 0.5 / self.pixels)
        return value / elapsed_s, np.where(mean > 0, error / value, 1.0)

    def _rate(self, rows, params, frame_us=5000, warmup=4, measured=10):
        import torch
        sim, image = self._start(rows, params, frame_us)
        counts = torch.zeros(image.numel(), dtype=torch.int64, device=self.device)
        for i in range(1, warmup + measured + 1):
            events = sim(image, i * frame_us)
            if i > warmup:
                self._add(counts, events)
        return self._summary(counts, len(rows), measured * frame_us * 1e-6)

    def _freq(self, rows, params, frames_per_period=50, warmup=1, periods=4):
        import torch
        frame_us = max(1, round(1e6 / rows[0]["freq_hz"] / frames_per_period))
        settle_us = 20000
        sim, image = self._start(rows, params, max(frame_us, 2000))
        for i in range(1, 11):
            sim(image, i * settle_us // 10)
        depth = torch.tensor([r["modulation"] for r in rows], dtype=torch.float64,
                             device=self.device)[:, None]
        counts = torch.zeros(image.numel(), dtype=torch.int64, device=self.device)
        for i in range(1, (warmup + periods) * frames_per_period + 1):
            phase = 2 * math.pi * rows[0]["freq_hz"] * i * frame_us * 1e-6
            events = sim(image * (1 + depth * math.sin(phase)), settle_us + i * frame_us)
            if i > warmup * frames_per_period:
                self._add(counts, events)
        elapsed_s = periods * frames_per_period * frame_us * 1e-6
        return self._summary(counts, len(rows), elapsed_s)

    def _latency(self, rows, params, frame_us=2000, warmup=10, window=10):
        import torch
        sim, image = self._start(rows, params, frame_us)
        for i in range(1, warmup + 1):
            sim(image, i * frame_us)
        start = warmup * frame_us
        contrast = torch.tensor([r["contrast"] for r in rows], dtype=torch.float64,
                                device=self.device)
        stepped = image * contrast[:, None]
        first = torch.full((image.numel(),), float(window * frame_us),
                           dtype=torch.float64, device=self.device)
        sim(stepped, start + 1)  # 1 us edge
        for i in range(1, window + 1):
            events = sim(stepped, start + 1 + i * frame_us)
            if events is None:
                continue
            row = events.y.long()
            wanted = events.p.bool() == (contrast > 1)[row]
            pixel = (row * self.pixels + events.x.long())[wanted]
            delay = events.t.to(torch.float64)[wanted] - start
            first.scatter_reduce_(0, pixel, delay, "amin")
            if bool((first.view(len(rows), -1) < window * frame_us)
                    .double().mean(1).min() > 0.5):
                break
        # Median and its 1-sigma order statistics.
        half = 0.5 / math.sqrt(self.pixels)
        levels = torch.tensor([0.5 - half, 0.5, 0.5 + half], dtype=torch.float64,
                              device=self.device)
        low, median, high = torch.quantile(
            first.view(len(rows), -1), levels, dim=1).cpu().numpy()
        return median, (high - low) / (2 * median)


# ---------------------------------------------------------------- observations

def read_observations(path):
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {"kind", "ipd_a", "theta_on", "value"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        raw_rows = list(reader)
    rows = []
    for number, raw in enumerate(raw_rows, start=2):
        def cell(name, default=None):
            text = (raw.get(name) or "").strip()
            return float(text) if text else default
        row = {
            "kind": raw["kind"].strip(), "ipd_a": cell("ipd_a"),
            "theta_on": cell("theta_on"), "theta_off": cell("theta_off"),
            "contrast": cell("contrast"), "freq_hz": cell("freq_hz"),
            "modulation": cell("modulation"), "value": cell("value"),
            "split": (raw.get("split") or "").strip() or "calib",
            "label": (raw.get("label") or "").strip(),
        }
        where = f"{path}, line {number}"
        if row["kind"] not in ("rate", "latency", "freq"):
            raise ValueError(f"{where}: unknown kind {row['kind']!r}")
        if row["split"] not in ("calib", "holdout"):
            raise ValueError(f"{where}: split must be calib or holdout")
        if row["value"] is None or row["value"] <= 0:
            raise ValueError(f"{where}: value must be positive")
        if row["kind"] == "latency" and (not row["contrast"] or row["contrast"] <= 0
                                         or row["contrast"] == 1):
            raise ValueError(f"{where}: latency needs a contrast other than 1")
        if row["kind"] == "freq" and not (row["freq_hz"] and row["modulation"]):
            raise ValueError(f"{where}: freq needs freq_hz and modulation")
        row["error"] = cell("error", 0.1 * row["value"])
        if row["error"] <= 0:
            raise ValueError(f"{where}: error must be positive")
        rows.append(row)
    if not rows:
        raise ValueError(f"no observations in {path}")
    return rows


def sigma_dex(rows, simulation_error):
    """Total error of each row (measurement, simulation, time step), in decades."""
    measured = np.array([r["error"] / r["value"] for r in rows])
    return np.sqrt(measured**2 + simulation_error**2 + MODEL_ERROR**2) / math.log(10)


# ---------------------------------------------------------------- estimation

def with_offsets(params, names, offsets):
    out = dict(params)
    for name, offset in zip(names, offsets):
        out[name] = params[name] * 10.0**offset
    return out


def jacobian(simulation, rows, params, names, offsets, sigma):
    """d(residual in sigma) / d(log10 parameter), central differences.

    Every run uses the same random seed, so most of the noise cancels.
    """
    columns = []
    for j in range(len(names)):
        shift = np.zeros(len(names))
        shift[j] = STEP_DEX
        high, _ = simulation(rows, with_offsets(params, names, offsets + shift))
        low, _ = simulation(rows, with_offsets(params, names, offsets - shift))
        columns.append(np.log10(high / low) / (2 * STEP_DEX) / sigma)
    return np.array(columns).T


def uncertainties(jac):
    """1-sigma of each parameter (decades) with all the others free."""
    if jac.shape[0] < jac.shape[1]:
        return np.full(jac.shape[1], np.inf)
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    if s[-1] <= 1e-9 * s[0]:
        return np.full(jac.shape[1], np.inf)
    return np.sqrt(((vt.T / s) ** 2).sum(1))


def determined_subset(jac, names):
    """Fix the least determined parameter until all the others are determined."""
    keep = list(range(len(names)))
    while keep:
        sigma = uncertainties(jac[:, keep])
        if np.isfinite(sigma).all() and sigma.max() <= WELL_DETERMINED_DEX:
            break
        if np.isfinite(sigma).all():
            worst = int(np.argmax(sigma))
        else:
            worst = int(np.argmin(np.linalg.norm(jac[:, keep], axis=0)))
        keep.pop(worst)
    return [names[i] for i in keep]


def fit(simulation, rows, params, names, max_nfev=12):
    from scipy.optimize import least_squares

    target = np.array([r["value"] for r in rows])
    x = np.zeros(len(names))
    # The simulation error depends on the event count, hence on the parameters:
    # fit with the starting errors, then again with those at the first solution.
    for round_number in (1, 2):
        _, error = simulation(rows, with_offsets(params, names, x))
        sigma = sigma_dex(rows, error)

        def residual(x):
            model, _ = simulation(rows, with_offsets(params, names, x))
            value = np.log10(model / target) / sigma
            print(f"  round {round_number} chi2 = {value @ value:9.2f}  " + "  ".join(
                f"{n}={params[n] * 10**o:.3g}" for n, o in zip(names, x)), flush=True)
            return value

        result = least_squares(
            residual, x,
            jac=lambda x: jacobian(simulation, rows, params, names, x, sigma),
            bounds=(-MAX_CHANGE_DEX, MAX_CHANGE_DEX), x_scale=0.3,
            ftol=1e-2, xtol=1e-2, gtol=1e-3, max_nfev=max_nfev)
        x = result.x
    dof = len(rows) - len(names)
    chi2 = float(result.fun @ result.fun)
    # A poor fit means underestimated errors or a wrong model: widen, never shrink.
    widen = math.sqrt(max(1.0, chi2 / dof)) if dof > 0 else 1.0
    return {
        "params": with_offsets(params, names, result.x),
        "sigma_dex": uncertainties(result.jac) * widen,
        "at_bound": [n for n, o in zip(names, result.x) if abs(o) > 0.98 * MAX_CHANGE_DEX],
        "chi2": chi2, "dof": dof, "residuals": result.fun,
        "converged": bool(result.success),
    }


# ---------------------------------------------------------------- commands

def load_params(args):
    params = dict(DEFAULT_PARAMS)
    if args.config:
        import yaml
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        section = config["simulator_params"]["graca"]
        for name, key in YAML_KEYS.items():
            if section.get(key) is not None:
                params[name] = float(section[key])
        args.large_signal = args.large_signal or section.get("large_signal_model")
    for item in args.set:
        name, separator, value = item.partition("=")
        if name not in params or not separator:
            raise SystemExit(f"--set expects NAME=VALUE with NAME in {list(params)}")
        params[name] = float(value)
    return params


def parse_names(text):
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in FITTABLE]
    if unknown or not names or len(set(names)) != len(names):
        raise SystemExit(f"choose distinct parameters among {FITTABLE}, got {names}")
    return names


def make_simulation(args):
    return Simulation(pixels=args.pixels, dt_us=args.dt_us, seed=args.seed,
                      large_signal=args.large_signal or "lpv", device=args.device)


def describe(row):
    text = f"{row['kind']:<7} {row['ipd_a']:.2e} A  theta {row['theta_on']:.3g}"
    return f"{text}  {row['label']}"


def factor(dex):
    return f"x/÷ {10**dex:.2f}" if math.isfinite(dex) and dex < 6 else "undetermined"


def cmd_sensitivity(args):
    params, names = load_params(args), parse_names(args.free)
    rows = [r for r in read_observations(args.observations) if r["split"] == "calib"]
    if not rows:
        raise SystemExit("no 'calib' rows")
    simulation = make_simulation(args)
    _, error = simulation(rows, params)
    jac = jacobian(simulation, rows, params, names, np.zeros(len(names)),
                   sigma_dex(rows, error))
    alone = [uncertainties(jac[:, [j]])[0] if jac[:, j].any() else math.inf
             for j in range(len(names))]
    print(f"{len(rows)} observations. Expected 1-sigma uncertainty:")
    print(f"  {'parameter':<14} {'all others known':<18} all listed free")
    for name, single, joint in zip(names, alone, uncertainties(jac)):
        print(f"  {name:<14} {factor(single):<18} {factor(joint)}")
    subset = determined_subset(jac, names)
    print("Determined together (within a factor "
          f"{10**WELL_DETERMINED_DEX:.1f}): {','.join(subset) or 'none'}")
    fixed = [n for n in names if n not in subset]
    if fixed:
        print(f"Keep fixed, or add observations: {','.join(fixed)}")
    return subset


def write_yaml(path, names, result, observations):
    lines = [
        f"# calibrate_graca.py fit of {observations}",
        "# Replace these keys under simulator_params.graca in config/sensor_model.yaml.",
        "# The values hold only together with the parameters that were kept fixed.",
    ]
    for name, sigma in zip(names, result["sigma_dex"]):
        value = result["params"][name]
        if name == "current_scale":
            lines.append(f"# current_scale = {value:.4g} ({factor(sigma)}): correct the "
                         "lux -> ampere conversion, not the sensor")
        else:
            lines.append(f"    {YAML_KEYS[name]}: {value:.4e}  # {factor(sigma)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_fit(args):
    params, names = load_params(args), parse_names(args.free)
    rows = read_observations(args.observations)
    calib = [r for r in rows if r["split"] == "calib"]
    holdout = [r for r in rows if r["split"] == "holdout"]
    if len(calib) <= len(names):
        raise SystemExit(f"{len(calib)} calib rows cannot determine {len(names)} parameters")
    simulation = make_simulation(args)
    print(f"Fitting {names} on {len(calib)} rows, {len(holdout)} held out")
    result = fit(simulation, calib, params, names, args.max_nfev)

    print(f"chi2/dof = {result['chi2']:.1f}/{result['dof']}")
    report = {"observations": str(args.observations), "large_signal": simulation.large_signal,
              "free": {}, "fixed": {n: v for n, v in params.items() if n not in names},
              "chi2": result["chi2"], "dof": result["dof"], "converged": result["converged"],
              "rows": []}
    problems = []
    for name, sigma in zip(names, result["sigma_dex"]):
        value = result["params"][name]
        print(f"  {name:<14} {params[name]:.4g} -> {value:.4g}  {factor(sigma)}")
        report["free"][name] = {"initial": params[name], "fitted": value,
                                "sigma_dex": sigma if math.isfinite(sigma) else None}
        if sigma > WELL_DETERMINED_DEX:
            problems.append(f"{name} is not determined by these observations: fix it")
    if result["at_bound"]:
        problems.append(f"at the edge of the search range: {result['at_bound']}")
    if not result["converged"]:
        problems.append("not converged: raise --max-nfev")
    if result["chi2"] > 2 * result["dof"]:
        problems.append("poor fit: errors underestimated or model not adequate")

    residuals = list(result["residuals"])
    if holdout:
        model, error = simulation(holdout, result["params"])
        held = np.log10(model / [r["value"] for r in holdout]) / sigma_dex(holdout, error)
        residuals += list(held)
        rms = float(np.sqrt(np.mean(held**2)))
        report["holdout_rms_sigma"] = rms
        print(f"holdout: RMS residual {rms:.2f} sigma over {len(holdout)} rows")
        if rms > 2:
            problems.append("holdout rows are not predicted")
    for row, residual in zip(calib + holdout, residuals):
        report["rows"].append({**row, "residual_sigma": float(residual)})
    report["problems"] = problems
    for problem in problems:
        print(f"WARNING: {problem}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_yaml(out.with_suffix(".yaml"), names, result, args.observations)
    print(f"Saved {out} and {out.with_suffix('.yaml')}")
    return report


def cmd_predict(args):
    params = load_params(args)
    rows = read_observations(args.observations)
    values, _ = make_simulation(args)(rows, params)
    for row, value in zip(rows, values):
        unit = "us" if row["kind"] == "latency" else "Hz"
        print(f"  {describe(row):<60} measured {row['value']:.4g}  model {value:.4g} {unit}")


def synthetic_design():
    """Conditions of the protocol: 1 to 3000 lux at 7.7 fA/lux."""
    rows = []

    def add(kind, ipd, theta, split="calib", **extra):
        row = dict.fromkeys(FIELDS)
        row.update(kind=kind, ipd_a=ipd, theta_on=theta, split=split, label="synthetic", **extra)
        rows.append(row)

    levels = [7.7e-15 * lux for lux in (1, 5, 30, 300, 3000)]
    for theta in (0.04, 0.06, 0.1):
        for ipd in levels:
            add("rate", ipd, theta, "holdout" if ipd == levels[2] else "calib")
    for ipd in levels:
        add("latency", ipd, 0.22, "holdout" if ipd == levels[2] else "calib", contrast=2.0)
    for freq in (100.0, 1000.0):
        add("freq", levels[3], 0.22, "holdout", freq_hz=freq, modulation=0.5)
    return rows


def cmd_synth(args):
    params = load_params(args)
    rng = np.random.default_rng(args.seed + 9999)
    truth = dict(params)
    for name in (parse_names(args.perturb) if args.perturb else []):
        truth[name] *= 10.0 ** rng.uniform(-0.3, 0.3)
        print(f"  {name}: {params[name]:.4g} -> {truth[name]:.4g}")
    # Not the seed a fit uses: the noise must differ from the fitted model's.
    args.seed += 1
    rows = synthetic_design()
    values, errors = make_simulation(args)(rows, truth)
    kept = []
    for row, value, error in zip(rows, values, errors):
        if error > 0.05:
            continue  # too few events: the "measurement" would be worse than stated
        relative = 0.05
        row["value"] = f"{value * (1 + relative * rng.standard_normal()):.6g}"
        row["error"] = f"{value * relative:.6g}"
        kept.append(row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(kept)
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=2) + "\n",
                                              encoding="utf-8")
    print(f"Saved {len(kept)} observations with 5% error to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="sensor_model.yaml with the starting parameters")
    common.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override one starting parameter (repeatable)")
    common.add_argument("--large-signal", choices=("lpv", "nonlinear"),
                        help="default: the config's, else lpv")
    common.add_argument("--pixels", type=int, default=2048, help="simulated pixels per row")
    common.add_argument("--dt-us", type=float, default=5.0,
                        help="time step; 5 us keeps noise rates within about 4%% of 1 us")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--device", default="cuda")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", parents=[common], help="synthetic observations")
    p.add_argument("--perturb", default="", help="parameters to change by up to a factor 2")
    p.add_argument("--out", default="output/calibration/synth_obs.csv")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("sensitivity", parents=[common], help="what can be determined")
    p.add_argument("--observations", required=True)
    p.add_argument("--free", default=",".join(FITTABLE))
    p.set_defaults(func=cmd_sensitivity)

    p = sub.add_parser("fit", parents=[common], help="fit parameters")
    p.add_argument("--observations", required=True)
    p.add_argument("--free", default="Csf,Isf,Cfb",
                   help="parameters to fit; choose them with 'sensitivity'")
    p.add_argument("--max-nfev", type=int, default=12)
    p.add_argument("--out", default="output/calibration/fit_result.json")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("predict", parents=[common], help="compare model and observations")
    p.add_argument("--observations", required=True)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
