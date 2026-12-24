import json

import numpy as np
import pytest
import torch

from scripts import calibrate_graca as cal

HEADER = "kind,ipd_a,theta_on,theta_off,contrast,freq_hz,modulation,value,error,split,label\n"
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def observations(tmp_path, *lines):
    path = tmp_path / "obs.csv"
    path.write_text(HEADER + "\n".join(lines) + "\n")
    return path


def test_defaults_for_empty_cells(tmp_path):
    row, = cal.read_observations(observations(tmp_path, "rate,1e-13,0.1,,,,,50,,,"))
    assert row["theta_off"] is None
    assert row["error"] == 5.0
    assert row["split"] == "calib"


@pytest.mark.parametrize("line", [
    "speed,1e-13,0.1,,,,,50,,,",
    "rate,1e-13,0.1,,,,,0,,,",
    "rate,1e-13,0.1,,,,,50,-1,,",
    "rate,1e-13,0.1,,,,,50,,test,",
    "latency,1e-13,0.1,,,,,50,,,",
    "latency,1e-13,0.1,,1,,,50,,,",
    "freq,1e-13,0.1,,,100,,50,,,",
])
def test_invalid_rows_are_rejected(tmp_path, line):
    with pytest.raises(ValueError, match="line 2"):
        cal.read_observations(observations(tmp_path, line))


def test_uncertainty_matches_the_covariance():
    jac = np.array([[10.0, 0.0], [0.0, 20.0], [5.0, 5.0]])
    expected = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)))
    np.testing.assert_allclose(cal.uncertainties(jac), expected)


def test_degenerate_and_insensitive_parameters_are_not_determined():
    a = np.array([30.0, 10.0, 0.0, 20.0])
    b = np.array([0.0, 20.0, 30.0, 10.0])
    jac = np.column_stack([a, a, b, np.zeros(4)])   # A and B act identically
    assert np.isinf(cal.uncertainties(jac)).all()
    assert np.isinf(cal.uncertainties(jac[:1, :2])).all()
    subset = cal.determined_subset(jac, ["A", "B", "C", "D"])
    assert "C" in subset and "D" not in subset
    assert ("A" in subset) != ("B" in subset)


@needs_cuda
def test_rows_keep_their_order_and_physics():
    rows = [
        {"kind": kind, "ipd_a": ipd, "theta_on": 0.2, "theta_off": None,
         "contrast": contrast, "freq_hz": None, "modulation": None}
        for kind, ipd, contrast in [
            ("latency", 2.3e-11, 2.0), ("rate", 2.3e-13, None),
            ("latency", 3.9e-14, 2.0), ("latency", 2.3e-11, 0.5)]
    ]
    for row in rows:
        if row["kind"] == "rate":
            row["theta_on"] = 0.05
    simulation = cal.Simulation(pixels=256, dt_us=10.0)
    values, errors = simulation(rows, cal.DEFAULT_PARAMS)
    assert values[2] > 3 * values[0]          # dark pixels are slower
    assert 0 < values[3] < 20000              # OFF step gives OFF events
    assert values[1] > 100
    assert 0 < errors[1] < 0.2


@needs_cuda
def test_fit_recovers_a_known_parameter_and_writes_pipeline_keys(tmp_path):
    fast = ["--pixels", "512", "--dt-us", "10"]
    obs, out = tmp_path / "obs.csv", tmp_path / "fit.json"
    cal.main(["synth", "--perturb", "Cfb", "--seed", "5", "--out", str(obs), *fast])
    header, *lines = obs.read_text().splitlines()
    kept = [line for line in lines if line.split(",")[2] in ("0.06", "0.22")
            and not line.startswith("freq")]    # fewer simulations, same check
    obs.write_text("\n".join([header, *kept]) + "\n")
    report = cal.main(["fit", "--free", "Cfb", "--observations", str(obs),
                       "--out", str(out), *fast])
    truth = json.loads(obs.with_suffix(".truth.json").read_text())["Cfb"]
    assert abs(np.log10(truth / cal.DEFAULT_PARAMS["Cfb"])) > 0.05
    assert report["free"]["Cfb"]["fitted"] == pytest.approx(truth, rel=0.12)
    assert "feedback_capacitance_F:" in out.with_suffix(".yaml").read_text()
