"""CUDA integration tests using physical optical currents, not normalized images."""
import pytest
import torch
from neurosim_cu_esim import GracaDVSSimulator

pytestmark = pytest.mark.cuda


def frame(value):
    return torch.full((4,4),value,device='cuda',dtype=torch.float64)


def make(**kwargs):
    return GracaDVSSimulator(width=4,height=4,max_events=4096,**kwargs)


def test_static_dark_and_lit_have_no_deterministic_events():
    for current in (0,1e-15,1e-14,1e-12,3e-11):
        s=make()
        s(frame(current),1000)
        assert s(frame(current),2000) is None
        assert torch.isfinite(s.state).all()


def test_first_step_is_not_erased_and_both_polarities_work():
    s=make(refractory_us=0)
    s(frame(1e-14),0)
    on=s(frame(1e-12),10000)
    assert on is not None and (on.p==1).any()
    assert (on.t.to(torch.int64)>0).all() and (on.t.to(torch.int64)<=10000).all()
    off=s(frame(1e-14),50000)
    assert off is not None and (off.p==0).any()
    assert on.x.dtype==torch.uint16 and on.t.dtype==torch.uint64


def test_same_linear_current_trajectory_is_partition_invariant():
    coarse,fine=make(refractory_us=0),make(refractory_us=0)
    for s in (coarse,fine): s(frame(1e-14),0)
    coarse(frame(1e-12),1000)
    for ts in range(10,1001,10):
        fine(frame(1e-14+(1e-12-1e-14)*ts/1000),ts)
    torch.testing.assert_close(coarse.state,fine.state,rtol=1e-8,atol=1e-11)


def test_larger_currents_are_not_clamped_to_one_picoamp():
    s=make()
    s(frame(2e-12),0)
    assert s(frame(4e-12),10000) is not None


def test_seeded_noise_repeats_analog_state():
    states=[]
    for _ in range(2):
        s=make(add_noise=True,seed=12)
        s(frame(1e-14),0)
        s(frame(1e-14),5000)
        states.append(s.state.clone())
    assert torch.equal(*states)
    assert states[0][4].std()>0


def test_stochastic_fpt_samples_crossing_times_inside_substeps():
    s = GracaDVSSimulator(
        width=1, height=1, max_events=10000, device='cuda',
        contrast_threshold=0.05, contrast_threshold_off=0.05,
        refractory_us=0, stochastic_events=True, add_noise=False,
        seed=7, dt_us=100,
    )
    image = torch.full((1, 1), 1e-13, device='cuda', dtype=torch.float64)
    s(image, 0)
    events = s(image, 100000)
    assert events is not None
    times = events.t.to(torch.int64)
    assert torch.all((times > 0) & (times <= 100000))
    assert torch.any(times % 100 != 0)


def test_ou_noise_can_use_endpoint_only_event_detection():
    s = GracaDVSSimulator(
        width=1, height=1, max_events=10000, device='cuda',
        contrast_threshold=0.05, contrast_threshold_off=0.05,
        refractory_us=0, stochastic_events=False, ou_noise=True,
        add_noise=True, seed=7, dt_us=100,
    )
    image = torch.full((1, 1), 1e-13, device='cuda', dtype=torch.float64)
    s(image, 0)
    events = s(image, 100000)
    assert events is not None
    assert torch.all((events.t.to(torch.int64) > 0) & (events.t.to(torch.int64) <= 100000))
    assert torch.count_nonzero(s.state[19]) > 0


def test_nondefault_cuda_stream_and_odd_dimensions():
    s=GracaDVSSimulator(width=33,height=9,max_events=10000)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        s(torch.full((9,33),1e-14,device='cuda'),0)
        events=s(torch.full((9,33),1e-12,device='cuda'),10000)
    stream.synchronize()
    assert events is not None
    assert int(events.x.to(torch.int32).max())<33
    assert int(events.y.to(torch.int32).max())<9


def test_overflow_raises_and_clears_state():
    s=GracaDVSSimulator(width=4,height=4,max_events=1,refractory_us=0)
    s(frame(1e-14),0)
    with pytest.raises(RuntimeError,match='overflow'):
        s(frame(1e-12),10000)
    assert not s.is_initialised


def count_events(image_values, *, dt_us, contrast, refractory_us, frame_us, pixels=20000):
    s = GracaDVSSimulator(
        width=pixels, height=1, max_events=2**22, device='cuda',
        contrast_threshold=contrast, refractory_us=refractory_us,
        stochastic_events=True, seed=11, dt_us=dt_us,
    )
    count = 0
    for index, value in enumerate(image_values):
        image = torch.full((1, pixels), value, device='cuda', dtype=torch.float64)
        events = s(image, index * frame_us)
        count += 0 if events is None else events.x.numel()
    return count


@pytest.mark.parametrize('threshold_sigma', (3.0, 3.5, 4.0))
@pytest.mark.parametrize('dt_over_tau', (3.14159, 0.1))
def test_ou_fpt_rate_matches_exact_first_passage_theory(threshold_sigma, dt_over_tau):
    # Fig. 6A of Graca & Delbruck (2025): dt = 0.5/fc is pi*tau.
    from scripts.reproduce_fig6a import exact_ou_event_rate, stationary_vsf_sigma

    current, dark, pixels, frames = 1e-13, 1e-15, 20000, 40
    sigma, tau = stationary_vsf_sigma(current + dark)
    probe = make()
    gain = probe.thr_on / probe.contrast_threshold
    frame_us = round(8 * 3.14159 * tau * 1e6)
    count = count_events(
        [current] * (frames + 1), dt_us=dt_over_tau * tau * 1e6,
        contrast=threshold_sigma * sigma / gain, refractory_us=0, frame_us=frame_us)
    fc = 1 / (2 * 3.14159 * tau)
    rate = count / (pixels * frames * frame_us * 1e-6) / fc
    assert rate == pytest.approx(exact_ou_event_rate(threshold_sigma), rel=0.08)


def test_ou_fpt_moving_signal_does_not_depend_on_the_timestep():
    # Sub-threshold ramp: most events need signal and noise together.
    values = [1e-13] * 4 + [1.25e-13] * 6
    args = dict(contrast=0.3, refractory_us=100, frame_us=5000)
    fine = count_events(values, dt_us=10, **args)
    coarse = count_events(values, dt_us=1000, **args)
    assert fine > 500
    assert coarse == pytest.approx(fine, rel=0.15)


def reference_nonlinear_trajectory(s, low, high, width_s, end_s):
    """Independent stiff ODE solution of the exponential-feedback photoreceptor."""
    np = pytest.importorskip('numpy')
    solve_ivp = pytest.importorskip('scipy.integrate').solve_ivp
    base = low + s.dark_current
    inverse = np.linalg.inv([[s.Cpd + s.Cfb, -s.Cfb], [-s.Cfb, s.Cpr + s.Cfb]])
    ga, gout, gsf = s.kappa_fb*s.Ipr/s.UT, 2*s.Ipr/s.VA, s.Isf/s.UT
    y = np.zeros(3)
    for stop, start, current in ((width_s, 0, high), (end_s, width_s, low)):
        def rhs(_, y, ipd=current + s.dark_current):
            feedback = base*np.exp((s.kappa_fb*y[1] - y[0])/s.UT)
            dvpd, dvpr = inverse @ [feedback - ipd, -ga*y[0] - gout*y[1]]
            return [dvpd, dvpr, gsf/s.Csf*(s.kappa_sf*y[1] - y[2])]
        y = solve_ivp(rhs, (start, stop), y, method='LSODA', rtol=1e-9, atol=1e-13).y[:, -1]
    return y


@pytest.mark.parametrize('low,high,width_us', [
    (1e-14, 1e-12, 50), (1e-14, 1e-12, 1000), (1e-13, 1e-11, 200), (1e-13, 1.1e-13, 500)])
def test_nonlinear_mode_matches_independent_ode(low, high, width_us):
    s = make(large_signal='nonlinear', dt_us=1, contrast_threshold=100)
    # Ideal 1 us edges so both descriptions see the same pulse.
    for current, t in ((low, 0), (high, 1), (high, width_us), (low, width_us + 1), (low, 2*width_us)):
        s(frame(current), t)
    expected = reference_nonlinear_trajectory(s, low, high, width_us*1e-6, 2*width_us*1e-6)
    peak = s.UT/s.kappa_fb  # one e-fold at Vpr
    assert s.state[3, 0, 0].item() == pytest.approx(expected[0], abs=2e-3*peak)
    assert s.state[2, 0, 0].item() == pytest.approx(expected[1], abs=2e-2*peak)
    assert s.state[4, 0, 0].item() == pytest.approx(expected[2], abs=1e-2*peak)


def test_nonlinear_and_lpv_share_the_equilibrium_but_not_short_pulses():
    settled, pulse = {}, {}
    for mode in ('lpv', 'nonlinear'):
        s = make(large_signal=mode, contrast_threshold=100)
        for current, t in ((1e-14, 0), (1e-12, 1), (1e-12, 50)):
            s(frame(current), t)
        pulse[mode] = s.state[2, 0, 0].item()
        s(frame(1e-12), 500000)
        settled[mode] = s.state[2, 0, 0].item()
    assert settled['nonlinear'] == pytest.approx(settled['lpv'], rel=1e-6)
    assert pulse['lpv'] > 3*pulse['nonlinear']


@pytest.mark.parametrize('mode', ['lpv', 'nonlinear'])
@pytest.mark.parametrize('path', [
    {}, {'add_noise': True}, {'ou_noise': True}, {'stochastic_events': True}])
def test_leak_produces_periodic_on_events_in_every_event_path(path, mode):
    # Large threshold and drift make noise negligible: 0.4 e-fold / 40 e-fold/s.
    s = GracaDVSSimulator(width=16, height=16, contrast_threshold=.4, refractory_us=100,
                          large_signal=mode, dt_us=20, max_events=2**16, seed=5, **path)
    s.Ileak = 40*s.Csf*s.thr_on/.4
    image = torch.full((16, 16), 1e-11, device='cuda', dtype=torch.float64)
    s(image, 0)
    events = s(image, 200000)
    assert (events.p == 1).all()
    rate = events.p.numel()/256/.2
    assert rate == pytest.approx(s.leak_event_rate_hz(1e-11), rel=.03)
    assert len(torch.unique(events.t.to(torch.int64))) > 100  # not synchronized


def test_photocurrent_leak_grows_with_illuminance():
    s = make(leak_photo_ratio=1e-3, Ileak=1e-17)
    assert s.leak_event_rate_hz(1e-11) > 100*s.leak_event_rate_hz(1e-14)


def test_bias_currents_set_thresholds_and_refractory():
    s = make(Ion=5e-9, Idiff=1e-9, Ioff=.2e-9, Irefr=1e-10)
    assert s.contrast_threshold == pytest.approx(s.contrast_threshold_off)
    assert s.contrast_threshold == pytest.approx(0.115, abs=.01)
    assert s.refractory_us == pytest.approx(200)
    # Common scaling cancels; temperature only enters through the finite loop gain.
    scaled = make(Ion=5e-8, Idiff=1e-8, Ioff=.2e-8, Irefr=1e-9, UT=30e-3)
    assert scaled.contrast_threshold == pytest.approx(s.contrast_threshold, rel=1e-2)
    assert scaled.refractory_us == pytest.approx(20)
    assert make(Ion=9e-9, Idiff=1e-9, Ioff=.2e-9).contrast_threshold > s.contrast_threshold


@pytest.mark.parametrize('bad', [
    {'Ion': 1e-9}, {'Ion': 1e-9, 'Idiff': 2e-9, 'Ioff': 1e-10},
    {'Ion': 5e-9, 'Idiff': 1e-9, 'Ioff': 1e-10, 'contrast_threshold': .2},
    {'Irefr': 1e-9, 'refractory_us': 100}, {'Irefr': 0}, {'large_signal': 'exact'}, {'Ileak': -1}])
def test_conflicting_or_invalid_biases_are_rejected(bad):
    with pytest.raises(ValueError):
        make(**bad)
