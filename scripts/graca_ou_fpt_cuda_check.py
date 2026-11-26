"""CUDA OU/FPT vs shot-noise ground-truth event-rate comparison.

Runs the same constant-photocurrent stimulus through the CUDA kernel twice:
  * ground truth: add_noise=True, stochastic_events=False, fine dt (1 us)
  * OU/FPT:       add_noise=True, stochastic_events=True,  coarse dt (0.5/fc)
and compares the steady-state event rates. With the corrected sigma the two
should agree within a few percent (paper Fig 6A: accurate at dt = 0.5/fc).
"""
import torch
from neurosim_cu_esim.graca import GracaDVSSimulator

WIDTH = HEIGHT = 8
IPD = 1.0e-12          # 1 pA photocurrent (plus dark current)
DARK = 1.0e-15
DURATION_US = 200_000  # 0.2 s
SEED = 12345
# Low contrast threshold so the barrier sits ~2.6 sigma_stat away and the
# steady-state event rate is non-zero (at the default 0.3 the barrier is
# ~38 sigma and neither model fires within 0.2 s).
CONTRAST_THRESHOLD = 0.02

# fc = 1/(2*pi*tau_pd); tau_pd ~ 2.92 ms -> fc ~ 54.5 Hz -> 0.5/fc ~ 9.2 ms
COARSE_DT_US = 9178.3
FINE_DT_US = 1.0


def run(stochastic_events, dt_us, seed):
    sim = GracaDVSSimulator(
        width=WIDTH, height=HEIGHT,
        dark_current=DARK,
        dt_us=dt_us,
        add_noise=True,
        stochastic_events=stochastic_events,
        contrast_threshold=CONTRAST_THRESHOLD,
        init_steady_state=True,
        seed=seed,
        device='cuda',
    )
    img = torch.full((HEIGHT, WIDTH), IPD, dtype=torch.float64, device='cuda')
    sim.init(img, 0)
    total = 0
    t = 0
    n = 0
    while t < DURATION_US:
        t += dt_us
        ev = sim.forward(img, int(t))
        if ev is not None:
            total += ev.x.numel()
            n += 1
    return total


def main():
    gt = run(stochastic_events=False, dt_us=FINE_DT_US, seed=SEED)
    ou = run(stochastic_events=True, dt_us=COARSE_DT_US, seed=SEED)
    dur_ms = DURATION_US / 1e3
    print("=" * 64)
    print(f"CUDA OU/FPT vs shot-noise ground truth (1 pA, 0.2 s, 8x8, ct={CONTRAST_THRESHOLD})")
    print("=" * 64)
    print(f"Ground truth (shot noise, dt={FINE_DT_US} us): {gt} events -> {gt/dur_ms:.1f} ev/ms")
    print(f"OU/FPT       (dt={COARSE_DT_US:.1f} us):       {ou} events -> {ou/dur_ms:.1f} ev/ms")
    if gt > 0:
        print(f"Ratio OU/GT = {ou/gt:.3f}")
    else:
        print("Ratio OU/GT = n/a (ground truth produced 0 events)")
    print("=" * 64)


if __name__ == '__main__':
    main()
