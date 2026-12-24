import unittest

import pytest

from scripts.graca_background_sweep import (
    event_buffer_capacity,
    event_rate_hz_per_pixel,
    exact_step_count,
    stationary_vsf_sigma,
)


class ExactStepCountTests(unittest.TestCase):
    def test_frame_interval_produces_exact_requested_timestep(self):
        cases = [
            (10_000, 10.0, 1000),
            (10_000, 100.0, 100),
            (10, 2.5, 4),
            (1, 0.1, 10),
            (144_305, 0.152, 949_375),
            (144_305, 7_595.0, 19),
            (7_595_000, 7_595.0, 1000),
        ]
        for frame_us, dt_us, expected_steps in cases:
            with self.subTest(frame_us=frame_us, dt_us=dt_us):
                steps = exact_step_count(frame_us, dt_us)
                self.assertEqual(steps, expected_steps)
                self.assertEqual(frame_us / steps, dt_us)

    def test_event_rate_is_normalized_by_pixel_time(self):
        self.assertEqual(event_rate_hz_per_pixel(100, 10.0, 5), 2.0)
        self.assertEqual(event_rate_hz_per_pixel(0, 10.0, 5), 0.0)

    def test_event_buffer_uses_refractory_bound_but_handles_zero_refractory(self):
        self.assertEqual(event_buffer_capacity(100, 144_305, 949_375, 100.0), 144_500)
        self.assertEqual(event_buffer_capacity(3, 10, 4, 0.0), 12)

    def test_rejects_nonintegral_frame_to_timestep_ratio(self):
        with self.assertRaisesRegex(ValueError, "not an integer multiple"):
            exact_step_count(10, 3.0)

    def test_rejects_binary64_ceil_that_would_add_a_substep(self):
        with self.assertRaisesRegex(ValueError, "binary64 arithmetic"):
            exact_step_count(21, 0.7)

    def test_rejects_intervals_over_kernel_substep_limit(self):
        with self.assertRaisesRegex(ValueError, "kernel limit"):
            exact_step_count(1_000_001, 1.0)

    def test_stationary_sigma_matches_full_circuit_across_illumination(self):
        expected = [
            (2e-15, 0.9989928297e-3),
            (101e-15, 0.6419490782e-3),
            (10001e-15, 0.1178509094e-3),
        ]
        for current_a, sigma_v in expected:
            with self.subTest(current_a=current_a):
                actual_sigma, tau = stationary_vsf_sigma(current_a)
                self.assertAlmostEqual(actual_sigma, sigma_v, delta=1e-10)
                self.assertGreater(tau, 0)


def test_once_per_step_detector_matches_gaussian_theory():
    """Independent samples: each excursion gives one event out and one back.

    Per step the rate is 4*Q(h), i.e. 8*Q(h) per 1/fc at dt*fc = 0.5, which is
    the "without optimization" curve of Fig. 6A.
    """
    import math
    import torch
    from scripts.reproduce_fig6a import step_reference

    generator = torch.Generator().manual_seed(0)
    reference = torch.zeros(200000, dtype=torch.float64)
    threshold, steps, events = 3.0, 200, 0
    for _ in range(steps):
        sample = torch.randn(reference.shape, generator=generator, dtype=torch.float64)
        fired, reference = step_reference(sample, reference, threshold)
        events += fired.sum().item()
    tail = 0.5 * math.erfc(threshold / math.sqrt(2))
    assert events / (steps * reference.numel()) == pytest.approx(4 * tail, rel=0.02)
