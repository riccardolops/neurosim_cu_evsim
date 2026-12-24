#pragma once
// Physical two-node photoreceptor model. All quantities are SI.
// Shared by the CUDA kernel and independent host-side validation harness.
#ifdef __CUDACC__
#define GRACA_HD __host__ __device__ __forceinline__
#else
#define GRACA_HD inline
#endif

namespace graca {
constexpr double electron_charge = 1.602176634e-19;
struct Circuit {
    double cpd, cfb, cpr, csf, ipr, isf, kfb, ksf, va, ut;
};
struct OperatingPoint {
    double gs, gm, ga, rout, loop_gain, zmdc;
};
GRACA_HD OperatingPoint operating_point(const Circuit& c, double ipd) {
    OperatingPoint p;
    p.gs = ipd / c.ut;
    p.gm = c.kfb * p.gs;
    p.ga = c.kfb * c.ipr / c.ut;
    p.rout = c.va / (2.0 * c.ipr);
    const double loop = p.ga * p.rout * c.kfb;
    p.loop_gain = loop / (1.0 + loop);
    p.zmdc = p.loop_gain / p.gm;
    return p;
}

// C d[vpd,vpr]/dt + G [vpd,vpr] = [-i_pd, i_pr].
// C = [[Cpd+Cfb,-Cfb],[-Cfb,Cpr+Cfb]],
// G = [[gs_fb,-gm_fb],[gm_amp,1/Rout]].
// The determinant gives the exact second-order denominator (thesis Table 2.1).
// Freeze G at the current LPV operating point for this trapezoidal step.
// force_pd/force_pr are integrated charges, e.g. sqrt(2*q*I*dt)*N(0,1).
GRACA_HD void node_step(const Circuit& c, const OperatingPoint& p, double dt,
                        double force_pd, double force_pr,
                        double& vpd, double& vpr) {
    const double h = 0.5 * dt;
    const double a = c.cpd + c.cfb + h * p.gs;
    const double b = -c.cfb - h * p.gm;
    const double d = -c.cfb + h * p.ga;
    const double e = c.cpr + c.cfb + h / p.rout;
    const double r0 = (c.cpd + c.cfb - h * p.gs) * vpd
                    + (-c.cfb + h * p.gm) * vpr + force_pd;
    const double r1 = (-c.cfb - h * p.ga) * vpd
                    + (c.cpr + c.cfb - h / p.rout) * vpr + force_pr;
    const double determinant = a * e - b * d;
    vpd = (r0 * e - b * r1) / determinant;
    vpr = (a * r1 - d * r0) / determinant;
}
GRACA_HD void signal_step(const Circuit& c, const OperatingPoint& p, double dt,
                          double target_old, double target_new,
                          double& vpd, double& vpr) {
    node_step(c, p, dt, -0.5 * dt * (target_old + target_new) / p.zmdc,
              0.0, vpd, vpr);
}
// Current (A) the feedback transistor supplies in weak inversion. Node voltages
// are deviations from the operating point where it supplies `base`.
GRACA_HD double feedback_current(const Circuit& c, double base, double vpd,
                                 double vpr) {
    return base * exp((c.kfb * vpr - vpd) / c.ut);
}
// Large-signal photoreceptor step with the exponential feedback transistor:
//   C d[vpd,vpr]/dt = [Ifb(vpr,vpd) - Ipd(t), -gm_amp*vpd - vpr/Rout].
// signal_step above drives the frozen linear circuit with Ipd*ln(Ipd/base), so
// for a pulse shorter than the photoreceptor time constant it moves up to
// ln(Ipd/base) times more charge than the photocurrent carries. This step
// conserves charge at Vpd. Both have the same equilibrium. The amplifier stays
// linear (Vpd moves by a few mV only). Implicit theta method + damped Newton.
GRACA_HD void nonlinear_signal_step(const Circuit& c, double base, double dt,
                                    double ipd_old, double ipd_new,
                                    double& vpd, double& vpr) {
    const double ga = c.kfb * c.ipr / c.ut;
    const double gout = 2.0 * c.ipr / c.va;
    const double c00 = c.cpd + c.cfb, c11 = c.cpr + c.cfb;
    const double ifb_old = feedback_current(c, base, vpd, vpr);
    // Trapezoidal while the pole is resolved, backward Euler (no ringing) when
    // it is much faster than the step.
    const double pole = fmax(ifb_old, ipd_new) / c.ut * (1.0 + c.kfb * ga / gout)
                      / (c.cpd + (1.0 + ga / gout) * c.cfb);
    const double theta = dt * pole > 2.0 ? 1.0 : 0.5;
    const double old0 = (1.0 - theta) * (ifb_old - ipd_old);
    const double old1 = -(1.0 - theta) * (ga * vpd + gout * vpr);
    double d0 = 0.0, d1 = 0.0;
    for (int i = 0; i < 100; ++i) {
        const double ifb = feedback_current(c, base, vpd + d0, vpr + d1);
        const double r0 = c00 * d0 - c.cfb * d1
                        - dt * (old0 + theta * (ifb - ipd_new));
        const double r1 = c11 * d1 - c.cfb * d0
                        - dt * (old1 - theta * (ga * (vpd + d0) + gout * (vpr + d1)));
        const double a = c00 + theta * dt * ifb / c.ut;
        const double b = -c.cfb - theta * dt * c.kfb * ifb / c.ut;
        const double d = -c.cfb + theta * dt * ga;
        const double e = c11 + theta * dt * gout;
        const double determinant = a * e - b * d;
        double s0 = -(r0 * e - b * r1) / determinant;
        double s1 = -(a * r1 - d * r0) / determinant;
        const double exponent = fabs(c.kfb * s1 - s0) / c.ut;
        if (exponent > 2.0) { s0 *= 2.0 / exponent; s1 *= 2.0 / exponent; }
        d0 += s0; d1 += s1;
        // Quadratic convergence: the error left after this update is ~1e-12.
        if (exponent < 1e-6 && fabs(s1) < 1e-8) break;
    }
    vpd += d0;
    vpr += d1;
}
GRACA_HD double sf_step(const Circuit& c, double dt, double in_old,
                       double in_new, double out_old, double noise_charge = 0.0) {
    const double gs = c.isf / c.ut;
    const double hgs = 0.5 * dt * gs;
    return ((c.csf - hgs) * out_old + c.ksf * hgs * (in_old + in_new)
            + noise_charge) / (c.csf + hgs);
}
// Sampled ideal reset switch: hold the detector reference for any step that
// starts in refractory, including its release endpoint. Release is therefore
// delayed by at most one substep. Endpoint events are similarly quantized.
GRACA_HD int detect_step(double vsf, double step_us, double threshold_on,
                         double threshold_off, double refractory_us,
                         double& reference, double& since_event_us,
                         double leak_step = 0.0) {
    if (since_event_us < refractory_us) {
        since_event_us += step_us;
        reference = vsf;
        return -1;
    }
    since_event_us += step_us;
    reference -= leak_step;  // reset-switch leak drifts the pixel towards ON
    const double difference = vsf - reference;
    const int polarity = difference >= threshold_on ? 1 :
                         (difference <= -threshold_off ? 0 : -1);
    if (polarity >= 0) {
        reference = vsf;
        since_event_us = 0.0;
    }
    return polarity;
}

// ---------------------------------------------------------------------------
// Ornstein-Uhlenbeck (OU) + first-passage-time (FPT) noise model
// (Graca & Delbruck 2025, "Towards a physically realistic computationally
//  efficient DVS pixel model").
//
// Replaces time-resolved shot noise with a single OU process for Vsf noise.
// Tied-down (bridge) probabilities detect crossings between timesteps. Accuracy
// of the event rate against the FULL circuit depends on the single-pole
// assumption: it needs one dominant pole between the photoreceptor and the SF.
// ---------------------------------------------------------------------------

struct OUParams {
    double tau;    // time constant (s)
    double sigma;  // noise intensity (V/sqrt(s))
    double theta;  // mean-reversion level (V)
};

// Match an OU process to the full circuit's stationary Vsf variance and
// zero-frequency PSD at this operating point.
GRACA_HD OUParams derive_ou_params(const Circuit& c, double ipd) {
    const double gs_fb = ipd / c.ut;
    const double gm_fb = c.kfb * ipd / c.ut;
    const double gm_amp = c.kfb * c.ipr / c.ut;
    const double rout = c.va / (2.0 * c.ipr);
    const double aloop = gm_amp * rout * c.kfb;

    const double zmdc = (1.0 / gm_fb) * (aloop / (aloop + 1.0));
    const double zoutdc = rout / (aloop + 1.0);
    const double gs_sf = c.isf / c.ut;

    // Noise PSD at Vsf (f→0), V²/Hz.
    // SF contribution: 4q·Isf·|Zout_sf|² with Zout_sf = 1/gs_sf (source-follower
    // output impedance), so the DC value is 4q·Isf/gs_sf².
    const double s0 = (4.0 * electron_charge * ipd * zmdc * zmdc * c.ksf * c.ksf
                     + 4.0 * electron_charge * c.ipr * zoutdc * zoutdc * c.ksf * c.ksf
                     + 4.0 * electron_charge * c.isf / (gs_sf * gs_sf));

    // Solve the 2-node PR Lyapunov equation for its stationary covariance.
    const double c00 = c.cpd + c.cfb;
    const double c01 = -c.cfb;
    const double c11 = c.cpr + c.cfb;
    const double c_det = c00 * c11 - c01 * c01;
    const double b00 = c11 / c_det;
    const double b01 = -c01 / c_det;
    const double b11 = c00 / c_det;

    const double a = -(b00 * gs_fb + b01 * gm_amp);
    const double b = -(-b00 * gm_fb + b01 / rout);
    const double d = -(b01 * gs_fb + b11 * gm_amp);
    const double e = -(-b01 * gm_fb + b11 / rout);
    const double d00 = 2.0 * electron_charge
                     * (ipd * b00 * b00 + c.ipr * b01 * b01);
    const double d01 = 2.0 * electron_charge
                     * (ipd * b00 * b01 + c.ipr * b01 * b11);
    const double d11 = 2.0 * electron_charge
                     * (ipd * b01 * b01 + c.ipr * b11 * b11);

    double matrix[3][4] = {
        {2.0 * a, 2.0 * b, 0.0, -d00},
        {d, a + e, b, -d01},
        {0.0, 2.0 * d, 2.0 * e, -d11}
    };
    for (int column = 0; column < 3; ++column) {
        int pivot = column;
        for (int row = column + 1; row < 3; ++row) {
            if (fabs(matrix[row][column]) > fabs(matrix[pivot][column])) {
                pivot = row;
            }
        }
        if (pivot != column) {
            for (int j = column; j < 4; ++j) {
                const double temporary = matrix[column][j];
                matrix[column][j] = matrix[pivot][j];
                matrix[pivot][j] = temporary;
            }
        }
        for (int row = column + 1; row < 3; ++row) {
            const double factor = matrix[row][column] / matrix[column][column];
            for (int j = column; j < 4; ++j) {
                matrix[row][j] -= factor * matrix[column][j];
            }
        }
    }
    const double p11 = matrix[2][3] / matrix[2][2];
    const double p01 = (matrix[1][3] - matrix[1][2] * p11) / matrix[1][1];

    // Add the source-follower pole and noise source to get stationary Vsf variance.
    const double sf_decay = gs_sf / c.csf;
    const double sf_drive = c.ksf * sf_decay;
    const double r0 = -p01 * sf_drive;
    const double r1 = -p11 * sf_drive;
    const double cross_det = (a - sf_decay) * (e - sf_decay) - b * d;
    const double cov_vpr_vsf = ((a - sf_decay) * r1 - d * r0) / cross_det;
    const double variance_vsf =
        (sf_drive * cov_vpr_vsf
         + electron_charge * c.isf / (c.csf * c.csf)) / sf_decay;

    // For an OU process S0 = 4·variance·tau; this matches both the full
    // circuit's stationary Vsf variance and its zero-frequency PSD.
    const double tau = s0 / (4.0 * variance_vsf);
    const double sigma = sqrt(s0 / 2.0) / tau;

    return OUParams{tau, sigma, 0.0};
}

GRACA_HD double ou_transition_variance(const OUParams& p, double dt) {
    return 0.5 * p.sigma * p.sigma * p.tau
         * (-expm1(-2.0 * dt / p.tau));
}

// Exact discrete-time transition for dU = -(U-theta)/tau dt + sigma dW.
GRACA_HD double ou_step(double u_prev, const OUParams& p, double dt,
                        double z) {
    const double decay = exp(-dt / p.tau);
    const double mean = p.theta + (u_prev - p.theta) * decay;
    return mean + z * sqrt(ou_transition_variance(p, dt));
}

// Largest noise-only step, in units of tau, over which the bridge below is
// used. The bridge replaces the curved barrier (see next comment) by its chord,
// so its error grows with dt/tau: about 4-8% in event rate at 0.25 tau and a
// factor of several at pi*tau (= 0.5/fc). Longer circuit steps subdivide only
// the noise; the circuit itself is not re-integrated.
constexpr double ou_max_bridge_step = 0.2;

// P(barrier touched inside a step | both end values), for an OU process.
// d0, d1: signed distances (V) from the process to the barrier at the start and
// end of the step; they may use different barrier values, so a moving signal is
// handled. W(v) = e^{s/tau} U(s), v = e^{2s/tau}-1, turns the OU process into
// Brownian motion; for a barrier linear in v the tied-down result is exact:
// exp(-2 d0 d1 e^{dt/tau} / (V (e^{2dt/tau}-1))) = exp(-d0 d1/(V sinh(dt/tau))).
// It tends to the Brownian-bridge formula exp(-2 d0 d1/(sigma^2 dt)) for dt->0.
GRACA_HD double ou_bridge_crossing_prob(double d0, double d1, double dt,
                                        const OUParams& p) {
    if (d0 <= 0.0 || d1 <= 0.0) return 1.0;
    if (dt <= 0.0 || p.tau <= 0.0 || p.sigma <= 0.0) return 0.0;
    const double stationary_variance = 0.5 * p.sigma * p.sigma * p.tau;
    return exp(-d0 * d1 / (stationary_variance * sinh(dt / p.tau)));
}

// First crossing time (s, within dt) given that the barrier is crossed and given
// both end values. For the Brownian bridge above, y = v/(v_end - v) follows an
// inverse Gaussian law; it is drawn with the Michael-Schucany-Haas transform
// from one standard normal z and one uniform u.
GRACA_HD double sample_bridge_crossing_time(double d0, double d1, double dt,
                                            const OUParams& p, double z,
                                            double u) {
    if (d0 <= 0.0 || dt <= 0.0) return 0.0;
    const double stationary_variance = 0.5 * p.sigma * p.sigma * p.tau;
    if (stationary_variance <= 0.0) return dt;
    const double v_end = expm1(2.0 * dt / p.tau);
    double end = fabs(d1) * exp(dt / p.tau);
    if (end < 1e-12 * d0) end = 1e-12 * d0;
    const double mean = d0 / end;
    const double shape = d0 * d0 / (stationary_variance * v_end);
    const double w = 0.5 * mean * z * z / shape;
    const double root = 1.0 / (1.0 + w + sqrt(w * (2.0 + w)));
    const double y = u * (1.0 + root) <= 1.0 ? mean * root : mean / root;
    const double time = 0.5 * p.tau * log1p(v_end * (y / (1.0 + y)));
    return time < dt ? time : dt;
}
} // namespace graca
#undef GRACA_HD
