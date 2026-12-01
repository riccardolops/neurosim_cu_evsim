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
                         double& reference, double& since_event_us) {
    if (since_event_us < refractory_us) {
        since_event_us += step_us;
        reference = vsf;
        return -1;
    }
    since_event_us += step_us;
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
// Runtime bridge probabilities and first-passage sampling detect crossings
// between timesteps; accuracy depends on the OU fit and bridge approximation.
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

// Normal CDF using erf
GRACA_HD double norm_cdf(double x) {
    return 0.5 * erfc(-x * 0.70710678118654752);  // 1/sqrt(2)
}

GRACA_HD double log_norm_cdf(double x) {
    if (x >= -8.0) return log(norm_cdf(x));
    const double inv_x2 = 1.0 / (x * x);
    const double series = 1.0 - inv_x2 + 3.0 * inv_x2 * inv_x2
                        - 15.0 * inv_x2 * inv_x2 * inv_x2
                        + 105.0 * inv_x2 * inv_x2 * inv_x2 * inv_x2;
    return -0.5 * x * x - log(-x) - 0.91893853320467274 + log(series);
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

// Giraudo's tied-down Wiener approximation, using the exact OU transition
// variance over this step. The drift cancels when conditioning on both ends.
GRACA_HD double ou_bridge_crossing_prob(double x_prev, double x_curr,
                                        double barrier, double dt,
                                        const OUParams& p) {
    if (x_prev >= barrier || x_curr >= barrier) return 1.0;
    if (dt <= 0.0 || p.tau <= 0.0 || p.sigma <= 0.0) return 0.0;
    const double variance = ou_transition_variance(p, dt);
    if (variance <= 0.0) return 0.0;
    const double d0 = barrier - x_prev;
    const double d1 = barrier - x_curr;
    return exp(-2.0 * d0 * d1 / variance);
}

GRACA_HD double ou_bridge_crossing_prob_lower(double x_prev, double x_curr,
                                              double barrier, double dt,
                                              const OUParams& p) {
    return ou_bridge_crossing_prob(-x_prev, -x_curr, -barrier, dt, p);
}

// First-passage CDF for Brownian motion with the OU drift frozen at its
// starting value. This runtime approximation avoids a discretized FPT table.
GRACA_HD double ou_fpt_cdf(double t, double x, double barrier,
                           const OUParams& p) {
    if (t <= 0.0) return 0.0;
    const double distance = barrier - x;
    if (distance <= 0.0) return 1.0;
    if (p.sigma <= 0.0 || p.tau <= 0.0) return 0.0;

    const double drift = (p.theta - x) / p.tau;
    const double sigma_sqrt_t = p.sigma * sqrt(t);
    const double first = (drift * t - distance) / sigma_sqrt_t;
    const double second = (-drift * t - distance) / sigma_sqrt_t;
    const double exponent = 2.0 * drift * distance / (p.sigma * p.sigma);
    const double log_second = exponent + log_norm_cdf(second);
    const double second_term = log_second < -745.0 ? 0.0 : exp(log_second);
    const double probability = norm_cdf(first) + second_term;
    return max(0.0, min(1.0, probability));
}

// Invert the local OU first-passage distribution conditioned on passage
// within dt.
GRACA_HD double sample_fpt_time(double x, double barrier, double dt,
                                const OUParams& p, double u) {
    if (x >= barrier) return 0.0;
    const double f_dt = ou_fpt_cdf(dt, x, barrier, p);
    if (f_dt <= 0.0) return dt;
    const double target = u * f_dt;
    double lo = 0.0;
    double hi = dt;
    for (int i = 0; i < 48; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (ou_fpt_cdf(mid, x, barrier, p) < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

GRACA_HD double sample_fpt_time_lower(double x, double barrier, double dt,
                                       const OUParams& p, double u) {
    const OUParams reflected{p.tau, p.sigma, -p.theta};
    return sample_fpt_time(-x, -barrier, dt, reflected, u);
}
} // namespace graca
#undef GRACA_HD
