//! Clean-room analytical microstrip physics (Hammerstad-Jensen 1980, Kirschning-Jansen 1982).

use gpuems_core::{C0, EPS0, ETA0, MU0};

use crate::schema::Substrate;

/// Frequency-dependent electrical parameters of a single microstrip line.
#[derive(Debug, Clone, Copy)]
pub struct MicrostripParams {
    pub z0: f64,
    pub eps_eff: f64,
    /// Attenuation constant `alpha` [Np/m].
    pub alpha_np_m: f64,
    /// Phase constant `beta` [rad/m].
    pub beta_rad_m: f64,
    /// Guided wavelength `lambda_g` [mm].
    pub lambda_g_mm: f64,
}

/// Hammerstad-Jensen (1980) quasi-static effective permittivity and impedance + Kirschning-Jansen dispersion.
pub fn analyze_mlin(sub: &Substrate, w_mm: f64, freq_hz: f64) -> MicrostripParams {
    let h = sub.h_mm.max(1e-4) * 1e-3;
    let t = sub.t_um.max(0.0) * 1e-6;
    let w = w_mm.max(1e-4) * 1e-3;
    let er = sub.eps_r.max(1.0);

    // Strip thickness correction (Hammerstad-Jensen)
    let u0 = w / h;
    let du1 = if t > 0.0 {
        let th = t / h;
        (th / std::f64::consts::PI)
            * (1.0 + 4.0 * std::f64::consts::E / (th * (6.517 * u0).tanh().powi(2)).max(1e-12)).ln()
    } else {
        0.0
    };
    let dur = 0.5 * (1.0 + 1.0 / (er - 1.0).max(0.0).sqrt().cosh()) * du1;
    let u = (u0 + dur).max(1e-4);

    // Effective permittivity (Hammerstad-Jensen)
    let a = 1.0
        + (1.0 / 49.0) * ((u.powi(4) + (u / 52.0).powi(2)) / (u.powi(4) + 0.432)).ln()
        + (1.0 / 18.7) * (1.0 + (u / 18.1).powi(3)).ln();
    let b = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let eps_eff_0 = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / u).powf(-a * b);

    // Free-space characteristic impedance (Hammerstad-Jensen)
    let f_u = 6.0 + (2.0 * std::f64::consts::PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    let z01 =
        (ETA0 / (2.0 * std::f64::consts::PI)) * (f_u / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln();
    let z0_0 = z01 / eps_eff_0.sqrt();

    // Kirschning-Jansen (1982) frequency dispersion
    let f_ghz = freq_hz.max(1.0) * 1e-9;
    let h_cm = h * 100.0;
    let p1 = 0.27488 + (0.6315 + 0.525 / (1.0 + 0.157 * f_ghz * h_cm).powi(20)) * u
        - 0.065683 * (-8.7513 * u).exp();
    let p2 = 0.33622 * (1.0 - (-0.03442 * er).exp());
    let p3 = 0.0363 * (-4.6 * u).exp() * (1.0 - (-(f_ghz * h_cm / 3.87).powf(4.97)).exp());
    let p4 = 1.0 + 2.751 * (1.0 - (-(er / 15.916).powi(8)).exp());
    let p = p1 * p2 * ((0.1844 + p3 * p4) * 10.0 * f_ghz * h_cm).powf(1.5763);
    let eps_eff = er - (er - eps_eff_0) / (1.0 + p);
    let z0 = z0_0 * (eps_eff_0 / eps_eff).sqrt();

    let lambda0 = C0 / freq_hz.max(1.0);
    let lambda_g = lambda0 / eps_eff.sqrt();
    let beta = 2.0 * std::f64::consts::PI / lambda_g;

    // Dielectric + conductor attenuation [Np/m]
    let alpha_d = if er > 1.0 {
        (std::f64::consts::PI / lambda0)
            * (er / eps_eff.sqrt())
            * ((eps_eff - 1.0) / (er - 1.0))
            * sub.tan_d.max(0.0)
    } else {
        0.0
    };
    let rs = (std::f64::consts::PI * freq_hz.max(1.0) * MU0 * sub.rho.max(1e-10)).sqrt();
    let alpha_c = rs / (z0 * w);
    let alpha = alpha_d + alpha_c;

    MicrostripParams {
        z0,
        eps_eff,
        alpha_np_m: alpha,
        beta_rad_m: beta,
        lambda_g_mm: lambda_g * 1e3,
    }
}

/// LineCalc synthesis: find physical width `W` [mm] yielding target impedance `z0_target` [Ohm].
pub fn synthesize_mlin_width(sub: &Substrate, z0_target: f64, freq_hz: f64) -> f64 {
    let mut lo = 0.02;
    let mut hi = sub.h_mm * 30.0;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let z = analyze_mlin(sub, mid, freq_hz).z0;
        if z > z0_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Physical length [mm] for a desired electrical length in degrees at `freq_hz`.
pub fn electrical_length_mm(sub: &Substrate, w_mm: f64, deg: f64, freq_hz: f64) -> f64 {
    let p = analyze_mlin(sub, w_mm, freq_hz);
    p.lambda_g_mm * (deg / 360.0)
}

/// Approximate even/odd mode parameters for coupled microstrip lines (Kirschning-Jansen style).
pub fn analyze_mcoupled(
    sub: &Substrate,
    w_mm: f64,
    s_mm: f64,
    freq_hz: f64,
) -> (MicrostripParams, MicrostripParams) {
    let single = analyze_mlin(sub, w_mm, freq_hz);
    let g = (s_mm / sub.h_mm.max(1e-4)).max(0.02);
    let u = (w_mm / sub.h_mm.max(1e-4)).max(0.05);
    // Coupling factor k decays smoothly with gap ratio s/h
    let coupling = (0.48 * (-0.95 * g).exp() * (1.0 / (1.0 + 0.12 * u))).clamp(0.005, 0.72);
    let z0e = single.z0 * ((1.0 + coupling) / (1.0 - coupling)).sqrt();
    let z0o = single.z0 * ((1.0 - coupling) / (1.0 + coupling)).sqrt();
    let er = sub.eps_r.max(1.0);
    let eps_e = (single.eps_eff * (1.0 + 0.14 * coupling)).min(er);
    let eps_o = (single.eps_eff * (1.0 - 0.22 * coupling)).max(1.0);

    let k0 = 2.0 * std::f64::consts::PI * freq_hz.max(1.0) / C0;
    let even = MicrostripParams {
        z0: z0e,
        eps_eff: eps_e,
        alpha_np_m: single.alpha_np_m,
        beta_rad_m: k0 * eps_e.sqrt(),
        lambda_g_mm: (2.0 * std::f64::consts::PI / (k0 * eps_e.sqrt())) * 1e3,
    };
    let odd = MicrostripParams {
        z0: z0o,
        eps_eff: eps_o,
        alpha_np_m: single.alpha_np_m * 1.15,
        beta_rad_m: k0 * eps_o.sqrt(),
        lambda_g_mm: (2.0 * std::f64::consts::PI / (k0 * eps_o.sqrt())) * 1e3,
    };
    (even, odd)
}

/// Hammerstad-Bekkadal open-end effective length extension `delta_L` [m] -> fringing capacitance [F].
pub fn mopen_fringing_cap(sub: &Substrate, w_mm: f64, freq_hz: f64) -> f64 {
    let p = analyze_mlin(sub, w_mm, freq_hz);
    let u = (w_mm / sub.h_mm.max(1e-4)).max(0.05);
    let dl_h = 0.412 * ((p.eps_eff + 0.3) * (u + 0.264)) / ((p.eps_eff - 0.258) * (u + 0.8));
    let dl = dl_h * sub.h_mm * 1e-3;
    dl * p.eps_eff.sqrt() / (C0 * p.z0)
}

/// Approximate series gap capacitance `Cg` and shunt fringing capacitance `Cp` [F] (Garg-Bahl).
pub fn mgap_caps(sub: &Substrate, w_mm: f64, s_mm: f64) -> (f64, f64) {
    let h = sub.h_mm.max(1e-4) * 1e-3;
    let w = w_mm.max(1e-4) * 1e-3;
    let s = s_mm.max(1e-4) * 1e-3;
    let c_gap = EPS0 * (sub.eps_r + 1.0) * 0.5 * w * (1.0 / (s / h + 0.12)).ln().max(0.05) * 0.35;
    let c_p = EPS0 * sub.eps_r * w * h / (s + 2.0 * h) * 0.25;
    (c_gap.max(1e-16), c_p.max(1e-16))
}

/// Cylindrical microstrip via inductance [H] (Goldfarb-Pucel approximation).
pub fn mvia_inductance_h(sub: &Substrate, d_mm: f64) -> f64 {
    let h = sub.h_mm.max(1e-4) * 1e-3;
    let r = (0.5 * d_mm.max(0.05)) * 1e-3;
    let term = (h + (r * r + h * h).sqrt()) / r;
    (MU0 / (2.0 * std::f64::consts::PI)) * (h * term.ln() + 1.5 * (r - (r * r + h * h).sqrt()))
}

/// Microstrip 90-deg bend parasitic `(L_bend [H], C_bend [F])`, reduced for mitered bend.
pub fn mbend_parasitics(sub: &Substrate, w_mm: f64, miter: f64) -> (f64, f64) {
    let h = sub.h_mm.max(1e-4);
    let u = (w_mm / h).max(0.1);
    let er = sub.eps_r.max(1.0);
    // Gupta / Garg-Bahl bend equivalents
    let c_pf =
        1e-3 * w_mm * ((14.0 * er + 12.5) * u - (1.83 * er - 2.25) + (0.02 * er) / u).max(0.01);
    let l_nh = 0.1 * h * (4.0 * u.sqrt() - 4.21).max(0.05);
    let miter_scale = (1.0 - miter.clamp(0.0, 0.85)).max(0.15);
    (l_nh * 1e-9 * miter_scale, c_pf * 1e-12 * miter_scale)
}
