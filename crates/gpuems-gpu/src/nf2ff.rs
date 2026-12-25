//! Near-to-Far-Field (NF2FF) radiation pattern solver using Huygens' equivalence principle.

use gpuems_core::{C0, CompiledNf2ff, ETA0};
use rayon::prelude::*;

/// Complex 3D radiation pattern on a `(theta, phi)` sphere grid.
#[derive(Debug, Clone)]
pub struct FarFieldPattern {
    pub freq_hz: f64,
    /// Polar angles `theta` in `[0, pi]` [rad] (length `n_theta`).
    pub thetas: Vec<f64>,
    /// Azimuthal angles `phi` in `[0, 2*pi)` [rad] (length `n_phi`).
    pub phis: Vec<f64>,
    /// Directivity `D(theta, phi)` (linear, row-major `ti * n_phi + pi`).
    pub directivity_linear: Vec<f64>,
    /// Directivity `D(theta, phi)` in dBi (`10 * log10(D)`).
    pub directivity_dbi: Vec<f64>,
    pub peak_dbi: f64,
    pub total_radiated_power: f64,
}

impl FarFieldPattern {
    #[inline]
    pub fn idx(&self, ti: usize, pi: usize) -> usize {
        ti * self.phis.len() + pi
    }

    /// E-plane cut (`phi = 0` and `phi = pi` wrapped over full `0..2pi` polar angle).
    pub fn e_plane_cut_dbi(&self) -> Vec<(f64, f64)> {
        self.vertical_cut_dbi(0)
    }

    /// H-plane cut (`phi = pi/2` and `phi = 3pi/2` wrapped over full `0..2pi` polar angle).
    pub fn h_plane_cut_dbi(&self) -> Vec<(f64, f64)> {
        let pi_90 = self.phis.len() / 4;
        self.vertical_cut_dbi(pi_90)
    }

    fn vertical_cut_dbi(&self, phi_idx: usize) -> Vec<(f64, f64)> {
        let nt = self.thetas.len();
        let np = self.phis.len();
        if nt == 0 || np == 0 {
            return Vec::new();
        }
        let phi_opp = (phi_idx + np / 2) % np;
        let mut pts = Vec::with_capacity(nt * 2);
        for ti in 0..nt {
            pts.push((self.thetas[ti], self.directivity_dbi[self.idx(ti, phi_idx)]));
        }
        for ti in (0..nt).rev() {
            pts.push((
                2.0 * std::f64::consts::PI - self.thetas[ti],
                self.directivity_dbi[self.idx(ti, phi_opp)],
            ));
        }
        pts
    }
}

/// Compute 3D far-field directivity from accumulated complex Huygens surface fields.
///
/// `surface_dft` stores `12` floats per patch for the requested frequency index:
/// `[Ex_re, Ex_im, Ey_re, Ey_im, Ez_re, Ez_im, Hx_re, Hx_im, Hy_re, Hy_im, Hz_re, Hz_im]`.
pub fn compute_farfield(
    nf2ff: &CompiledNf2ff,
    freq_idx: usize,
    surface_dft: &[f32],
    n_theta: usize,
    n_phi: usize,
) -> Option<FarFieldPattern> {
    let freq_hz = *nf2ff.freqs_hz.get(freq_idx)?;
    let n_patches = nf2ff.patches.len();
    if n_patches == 0 || surface_dft.len() < n_patches * 12 {
        return None;
    }

    // Precompute equivalent surface currents Js = n x H, Ms = -n x E multiplied by patch area dA.
    struct PatchCurrent {
        pos: [f64; 3],
        js_re: [f64; 3],
        js_im: [f64; 3],
        ms_re: [f64; 3],
        ms_im: [f64; 3],
    }

    let currents: Vec<PatchCurrent> = nf2ff
        .patches
        .iter()
        .enumerate()
        .map(|(p, patch)| {
            let b = p * 12;
            let e_re = [
                surface_dft[b] as f64,
                surface_dft[b + 2] as f64,
                surface_dft[b + 4] as f64,
            ];
            let e_im = [
                surface_dft[b + 1] as f64,
                surface_dft[b + 3] as f64,
                surface_dft[b + 5] as f64,
            ];
            let h_re = [
                surface_dft[b + 6] as f64,
                surface_dft[b + 8] as f64,
                surface_dft[b + 10] as f64,
            ];
            let h_im = [
                surface_dft[b + 7] as f64,
                surface_dft[b + 9] as f64,
                surface_dft[b + 11] as f64,
            ];
            let n = [
                patch.normal[0] as f64,
                patch.normal[1] as f64,
                patch.normal[2] as f64,
            ];
            let da = patch.area as f64;
            let js_re = scale3(cross3(n, h_re), da);
            let js_im = scale3(cross3(n, h_im), da);
            let ms_re = scale3(cross3(n, e_re), -da);
            let ms_im = scale3(cross3(n, e_im), -da);
            PatchCurrent {
                pos: [
                    patch.pos[0] as f64,
                    patch.pos[1] as f64,
                    patch.pos[2] as f64,
                ],
                js_re,
                js_im,
                ms_re,
                ms_im,
            }
        })
        .collect();

    let nt = n_theta.max(9);
    let np = n_phi.max(16);
    let d_theta = std::f64::consts::PI / (nt - 1) as f64;
    let d_phi = std::f64::consts::TAU / np as f64;

    let thetas: Vec<f64> = (0..nt).map(|i| i as f64 * d_theta).collect();
    let phis: Vec<f64> = (0..np).map(|j| j as f64 * d_phi).collect();

    let k0 = 2.0 * std::f64::consts::PI * freq_hz / C0;
    let pref = k0 / (4.0 * std::f64::consts::PI);

    // Parallel radiation intensity U(theta, phi) over all sphere directions.
    let intensities: Vec<f64> = (0..nt * np)
        .into_par_iter()
        .map(|idx| {
            let ti = idx / np;
            let pi = idx % np;
            let th = thetas[ti];
            let ph = phis[pi];
            let (st, ct) = (th.sin(), th.cos());
            let (sp, cp) = (ph.sin(), ph.cos());

            let r_hat = [st * cp, st * sp, ct];
            let th_hat = [ct * cp, ct * sp, -st];
            let ph_hat = [-sp, cp, 0.0];

            let (mut n_re, mut n_im) = ([0.0; 3], [0.0; 3]);
            let (mut l_re, mut l_im) = ([0.0; 3], [0.0; 3]);

            for pc in &currents {
                let phase = k0 * dot3(r_hat, pc.pos);
                let (c, s) = (phase.cos(), phase.sin());
                for a in 0..3 {
                    n_re[a] += pc.js_re[a] * c - pc.js_im[a] * s;
                    n_im[a] += pc.js_re[a] * s + pc.js_im[a] * c;
                    l_re[a] += pc.ms_re[a] * c - pc.ms_im[a] * s;
                    l_im[a] += pc.ms_re[a] * s + pc.ms_im[a] * c;
                }
            }

            let n_th_re = dot3(n_re, th_hat);
            let n_th_im = dot3(n_im, th_hat);
            let n_ph_re = dot3(n_re, ph_hat);
            let n_ph_im = dot3(n_im, ph_hat);

            let l_th_re = dot3(l_re, th_hat);
            let l_th_im = dot3(l_im, th_hat);
            let l_ph_re = dot3(l_re, ph_hat);
            let l_ph_im = dot3(l_im, ph_hat);

            // |E_theta|^2 = pref^2 * |L_phi + eta0 * N_theta|^2
            // |E_phi|^2   = pref^2 * |L_theta - eta0 * N_phi|^2
            let e_th_re = l_ph_re + ETA0 * n_th_re;
            let e_th_im = l_ph_im + ETA0 * n_th_im;
            let e_ph_re = l_th_re - ETA0 * n_ph_re;
            let e_ph_im = l_th_im - ETA0 * n_ph_im;

            let e_sq = pref
                * pref
                * (e_th_re * e_th_re + e_th_im * e_th_im + e_ph_re * e_ph_re + e_ph_im * e_ph_im);
            0.5 * e_sq / ETA0
        })
        .collect();

    // Integrate total radiated power P_rad = sum U * sin(theta) * d_theta * d_phi
    let mut p_rad = 0.0f64;
    for (ti, &th) in thetas.iter().enumerate() {
        let w = if ti == 0 || ti + 1 == nt { 0.5 } else { 1.0 };
        let st = th.sin();
        let row = ti * np;
        let mut row_sum = 0.0;
        for pi in 0..np {
            row_sum += intensities[row + pi];
        }
        p_rad += row_sum * st * w * d_theta * d_phi;
    }

    let inv_avg = if p_rad > 1e-30 {
        4.0 * std::f64::consts::PI / p_rad
    } else {
        0.0
    };

    let mut directivity_linear = Vec::with_capacity(intensities.len());
    let mut directivity_dbi = Vec::with_capacity(intensities.len());
    let mut peak_lin = 0.0f64;

    for &u in &intensities {
        let d = (u * inv_avg).max(0.0);
        if d > peak_lin {
            peak_lin = d;
        }
        directivity_linear.push(d);
        directivity_dbi.push(10.0 * d.max(1e-6).log10());
    }

    let peak_dbi = 10.0 * peak_lin.max(1e-6).log10();

    Some(FarFieldPattern {
        freq_hz,
        thetas,
        phis,
        directivity_linear,
        directivity_dbi,
        peak_dbi,
        total_radiated_power: p_rad,
    })
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
