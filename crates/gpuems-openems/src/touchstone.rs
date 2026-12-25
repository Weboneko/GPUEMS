use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use gpuems_core::ExcitationSpec;

use crate::error::OpenEmsResult;

/// Frequency sweep configuration for Touchstone S-parameter extraction.
#[derive(Debug, Clone, Copy)]
pub struct FrequencySweep {
    pub f_start_hz: f64,
    pub f_stop_hz: f64,
    pub num_points: usize,
    pub r0: f64,
}

/// Compute a 1-port transfer/reflection spectrum via DFT and write Touchstone `.s1p`.
pub fn export_s1p(
    port_voltage: &[f32],
    excitation: &ExcitationSpec,
    dt: f64,
    sweep: FrequencySweep,
    path: &Path,
) -> OpenEmsResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let content = compute_s1p_string(port_voltage, excitation, dt, sweep);
    fs::write(path, content)?;
    Ok(())
}

/// Compute Touchstone `.s1p` text from recorded time-domain port voltage and source excitation.
pub fn compute_s1p_string(
    port_voltage: &[f32],
    excitation: &ExcitationSpec,
    dt: f64,
    sweep: FrequencySweep,
) -> String {
    let n_pts = sweep.num_points.max(2);
    let mut out = String::with_capacity(n_pts * 48 + 128);
    let _ = writeln!(out, "! Exported by GPUEMS (Apache-2.0)");
    let _ = writeln!(out, "# GHZ S RI R {:.2}", sweep.r0);

    let df = (sweep.f_stop_hz - sweep.f_start_hz) / (n_pts - 1) as f64;

    for idx in 0..n_pts {
        let f = sweep.f_start_hz + df * idx as f64;
        let omega = 2.0 * std::f64::consts::PI * f;

        let (mut v_re, mut v_im) = (0.0f64, 0.0f64);
        let (mut e_re, mut e_im) = (0.0f64, 0.0f64);

        for (n, &v) in port_voltage.iter().enumerate() {
            let t = n as f64 * dt;
            let angle = omega * t;
            let c = angle.cos();
            let s = -angle.sin();
            let vf = v as f64;
            v_re += vf * c;
            v_im += vf * s;

            let ef = excitation.evaluate(t, n) as f64;
            e_re += ef * c;
            e_im += ef * s;
        }

        let denom = (e_re * e_re + e_im * e_im).max(1e-30);
        let s11_re = (v_re * e_re + v_im * e_im) / denom;
        let s11_im = (v_im * e_re - v_re * e_im) / denom;

        let _ = writeln!(out, "{:.6} {:.6e} {:.6e}", f * 1e-9, s11_re, s11_im);
    }

    out
}
