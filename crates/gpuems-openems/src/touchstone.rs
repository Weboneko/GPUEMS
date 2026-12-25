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

/// Time-domain V(t) & I(t) waveforms for one port (used for power-wave S-parameter extraction).
#[derive(Debug, Clone)]
pub struct PortWaveform<'a> {
    pub id: u32,
    pub resistance: f64,
    pub voltage: &'a [f32],
    pub current: &'a [f32],
}

/// Multi-port complex S-parameter matrix across a frequency sweep (Touchstone `.s1p`..`.sNp`).
#[derive(Debug, Clone)]
pub struct SParamMatrix {
    pub num_ports: usize,
    pub r0: f64,
    pub freqs_hz: Vec<f64>,
    /// `entries[f_idx][row * num_ports + col] = (re, im)`.
    pub entries: Vec<Vec<(f64, f64)>>,
}

impl SParamMatrix {
    pub fn empty(num_ports: usize, r0: f64, freqs_hz: Vec<f64>) -> Self {
        let entries = vec![vec![(0.0, 0.0); num_ports * num_ports]; freqs_hz.len()];
        Self {
            num_ports,
            r0,
            freqs_hz,
            entries,
        }
    }

    /// Access `S_{row+1, col+1}` (0-based indices) at frequency index `f_idx`.
    #[inline]
    pub fn get(&self, f_idx: usize, row: usize, col: usize) -> (f64, f64) {
        self.entries[f_idx][row * self.num_ports + col]
    }

    /// Set `S_{row+1, col+1}` (0-based indices) at frequency index `f_idx`.
    #[inline]
    pub fn set(&mut self, f_idx: usize, row: usize, col: usize, val: (f64, f64)) {
        self.entries[f_idx][row * self.num_ports + col] = val;
    }

    /// Magnitude in dB of `S_{row+1, col+1}` at `f_idx`.
    pub fn mag_db(&self, f_idx: usize, row: usize, col: usize) -> f64 {
        let (re, im) = self.get(f_idx, row, col);
        let mag = (re * re + im * im).sqrt().max(1e-12);
        20.0 * mag.log10()
    }

    /// Compute one column `S_{i, excited_col}(f)` from a single FDTD run where `excited_col` was driven.
    ///
    /// Uses true power waves `a_k = (V_k + Z0*I_k)/(2*sqrt(Z0))`, `b_k = (V_k - Z0*I_k)/(2*sqrt(Z0))`
    /// with leapfrog half-step phase alignment `exp(-j*pi*f*dt)` on `I(f)`.
    pub fn from_single_excitation(
        ports: &[PortWaveform<'_>],
        excited_col: usize,
        dt: f64,
        sweep: FrequencySweep,
    ) -> Self {
        let n_ports = ports.len().max(1);
        let n_pts = sweep.num_points.max(2);
        let df = (sweep.f_stop_hz - sweep.f_start_hz) / (n_pts - 1) as f64;
        let freqs_hz: Vec<f64> = (0..n_pts)
            .map(|i| sweep.f_start_hz + df * i as f64)
            .collect();

        let mut mat = Self::empty(n_ports, sweep.r0, freqs_hz);
        if ports.is_empty() || excited_col >= ports.len() {
            return mat;
        }
        mat.fill_column_from_waveforms(ports, excited_col, dt);
        mat
    }

    /// Populate column `excited_col` (`S_{k, excited_col}` for all `k`) from recorded port waveforms.
    pub fn fill_column_from_waveforms(
        &mut self,
        ports: &[PortWaveform<'_>],
        excited_col: usize,
        dt: f64,
    ) {
        if ports.len() != self.num_ports || excited_col >= self.num_ports {
            return;
        }
        let n_samples = ports
            .iter()
            .map(|p| p.voltage.len().min(p.current.len()))
            .min()
            .unwrap_or(0);
        if n_samples == 0 {
            return;
        }

        for (f_idx, &f) in self.freqs_hz.iter().enumerate() {
            let omega = 2.0 * std::f64::consts::PI * f;
            // Half-step alignment factor exp(-j * pi * f * dt) aligns H(n-1/2) to E(n).
            let half_ang = -std::f64::consts::PI * f * dt;
            let (hc, hs) = (half_ang.cos(), half_ang.sin());

            let mut a_exc = (0.0f64, 0.0f64);
            let mut b_all = vec![(0.0f64, 0.0f64); self.num_ports];

            for (k, port) in ports.iter().enumerate() {
                let (mut v_re, mut v_im) = (0.0f64, 0.0f64);
                let (mut i_re, mut i_im) = (0.0f64, 0.0f64);

                for n in 0..n_samples {
                    let ang = omega * (n as f64) * dt;
                    let c = ang.cos();
                    let s = -ang.sin();
                    let vf = port.voltage[n] as f64;
                    let inf = port.current[n] as f64;
                    v_re += vf * c;
                    v_im += vf * s;
                    i_re += inf * c;
                    i_im += inf * s;
                }

                // Apply leapfrog half-step phase shift to I(f)
                let ia_re = i_re * hc - i_im * hs;
                let ia_im = i_re * hs + i_im * hc;

                let z0 = port.resistance.max(1e-6);
                let inv_2sqrt = 0.5 / z0.sqrt();
                let a_k = (
                    (v_re + z0 * ia_re) * inv_2sqrt,
                    (v_im + z0 * ia_im) * inv_2sqrt,
                );
                let b_k = (
                    (v_re - z0 * ia_re) * inv_2sqrt,
                    (v_im - z0 * ia_im) * inv_2sqrt,
                );

                if k == excited_col {
                    a_exc = a_k;
                }
                b_all[k] = b_k;
            }

            let denom = (a_exc.0 * a_exc.0 + a_exc.1 * a_exc.1).max(1e-30);
            for (k, &(br, bi)) in b_all.iter().enumerate() {
                let re = (br * a_exc.0 + bi * a_exc.1) / denom;
                let im = (bi * a_exc.0 - br * a_exc.1) / denom;
                self.entries[f_idx][k * self.num_ports + excited_col] = (re, im);
            }
        }
    }

    /// Recommended Touchstone extension (`s1p`, `s2p`, ..., `s17p`).
    pub fn file_extension(&self) -> String {
        format!("s{}p", self.num_ports.max(1))
    }

    /// Format this matrix as a standards-compliant Touchstone v1.1 `.sNp` string.
    pub fn to_touchstone_string(&self) -> String {
        let n = self.num_ports;
        let mut out = String::with_capacity(self.freqs_hz.len() * n * n * 28 + 256);
        let _ = writeln!(
            out,
            "! Exported by GPUEMS (Apache-2.0) — {n}-port Touchstone"
        );
        let _ = writeln!(out, "# GHZ S RI R {:.2}", self.r0);

        for (f_idx, &f_hz) in self.freqs_hz.iter().enumerate() {
            let f_ghz = f_hz * 1e-9;
            match n {
                1 => {
                    let (re, im) = self.get(f_idx, 0, 0);
                    let _ = writeln!(out, "{f_ghz:.6} {re:.6e} {im:.6e}");
                }
                2 => {
                    // Touchstone 2-port order: freq S11 S21 S12 S22
                    let s11 = self.get(f_idx, 0, 0);
                    let s21 = self.get(f_idx, 1, 0);
                    let s12 = self.get(f_idx, 0, 1);
                    let s22 = self.get(f_idx, 1, 1);
                    let _ = writeln!(
                        out,
                        "{f_ghz:.6} {:.6e} {:.6e} {:.6e} {:.6e} {:.6e} {:.6e} {:.6e} {:.6e}",
                        s11.0, s11.1, s21.0, s21.1, s12.0, s12.1, s22.0, s22.1
                    );
                }
                _ => {
                    // Touchstone N>=3: row-major, max 4 pairs per line; subsequent rows indented.
                    for row in 0..n {
                        for col in 0..n {
                            if col == 0 {
                                if row == 0 {
                                    let _ = write!(out, "{f_ghz:.6}");
                                } else {
                                    let _ = write!(out, "         ");
                                }
                            } else if col % 4 == 0 {
                                let _ = write!(out, "\n         ");
                            }
                            let (re, im) = self.get(f_idx, row, col);
                            let _ = write!(out, " {re:.6e} {im:.6e}");
                        }
                        out.push('\n');
                    }
                }
            }
        }
        out
    }

    /// Write this S-parameter matrix to a Touchstone `.sNp` file on disk.
    pub fn export_file(&self, path: &Path) -> OpenEmsResult<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_touchstone_string())?;
        Ok(())
    }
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
