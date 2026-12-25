//! Multi-objective electromagnetic fitness scoring for evolutionary antenna optimization.

use gpuems_gpu::FarFieldPattern;
use gpuems_openems::SParamMatrix;
use serde::{Deserialize, Serialize};

/// Target frequency band for return-loss matching (`S11 <= target_s11_db`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandTarget {
    pub f_start_ghz: f64,
    pub f_stop_ghz: f64,
    /// Clamped target return loss [dB] (e.g., `-18.0`). Values better than this earn a gentle bonus.
    pub target_s11_db: f64,
}

impl BandTarget {
    pub fn single_freq(f0_ghz: f64, half_bw_ghz: f64, target_s11_db: f64) -> Self {
        Self {
            f_start_ghz: (f0_ghz - half_bw_ghz).max(0.05),
            f_stop_ghz: f0_ghz + half_bw_ghz,
            target_s11_db,
        }
    }

    pub fn center_ghz(&self) -> f64 {
        0.5 * (self.f_start_ghz + self.f_stop_ghz)
    }
}

/// Multi-objective RF optimization goals and relative weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitnessGoal {
    pub bands: Vec<BandTarget>,
    /// Sweep window start [GHz] for S11 spectrum extraction.
    pub sweep_start_ghz: f64,
    /// Sweep window stop [GHz] for S11 spectrum extraction.
    pub sweep_stop_ghz: f64,
    /// Desired main-lobe elevation angle `theta` [deg] (`0.0` = broadside).
    pub target_theta_deg: f64,
    /// Desired main-lobe azimuth angle `phi` [deg].
    pub target_phi_deg: f64,
    /// Maximum acceptable sidelobe level relative to peak [dB] (e.g., `-12.0`).
    pub max_sll_db: f64,
    /// Minimum acceptable front-to-back ratio [dB] (e.g., `12.0`).
    pub min_fb_db: f64,
    /// Weight on worst-case in-band return loss.
    pub w_s11: f64,
    /// Weight on contiguous `-10 dB` bandwidth around primary band center.
    pub w_bw: f64,
    /// Weight on target-angle directivity [dBi].
    pub w_gain: f64,
    /// Weight on sidelobe / front-to-back penalties.
    pub w_sll: f64,
    /// Weight on copper perimeter smoothness penalty (Pixel Auto-Build mode).
    pub w_smooth: f64,
}

impl Default for FitnessGoal {
    fn default() -> Self {
        Self::for_center_ghz(5.8)
    }
}

impl FitnessGoal {
    pub fn for_center_ghz(f0_ghz: f64) -> Self {
        let half_bw = (f0_ghz * 0.008).max(0.02);
        Self {
            bands: vec![BandTarget::single_freq(f0_ghz, half_bw, -18.0)],
            sweep_start_ghz: (f0_ghz * 0.80).max(0.1),
            sweep_stop_ghz: f0_ghz * 1.20,
            target_theta_deg: 0.0,
            target_phi_deg: 0.0,
            max_sll_db: -12.0,
            min_fb_db: 12.0,
            w_s11: 1.0,
            w_bw: 0.25,
            w_gain: 0.60,
            w_sll: 0.20,
            w_smooth: 0.08,
        }
    }

    pub fn primary_f0_ghz(&self) -> f64 {
        self.bands.first().map_or(5.8, BandTarget::center_ghz)
    }
}

/// Measured electromagnetic performance and composite fitness score for one candidate.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CandidateMetrics {
    /// Higher is better.
    pub fitness: f64,
    /// Worst (highest) `S11` across all target band points [dB].
    pub worst_inband_s11_db: f64,
    /// Best (lowest) `S11` across the sweep [dB].
    pub best_s11_db: f64,
    /// Frequency of `best_s11_db` [GHz].
    pub f_res_ghz: f64,
    /// Contiguous `-10 dB` bandwidth around primary target center [MHz].
    pub bw_mhz: f64,
    /// Directivity at the target steering angle `(target_theta_deg, target_phi_deg)` [dBi].
    pub target_dbi: f64,
    /// Peak 3D directivity [dBi].
    pub peak_dbi: f64,
    /// Beam squint (angle of peak away from target `theta`) [deg].
    pub beam_squint_deg: f64,
    /// Front-to-back ratio [dB].
    pub fb_db: f64,
    /// Worst upper-hemisphere sidelobe level relative to peak [dB] (negative is better).
    pub sll_db: f64,
    /// Copper roughness ratio (`0.0` = clean rectangle).
    pub roughness: f64,
    /// Wall-clock evaluation duration [s].
    pub eval_secs: f64,
    pub steps: usize,
    pub final_energy_db: f32,
}

/// Score a full-wave FDTD simulation result against `FitnessGoal`.
pub fn score_candidate(
    goal: &FitnessGoal,
    sparam: Option<&SParamMatrix>,
    farfield: Option<&FarFieldPattern>,
    roughness: f64,
    eval_secs: f64,
    steps: usize,
    final_energy_db: f32,
) -> CandidateMetrics {
    let mut m = CandidateMetrics {
        worst_inband_s11_db: 0.0,
        best_s11_db: 0.0,
        f_res_ghz: goal.primary_f0_ghz(),
        bw_mhz: 0.0,
        target_dbi: 0.0,
        peak_dbi: 0.0,
        beam_squint_deg: 0.0,
        fb_db: 0.0,
        sll_db: 0.0,
        roughness,
        eval_secs,
        steps,
        final_energy_db,
        fitness: -100.0,
    };

    let mut s11_term = 0.0;
    let mut bw_term = 0.0;

    if let Some(mat) = sparam
        && !mat.freqs_hz.is_empty()
        && mat.num_ports >= 1
    {
        let mut best_db = f64::INFINITY;
        let mut best_f = goal.primary_f0_ghz();
        for (fi, &f_hz) in mat.freqs_hz.iter().enumerate() {
            let db = mat.mag_db(fi, 0, 0).clamp(-60.0, 0.0);
            if db < best_db {
                best_db = db;
                best_f = f_hz * 1e-9;
            }
        }
        m.best_s11_db = best_db;
        m.f_res_ghz = best_f;

        // Evaluate worst-case S11 across all requested bands
        let mut band_scores = Vec::with_capacity(goal.bands.len().max(1));
        let mut overall_worst = f64::NEG_INFINITY;
        for band in &goal.bands {
            let mut band_worst = f64::NEG_INFINITY;
            let mut found = false;
            for (fi, &f_hz) in mat.freqs_hz.iter().enumerate() {
                let fg = f_hz * 1e-9;
                if fg >= band.f_start_ghz - 1e-6 && fg <= band.f_stop_ghz + 1e-6 {
                    let db = mat.mag_db(fi, 0, 0).clamp(-60.0, 0.0);
                    band_worst = band_worst.max(db);
                    found = true;
                }
            }
            if !found {
                // Fall back to nearest point to band center
                let c = band.center_ghz();
                let nearest_fi = mat
                    .freqs_hz
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (*a * 1e-9 - c).abs().total_cmp(&(*b * 1e-9 - c).abs())
                    })
                    .map_or(0, |(idx, _)| idx);
                band_worst = mat.mag_db(nearest_fi, 0, 0).clamp(-60.0, 0.0);
            }
            overall_worst = overall_worst.max(band_worst);
            // Hinge at target_s11_db so deeply matched designs still trade cleanly with gain/BW
            let target = band.target_s11_db.min(-1.0);
            let score = if band_worst <= target {
                -target + 0.08 * (target - band_worst)
            } else {
                -band_worst
            };
            band_scores.push(score);
        }
        if !band_scores.is_empty() {
            m.worst_inband_s11_db = overall_worst;
            s11_term = band_scores.iter().sum::<f64>() / band_scores.len() as f64;
            // Smooth frequency-pulling guidance so out-of-band resonances climb smoothly toward f0
            let f0 = goal.primary_f0_ghz().max(0.05);
            let df_rel = (m.f_res_ghz - f0) / (0.12 * f0);
            let pull = 0.35 * (-m.best_s11_db).min(18.0) * (-df_rel * df_rel).exp();
            s11_term += pull;
        }

        // Contiguous -10 dB bandwidth around primary target frequency
        let f0 = goal.primary_f0_ghz();
        let center_fi = mat
            .freqs_hz
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a * 1e-9 - f0).abs().total_cmp(&(*b * 1e-9 - f0).abs()))
            .map_or(0, |(idx, _)| idx);
        if mat.mag_db(center_fi, 0, 0) <= -10.0 {
            let mut lo = center_fi;
            while lo > 0 && mat.mag_db(lo - 1, 0, 0) <= -10.0 {
                lo -= 1;
            }
            let mut hi = center_fi;
            while hi + 1 < mat.freqs_hz.len() && mat.mag_db(hi + 1, 0, 0) <= -10.0 {
                hi += 1;
            }
            m.bw_mhz = (mat.freqs_hz[hi] - mat.freqs_hz[lo]) * 1e-6;
            bw_term = (m.bw_mhz / 10.0).min(30.0);
        }
    }

    let mut gain_term = 0.0;
    let mut sll_penalty = 0.0;
    if let Some(ff) = farfield
        && !ff.thetas.is_empty()
        && !ff.phis.is_empty()
    {
        m.peak_dbi = ff.peak_dbi;
        let tgt_th = goal.target_theta_deg.to_radians();
        let tgt_ph = goal.target_phi_deg.rem_euclid(360.0).to_radians();
        let ti_tgt = ff
            .thetas
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - tgt_th).abs().total_cmp(&(*b - tgt_th).abs()))
            .map_or(0, |(idx, _)| idx);
        let pi_tgt = ff
            .phis
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - tgt_ph).abs().total_cmp(&(*b - tgt_ph).abs()))
            .map_or(0, |(idx, _)| idx);

        m.target_dbi = ff.directivity_dbi[ff.idx(ti_tgt, pi_tgt)];
        let back_dbi = ff.directivity_dbi[ff.idx(ff.thetas.len() - 1, 0)];
        m.fb_db = m.target_dbi - back_dbi;

        // Find peak direction for squint calculation
        let mut peak_ti = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for ti in 0..ff.thetas.len() {
            for pi in 0..ff.phis.len() {
                let v = ff.directivity_dbi[ff.idx(ti, pi)];
                if v > best_v {
                    best_v = v;
                    peak_ti = ti;
                }
            }
        }
        m.beam_squint_deg = (ff.thetas[peak_ti].to_degrees() - goal.target_theta_deg).abs();

        // Worst sidelobe in upper hemisphere outside main lobe cone (>= 24 deg from target)
        let mut max_sll = f64::NEG_INFINITY;
        for ti in 0..ff.thetas.len() {
            let th_deg = ff.thetas[ti].to_degrees();
            if th_deg > 90.0 || (th_deg - goal.target_theta_deg).abs() < 24.0 {
                continue;
            }
            for pi in 0..ff.phis.len() {
                max_sll = max_sll.max(ff.directivity_dbi[ff.idx(ti, pi)]);
            }
        }
        m.sll_db = if max_sll.is_finite() {
            max_sll - ff.peak_dbi
        } else {
            -30.0
        };

        gain_term = m.target_dbi - 0.12 * m.beam_squint_deg;
        sll_penalty =
            (m.sll_db - goal.max_sll_db).max(0.0) + 0.5 * (goal.min_fb_db - m.fb_db).max(0.0);
    }

    m.fitness = goal.w_s11 * s11_term + goal.w_bw * bw_term + goal.w_gain * gain_term
        - goal.w_sll * sll_penalty
        - goal.w_smooth * roughness * 12.0;
    m
}
