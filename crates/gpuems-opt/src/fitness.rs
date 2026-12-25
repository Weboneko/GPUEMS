//! Multi-objective electromagnetic fitness scoring for parametric Luau RF optimization:
//! - Multi-band S11 return loss, `-10 dB` bandwidth, and explicit target resonance pull
//! - Multi-port S-parameters (transmission/IL, isolation/rejection, amplitude & circular phase balance)
//! - 3D Far-field directivity, peak gain, beam squint, upper-hemisphere SLL, and F/B ratio
//! - Pre-FDTD geometric/DRC constraints (`ems.constraint`) with strict feasibility dominance

use std::collections::BTreeSet;

use gpuems_gpu::FarFieldPattern;
use gpuems_lua::ConstraintEval;
use gpuems_openems::SParamMatrix;
use serde::{Deserialize, Serialize};

/// Target frequency band for return-loss matching (`S11 <= target_s11_db`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandTarget {
    pub f_start_ghz: f64,
    pub f_stop_ghz: f64,
    /// Clamped target return loss [dB] (e.g., `-18.0`). Values better than this earn a gentle bonus.
    pub target_s11_db: f64,
    #[serde(default = "default_one")]
    pub weight: f64,
}

fn default_one() -> f64 {
    1.0
}

impl BandTarget {
    pub fn single_freq(f0_ghz: f64, half_bw_ghz: f64, target_s11_db: f64) -> Self {
        Self {
            f_start_ghz: (f0_ghz - half_bw_ghz).max(0.05),
            f_stop_ghz: f0_ghz + half_bw_ghz,
            target_s11_db,
            weight: 1.0,
        }
    }

    pub fn center_ghz(&self) -> f64 {
        0.5 * (self.f_start_ghz + self.f_stop_ghz)
    }
}

/// Multi-port S-parameter objective type (`1`-based port numbering matching Luau `ems.lumped_port`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PortGoalKind {
    /// Forward transmission / insertion loss: maximize `S_{rx, tx}` up to `target_db` (e.g., `>= -1.0 dB`).
    TransmissionMin {
        rx_port: usize,
        tx_port: usize,
        target_db: f64,
    },
    /// Port-to-port isolation or stopband rejection: minimize `S_{rx, tx}` down to `target_db` (e.g., `<= -20.0 dB`).
    IsolationMax {
        rx_port: usize,
        tx_port: usize,
        target_db: f64,
    },
    /// Equal-split amplitude balance across `rx_ports` driven by `tx_port`:
    /// `max_k |S_{k,tx}|_dB - min_k |S_{k,tx}|_dB <= max_spread_db`.
    AmplitudeBalance {
        rx_ports: Vec<usize>,
        tx_port: usize,
        max_spread_db: f64,
    },
    /// Equal-phase balance across `rx_ports` driven by `tx_port`:
    /// circular phase spread `<= max_spread_deg` (handles `-180° / +180°` wrap-around cleanly).
    PhaseBalance {
        rx_ports: Vec<usize>,
        tx_port: usize,
        max_spread_deg: f64,
    },
}

/// Configured multi-port S-parameter goal over a frequency band `[f_start_ghz, f_stop_ghz]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortGoal {
    pub label: String,
    pub f_start_ghz: f64,
    pub f_stop_ghz: f64,
    pub weight: f64,
    pub kind: PortGoalKind,
}

impl PortGoal {
    pub fn tx_port_zero_based(&self) -> usize {
        let p = match &self.kind {
            PortGoalKind::TransmissionMin { tx_port, .. }
            | PortGoalKind::IsolationMax { tx_port, .. }
            | PortGoalKind::AmplitudeBalance { tx_port, .. }
            | PortGoalKind::PhaseBalance { tx_port, .. } => *tx_port,
        };
        p.saturating_sub(1)
    }

    pub fn summary(&self) -> String {
        match &self.kind {
            PortGoalKind::TransmissionMin {
                rx_port,
                tx_port,
                target_db,
            } => format!("S{rx_port},{tx_port} >= {target_db:.1} dB"),
            PortGoalKind::IsolationMax {
                rx_port,
                tx_port,
                target_db,
            } => format!("S{rx_port},{tx_port} <= {target_db:.1} dB"),
            PortGoalKind::AmplitudeBalance {
                rx_ports,
                tx_port,
                max_spread_db,
            } => format!(
                "AMP BAL ({}p from P{tx_port}) <= {max_spread_db:.2} dB",
                rx_ports.len()
            ),
            PortGoalKind::PhaseBalance {
                rx_ports,
                tx_port,
                max_spread_deg,
            } => format!(
                "PHASE BAL ({}p from P{tx_port}) <= {max_spread_deg:.1} deg",
                rx_ports.len()
            ),
        }
    }
}

/// Multi-objective RF optimization goals and relative weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitnessGoal {
    pub bands: Vec<BandTarget>,
    /// Optional multi-port S-parameter goals (transmission, isolation, amplitude/phase balance).
    #[serde(default)]
    pub port_goals: Vec<PortGoal>,
    /// Sweep window start [GHz] for S-parameter spectrum extraction.
    pub sweep_start_ghz: f64,
    /// Sweep window stop [GHz] for S-parameter spectrum extraction.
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
    /// Weight on multi-port S-parameter goals.
    #[serde(default = "default_one")]
    pub w_ports: f64,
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
            port_goals: Vec::new(),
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
            w_ports: 1.0,
        }
    }

    pub fn primary_f0_ghz(&self) -> f64 {
        self.bands.first().map_or(5.8, BandTarget::center_ghz)
    }

    /// Unique 0-based source port columns that must be excited during FDTD evaluation.
    /// Always includes column `0` (port 1); adds additional columns only if a `PortGoal` needs them.
    pub fn required_source_ports(&self, num_ports: usize) -> Vec<usize> {
        let mut cols = BTreeSet::new();
        if num_ports > 0 {
            cols.insert(0usize);
        }
        for pg in &self.port_goals {
            let c = pg.tx_port_zero_based();
            if c < num_ports {
                cols.insert(c);
            }
        }
        cols.into_iter().collect()
    }
}

/// Measured electromagnetic performance and composite fitness score for one candidate.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CandidateMetrics {
    /// Higher is better. Infeasible candidates are strictly `< -1000.0`.
    pub fitness: f64,
    /// True if all `ems.constraint(...)` checks passed.
    #[serde(default = "default_true")]
    pub feasible: bool,
    /// Minimum margin across all `ems.constraint(...)` (`>= 0` feasible, `< 0` violated).
    #[serde(default = "default_one")]
    pub min_constraint_margin: f64,
    /// Sum of constraint violation depths (`0.0` if feasible).
    #[serde(default)]
    pub constraint_violation: f64,
    /// Worst (highest) `S11` across all target band points [dB].
    pub worst_inband_s11_db: f64,
    /// Best (lowest) `S11` across the sweep [dB].
    pub best_s11_db: f64,
    /// Frequency of `best_s11_db` [GHz].
    pub f_res_ghz: f64,
    /// Contiguous `-10 dB` bandwidth around primary target center [MHz].
    pub bw_mhz: f64,
    /// Representative forward transmission `S21` at primary band center [dB] (if `>= 2` ports).
    #[serde(default)]
    pub s21_db: Option<f64>,
    /// Multi-port amplitude spread across balanced output ports [dB] (if `AmplitudeBalance` active).
    #[serde(default)]
    pub amp_spread_db: Option<f64>,
    /// Multi-port circular phase spread across balanced output ports [deg] (if `PhaseBalance` active).
    #[serde(default)]
    pub phase_spread_deg: Option<f64>,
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
    /// Per-term fitness breakdown for UI diagnostics.
    #[serde(default)]
    pub breakdown: Vec<(String, f64)>,
    /// Wall-clock evaluation duration [s].
    pub eval_secs: f64,
    pub steps: usize,
    pub final_energy_db: f32,
}

fn default_true() -> bool {
    true
}

impl CandidateMetrics {
    /// Construct a dominated infeasible record when `ems.constraint(...)` rejected a candidate
    /// before FDTD (zero GPU time spent).
    pub fn infeasible(constraints: &[ConstraintEval], violation: f64, eval_secs: f64) -> Self {
        let min_margin = constraints
            .iter()
            .map(|c| c.margin)
            .fold(f64::INFINITY, f64::min);
        let min_margin = if min_margin.is_finite() {
            min_margin
        } else {
            -violation.max(1.0)
        };
        let mut breakdown = Vec::new();
        for c in constraints.iter().filter(|c| !c.satisfied) {
            breakdown.push((format!("CNSTR {}", c.name), c.margin));
        }
        Self {
            fitness: -1000.0 - violation.max(1e-6),
            feasible: false,
            min_constraint_margin: min_margin,
            constraint_violation: violation,
            breakdown,
            eval_secs,
            ..Self::default()
        }
    }
}

/// Score a full-wave FDTD simulation result against `FitnessGoal` and any declared constraints.
pub fn score_candidate(
    goal: &FitnessGoal,
    sparam: Option<&SParamMatrix>,
    farfield: Option<&FarFieldPattern>,
    constraints: &[ConstraintEval],
    eval_secs: f64,
    steps: usize,
    final_energy_db: f32,
) -> CandidateMetrics {
    let min_constraint_margin = if constraints.is_empty() {
        1.0
    } else {
        constraints
            .iter()
            .map(|c| c.margin)
            .fold(f64::INFINITY, f64::min)
    };
    let feasible = constraints.iter().all(|c| c.satisfied);
    let constraint_violation: f64 = constraints
        .iter()
        .filter(|c| !c.satisfied)
        .map(|c| (-c.margin).max(1e-6))
        .sum();

    let mut m = CandidateMetrics {
        feasible,
        min_constraint_margin,
        constraint_violation,
        worst_inband_s11_db: 0.0,
        best_s11_db: 0.0,
        f_res_ghz: goal.primary_f0_ghz(),
        bw_mhz: 0.0,
        s21_db: None,
        amp_spread_db: None,
        phase_spread_deg: None,
        target_dbi: 0.0,
        peak_dbi: 0.0,
        beam_squint_deg: 0.0,
        fb_db: 0.0,
        sll_db: 0.0,
        breakdown: Vec::new(),
        eval_secs,
        steps,
        final_energy_db,
        fitness: -100.0,
    };

    let mut s11_term = 0.0;
    let mut bw_term = 0.0;
    let mut port_term = 0.0;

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

        // Multi-band S11 evaluation
        let mut weighted_sum = 0.0;
        let mut total_w = 0.0;
        let mut overall_worst = f64::NEG_INFINITY;

        for band in &goal.bands {
            let idxs = band_freq_indices(mat, band.f_start_ghz, band.f_stop_ghz);
            let band_worst = idxs
                .iter()
                .map(|&fi| mat.mag_db(fi, 0, 0).clamp(-60.0, 0.0))
                .fold(f64::NEG_INFINITY, f64::max);
            overall_worst = overall_worst.max(band_worst);

            // Hinge at target_s11_db so deeply matched designs trade cleanly with gain/BW/ports
            let target = band.target_s11_db.min(-1.0);
            let score = if band_worst <= target {
                -target + 0.10 * (target - band_worst)
            } else {
                -band_worst
            };
            let w = band.weight.max(0.01);
            weighted_sum += w * score;
            total_w += w;
        }
        if total_w > 0.0 {
            m.worst_inband_s11_db = overall_worst;
            s11_term = weighted_sum / total_w;
            // Smooth resonance frequency pull so out-of-band dips climb smoothly into f0
            let f0 = goal.primary_f0_ghz().max(0.05);
            let df_rel = (m.f_res_ghz - f0) / (0.12 * f0);
            let pull = 0.35 * (-m.best_s11_db).min(18.0) * (-df_rel * df_rel).exp();
            s11_term += pull;
        }

        // Contiguous -10 dB bandwidth around primary target frequency
        let f0 = goal.primary_f0_ghz();
        let center_fi = nearest_freq_index(mat, f0);
        if mat.num_ports >= 2 {
            m.s21_db = Some(mat.mag_db(center_fi, 1, 0).clamp(-80.0, 0.0));
        }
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

        // Multi-port S-parameter objectives
        for pg in &goal.port_goals {
            let idxs = band_freq_indices(mat, pg.f_start_ghz, pg.f_stop_ghz);
            let (pg_score, amp_sp, ph_sp) = score_port_goal(mat, pg, &idxs);
            if let Some(a) = amp_sp {
                m.amp_spread_db = Some(m.amp_spread_db.map_or(a, |prev| prev.max(a)));
            }
            if let Some(p) = ph_sp {
                m.phase_spread_deg = Some(m.phase_spread_deg.map_or(p, |prev| prev.max(p)));
            }
            let weighted = pg.weight * pg_score;
            port_term += weighted;
            m.breakdown
                .push((pg.label.clone(), goal.w_ports * weighted));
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

        // Peak direction for beam squint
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

        // Worst upper-hemisphere sidelobe outside main-lobe cone (>= 24 deg from target)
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

    let c_s11 = goal.w_s11 * s11_term;
    let c_bw = goal.w_bw * bw_term;
    let c_gain = goal.w_gain * gain_term;
    let c_sll = -goal.w_sll * sll_penalty;
    let c_ports = goal.w_ports * port_term;

    m.breakdown.insert(0, ("S11 Match".into(), c_s11));
    if goal.w_bw > 0.0 {
        m.breakdown.push(("-10dB BW".into(), c_bw));
    }
    if goal.w_gain > 0.0 && farfield.is_some() {
        m.breakdown.push(("Far-Field Gain".into(), c_gain));
    }
    if goal.w_sll > 0.0 && farfield.is_some() {
        m.breakdown.push(("SLL / F-B".into(), c_sll));
    }

    let raw_fit = c_s11 + c_bw + c_gain + c_sll + c_ports;
    m.fitness = if feasible {
        raw_fit
    } else {
        -1000.0 - constraint_violation
    };
    m
}

fn nearest_freq_index(mat: &SParamMatrix, f_ghz: f64) -> usize {
    mat.freqs_hz
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (*a * 1e-9 - f_ghz)
                .abs()
                .total_cmp(&(*b * 1e-9 - f_ghz).abs())
        })
        .map_or(0, |(idx, _)| idx)
}

fn band_freq_indices(mat: &SParamMatrix, f_start_ghz: f64, f_stop_ghz: f64) -> Vec<usize> {
    let mut idxs: Vec<usize> = mat
        .freqs_hz
        .iter()
        .enumerate()
        .filter_map(|(fi, &f_hz)| {
            let fg = f_hz * 1e-9;
            (fg >= f_start_ghz - 1e-6 && fg <= f_stop_ghz + 1e-6).then_some(fi)
        })
        .collect();
    if idxs.is_empty() {
        idxs.push(nearest_freq_index(mat, 0.5 * (f_start_ghz + f_stop_ghz)));
    }
    idxs
}

/// Evaluate one multi-port S-parameter goal across `freq_indices`.
/// Returns `(score, optional_amp_spread_db, optional_phase_spread_deg)`.
fn score_port_goal(
    mat: &SParamMatrix,
    pg: &PortGoal,
    freq_indices: &[usize],
) -> (f64, Option<f64>, Option<f64>) {
    match &pg.kind {
        PortGoalKind::TransmissionMin {
            rx_port,
            tx_port,
            target_db,
        } => {
            let r = rx_port.saturating_sub(1);
            let c = tx_port.saturating_sub(1);
            if r >= mat.num_ports || c >= mat.num_ports {
                return (0.0, None, None);
            }
            // Worst (minimum) transmission in band
            let worst_db = freq_indices
                .iter()
                .map(|&fi| mat.mag_db(fi, r, c).clamp(-80.0, 0.0))
                .fold(f64::INFINITY, f64::min);
            // Score: 0 when missing target by large margin, +10 at target, gentle bonus above target
            let deficit = (*target_db - worst_db).max(0.0);
            let excess = (worst_db - *target_db).max(0.0);
            let score = 10.0 - 2.0 * deficit + 0.5 * excess;
            (score, None, None)
        }
        PortGoalKind::IsolationMax {
            rx_port,
            tx_port,
            target_db,
        } => {
            let r = rx_port.saturating_sub(1);
            let c = tx_port.saturating_sub(1);
            if r >= mat.num_ports || c >= mat.num_ports {
                return (0.0, None, None);
            }
            // Worst (highest) leakage in band
            let worst_db = freq_indices
                .iter()
                .map(|&fi| mat.mag_db(fi, r, c).clamp(-80.0, 0.0))
                .fold(f64::NEG_INFINITY, f64::max);
            let target = target_db.min(-1.0);
            let score = if worst_db <= target {
                -target + 0.10 * (target - worst_db)
            } else {
                -worst_db
            };
            (score, None, None)
        }
        PortGoalKind::AmplitudeBalance {
            rx_ports,
            tx_port,
            max_spread_db,
        } => {
            let c = tx_port.saturating_sub(1);
            let valid_r: Vec<usize> = rx_ports
                .iter()
                .map(|p| p.saturating_sub(1))
                .filter(|&r| r < mat.num_ports)
                .collect();
            if c >= mat.num_ports || valid_r.len() < 2 {
                return (0.0, None, None);
            }
            let mut worst_spread = 0.0f64;
            for &fi in freq_indices {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &r in &valid_r {
                    let db = mat.mag_db(fi, r, c).clamp(-80.0, 0.0);
                    lo = lo.min(db);
                    hi = hi.max(db);
                }
                worst_spread = worst_spread.max(hi - lo);
            }
            let excess = (worst_spread - *max_spread_db).max(0.0);
            let score = 10.0 - 3.0 * excess - 0.5 * worst_spread.min(*max_spread_db);
            (score, Some(worst_spread), None)
        }
        PortGoalKind::PhaseBalance {
            rx_ports,
            tx_port,
            max_spread_deg,
        } => {
            let c = tx_port.saturating_sub(1);
            let valid_r: Vec<usize> = rx_ports
                .iter()
                .map(|p| p.saturating_sub(1))
                .filter(|&r| r < mat.num_ports)
                .collect();
            if c >= mat.num_ports || valid_r.len() < 2 {
                return (0.0, None, None);
            }
            let mut worst_spread_deg = 0.0f64;
            for &fi in freq_indices {
                let angles: Vec<f64> = valid_r
                    .iter()
                    .map(|&r| {
                        let (re, im) = mat.get(fi, r, c);
                        im.atan2(re)
                    })
                    .collect();
                let spread = circular_phase_spread_deg(&angles);
                worst_spread_deg = worst_spread_deg.max(spread);
            }
            let excess = (worst_spread_deg - *max_spread_deg).max(0.0);
            let score = 10.0 - 0.35 * excess - 0.05 * worst_spread_deg.min(*max_spread_deg);
            (score, None, Some(worst_spread_deg))
        }
    }
}

/// Exact minimal angular arc [deg] containing all angles on the unit circle (`[0, 360]`).
/// Handles `-179°` vs `+179°` wrap-around cleanly (returns `2.0°`, NOT `358.0°`).
pub fn circular_phase_spread_deg(angles_rad: &[f64]) -> f64 {
    if angles_rad.len() < 2 {
        return 0.0;
    }
    let mut degs: Vec<f64> = angles_rad
        .iter()
        .map(|a| a.to_degrees().rem_euclid(360.0))
        .collect();
    degs.sort_by(f64::total_cmp);
    let mut max_gap = 0.0f64;
    for w in degs.windows(2) {
        max_gap = max_gap.max(w[1] - w[0]);
    }
    // Wrap-around gap from last to first + 360
    let wrap_gap = (degs[0] + 360.0) - *degs.last().unwrap();
    max_gap = max_gap.max(wrap_gap);
    (360.0 - max_gap).clamp(0.0, 360.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_phase_spread_handles_wraparound() {
        let angles = [179.0f64.to_radians(), (-179.0f64).to_radians()];
        let spread = circular_phase_spread_deg(&angles);
        assert!(
            (spread - 2.0).abs() < 1e-9,
            "expected 2.0 deg wraparound spread, got {spread}"
        );

        let quad = [
            0.0f64.to_radians(),
            90.0f64.to_radians(),
            180.0f64.to_radians(),
            270.0f64.to_radians(),
        ];
        assert!((circular_phase_spread_deg(&quad) - 270.0).abs() < 1e-9);
    }

    #[test]
    fn multiport_balance_and_isolation_scoring_works() {
        let mut mat = SParamMatrix::empty(3, 50.0, vec![5.75e9, 5.80e9, 5.85e9]);
        for fi in 0..3 {
            // S11 = -20 dB (0.1)
            mat.set(fi, 0, 0, (0.1, 0.0));
            // S21 = -3.1 dB (0.70), phase = +179 deg
            let a2 = 179.0f64.to_radians();
            mat.set(fi, 1, 0, (0.70 * a2.cos(), 0.70 * a2.sin()));
            // S31 = -3.2 dB (0.692), phase = -179 deg
            let a3 = (-179.0f64).to_radians();
            mat.set(fi, 2, 0, (0.692 * a3.cos(), 0.692 * a3.sin()));
        }

        let mut goal = FitnessGoal::for_center_ghz(5.8);
        goal.port_goals.push(PortGoal {
            label: "Split Amp".into(),
            f_start_ghz: 5.75,
            f_stop_ghz: 5.85,
            weight: 1.0,
            kind: PortGoalKind::AmplitudeBalance {
                rx_ports: vec![2, 3],
                tx_port: 1,
                max_spread_db: 0.5,
            },
        });
        goal.port_goals.push(PortGoal {
            label: "Split Phase".into(),
            f_start_ghz: 5.75,
            f_stop_ghz: 5.85,
            weight: 1.0,
            kind: PortGoalKind::PhaseBalance {
                rx_ports: vec![2, 3],
                tx_port: 1,
                max_spread_deg: 5.0,
            },
        });

        let m = score_candidate(&goal, Some(&mat), None, &[], 0.5, 500, -35.0);
        assert!(m.feasible);
        assert!(m.amp_spread_db.unwrap() < 0.15);
        assert!((m.phase_spread_deg.unwrap() - 2.0).abs() < 1e-6);
        assert!(m.fitness > 30.0);
    }
}
