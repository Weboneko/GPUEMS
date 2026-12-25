//! Scale-invariant dimensionless electromagnetic physics conditioning, canonical 32x32
//! manufacturable planar copper grid representation, DRC projection, Luau scene generation,
//! and physics-prior planar antenna topology synthesis (for dataset generation & warm starts).

use std::collections::VecDeque;
use std::fmt::Write as _;

use gpuems_core::C0;
use gpuems_evo::{BandTarget, CandidateMetrics, FitnessGoal};
use gpuems_openems::SParamMatrix;
use serde::{Deserialize, Serialize};

use crate::nn::MlRng;

/// Canonical v1 planar copper grid resolution (stored in `.gpuml` header so 64x64/128x128 scale cleanly).
pub const DEFAULT_GRID_RES: usize = 32;
/// Fixed broadband S11 spectrum sample count predicted by the forward physics surrogate.
pub const S11_BINS: usize = 64;
/// Fixed dimensionless physics condition vector length (`COND_DIM`).
pub const COND_DIM: usize = 24;
/// Surrogate output vector dimension: `64` normalized S11 bins + `6` EM telemetry scalars.
pub const SURR_OUT_DIM: usize = S11_BINS + 6;
/// Latent noise vector dimension for multi-modal 1-to-many inverse generation.
pub const LATENT_DIM: usize = 16;

/// Spatial symmetry enforced on the synthesized planar copper layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryMode {
    /// Mirror across the feed centerline `X = 0` (clean linear broadside beams).
    MirrorX,
    /// Four-way quadrant symmetry (`X` and `Y`).
    FourWay,
    /// Unrestricted asymmetric copper (circular polarization, skewed beams, L-branches).
    None,
}

impl SymmetryMode {
    pub const ALL: [Self; 3] = [Self::MirrorX, Self::FourWay, Self::None];

    pub fn label(self) -> &'static str {
        match self {
            Self::MirrorX => "Mirror-X",
            Self::FourWay => "4-Way",
            Self::None => "Asymmetric",
        }
    }

    pub fn encode(self) -> f32 {
        match self {
            Self::MirrorX => 1.0,
            Self::FourWay => 0.5,
            Self::None => 0.0,
        }
    }
}

/// Physical PCB substrate, board canvas, and feed specification for ML planar antenna synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanarAntennaSpec {
    pub name: String,
    pub f0_ghz: f64,
    pub f_bw_ghz: f64,
    pub eps_r: f64,
    pub h_mm: f64,
    pub tan_d: f64,
    pub z0_ohm: f64,
    /// Copper synthesis canvas width along X [mm].
    pub canvas_w_mm: f64,
    /// Copper synthesis canvas length along Y [mm].
    pub canvas_h_mm: f64,
    /// Canonical neural grid resolution (default 32x32).
    pub grid_res: usize,
    /// Microstrip feed stub length below canvas [mm].
    pub feed_len_mm: f64,
    /// Ground plane & substrate margin around canvas [mm].
    pub board_margin_mm: f64,
    pub symmetry: SymmetryMode,
    /// When `false`, BFS prunes floating islands; when `true`, parasitic directors/couplers are kept.
    pub allow_parasitics: bool,
}

impl Default for PlanarAntennaSpec {
    fn default() -> Self {
        Self::for_frequency(5.8, 3.0, 0.76)
    }
}

impl PlanarAntennaSpec {
    /// Auto-size a sensible planar canvas (`~0.60 lambda_eff`) for `f0_ghz`.
    pub fn for_frequency(f0_ghz: f64, eps_r: f64, h_mm: f64) -> Self {
        let f0 = f0_ghz.max(0.3) * 1e9;
        let er = eps_r.max(1.0);
        let lambda_g_mm = (C0 / (f0 * (0.5 * (er + 1.0)).sqrt())) * 1e3;
        let w = ((lambda_g_mm * 0.60) * 2.0).round() / 2.0;
        let l = ((lambda_g_mm * 0.54) * 2.0).round() / 2.0;
        Self {
            name: format!("ML Synthesized {f0_ghz:.2} GHz Planar Antenna"),
            f0_ghz,
            f_bw_ghz: (f0_ghz * 0.30).max(0.4),
            eps_r: er,
            h_mm: h_mm.max(0.08),
            tan_d: 0.0018,
            z0_ohm: 50.0,
            canvas_w_mm: w.clamp(2.5, 220.0),
            canvas_h_mm: l.clamp(2.5, 220.0),
            grid_res: DEFAULT_GRID_RES,
            feed_len_mm: (h_mm * 6.0).clamp(1.5, 14.0),
            board_margin_mm: (lambda_g_mm * 0.22).clamp(2.0, 28.0),
            symmetry: SymmetryMode::MirrorX,
            allow_parasitics: false,
        }
    }

    /// Guided wavelength `lambda_g` [mm] at reference frequency `f_ref_ghz`.
    pub fn lambda_g_mm(&self, f_ref_ghz: f64) -> f64 {
        let f0 = f_ref_ghz.max(0.1) * 1e9;
        let eps_eff = 0.5 * (self.eps_r.max(1.0) + 1.0);
        (C0 / (f0 * eps_eff.sqrt())) * 1e3
    }

    /// Hammerstad approximation for `z0_ohm` microstrip feed trace width [mm].
    pub fn feed_width_mm(&self) -> f64 {
        let er = self.eps_r.max(1.0);
        let z0 = self.z0_ohm.clamp(15.0, 150.0);
        let a =
            z0 / 60.0 * ((er + 1.0) / 2.0).sqrt() + (er - 1.0) / (er + 1.0) * (0.23 + 0.11 / er);
        let b = 377.0 * std::f64::consts::PI / (2.0 * z0 * er.sqrt());
        let w_over_h = if a > 1.52 {
            let e_a = a.exp();
            8.0 * e_a / (e_a * e_a - 2.0)
        } else {
            (2.0 / std::f64::consts::PI)
                * (b - 1.0 - (2.0 * b - 1.0).ln()
                    + (er - 1.0) / (2.0 * er) * ((b - 1.0).ln() + 0.39 - 0.61 / er))
        };
        (w_over_h * self.h_mm).clamp(0.15, self.canvas_w_mm * 0.35)
    }

    pub fn pixel_size_mm(&self) -> (f64, f64) {
        let n = self.grid_res.max(4) as f64;
        (self.canvas_w_mm / n, self.canvas_h_mm / n)
    }

    /// Number of feed anchor pixels along the bottom edge `iy = 0`.
    pub fn feed_anchor_pixels(&self) -> usize {
        let (dx, _) = self.pixel_size_mm();
        let raw = (self.feed_width_mm() / dx.max(1e-6)).round() as usize;
        raw.clamp(2, (self.grid_res / 3).max(2))
    }

    /// Encode `(spec, goal)` into the scale-invariant dimensionless physics vector `[COND_DIM]`.
    ///
    /// Because Maxwell's equations are scale-invariant, normalizing all physical lengths by
    /// `lambda_g(f_ref)` and all frequencies by `f_ref` allows one generalized `.gpuml` model
    /// to operate seamlessly from ~0.4 GHz to 77 GHz across arbitrary PCB substrates.
    pub fn encode_condition(&self, goal: &FitnessGoal) -> [f32; COND_DIM] {
        let f_ref = goal.primary_f0_ghz().max(0.1);
        let lam_g = self.lambda_g_mm(f_ref).max(1e-3);
        let mut c = [0.0f32; COND_DIM];

        c[0] = ((self.canvas_w_mm / lam_g).clamp(0.08, 4.0)).log2() as f32;
        c[1] = ((self.canvas_h_mm / lam_g).clamp(0.08, 4.0)).log2() as f32;
        c[2] = ((self.h_mm / lam_g).clamp(0.002, 0.35)).log2() as f32 / 4.0;
        c[3] = ((self.eps_r - 1.0) / 10.0).clamp(0.0, 2.5) as f32;
        c[4] = ((self.tan_d.max(1e-4).log10() + 4.0) / 3.0).clamp(0.0, 1.5) as f32;
        c[5] = (self.feed_width_mm() / self.canvas_w_mm.max(0.5)).clamp(0.01, 0.5) as f32;
        c[6] = (goal.sweep_start_ghz / f_ref).clamp(0.2, 2.0) as f32;
        c[7] = (goal.sweep_stop_ghz / f_ref).clamp(0.5, 4.0) as f32;

        for (bi, band) in goal.bands.iter().take(3).enumerate() {
            let off = 8 + bi * 4;
            c[off] = (band.f_start_ghz / f_ref).clamp(0.2, 4.0) as f32;
            c[off + 1] = (band.f_stop_ghz / f_ref).clamp(0.2, 4.0) as f32;
            c[off + 2] = (band.target_s11_db.clamp(-40.0, -3.0) / -40.0) as f32;
            c[off + 3] = 1.0;
        }

        c[20] = (goal.target_theta_deg / 90.0).clamp(0.0, 1.0) as f32;
        c[21] = (goal.target_phi_deg.rem_euclid(360.0) / 360.0) as f32;
        c[22] = self.symmetry.encode();
        c[23] = if self.allow_parasitics { 1.0 } else { 0.0 };
        c
    }
}

/// Extract normalized surrogate target vector `[SURR_OUT_DIM]` from real FDTD simulation outputs.
pub fn encode_fdtd_target(
    goal: &FitnessGoal,
    sparam: Option<&SParamMatrix>,
    metrics: &CandidateMetrics,
) -> [f32; SURR_OUT_DIM] {
    let mut y = [0.0f32; SURR_OUT_DIM];
    let f_lo = goal.sweep_start_ghz.max(0.05);
    let f_hi = goal.sweep_stop_ghz.max(f_lo + 0.05);

    if let Some(mat) = sparam
        && !mat.freqs_hz.is_empty()
        && mat.num_ports >= 1
    {
        for (bi, slot) in y.iter_mut().enumerate().take(S11_BINS) {
            let t = bi as f64 / (S11_BINS - 1) as f64;
            let f_ghz = f_lo + t * (f_hi - f_lo);
            let s11_db = sample_s11_db(mat, f_ghz).clamp(-40.0, 0.0);
            *slot = (s11_db / 40.0) as f32; // in [-1.0, 0.0]
        }
    }

    y[S11_BINS] = (metrics.target_dbi.clamp(-10.0, 25.0) / 20.0) as f32;
    y[S11_BINS + 1] = (metrics.peak_dbi.clamp(-10.0, 25.0) / 20.0) as f32;
    y[S11_BINS + 2] = (metrics.fb_db.clamp(-10.0, 35.0) / 30.0) as f32;
    y[S11_BINS + 3] = (metrics.sll_db.clamp(-35.0, 0.0) / 30.0) as f32;
    y[S11_BINS + 4] = (metrics.beam_squint_deg.clamp(0.0, 90.0) / 90.0) as f32;
    y[S11_BINS + 5] = ((metrics.f_res_ghz - f_lo) / (f_hi - f_lo)).clamp(0.0, 1.0) as f32;
    y
}

fn sample_s11_db(mat: &SParamMatrix, f_ghz: f64) -> f64 {
    let f_hz = f_ghz * 1e9;
    let n = mat.freqs_hz.len();
    if n == 1 || f_hz <= mat.freqs_hz[0] {
        return mat.mag_db(0, 0, 0);
    }
    if f_hz >= mat.freqs_hz[n - 1] {
        return mat.mag_db(n - 1, 0, 0);
    }
    let idx = mat.freqs_hz.partition_point(|&v| v < f_hz).clamp(1, n - 1);
    let f0 = mat.freqs_hz[idx - 1];
    let f1 = mat.freqs_hz[idx];
    let a = ((f_hz - f0) / (f1 - f0).max(1.0)).clamp(0.0, 1.0);
    let v0 = mat.mag_db(idx - 1, 0, 0);
    let v1 = mat.mag_db(idx, 0, 0);
    v0 + a * (v1 - v0)
}

/// Differentiable surrogate RF fitness + analytical gradient w.r.t. the surrogate's `SURR_OUT_DIM`
/// prediction vector. Enables end-to-end Tandem Generator training AND gradient refinement for ANY
/// user `FitnessGoal` without retraining the forward surrogate!
pub fn differentiable_rf_fitness(pred: &[f32], goal: &FitnessGoal) -> (f32, [f32; SURR_OUT_DIM]) {
    debug_assert_eq!(pred.len(), SURR_OUT_DIM);
    let mut grad = [0.0f32; SURR_OUT_DIM];

    let f_lo = goal.sweep_start_ghz.max(0.05);
    let f_hi = goal.sweep_stop_ghz.max(f_lo + 0.05);

    // 1. Multi-band smooth worst-case (LogSumExp soft-max) in-band S11 matching
    let mut s11_term = 0.0f32;
    let n_bands = goal.bands.len().max(1) as f32;
    let beta_lse = 0.6f32; // smooth max temperature in dB

    for band in &goal.bands {
        let mut bins = Vec::new();
        for bi in 0..S11_BINS {
            let t = bi as f64 / (S11_BINS - 1) as f64;
            let fg = f_lo + t * (f_hi - f_lo);
            if fg >= band.f_start_ghz - 1e-6 && fg <= band.f_stop_ghz + 1e-6 {
                bins.push(bi);
            }
        }
        if bins.is_empty() {
            let c = band.center_ghz();
            let nearest = (((c - f_lo) / (f_hi - f_lo)).clamp(0.0, 1.0) * (S11_BINS - 1) as f64)
                .round() as usize;
            bins.push(nearest.min(S11_BINS - 1));
        }

        // Smooth max over in-band S11 [dB] (higher dB = worse matching)
        let mut max_db = f32::NEG_INFINITY;
        for &bi in &bins {
            let db = (pred[bi] * 40.0).clamp(-45.0, 5.0);
            max_db = max_db.max(db);
        }
        let mut sum_exp = 0.0f32;
        for &bi in &bins {
            let db = (pred[bi] * 40.0).clamp(-45.0, 5.0);
            sum_exp += ((db - max_db) * beta_lse).exp();
        }
        let soft_worst_db = max_db + sum_exp.ln() / beta_lse;
        let target = band.target_s11_db.min(-1.0) as f32;

        // Smooth hinge matching `score_candidate`
        let (band_score, d_score_d_worst) = if soft_worst_db <= target {
            (-target + 0.08 * (target - soft_worst_db), -0.08f32)
        } else {
            (-soft_worst_db, -1.0f32)
        };
        s11_term += band_score / n_bands;

        let scale = (goal.w_s11 as f32) * (d_score_d_worst / n_bands) * 40.0;
        for &bi in &bins {
            let db = (pred[bi] * 40.0).clamp(-45.0, 5.0);
            let w_i = ((db - max_db) * beta_lse).exp() / sum_exp.max(1e-12);
            grad[bi] += scale * w_i;
        }
    }

    // 2. Smooth bandwidth bonus (fraction of near-band bins below -10 dB via soft sigmoid)
    let f0 = goal.primary_f0_ghz();
    let mut bw_term = 0.0f32;
    let step_mhz = ((f_hi - f_lo) * 1000.0 / (S11_BINS - 1) as f64) as f32;
    for bi in 0..S11_BINS {
        let t = bi as f64 / (S11_BINS - 1) as f64;
        let fg = f_lo + t * (f_hi - f_lo);
        let dist = ((fg - f0) / (0.15 * f0.max(0.1))) as f32;
        let win = (-0.5 * dist * dist).exp();
        if win > 0.05 {
            let db = pred[bi] * 40.0;
            // Sigmoid(-0.5 * (db + 10.0)) -> 1 when S11 < -10 dB
            let z = (-0.5 * (db + 10.0)).clamp(-20.0, 20.0);
            let s = 1.0 / (1.0 + (-z).exp());
            let contrib = win * s * (step_mhz / 12.0);
            bw_term += contrib;
            let ds_ddb = -0.5 * s * (1.0 - s);
            grad[bi] += (goal.w_bw as f32) * win * (step_mhz / 12.0) * ds_ddb * 40.0;
        }
    }

    // 3. Directivity, squint, SLL, and F/B terms
    let target_dbi = pred[S11_BINS] * 20.0;
    let fb_db = pred[S11_BINS + 2] * 30.0;
    let sll_db = pred[S11_BINS + 3] * 30.0;
    let squint_deg = pred[S11_BINS + 4] * 90.0;

    let gain_term = target_dbi - 0.12 * squint_deg;
    grad[S11_BINS] += (goal.w_gain as f32) * 20.0;
    grad[S11_BINS + 4] += -(goal.w_gain as f32) * 0.12 * 90.0;

    let mut sll_pen = 0.0f32;
    let max_sll = goal.max_sll_db as f32;
    if sll_db > max_sll {
        sll_pen += sll_db - max_sll;
        grad[S11_BINS + 3] += -(goal.w_sll as f32) * 30.0;
    }
    let min_fb = goal.min_fb_db as f32;
    if fb_db < min_fb {
        sll_pen += 0.5 * (min_fb - fb_db);
        grad[S11_BINS + 2] += (goal.w_sll as f32) * 0.5 * 30.0;
    }

    let fitness = (goal.w_s11 as f32) * s11_term
        + (goal.w_bw as f32) * bw_term
        + (goal.w_gain as f32) * gain_term
        - (goal.w_sll as f32) * sll_pen;

    (fitness, grad)
}

/// Convert a surrogate 64-bin S11 prediction `[SURR_OUT_DIM]` into `(freqs_ghz, s11_db)` for plotting.
pub fn decode_surrogate_s11(pred: &[f32], goal: &FitnessGoal) -> (Vec<f64>, Vec<f64>) {
    let f_lo = goal.sweep_start_ghz.max(0.05);
    let f_hi = goal.sweep_stop_ghz.max(f_lo + 0.05);
    let mut freqs = Vec::with_capacity(S11_BINS);
    let mut s11_db = Vec::with_capacity(S11_BINS);
    for (bi, &p_val) in pred.iter().enumerate().take(S11_BINS) {
        let t = bi as f64 / (S11_BINS - 1) as f64;
        freqs.push(f_lo + t * (f_hi - f_lo));
        s11_db.push((p_val as f64 * 40.0).clamp(-45.0, 0.0));
    }
    (freqs, s11_db)
}

/// Reconstruct a normalized dimensionless `FitnessGoal` (with `f_ref = 1.0 GHz`) directly from a
/// `COND_DIM` vector so offline Tandem Generator training optimizes each sample's exact target bands.
pub fn decode_dimensionless_goal(cond: &[f32; COND_DIM]) -> FitnessGoal {
    let sweep_lo = (cond[6] as f64).clamp(0.2, 1.5);
    let sweep_hi = (cond[7] as f64).max(sweep_lo + 0.2);
    let mut bands = Vec::new();
    for bi in 0..3 {
        let off = 8 + bi * 4;
        if cond[off + 3] > 0.5 {
            let f_start = (cond[off] as f64).clamp(sweep_lo, sweep_hi);
            let f_stop = (cond[off + 1] as f64).clamp(f_start + 0.005, sweep_hi + 0.1);
            let target_s11 = (cond[off + 2] as f64 * -40.0).clamp(-35.0, -6.0);
            bands.push(BandTarget {
                f_start_ghz: f_start,
                f_stop_ghz: f_stop,
                target_s11_db: target_s11,
            });
        }
    }
    if bands.is_empty() {
        bands.push(BandTarget::single_freq(1.0, 0.02, -18.0));
    }
    FitnessGoal {
        bands,
        sweep_start_ghz: sweep_lo,
        sweep_stop_ghz: sweep_hi,
        target_theta_deg: (cond[20] as f64 * 90.0).clamp(0.0, 75.0),
        target_phi_deg: (cond[21] as f64 * 360.0).rem_euclid(360.0),
        ..FitnessGoal::for_center_ghz(1.0)
    }
}

/// Binary `res x res` planar copper mask representing a manufacturable PCB radiator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopperGrid {
    pub res: usize,
    /// Row-major `iy * res + ix` (`iy = 0` is the feed edge `y = 0`).
    pub cells: Vec<bool>,
}

impl CopperGrid {
    pub fn empty(res: usize) -> Self {
        Self {
            res,
            cells: vec![false; res * res],
        }
    }

    pub fn from_probs(res: usize, probs: &[f32], threshold: f32, spec: &PlanarAntennaSpec) -> Self {
        let mut g = Self {
            res,
            cells: probs.iter().map(|&p| p >= threshold).collect(),
        };
        g.repair_drc(spec);
        g
    }

    /// Pack into compact bit-array (`res*res / 8` bytes, e.g., 128 bytes for 32x32).
    pub fn pack_bits(&self) -> Vec<u8> {
        let n_bytes = self.cells.len().div_ceil(8);
        let mut out = vec![0u8; n_bytes];
        for (i, &c) in self.cells.iter().enumerate() {
            if c {
                out[i / 8] |= 1 << (i % 8);
            }
        }
        out
    }

    pub fn unpack_bits(res: usize, bytes: &[u8]) -> Self {
        let n = res * res;
        let mut cells = vec![false; n];
        for (i, c) in cells.iter_mut().enumerate() {
            let b = bytes.get(i / 8).copied().unwrap_or(0);
            *c = ((b >> (i % 8)) & 1) != 0;
        }
        Self { res, cells }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        self.cells
            .iter()
            .map(|&c| if c { 1.0 } else { 0.0 })
            .collect()
    }

    /// Build 4-channel CoordConv input `[4, res, res]` from continuous copper values `[res*res]`.
    pub fn build_coordconv_input(copper: &[f32], res: usize) -> Vec<f32> {
        let hw = res * res;
        debug_assert_eq!(copper.len(), hw);
        let mut out = vec![0.0f32; 4 * hw];
        out[..hw].copy_from_slice(copper);
        let inv = 1.0 / (res.saturating_sub(1).max(1) as f32);
        for iy in 0..res {
            let y_norm = iy as f32 * inv; // [0, 1], feed at y=0
            for ix in 0..res {
                let x_norm = 2.0 * (ix as f32 * inv) - 1.0; // [-1, 1], feed at x=0
                let r_feed = (x_norm * x_norm + y_norm * y_norm).sqrt();
                let idx = iy * res + ix;
                out[hw + idx] = x_norm;
                out[2 * hw + idx] = y_norm;
                out[3 * hw + idx] = r_feed;
            }
        }
        out
    }

    #[inline]
    pub fn get(&self, ix: usize, iy: usize) -> bool {
        if ix < self.res && iy < self.res {
            self.cells[iy * self.res + ix]
        } else {
            false
        }
    }

    #[inline]
    pub fn set(&mut self, ix: usize, iy: usize, v: bool) {
        if ix < self.res && iy < self.res {
            self.cells[iy * self.res + ix] = v;
        }
    }

    pub fn fill_rect(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, val: bool) {
        let x1 = x1.min(self.res);
        let y1 = y1.min(self.res);
        for iy in y0..y1 {
            for ix in x0..x1 {
                self.set(ix, iy, val);
            }
        }
    }

    /// Enforce symmetry, feed anchor attachment, 1-pixel despeckling, checkerboard pinch-point
    /// removal, and BFS 4-connectivity from the microstrip feed (unless `allow_parasitics`).
    pub fn repair_drc(&mut self, spec: &PlanarAntennaSpec) {
        self.apply_symmetry(spec.symmetry);

        // Anchor bottom-center feed pixels cleanly
        let anchor_w = spec.feed_anchor_pixels();
        let x0 = (self.res.saturating_sub(anchor_w)) / 2;
        let x1 = (x0 + anchor_w).min(self.res);
        self.fill_rect(x0, 0, x1, 2.min(self.res), true);

        // Remove isolated 1-pixel holes/protrusions (single pass morphological cleanup)
        let snap = self.cells.clone();
        for iy in 1..self.res.saturating_sub(1) {
            for ix in 1..self.res.saturating_sub(1) {
                let n = (snap[iy * self.res + ix - 1] as u8)
                    + (snap[iy * self.res + ix + 1] as u8)
                    + (snap[(iy - 1) * self.res + ix] as u8)
                    + (snap[(iy + 1) * self.res + ix] as u8);
                if n == 4 {
                    self.set(ix, iy, true);
                } else if n == 0 {
                    self.set(ix, iy, false);
                }
            }
        }
        self.apply_symmetry(spec.symmetry);

        // Eliminate diagonal checkerboard point-touches (`1,0 / 0,1` or `0,1 / 1,0`)
        for _ in 0..2 {
            for iy in 0..self.res.saturating_sub(1) {
                for ix in 0..self.res.saturating_sub(1) {
                    let a = self.get(ix, iy);
                    let b = self.get(ix + 1, iy);
                    let c = self.get(ix, iy + 1);
                    let d = self.get(ix + 1, iy + 1);
                    if a && d && !b && !c {
                        self.set(ix + 1, iy, true);
                    } else if b && c && !a && !d {
                        self.set(ix, iy, true);
                    }
                }
            }
            self.apply_symmetry(spec.symmetry);
        }

        // BFS 4-connectivity from feed anchor
        if !spec.allow_parasitics {
            let mut visited = vec![false; self.res * self.res];
            let mut q = VecDeque::new();
            for (ax, vis) in visited.iter_mut().enumerate().take(x1).skip(x0) {
                if self.get(ax, 0) {
                    *vis = true;
                    q.push_back((ax, 0usize));
                }
            }
            while let Some((x, y)) = q.pop_front() {
                let neighbors = [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < self.res && ny < self.res && self.get(nx, ny) {
                        let idx = ny * self.res + nx;
                        if !visited[idx] {
                            visited[idx] = true;
                            q.push_back((nx, ny));
                        }
                    }
                }
            }
            for (cell, &vis) in self.cells.iter_mut().zip(visited.iter()) {
                if *cell && !vis {
                    *cell = false;
                }
            }
            self.apply_symmetry(spec.symmetry);
        }
    }

    pub fn apply_symmetry(&mut self, sym: SymmetryMode) {
        match sym {
            SymmetryMode::None => {}
            SymmetryMode::MirrorX => {
                for iy in 0..self.res {
                    for ix in 0..self.res / 2 {
                        let v = self.get(ix, iy);
                        self.set(self.res - 1 - ix, iy, v);
                    }
                }
            }
            SymmetryMode::FourWay => {
                for iy in 0..self.res / 2 {
                    for ix in 0..self.res / 2 {
                        let v = self.get(ix, iy);
                        self.set(self.res - 1 - ix, iy, v);
                        self.set(ix, self.res - 1 - iy, v);
                        self.set(self.res - 1 - ix, self.res - 1 - iy, v);
                    }
                }
            }
        }
    }

    /// Normalized copper perimeter roughness (`0.0` = clean rectangle).
    pub fn perimeter_roughness(&self) -> f64 {
        let mut area = 0usize;
        let mut perim = 0usize;
        for iy in 0..self.res {
            for ix in 0..self.res {
                if !self.get(ix, iy) {
                    continue;
                }
                area += 1;
                if ix == 0 || !self.get(ix - 1, iy) {
                    perim += 1;
                }
                if ix + 1 == self.res || !self.get(ix + 1, iy) {
                    perim += 1;
                }
                if iy == 0 || !self.get(ix, iy - 1) {
                    perim += 1;
                }
                if iy + 1 == self.res || !self.get(ix, iy + 1) {
                    perim += 1;
                }
            }
        }
        if area == 0 {
            return 1.0;
        }
        let ideal = 4.0 * (area as f64).sqrt();
        ((perim as f64 / ideal) - 1.0).max(0.0)
    }

    /// Merge contiguous copper pixels into minimal non-overlapping axis-aligned rectangles
    /// `[x0, y0, x1, y1]` in mm (`x` centered at 0, `y` starting at 0).
    pub fn merged_rects_mm(&self, spec: &PlanarAntennaSpec) -> Vec<[f64; 4]> {
        let (dx, dy) = spec.pixel_size_mm();
        let x_off = -0.5 * spec.canvas_w_mm;

        let mut active: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut finished: Vec<(usize, usize, usize, usize)> = Vec::new();

        for iy in 0..self.res {
            let mut row_runs = Vec::new();
            let mut ix = 0;
            while ix < self.res {
                if self.get(ix, iy) {
                    let start = ix;
                    while ix < self.res && self.get(ix, iy) {
                        ix += 1;
                    }
                    row_runs.push((start, ix));
                } else {
                    ix += 1;
                }
            }

            let mut next_active = Vec::new();
            let mut matched = vec![false; row_runs.len()];
            for (ax0, ax1, ay0, ay1) in active {
                if let Some(pos) = row_runs
                    .iter()
                    .enumerate()
                    .find(|(ri, (rx0, rx1))| !matched[*ri] && *rx0 == ax0 && *rx1 == ax1)
                    .map(|(ri, _)| ri)
                {
                    matched[pos] = true;
                    next_active.push((ax0, ax1, ay0, ay1 + 1));
                } else {
                    finished.push((ax0, ax1, ay0, ay1));
                }
            }
            for (ri, &(rx0, rx1)) in row_runs.iter().enumerate() {
                if !matched[ri] {
                    next_active.push((rx0, rx1, iy, iy + 1));
                }
            }
            active = next_active;
        }
        finished.extend(active);

        finished
            .into_iter()
            .map(|(x0, x1, y0, y1)| {
                [
                    x_off + x0 as f64 * dx,
                    y0 as f64 * dy,
                    x_off + x1 as f64 * dx,
                    y1 as f64 * dy,
                ]
            })
            .collect()
    }

    /// Generate a complete, self-contained, DRC-clean GPUEMS Luau script with uniform-in-canvas
    /// graded meshing (keeps 32x32 FDTD evaluation ~0.2-0.6 s on GPU!).
    pub fn to_luau(&self, spec: &PlanarAntennaSpec) -> String {
        let feed_w = spec.feed_width_mm();
        let rects = self.merged_rects_mm(spec);
        let (px_x, px_y) = spec.pixel_size_mm();
        let bx = 0.5 * spec.canvas_w_mm + spec.board_margin_mm;
        let by_min = -(spec.feed_len_mm + spec.board_margin_mm * 0.75);
        let by_max = spec.canvas_h_mm + spec.board_margin_mm;
        let lambda0_mm = (C0 / (spec.f0_ghz.max(0.2) * 1e9)) * 1e3;
        let air_xy = (0.28 * lambda0_mm).clamp(8.0, 40.0);
        let air_z_lo = (0.26 * lambda0_mm).clamp(8.0, 32.0);
        let air_z_hi = (0.36 * lambda0_mm).clamp(12.0, 44.0);
        let max_xy_air = (lambda0_mm / 28.0).clamp(0.4, 3.0);
        let max_xy_canvas = (px_x.min(px_y)).clamp(0.25, max_xy_air);
        let max_z_lo = (air_z_lo / 12.0).clamp(0.5, 2.5);
        let max_z_hi = (air_z_hi / 16.0).clamp(0.6, 2.5);

        let mut out = String::with_capacity(4096);
        let _ = writeln!(
            out,
            "-- Synthesized by GPUEMS In-House ML Antenna Loopback ({}x{} copper grid, {} merged rects)",
            self.res,
            self.res,
            rects.len()
        );
        let _ = writeln!(out, "local F0: number = {:.6e}", spec.f0_ghz * 1e9);
        let _ = writeln!(out, "local FC: number = {:.6e}", spec.f_bw_ghz * 1e9);
        let _ = writeln!(out, "local EPS_R: number = {:.4}", spec.eps_r);
        let _ = writeln!(out, "local TAN_D: number = {:.6}", spec.tan_d);
        let _ = writeln!(out, "local H: number = {:.4}", spec.h_mm);
        let _ = writeln!(out, "local FEED_W: number = {:.4}", feed_w);
        let _ = writeln!(out, "local FEED_L: number = {:.4}", spec.feed_len_mm);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "local function graded(keys: {{ number }}, max_step: number, tol: number): {{ number }}"
        );
        let _ = writeln!(out, "    table.sort(keys)");
        let _ = writeln!(out, "    local uniq = {{}}");
        let _ = writeln!(out, "    for _, v in ipairs(keys) do");
        let _ = writeln!(
            out,
            "        if #uniq == 0 or (v - uniq[#uniq]) > tol then table.insert(uniq, v) end"
        );
        let _ = writeln!(out, "    end");
        let _ = writeln!(out, "    local out = {{ uniq[1] }}");
        let _ = writeln!(out, "    for i = 1, #uniq - 1 do");
        let _ = writeln!(out, "        local a, b = uniq[i], uniq[i + 1]");
        let _ = writeln!(
            out,
            "        local n = math.max(1, math.ceil((b - a) / max_step - 1e-9))"
        );
        let _ = writeln!(
            out,
            "        for k = 1, n do table.insert(out, a + (b - a) * k / n) end"
        );
        let _ = writeln!(out, "    end");
        let _ = writeln!(out, "    return out");
        let _ = writeln!(out, "end");
        let _ = writeln!(out);

        let _ = writeln!(out, "local copper_rects = {{");
        for r in &rects {
            let _ = writeln!(
                out,
                "    {{ {:.4}, {:.4}, {:.4}, {:.4} }},",
                r[0], r[1], r[2], r[3]
            );
        }
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);

        // Piecewise graded mesh: uniform 1-cell-per-pixel inside the copper canvas + coarser air margin
        let half_w = 0.5 * spec.canvas_w_mm;
        let _ = writeln!(
            out,
            "local x_lo = graded({{ {:.4}, {:.4}, {:.4} }}, {max_xy_air:.4}, 0.12)",
            -bx - air_xy,
            -bx,
            -half_w
        );
        let _ = writeln!(
            out,
            "local x_mid = graded({{ {:.4}, -0.5 * FEED_W, 0.0, 0.5 * FEED_W, {:.4} }}, {max_xy_canvas:.4}, 0.08)",
            -half_w, half_w
        );
        let _ = writeln!(
            out,
            "local x_hi = graded({{ {:.4}, {:.4}, {:.4} }}, {max_xy_air:.4}, 0.12)",
            half_w,
            bx,
            bx + air_xy
        );
        let _ = writeln!(out, "local x_lines = {{}}");
        let _ = writeln!(
            out,
            "for i = 1, #x_lo - 1 do table.insert(x_lines, x_lo[i]) end"
        );
        let _ = writeln!(
            out,
            "for i = 1, #x_mid - 1 do table.insert(x_lines, x_mid[i]) end"
        );
        let _ = writeln!(
            out,
            "for i = 1, #x_hi do table.insert(x_lines, x_hi[i]) end"
        );

        let _ = writeln!(
            out,
            "local y_lo = graded({{ {:.4}, {:.4}, -FEED_L, 0.0 }}, {max_xy_air:.4}, 0.12)",
            by_min - air_xy,
            by_min
        );
        let _ = writeln!(
            out,
            "local y_mid = graded({{ 0.0, {:.4} }}, {max_xy_canvas:.4}, 0.08)",
            spec.canvas_h_mm
        );
        let _ = writeln!(
            out,
            "local y_hi = graded({{ {:.4}, {:.4}, {:.4} }}, {max_xy_air:.4}, 0.12)",
            spec.canvas_h_mm,
            by_max,
            by_max + air_xy
        );
        let _ = writeln!(out, "local y_lines = {{}}");
        let _ = writeln!(
            out,
            "for i = 1, #y_lo - 1 do table.insert(y_lines, y_lo[i]) end"
        );
        let _ = writeln!(
            out,
            "for i = 1, #y_mid - 1 do table.insert(y_lines, y_mid[i]) end"
        );
        let _ = writeln!(
            out,
            "for i = 1, #y_hi do table.insert(y_lines, y_hi[i]) end"
        );

        let _ = writeln!(
            out,
            "local z_lo = graded({{ -{air_z_lo:.4}, 0.0 }}, {max_z_lo:.4}, 0.10)"
        );
        let _ = writeln!(
            out,
            "local z_hi = graded({{ H, H + {air_z_hi:.4} }}, {max_z_hi:.4}, 0.10)"
        );
        let _ = writeln!(out, "local z_lines = {{}}");
        let _ = writeln!(
            out,
            "for i = 1, #z_lo - 1 do table.insert(z_lines, z_lo[i]) end"
        );
        let _ = writeln!(out, "for k = 0, 4 do table.insert(z_lines, H * k / 4) end");
        let _ = writeln!(
            out,
            "for i = 2, #z_hi do table.insert(z_lines, z_hi[i]) end"
        );
        let _ = writeln!(out);

        let _ = writeln!(out, "ems.name({:?})", spec.name);
        let _ = writeln!(
            out,
            "ems.grid({{ x = x_lines, y = y_lines, z = z_lines, unit = 1e-3 }})"
        );
        let _ = writeln!(
            out,
            "ems.boundaries({{ xmin = \"cpml\", xmax = \"cpml\", ymin = \"cpml\", ymax = \"cpml\", zmin = \"cpml\", zmax = \"cpml\", pml_cells = 8 }})"
        );
        let _ = writeln!(
            out,
            "local sigma_sub = TAN_D * 2.0 * math.pi * F0 * 8.8541878128e-12 * EPS_R"
        );
        let _ = writeln!(
            out,
            "ems.material(\"substrate\", {{ eps_r = EPS_R, sigma = sigma_sub, color = {{ 0.22, 0.56, 0.34, 0.50 }} }})"
        );
        let _ = writeln!(
            out,
            "ems.material(\"copper\", {{ pec = true, color = {{ 1.00, 0.67, 0.25, 1.00 }} }})"
        );
        let _ = writeln!(
            out,
            "ems.box(\"substrate\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, H }}, priority = 1 }})",
            -bx, by_min, bx, by_max
        );
        let _ = writeln!(
            out,
            "ems.box(\"copper\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, 0.0 }}, priority = 10 }})",
            -bx, by_min, bx, by_max
        );
        let _ = writeln!(
            out,
            "ems.box(\"copper\", {{ start = {{ -0.5 * FEED_W, -FEED_L, H }}, stop = {{ 0.5 * FEED_W, {:.4}, H }}, priority = 12 }})",
            px_y.max(0.25)
        );
        let _ = writeln!(out, "for _, r in ipairs(copper_rects) do");
        let _ = writeln!(
            out,
            "    ems.box(\"copper\", {{ start = {{ r[1], r[2], H }}, stop = {{ r[3], r[4], H }}, priority = 12 }})"
        );
        let _ = writeln!(out, "end");
        let _ = writeln!(out, "ems.excite_gaussian({{ f0 = F0, fc = FC }})");
        let _ = writeln!(
            out,
            "ems.lumped_port({{ id = 1, r = {:.2}, axis = \"z\", start = {{ -0.5 * FEED_W, -FEED_L, 0.0 }}, stop = {{ 0.5 * FEED_W, -FEED_L, H }}, excite = true, amplitude = 1.0 }})",
            spec.z0_ohm
        );
        let _ = writeln!(out, "ems.nf2ff({{ freqs = {{ F0 }}, margin = 2 }})");
        let _ = writeln!(
            out,
            "ems.sim({{ max_steps = 14000, end_energy_db = -35.0 }})"
        );
        out
    }

    /// Generate a diverse physics-prior planar antenna sample (used for offline pre-training
    /// dataset generation and cold-start warm-up when no `.gpuml` blob is loaded yet).
    pub fn sample_physics_prior(
        spec: &PlanarAntennaSpec,
        rng: &mut MlRng,
        family_hint: usize,
    ) -> Self {
        let n = spec.grid_res.max(8);
        let mut g = Self::empty(n);
        let family = family_hint % 8;

        // Analytical half-wave microstrip patch length & width in pixel coordinates (with fringing)
        let lam_g = spec.lambda_g_mm(spec.f0_ghz);
        let (px_x, px_y) = spec.pixel_size_mm();
        let res_l_mm = (0.47 * lam_g - 0.8 * spec.h_mm).max(2.0 * px_y);
        let res_w_mm = (0.56 * lam_g).max(2.0 * px_x);
        let res_l_px = ((res_l_mm / px_y.max(1e-6)).round() as usize).clamp(4, n - 2);
        let res_w_px = ((res_w_mm / px_x.max(1e-6)).round() as usize).clamp(4, n - 2);

        match family {
            0 => {
                // Resonant-centered microstrip patch (sweeping ±20% around analytical lambda_g/2)
                let pw = ((res_w_px as f64 * rng.range_f64(0.80, 1.22)).round() as usize)
                    .clamp(4, n - 2);
                let ph = ((res_l_px as f64 * rng.range_f64(0.84, 1.18)).round() as usize)
                    .clamp(4, n - 2);
                let x0 = (n - pw) / 2;
                let y0 = rng.range_usize(0, (n - ph).min(4) + 1);
                g.fill_rect(x0, y0, x0 + pw, (y0 + ph).min(n), true);
                if y0 > 0 {
                    let fw = spec.feed_anchor_pixels();
                    let fx0 = (n - fw) / 2;
                    g.fill_rect(fx0, 0, fx0 + fw, y0 + 1, true);
                }
            }
            1 => {
                // Inset-fed resonant patch (50 Ohm impedance-matched notch ~20-42% of patch length)
                let pw = ((res_w_px as f64 * rng.range_f64(0.85, 1.20)).round() as usize)
                    .clamp(6, n - 2);
                let ph = ((res_l_px as f64 * rng.range_f64(0.88, 1.15)).round() as usize)
                    .clamp(6, n - 2);
                let x0 = (n - pw) / 2;
                g.fill_rect(x0, 0, x0 + pw, ph, true);
                let fw = spec.feed_anchor_pixels();
                let notch_w = rng.range_usize(1, (n / 12).max(2) + 1);
                let notch_h = ((ph as f64 * rng.range_f64(0.20, 0.42)).round() as usize)
                    .clamp(2, ph.saturating_sub(2).max(2));
                let cx = n / 2;
                let left_end = cx.saturating_sub(fw / 2);
                let right_start = (cx + fw.div_ceil(2)).min(n);
                g.fill_rect(
                    left_end.saturating_sub(notch_w),
                    0,
                    left_end,
                    notch_h,
                    false,
                );
                g.fill_rect(
                    right_start,
                    0,
                    (right_start + notch_w).min(n),
                    notch_h,
                    false,
                );
            }
            2 => {
                // Wideband U-slot / E-slot resonant patch
                let pw = ((res_w_px as f64 * rng.range_f64(0.90, 1.25)).round() as usize)
                    .clamp(8, n - 2);
                let ph = ((res_l_px as f64 * rng.range_f64(0.90, 1.20)).round() as usize)
                    .clamp(8, n - 2);
                let x0 = (n - pw) / 2;
                g.fill_rect(x0, 0, x0 + pw, ph, true);
                let sw = rng.range_usize(1, 3);
                let ux0 = x0 + rng.range_usize(2, (pw / 4).max(3));
                let ux1 = (x0 + pw).saturating_sub(ux0 - x0);
                let uy0 = rng.range_usize(ph / 5, ph / 2);
                let uy1 = rng.range_usize(uy0 + 3, (ph - 2).max(uy0 + 4));
                if ux1 > ux0 + 2 * sw {
                    g.fill_rect(ux0, uy0, ux1, (uy0 + sw).min(n), false);
                    g.fill_rect(ux0, uy0, ux0 + sw, uy1.min(n), false);
                    g.fill_rect(ux1 - sw, uy0, ux1, uy1.min(n), false);
                }
            }
            3 => {
                // Stepped bowtie / tapered wideband radiator
                let h_top = rng.range_usize(n / 2, n);
                let min_half = (spec.feed_anchor_pixels() / 2).max(1);
                let max_half = rng.range_usize(n / 4, n / 2);
                let cx = n / 2;
                for iy in 0..h_top {
                    let frac = iy as f64 / h_top.max(1) as f64;
                    let half = min_half + ((max_half - min_half) as f64 * frac.powf(0.8)) as usize;
                    g.fill_rect(
                        cx.saturating_sub(half),
                        iy,
                        (cx + half).min(n),
                        iy + 1,
                        true,
                    );
                }
            }
            4 => {
                // Dual-band branched / fork / T-monopole radiator
                let fw = spec.feed_anchor_pixels().max(2);
                let cx = n / 2;
                let stem_h = rng.range_usize(n / 4, (n * 3) / 4);
                g.fill_rect(cx - fw / 2, 0, cx + fw.div_ceil(2), stem_h, true);
                // Main top bar
                let bar_w = rng.range_usize(n / 2, n - 2);
                let bar_h = rng.range_usize(2, n / 5 + 2);
                g.fill_rect(
                    (n - bar_w) / 2,
                    stem_h.saturating_sub(bar_h / 2),
                    (n + bar_w) / 2,
                    (stem_h + bar_h).min(n),
                    true,
                );
                // Secondary lower stub arms
                let arm_y = rng.range_usize(3, stem_h.saturating_sub(2).max(4));
                let arm_w = rng.range_usize(n / 3, n - 4);
                g.fill_rect(
                    (n - arm_w) / 2,
                    arm_y,
                    (n + arm_w) / 2,
                    (arm_y + 2).min(n),
                    true,
                );
            }
            5 => {
                // Quarter-wave transformer + compact patch + optional parasitic director
                let fw = spec.feed_anchor_pixels().max(2);
                let cx = n / 2;
                let qw_h = rng.range_usize(n / 6, n / 3);
                let qw_w = rng.range_usize(1, fw + 2);
                g.fill_rect(
                    cx.saturating_sub(qw_w / 2),
                    0,
                    (cx + qw_w.div_ceil(2)).min(n),
                    qw_h,
                    true,
                );
                let pw = rng.range_usize(n / 2, n - 2);
                let ph = rng.range_usize(n / 3, (n - qw_h).max(n / 3 + 1));
                let x0 = (n - pw) / 2;
                g.fill_rect(x0, qw_h, x0 + pw, (qw_h + ph).min(n), true);
                if spec.allow_parasitics && qw_h + ph + 3 < n {
                    let dw = (pw * 3) / 4;
                    g.fill_rect(
                        (n - dw) / 2,
                        qw_h + ph + 2,
                        (n + dw) / 2,
                        (qw_h + ph + 4).min(n),
                        true,
                    );
                }
            }
            6 => {
                // Corner-truncated / stepped octagonal patch (circular/broadband polarization)
                let pw = rng.range_usize((n * 3) / 5, n - 2);
                let ph = rng.range_usize((n * 3) / 5, n - 2);
                let x0 = (n - pw) / 2;
                g.fill_rect(x0, 0, x0 + pw, ph, true);
                let cut = rng.range_usize(2, (pw / 4).max(3));
                for k in 0..cut {
                    g.fill_rect(x0, ph.saturating_sub(cut - k), x0 + k + 1, ph, false);
                    g.fill_rect(x0 + pw - k - 1, 0, x0 + pw, cut - k, false);
                }
            }
            _ => {
                // Coherent multi-rectangle structured random assembly (broad topological diversity)
                let n_blocks = rng.range_usize(4, 11);
                for b in 0..n_blocks {
                    let bw = rng.range_usize(2, (n / 2).max(3));
                    let bh = rng.range_usize(2, (n / 2).max(3));
                    let x0 = rng.range_usize(0, n - bw + 1);
                    let y0 = rng.range_usize(0, n - bh + 1);
                    let val = b < 3 || rng.gen_bool(0.68);
                    g.fill_rect(x0, y0, x0 + bw, y0 + bh, val);
                }
            }
        }

        // Optional random slot/stub perturbation for rich coverage
        if rng.gen_bool(0.45) {
            let sw = rng.range_usize(1, (n / 6).max(2));
            let sh = rng.range_usize(1, (n / 6).max(2));
            let x0 = rng.range_usize(1, n.saturating_sub(sw));
            let y0 = rng.range_usize(2, n.saturating_sub(sh));
            g.fill_rect(x0, y0, x0 + sw, y0 + sh, rng.gen_bool(0.5));
        }

        g.repair_drc(spec);
        g
    }
}

/// Sample a randomized generalized `(PlanarAntennaSpec, FitnessGoal)` pair across 0.8-24 GHz
/// and diverse substrates for offline pre-training dataset generation.
pub fn sample_generalized_spec(
    rng: &mut MlRng,
    grid_res: usize,
) -> (PlanarAntennaSpec, FitnessGoal) {
    // Log-uniform frequency sampling across 0.9 - 24 GHz (dimensionless physics generalizes further!)
    let log_f = rng.range_f64((0.9f64).ln(), (24.0f64).ln());
    let f0_ghz = (log_f.exp() * 20.0).round() / 20.0;

    // Realistic PCB substrates (Rogers 5880 ~2.2, RO4350B ~3.5, FR4 ~4.4, Rogers 6010 ~10.2)
    let eps_r = rng.range_f64(2.0, 10.2);
    let lam_g_mm = (C0 / (f0_ghz * 1e9 * (0.5 * (eps_r + 1.0)).sqrt())) * 1e3;
    let h_over_lam = rng.range_f64(0.012, 0.065);
    let h_mm = (lam_g_mm * h_over_lam).clamp(0.15, 3.2);
    let tan_d = 10f64.powf(rng.range_f64(-3.4, -1.7));

    let mut spec = PlanarAntennaSpec::for_frequency(f0_ghz, eps_r, h_mm);
    spec.grid_res = grid_res;
    spec.tan_d = tan_d;
    spec.canvas_w_mm = (lam_g_mm * rng.range_f64(0.45, 0.85)).clamp(3.0, 180.0);
    spec.canvas_h_mm = (lam_g_mm * rng.range_f64(0.42, 0.80)).clamp(3.0, 180.0);
    spec.symmetry = match rng.range_usize(0, 10) {
        0..=6 => SymmetryMode::MirrorX,
        7..=8 => SymmetryMode::None,
        _ => SymmetryMode::FourWay,
    };
    spec.allow_parasitics = rng.gen_bool(0.25);

    let mut goal = FitnessGoal::for_center_ghz(f0_ghz);
    if rng.gen_bool(0.25) {
        // Dual-band goal
        let f2 = (f0_ghz * rng.range_f64(1.35, 2.1)).min(40.0);
        goal.bands = vec![
            BandTarget::single_freq(f0_ghz, f0_ghz * 0.02, -15.0),
            BandTarget::single_freq(f2, f2 * 0.02, -15.0),
        ];
        goal.sweep_start_ghz = (f0_ghz * 0.75).max(0.2);
        goal.sweep_stop_ghz = f2 * 1.18;
        spec.f_bw_ghz = (goal.sweep_stop_ghz - goal.sweep_start_ghz) * 0.65;
    }
    (spec, goal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_invariance_matches_across_10x_frequency() {
        let s1 = PlanarAntennaSpec::for_frequency(3.0, 4.4, 1.6);
        let g1 = FitnessGoal::for_center_ghz(3.0);
        let c1 = s1.encode_condition(&g1);

        let mut s2 = PlanarAntennaSpec::for_frequency(30.0, 4.4, 0.16);
        // Exact 10x physical scaling (without rounding drift)
        s2.canvas_w_mm = s1.canvas_w_mm / 10.0;
        s2.canvas_h_mm = s1.canvas_h_mm / 10.0;
        let g2 = FitnessGoal::for_center_ghz(30.0);
        let c2 = s2.encode_condition(&g2);

        for i in 0..COND_DIM {
            assert!(
                (c1[i] - c2[i]).abs() < 1e-4,
                "scale-invariance broken at cond[{i}]: {} vs {}",
                c1[i],
                c2[i]
            );
        }
    }

    #[test]
    fn copper_grid_32x32_drc_and_luau_compile() {
        let spec = PlanarAntennaSpec::for_frequency(5.8, 3.0, 0.76);
        let mut rng = MlRng::from_seed(42);
        for fam in 0..8 {
            let g = CopperGrid::sample_physics_prior(&spec, &mut rng, fam);
            assert_eq!(g.res, 32);
            // Bit-pack roundtrip
            let packed = g.pack_bits();
            assert_eq!(packed.len(), 128);
            assert_eq!(CopperGrid::unpack_bits(32, &packed), g);
            // Zero diagonal pinch points
            for iy in 0..g.res - 1 {
                for ix in 0..g.res - 1 {
                    let a = g.get(ix, iy);
                    let b = g.get(ix + 1, iy);
                    let c = g.get(ix, iy + 1);
                    let d = g.get(ix + 1, iy + 1);
                    assert!(!(a && d && !b && !c));
                    assert!(!(b && c && !a && !d));
                }
            }
            let luau = g.to_luau(&spec);
            let eval = gpuems_lua::eval_scene_named(&luau, "ml_copper_test")
                .unwrap_or_else(|e| panic!("fam {fam} Luau failed: {e}"));
            assert_eq!(eval.scene.ports.len(), 1);
        }
    }

    #[test]
    fn differentiable_rf_fitness_grad_check() {
        let goal = FitnessGoal::for_center_ghz(5.8);
        let mut rng = MlRng::from_seed(3);
        let mut pred = [0.0f32; SURR_OUT_DIM];
        for p in pred.iter_mut().take(S11_BINS) {
            *p = -rng.range_f32(0.05, 0.65);
        }
        pred[S11_BINS] = 0.35;
        pred[S11_BINS + 2] = 0.30;
        pred[S11_BINS + 3] = -0.25;
        pred[S11_BINS + 4] = 0.1;

        let (_, grad) = differentiable_rf_fitness(&pred, &goal);
        let eps = 1e-3f32;
        for i in 0..SURR_OUT_DIM {
            let mut pp = pred;
            let mut pm = pred;
            pp[i] += eps;
            pm[i] -= eps;
            let (fp, _) = differentiable_rf_fitness(&pp, &goal);
            let (fm, _) = differentiable_rf_fitness(&pm, &goal);
            let num = (fp - fm) / (2.0 * eps);
            assert!(
                (grad[i] - num).abs() < 5e-2,
                "rf fitness grad[{i}] mismatch: analytic={} num={num}",
                grad[i]
            );
        }
    }
}
