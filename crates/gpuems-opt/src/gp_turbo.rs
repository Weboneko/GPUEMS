//! TuRBO (Trust-Region Bayesian Optimization) with an anisotropic Matérn-5/2 ARD
//! Gaussian Process surrogate, Expected Improvement + Thompson Sampling acquisition,
//! and constraint-aware feasibility weighting (`ems.constraint`).

use serde::{Deserialize, Serialize};

use crate::linalg::{
    cholesky_logdet, cholesky_solve, cholesky_with_jitter, normal_cdf, normal_pdf, solve_lower,
};
use crate::rng::Rng;
use crate::space::reflect_unit;

/// Maximum observations retained inside exact `O(N^3)` Cholesky GP (keeps ask/tell `< 5 ms`).
const MAX_GP_OBS: usize = 320;

/// Serializable TuRBO + Matérn-5/2 ARD Gaussian Process optimizer state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpTurboOptimizer {
    pub dim: usize,
    pub rng: Rng,
    /// Initial Latin Hypercube exploration queue (evaluated before surrogate fitting).
    pub init_queue: Vec<Vec<f64>>,
    /// Observed points in `[0, 1]^dim`.
    pub obs_x: Vec<Vec<f64>>,
    /// Observed objective values (higher is better; only valid for `obs_feasible[i] == true`).
    pub obs_y: Vec<f64>,
    /// Minimum constraint margin (`>= 0` feasible, `< 0` violated).
    pub obs_margin: Vec<f64>,
    /// Whether observation `i` satisfied all `ems.constraint(...)` checks.
    pub obs_feasible: Vec<bool>,
    /// Fitted per-dimension ARD lengthscales `l_1 .. l_d` in `[0.04, 2.5]`.
    pub lengthscales: Vec<f64>,
    /// Fitted signal variance `sigma_f^2`.
    pub signal_var: f64,
    /// Fitted observation noise variance `sigma_n^2`.
    pub noise_var: f64,
    /// Trust-region side length in `[l_min, l_max]`.
    pub tr_length: f64,
    pub tr_min: f64,
    pub tr_max: f64,
    pub success_count: usize,
    pub fail_count: usize,
    pub best_feasible_y: Option<f64>,
    pub best_feasible_x: Option<Vec<f64>>,
    pub total_told: usize,
}

impl GpTurboOptimizer {
    /// Create a new TuRBO GP optimizer initialized with stratified LHS points.
    pub fn new(dim: usize, init_lhs: Vec<Vec<f64>>, seed: u64) -> Self {
        Self {
            dim,
            rng: Rng::new(seed),
            init_queue: init_lhs,
            obs_x: Vec::new(),
            obs_y: Vec::new(),
            obs_margin: Vec::new(),
            obs_feasible: Vec::new(),
            lengthscales: vec![0.45; dim],
            signal_var: 1.0,
            noise_var: 1e-4,
            tr_length: 0.8,
            tr_min: 0.03125, // 2^-5
            tr_max: 1.0,
            success_count: 0,
            fail_count: 0,
            best_feasible_y: None,
            best_feasible_x: None,
            total_told: 0,
        }
    }

    /// Record an evaluated candidate `(x, fitness, min_constraint_margin, feasible)`.
    pub fn tell(&mut self, x: Vec<f64>, y: f64, min_margin: f64, feasible: bool) {
        self.total_told += 1;
        let improved = if feasible {
            match self.best_feasible_y {
                None => true,
                Some(best) => y > best + 1e-5 * best.abs().max(1.0),
            }
        } else {
            false
        };

        if improved {
            self.best_feasible_y = Some(y);
            self.best_feasible_x = Some(x.clone());
            self.success_count += 1;
            self.fail_count = 0;
        } else if self.init_queue.is_empty() {
            self.success_count = 0;
            self.fail_count += 1;
        }

        // TuRBO trust-region expansion / contraction rules
        let success_tol = 3usize;
        let fail_tol = self.dim.max(4);
        if self.success_count >= success_tol {
            self.tr_length = (self.tr_length * 2.0).min(self.tr_max);
            self.success_count = 0;
        } else if self.fail_count >= fail_tol {
            self.tr_length *= 0.5;
            self.fail_count = 0;
            if self.tr_length < self.tr_min {
                // Restart trust region to escape local basin while preserving GP memory
                self.tr_length = 0.8;
            }
        }

        self.obs_x.push(x);
        self.obs_y.push(y);
        self.obs_margin.push(min_margin);
        self.obs_feasible.push(feasible);
    }

    /// Propose the next candidate in `[0, 1]^dim`.
    pub fn ask(&mut self) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        if !self.init_queue.is_empty() {
            return self.init_queue.remove(0);
        }

        // Gather feasible subset for objective GP (keep bounded size for fast Cholesky)
        let feas_indices = self.select_active_indices(true);
        if feas_indices.len() < 3 {
            // Not enough feasible points yet: search around best-margin point or explore globally
            return self.ask_feasibility_search();
        }

        // Build standardized objective GP dataset
        let fx: Vec<Vec<f64>> = feas_indices
            .iter()
            .map(|&i| self.obs_x[i].clone())
            .collect();
        let fy_raw: Vec<f64> = feas_indices.iter().map(|&i| self.obs_y[i]).collect();
        let (y_mean, y_std, fy) = standardize(&fy_raw);

        // Fit ARD lengthscales every evaluation early on, then every 3 evaluations
        if self.total_told <= 25 || self.total_told.is_multiple_of(3) {
            self.fit_hyperparameters(&fx, &fy);
        }

        let Some(obj_gp) = FittedGp::fit(
            &fx,
            &fy,
            &self.lengthscales,
            self.signal_var,
            self.noise_var,
        ) else {
            return self.random_in_trust_region();
        };

        // Optional feasibility GP when any constraint violations have been observed
        let has_infeasible = self.obs_feasible.iter().any(|&f| !f);
        let feas_gp = if has_infeasible {
            let all_idx = self.select_active_indices(false);
            let cx: Vec<Vec<f64>> = all_idx.iter().map(|&i| self.obs_x[i].clone()).collect();
            let cm_raw: Vec<f64> = all_idx.iter().map(|&i| self.obs_margin[i]).collect();
            // Scale margins without shifting 0 threshold so `margin >= 0` stays at 0!
            let c_scale = cm_raw
                .iter()
                .map(|v| v.abs())
                .fold(0.0f64, f64::max)
                .max(1e-6);
            let cm: Vec<f64> = cm_raw.iter().map(|&v| v / c_scale).collect();
            FittedGp::fit(&cx, &cm, &self.lengthscales, 1.0, 1e-3)
        } else {
            None
        };

        // Compute ARD-weighted trust-region bounds around best feasible point
        let center = self
            .best_feasible_x
            .clone()
            .unwrap_or_else(|| vec![0.5; self.dim]);
        let (tr_lo, tr_hi) = self.trust_region_box(&center);

        // Generate rich candidate pool inside TR: Sobol-like perturbations + coordinate hits + global
        let n_cand = (180 + self.dim * 40).min(600);
        let mut candidates = Vec::with_capacity(n_cand);
        let prob_perturb = (20.0 / self.dim.max(1) as f64).min(1.0);
        for c_idx in 0..n_cand {
            let mut x = center.clone();
            if c_idx < n_cand * 3 / 4 {
                // TuRBO sparse perturbation around champion inside TR
                let mut perturbed = false;
                for j in 0..self.dim {
                    if self.rng.next_f64() < prob_perturb {
                        x[j] = tr_lo[j] + self.rng.next_f64() * (tr_hi[j] - tr_lo[j]);
                        perturbed = true;
                    }
                }
                if !perturbed {
                    let j = self.rng.gen_usize(self.dim);
                    x[j] = tr_lo[j] + self.rng.next_f64() * (tr_hi[j] - tr_lo[j]);
                }
            } else if c_idx < n_cand * 9 / 10 {
                // Local Gaussian fine draw around champion
                let sigma = 0.18 * self.tr_length;
                for j in 0..self.dim {
                    x[j] = reflect_unit(center[j] + self.rng.next_normal() * sigma);
                }
            } else {
                // Global exploration safeguard (10%)
                for xj in &mut x {
                    *xj = self.rng.next_f64();
                }
            }
            candidates.push(x);
        }

        // Alternate Expected Improvement (70%) and Thompson Sampling (30%) for fast local+global balance
        let use_thompson = self.total_told.is_multiple_of(3);
        let y_best_std = (self.best_feasible_y.unwrap_or(y_mean) - y_mean) / y_std;

        let mut best_cand = candidates[0].clone();
        let mut best_acq = f64::NEG_INFINITY;

        for cand in &candidates {
            // Mild repulsion from exact duplicate observed points
            let min_dist_sq = self
                .obs_x
                .iter()
                .map(|ox| dist_sq(ox, cand))
                .fold(f64::INFINITY, f64::min);
            if min_dist_sq < 1e-10 {
                continue;
            }

            let (mu, std) = obj_gp.predict(cand);
            let base_acq = if use_thompson {
                mu + std * self.rng.next_normal()
            } else {
                expected_improvement(mu, std, y_best_std, 0.01)
            };

            let p_feas = if let Some(ref fgp) = feas_gp {
                let (cm, cs) = fgp.predict(cand);
                normal_cdf(cm / cs.max(1e-6)).clamp(1e-3, 1.0)
            } else {
                1.0
            };

            let acq = if use_thompson {
                // For Thompson (can be negative), bias infeasible points downward
                base_acq + 3.0 * p_feas.ln()
            } else {
                base_acq * p_feas
            };

            if acq > best_acq {
                best_acq = acq;
                best_cand = cand.clone();
            }
        }

        best_cand
    }

    /// Normalized ARD inverse lengthscales (`1 / l_j`, summing to 1.0) for Sensitivity Tornado.
    pub fn ard_importances(&self) -> Vec<f64> {
        if self.lengthscales.is_empty() {
            return Vec::new();
        }
        let inv: Vec<f64> = self
            .lengthscales
            .iter()
            .map(|&l| 1.0 / l.max(1e-4))
            .collect();
        let sum: f64 = inv.iter().sum::<f64>().max(1e-12);
        inv.into_iter().map(|v| v / sum).collect()
    }

    fn select_active_indices(&self, feasible_only: bool) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.obs_x.len())
            .filter(|&i| !feasible_only || self.obs_feasible[i])
            .collect();
        if idx.len() <= MAX_GP_OBS {
            return idx;
        }
        // Retain top half by fitness/margin + most recent half so GP stays sharp & fast
        let keep_recent = MAX_GP_OBS / 2;
        let recent_start = idx.len() - keep_recent;
        let mut recent: Vec<usize> = idx[recent_start..].to_vec();
        let mut earlier: Vec<usize> = idx[..recent_start].to_vec();
        earlier.sort_by(|&a, &b| {
            let va = if feasible_only {
                self.obs_y[a]
            } else {
                self.obs_margin[a]
            };
            let vb = if feasible_only {
                self.obs_y[b]
            } else {
                self.obs_margin[b]
            };
            vb.total_cmp(&va)
        });
        earlier.truncate(MAX_GP_OBS - keep_recent);
        earlier.append(&mut recent);
        idx = earlier;
        idx.sort_unstable();
        idx
    }

    fn ask_feasibility_search(&mut self) -> Vec<f64> {
        // Pick point with least constraint violation and perturb around it, or sample globally
        let best_m_idx = self
            .obs_margin
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i);
        if let Some(idx) = best_m_idx
            && self.rng.next_f64() < 0.7
        {
            return self.obs_x[idx]
                .iter()
                .map(|&v| reflect_unit(v + self.rng.next_normal() * 0.18))
                .collect();
        }
        (0..self.dim).map(|_| self.rng.next_f64()).collect()
    }

    fn trust_region_box(&self, center: &[f64]) -> (Vec<f64>, Vec<f64>) {
        // Scale trust-region widths proportionally to ARD lengthscales (geometric mean = 1)
        let log_mean = self.lengthscales.iter().map(|l| l.ln()).sum::<f64>()
            / self.lengthscales.len().max(1) as f64;
        let geom = log_mean.exp().max(1e-6);
        let mut lo = Vec::with_capacity(self.dim);
        let mut hi = Vec::with_capacity(self.dim);
        for (j, &cj) in center.iter().enumerate().take(self.dim) {
            let weight = (self.lengthscales[j] / geom).clamp(0.35, 2.8);
            let half = 0.5 * self.tr_length * weight;
            lo.push((cj - half).clamp(0.0, 1.0));
            hi.push((cj + half).clamp(0.0, 1.0));
        }
        (lo, hi)
    }

    fn random_in_trust_region(&mut self) -> Vec<f64> {
        let center = self
            .best_feasible_x
            .clone()
            .unwrap_or_else(|| vec![0.5; self.dim]);
        let (lo, hi) = self.trust_region_box(&center);
        (0..self.dim)
            .map(|j| lo[j] + self.rng.next_f64() * (hi[j] - lo[j]))
            .collect()
    }

    /// Lightweight coordinate-ascent marginal log-likelihood fit of ARD lengthscales & noise.
    fn fit_hyperparameters(&mut self, xs: &[Vec<f64>], ys: &[f64]) {
        if xs.len() < 4 {
            return;
        }
        let mut best_ls = self.lengthscales.clone();
        let mut best_noise = self.noise_var;
        let mut best_mll = marginal_log_likelihood(xs, ys, &best_ls, 1.0, best_noise);

        // Quick isotropic grid probe to anchor overall scale
        for &iso in &[0.15, 0.35, 0.75, 1.4] {
            let cand_ls = vec![iso; self.dim];
            for &nv in &[1e-4, 1e-3, 1e-2] {
                let mll = marginal_log_likelihood(xs, ys, &cand_ls, 1.0, nv);
                if mll > best_mll {
                    best_mll = mll;
                    best_ls = cand_ls.clone();
                    best_noise = nv;
                }
            }
        }

        // Per-dimension ARD coordinate refinement (2 passes)
        let factors = [0.55, 0.78, 1.28, 1.8];
        for _ in 0..2 {
            for j in 0..self.dim {
                let cur = best_ls[j];
                for &fac in &factors {
                    let trial = (cur * fac).clamp(0.04, 2.5);
                    let mut cand = best_ls.clone();
                    cand[j] = trial;
                    let mll = marginal_log_likelihood(xs, ys, &cand, 1.0, best_noise);
                    if mll > best_mll {
                        best_mll = mll;
                        best_ls = cand;
                    }
                }
            }
        }

        self.lengthscales = best_ls;
        self.signal_var = 1.0;
        self.noise_var = best_noise;
    }
}

struct FittedGp {
    xs: Vec<Vec<f64>>,
    l: Vec<f64>,
    alpha: Vec<f64>,
    lengthscales: Vec<f64>,
    signal_var: f64,
}

impl FittedGp {
    fn fit(
        xs: &[Vec<f64>],
        ys: &[f64],
        lengthscales: &[f64],
        signal_var: f64,
        noise_var: f64,
    ) -> Option<Self> {
        let n = xs.len();
        if n == 0 {
            return None;
        }
        let k_mat = build_kernel_matrix(xs, lengthscales, signal_var, noise_var);
        let l = cholesky_with_jitter(&k_mat, n)?;
        let alpha = cholesky_solve(&l, n, ys);
        Some(Self {
            xs: xs.to_vec(),
            l,
            alpha,
            lengthscales: lengthscales.to_vec(),
            signal_var,
        })
    }

    fn predict(&self, x: &[f64]) -> (f64, f64) {
        let n = self.xs.len();
        let mut k_star = Vec::with_capacity(n);
        for xi in &self.xs {
            k_star.push(matern52_ard(x, xi, &self.lengthscales, self.signal_var));
        }
        let mean: f64 = k_star
            .iter()
            .zip(self.alpha.iter())
            .map(|(k, a)| k * a)
            .sum();
        let v = solve_lower(&self.l, n, &k_star);
        let v_norm_sq: f64 = v.iter().map(|vi| vi * vi).sum();
        let var = (self.signal_var - v_norm_sq).max(1e-9);
        (mean, var.sqrt())
    }
}

/// Anisotropic Matérn-5/2 covariance kernel.
#[inline]
fn matern52_ard(a: &[f64], b: &[f64], lengthscales: &[f64], signal_var: f64) -> f64 {
    let mut r2 = 0.0;
    for j in 0..a.len() {
        let d = (a[j] - b[j]) / lengthscales[j].max(1e-4);
        r2 += d * d;
    }
    let r = r2.sqrt();
    let s5r = 5.0f64.sqrt() * r;
    signal_var * (1.0 + s5r + (5.0 / 3.0) * r2) * (-s5r).exp()
}

fn build_kernel_matrix(
    xs: &[Vec<f64>],
    lengthscales: &[f64],
    signal_var: f64,
    noise_var: f64,
) -> Vec<f64> {
    let n = xs.len();
    let mut k = vec![0.0; n * n];
    for i in 0..n {
        k[i * n + i] = signal_var + noise_var;
        for j in (i + 1)..n {
            let v = matern52_ard(&xs[i], &xs[j], lengthscales, signal_var);
            k[i * n + j] = v;
            k[j * n + i] = v;
        }
    }
    k
}

fn marginal_log_likelihood(
    xs: &[Vec<f64>],
    ys: &[f64],
    lengthscales: &[f64],
    signal_var: f64,
    noise_var: f64,
) -> f64 {
    let n = xs.len();
    let k_mat = build_kernel_matrix(xs, lengthscales, signal_var, noise_var);
    let Some(l) = cholesky_with_jitter(&k_mat, n) else {
        return f64::NEG_INFINITY;
    };
    let alpha = cholesky_solve(&l, n, ys);
    let data_fit: f64 = ys.iter().zip(alpha.iter()).map(|(y, a)| y * a).sum();
    let logdet = cholesky_logdet(&l, n);
    // Weak log-normal prior on lengthscales to prevent degenerate collapses on tiny N
    let prior: f64 = lengthscales
        .iter()
        .map(|&ls| -0.08 * (ls.ln() + 0.7).powi(2))
        .sum();
    -0.5 * (data_fit + logdet) + prior
}

/// Expected Improvement acquisition function for maximization.
#[inline]
fn expected_improvement(mu: f64, sigma: f64, y_best: f64, xi: f64) -> f64 {
    if sigma <= 1e-9 {
        return 0.0;
    }
    let imp = mu - y_best - xi;
    let z = imp / sigma;
    (imp * normal_cdf(z) + sigma * normal_pdf(z)).max(0.0)
}

fn standardize(ys: &[f64]) -> (f64, f64, Vec<f64>) {
    let n = ys.len().max(1) as f64;
    let mean = ys.iter().sum::<f64>() / n;
    let var = ys.iter().map(|&y| (y - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt().max(1e-6);
    let norm = ys.iter().map(|&y| (y - mean) / std).collect();
    (mean, std, norm)
}

#[inline]
fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::{ParamSpec, ParameterSpace};

    #[test]
    fn gp_turbo_converges_fast_on_4d_anisotropic_target() {
        // Anisotropic RF-like resonance landscape where dims 0,1 dominate and dims 2,3 are weak
        let target = [0.72, 0.31, 0.60, 0.25];
        let weights = [12.0, 8.0, 1.5, 0.5];
        let eval = |x: &[f64]| -> f64 {
            let mut loss = 0.0;
            for j in 0..4 {
                loss += weights[j] * (x[j] - target[j]).powi(2);
            }
            -loss
        };

        let specs: Vec<ParamSpec> = (0..4)
            .map(|i| ParamSpec {
                name: format!("P{i}"),
                default: 0.5,
                min: 0.0,
                max: 1.0,
                step: None,
                log: false,
                unit: "".into(),
                locked: false,
            })
            .collect();
        let space = ParameterSpace::new(specs);
        let mut rng = Rng::new(7);
        let lhs = space.latin_hypercube(8, &mut rng);
        let mut opt = GpTurboOptimizer::new(4, lhs, 123);

        let mut best = f64::NEG_INFINITY;
        for _ in 0..42 {
            let x = opt.ask();
            let y = eval(&x);
            if y > best {
                best = y;
            }
            opt.tell(x, y, 1.0, true);
        }
        assert!(
            best > -0.05,
            "TuRBO GP should converge tightly within 42 evals, got best={best:.5}"
        );
        // ARD should identify dim 0 & 1 as more important than dim 3
        let imp = opt.ard_importances();
        assert!(
            imp[0] + imp[1] > imp[3],
            "ARD importances should rank sensitive dims higher: {imp:?}"
        );
    }

    #[test]
    fn gp_turbo_respects_hard_constraints() {
        // Optimum lies at x = [0.2, 0.2], but constraint requires x[0] + x[1] >= 1.0!
        // Constrained optimum is at [0.5, 0.5] with f = -0.18.
        let mut rng = Rng::new(9);
        let lhs: Vec<Vec<f64>> = (0..6)
            .map(|_| vec![rng.next_f64(), rng.next_f64()])
            .collect();
        let mut opt = GpTurboOptimizer::new(2, lhs, 99);

        for _ in 0..35 {
            let x = opt.ask();
            let margin = (x[0] + x[1]) - 1.0;
            let feas = margin >= 0.0;
            let y = if feas {
                -((x[0] - 0.2).powi(2) + (x[1] - 0.2).powi(2))
            } else {
                -1000.0 + margin
            };
            opt.tell(x, y, margin, feas);
        }

        let best_y = opt.best_feasible_y.expect("must find feasible solution");
        assert!(
            best_y > -0.22,
            "constrained optimum is -0.18, got {best_y:.4}"
        );
    }
}
