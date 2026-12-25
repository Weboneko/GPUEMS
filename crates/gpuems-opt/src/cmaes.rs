//! Full-Covariance Hansen `(μ/μ_w, λ)` CMA-ES with conjugate step-size adaptation (`p_sigma`),
//! cumulation path (`p_c`), rank-1 + rank-μ covariance adaptation, and Jacobi eigendecomposition.

use serde::{Deserialize, Serialize};

use crate::linalg::jacobi_eigen_symmetric;
use crate::rng::Rng;
use crate::space::reflect_unit;

/// Full-covariance CMA-ES operating in normalized `[0, 1]^dim` space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullCmaEs {
    pub dim: usize,
    pub lambda: usize,
    pub mu: usize,
    pub weights: Vec<f64>,
    pub mu_eff: f64,
    pub c_sigma: f64,
    pub d_sigma: f64,
    pub c_c: f64,
    pub c_1: f64,
    pub c_mu: f64,
    pub chi_n: f64,

    pub mean: Vec<f64>,
    pub sigma: f64,
    pub p_sigma: Vec<f64>,
    pub p_c: Vec<f64>,
    /// Row-major `dim x dim` symmetric positive-definite covariance matrix `C`.
    pub cov: Vec<f64>,
    /// Eigenvectors `B` (columns are eigenvectors, row-major `b[r * dim + c]`).
    pub b_mat: Vec<f64>,
    /// Square roots of eigenvalues `D` (`D_j = sqrt(eval_j)`).
    pub d_vec: Vec<f64>,

    pub generation: usize,
    pub rng: Rng,
    /// Current generation's pending candidate pool (raw `y` + repaired `x`).
    pending_x: Vec<Vec<f64>>,
    pending_z: Vec<Vec<f64>>,
    pending_cursor: usize,
    told_batch: Vec<(Vec<f64>, f64)>,
}

impl FullCmaEs {
    /// Initialize Full-Covariance CMA-ES centered at `init_mean` (in `[0, 1]^dim`).
    pub fn new(init_mean: Vec<f64>, sigma0: f64, pop_size: Option<usize>, seed: u64) -> Self {
        let n = init_mean.len().max(1);
        let n_f = n as f64;
        let default_lambda = 4 + (3.0 * n_f.ln()).floor() as usize;
        let lambda = pop_size.unwrap_or(default_lambda).max(4);
        let mu = (lambda / 2).max(2);

        // Log-linear recombination weights (Hansen 2016)
        let mut weights: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0))
            .collect();
        let w_sum: f64 = weights.iter().sum::<f64>().max(1e-12);
        for w in &mut weights {
            *w /= w_sum;
        }
        let w_sq_sum: f64 = weights.iter().map(|w| w * w).sum();
        let mu_eff = 1.0 / w_sq_sum.max(1e-12);

        let c_sigma = (mu_eff + 2.0) / (n_f + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (n_f + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / n_f) / (n_f + 4.0 + 2.0 * mu_eff / n_f);
        let c_1 = 2.0 / ((n_f + 1.3).powi(2) + mu_eff);
        let c_mu =
            (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n_f + 2.0).powi(2) + mu_eff)).min(1.0 - c_1);
        let chi_n = n_f.sqrt() * (1.0 - 1.0 / (4.0 * n_f) + 1.0 / (21.0 * n_f * n_f));

        let mut cov = vec![0.0; n * n];
        let mut b_mat = vec![0.0; n * n];
        for i in 0..n {
            cov[i * n + i] = 1.0;
            b_mat[i * n + i] = 1.0;
        }

        let mut opt = Self {
            dim: n,
            lambda,
            mu,
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
            chi_n,
            mean: init_mean.iter().map(|v| v.clamp(0.0, 1.0)).collect(),
            sigma: sigma0.clamp(0.02, 0.5),
            p_sigma: vec![0.0; n],
            p_c: vec![0.0; n],
            cov,
            b_mat,
            d_vec: vec![1.0; n],
            generation: 0,
            rng: Rng::new(seed),
            pending_x: Vec::new(),
            pending_z: Vec::new(),
            pending_cursor: 0,
            told_batch: Vec::new(),
        };
        opt.sample_generation();
        opt
    }

    /// Ask for the next candidate vector in `[0, 1]^dim`.
    pub fn ask(&mut self) -> Vec<f64> {
        if self.pending_cursor >= self.pending_x.len() {
            self.sample_generation();
        }
        let x = self.pending_x[self.pending_cursor].clone();
        self.pending_cursor += 1;
        x
    }

    /// Tell the fitness (higher is better) for an evaluated candidate.
    pub fn tell(&mut self, x: Vec<f64>, fitness: f64) {
        self.told_batch.push((x, fitness));
        if self.told_batch.len() >= self.lambda {
            self.update_distribution();
            self.told_batch.clear();
            self.sample_generation();
        }
    }

    fn sample_generation(&mut self) {
        let n = self.dim;
        self.pending_x.clear();
        self.pending_z.clear();
        self.pending_cursor = 0;

        for _ in 0..self.lambda {
            let z: Vec<f64> = (0..n).map(|_| self.rng.next_normal()).collect();
            // y = B * (D * z)
            let mut x = vec![0.0; n];
            for (r, xr) in x.iter_mut().enumerate().take(n) {
                let mut yr = 0.0;
                for (c, &zc) in z.iter().enumerate().take(n) {
                    yr += self.b_mat[r * n + c] * self.d_vec[c] * zc;
                }
                *xr = reflect_unit(self.mean[r] + self.sigma * yr);
            }
            self.pending_z.push(z);
            self.pending_x.push(x);
        }
    }

    fn update_distribution(&mut self) {
        let n = self.dim;
        // Sort batch descending by fitness (maximization)
        let mut order: Vec<usize> = (0..self.told_batch.len()).collect();
        order.sort_by(|&a, &b| self.told_batch[b].1.total_cmp(&self.told_batch[a].1));

        let old_mean = self.mean.clone();
        let mut new_mean = vec![0.0; n];
        let mut step_ys: Vec<Vec<f64>> = Vec::with_capacity(self.mu);

        for (rank, &idx) in order.iter().take(self.mu).enumerate() {
            let w = self.weights[rank];
            let xk = &self.told_batch[idx].0;
            let mut yk = vec![0.0; n];
            for j in 0..n {
                new_mean[j] += w * xk[j];
                yk[j] = (xk[j] - old_mean[j]) / self.sigma.max(1e-12);
            }
            step_ys.push(yk);
        }
        self.mean = new_mean.iter().map(|v| v.clamp(0.0, 1.0)).collect();

        // Mean step y_w = (m_new - m_old) / sigma
        let y_w: Vec<f64> = (0..n)
            .map(|j| (self.mean[j] - old_mean[j]) / self.sigma.max(1e-12))
            .collect();

        // C^{-1/2} * y_w = B * D^{-1} * B^T * y_w
        let mut bt_yw = vec![0.0; n];
        for (c, slot) in bt_yw.iter_mut().enumerate().take(n) {
            let mut s = 0.0;
            for (r, &ywr) in y_w.iter().enumerate().take(n) {
                s += self.b_mat[r * n + c] * ywr;
            }
            *slot = s / self.d_vec[c].max(1e-8);
        }
        let mut invsqrt_yw = vec![0.0; n];
        for (r, slot) in invsqrt_yw.iter_mut().enumerate().take(n) {
            let mut s = 0.0;
            for (c, &bc) in bt_yw.iter().enumerate().take(n) {
                s += self.b_mat[r * n + c] * bc;
            }
            *slot = s;
        }

        // Update conjugate evolution path p_sigma
        let cs_fac = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        for (ps, &iy) in self.p_sigma.iter_mut().zip(invsqrt_yw.iter()) {
            *ps = (1.0 - self.c_sigma) * *ps + cs_fac * iy;
        }
        let p_sigma_norm = self.p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();

        // Heaviside stall indicator h_sigma
        let gen_next = (self.generation + 1) as i32;
        let denom = (1.0 - (1.0 - self.c_sigma).powi(2 * gen_next))
            .sqrt()
            .max(1e-9);
        let h_sigma = if p_sigma_norm / denom < (1.4 + 2.0 / (n as f64 + 1.0)) * self.chi_n {
            1.0
        } else {
            0.0
        };

        // Update cumulation path p_c
        let cc_fac = h_sigma * (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for (pc, &yw) in self.p_c.iter_mut().zip(y_w.iter()) {
            *pc = (1.0 - self.c_c) * *pc + cc_fac * yw;
        }

        // Rank-1 + Rank-mu covariance update
        let delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c);
        let decay = 1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h;
        for i in 0..n {
            for j in 0..=i {
                let mut rank_mu = 0.0;
                for (rank, yk) in step_ys.iter().enumerate() {
                    rank_mu += self.weights[rank] * yk[i] * yk[j];
                }
                let val = decay * self.cov[i * n + j]
                    + self.c_1 * self.p_c[i] * self.p_c[j]
                    + self.c_mu * rank_mu;
                self.cov[i * n + j] = val;
                self.cov[j * n + i] = val;
            }
        }

        // Step-size adaptation (CSA)
        let exp_arg =
            ((self.c_sigma / self.d_sigma) * (p_sigma_norm / self.chi_n - 1.0)).clamp(-1.0, 1.0);
        self.sigma = (self.sigma * exp_arg.exp()).clamp(1e-4, 0.6);

        // Eigendecomposition C = B D^2 B^T with condition-number safeguard
        let (evals, vecs) = jacobi_eigen_symmetric(&self.cov, n);
        let max_ev = evals.iter().copied().fold(1e-12f64, f64::max);
        let min_floor = (max_ev * 1e-10).max(1e-12);
        self.d_vec = evals
            .into_iter()
            .map(|ev| ev.max(min_floor).sqrt())
            .collect();
        self.b_mat = vecs;

        // Reconstruct clean SPD C if any eigenvalue was floored
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0;
                for k in 0..n {
                    s += self.b_mat[i * n + k]
                        * (self.d_vec[k] * self.d_vec[k])
                        * self.b_mat[j * n + k];
                }
                self.cov[i * n + j] = s;
                self.cov[j * n + i] = s;
            }
        }

        self.generation += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_cmaes_solves_rotated_coupled_ellipsoid() {
        // Strongly coupled 4D rotated valley (where diagonal CMA-ES struggles):
        // y0 = (x0 + x1)/sqrt(2), y1 = (x0 - x1)/sqrt(2), y2 = (x2 + x3)/sqrt(2), y3 = (x2 - x3)/sqrt(2)
        // Condition number = 1000 along rotated axes!
        let target = [0.68, 0.34, 0.28, 0.74];
        let eval = |x: &[f64]| -> f64 {
            let d0 = x[0] - target[0];
            let d1 = x[1] - target[1];
            let d2 = x[2] - target[2];
            let d3 = x[3] - target[3];
            let u0 = (d0 + d1) * std::f64::consts::FRAC_1_SQRT_2;
            let u1 = (d0 - d1) * std::f64::consts::FRAC_1_SQRT_2;
            let u2 = (d2 + d3) * std::f64::consts::FRAC_1_SQRT_2;
            let u3 = (d2 - d3) * std::f64::consts::FRAC_1_SQRT_2;
            -(1000.0 * u0 * u0 + 1.0 * u1 * u1 + 500.0 * u2 * u2 + 2.0 * u3 * u3)
        };

        let mut opt = FullCmaEs::new(vec![0.5; 4], 0.25, Some(10), 2026);
        let mut best = f64::NEG_INFINITY;
        for _ in 0..700 {
            let x = opt.ask();
            let f = eval(&x);
            if f > best {
                best = f;
            }
            opt.tell(x, f);
        }
        assert!(
            best > -1e-4,
            "Full-covariance CMA-ES should solve coupled rotated valley, got best={best:.6}"
        );
    }
}
