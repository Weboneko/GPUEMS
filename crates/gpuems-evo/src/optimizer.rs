//! Continuous evolutionary optimizers for parametric Luau scripts:
//! - **Differential Evolution (`DE/current-to-best/1/bin`)**
//! - **Diagonal CMA-ES** (Covariance Matrix Adaptation Evolution Strategy)

use serde::{Deserialize, Serialize};

use crate::rng::DetRng;

/// Bounds and lock flag for one continuous `ems.param` variable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamBound {
    pub name: String,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    pub locked: bool,
    pub unit: String,
}

impl ParamBound {
    pub fn from_decl(d: &gpuems_lua::ParamDecl) -> Self {
        Self {
            name: d.name.clone(),
            min: d.min,
            max: d.max,
            default: d.default,
            locked: false,
            unit: d.unit.clone(),
        }
    }

    #[inline]
    pub fn clamp(&self, v: f64) -> f64 {
        if self.locked {
            self.default
        } else {
            v.clamp(self.min, self.max)
        }
    }
}

/// Optimization algorithm for continuous parametric Luau scripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParametricAlgo {
    /// `DE/current-to-best/1/bin`: robust on noisy, multi-modal RF landscapes with small populations.
    DifferentialEvolution,
    /// Diagonal CMA-ES: rapid step-size adaptation for tightly coupled dimensions.
    CmaEs,
}

impl ParametricAlgo {
    pub const ALL: [Self; 2] = [Self::DifferentialEvolution, Self::CmaEs];

    pub fn label(self) -> &'static str {
        match self {
            Self::DifferentialEvolution => "DE (current-to-best)",
            Self::CmaEs => "CMA-ES (diagonal)",
        }
    }
}

/// Ask-tell stateful evolutionary optimizer for continuous bounded vectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParametricOptimizer {
    pub algo: ParametricAlgo,
    pub bounds: Vec<ParamBound>,
    pub pop_size: usize,
    pub generation: usize,
    // Shared best tracker
    pub best_vec: Vec<f64>,
    pub best_fit: f64,
    // DE population state
    de_pop: Vec<Vec<f64>>,
    de_fit: Vec<f64>,
    de_trials: Vec<Vec<f64>>,
    // Diagonal CMA-ES state (in normalized [0, 1] coordinates)
    cma_mean: Vec<f64>,
    cma_diag: Vec<f64>,
    cma_sigma: f64,
    cma_last_pop: Vec<Vec<f64>>,
}

impl ParametricOptimizer {
    pub fn new(algo: ParametricAlgo, bounds: Vec<ParamBound>, pop_size: usize) -> Self {
        let dim = bounds.len();
        let pop_size = pop_size.max(4);
        let defaults: Vec<f64> = bounds.iter().map(|b| b.clamp(b.default)).collect();
        let norm_default: Vec<f64> = bounds
            .iter()
            .map(|b| ((b.default - b.min) / (b.max - b.min).max(1e-12)).clamp(0.0, 1.0))
            .collect();

        Self {
            algo,
            bounds,
            pop_size,
            generation: 0,
            best_vec: defaults,
            best_fit: f64::NEG_INFINITY,
            de_pop: Vec::new(),
            de_fit: Vec::new(),
            de_trials: Vec::new(),
            cma_mean: norm_default,
            cma_diag: vec![1.0; dim],
            cma_sigma: 0.20,
            cma_last_pop: Vec::new(),
        }
    }

    /// Generate the next batch of candidate parameter vectors (`len == pop_size`).
    pub fn ask(&mut self, rng: &mut DetRng) -> Vec<Vec<f64>> {
        let dim = self.bounds.len();
        if dim == 0 {
            return vec![Vec::new(); self.pop_size];
        }

        match self.algo {
            ParametricAlgo::DifferentialEvolution => {
                if self.de_pop.is_empty() {
                    // Generation 0: Candidate 0 = exact script defaults; rest = Latin-like stratified random
                    let mut init = Vec::with_capacity(self.pop_size);
                    init.push(self.bounds.iter().map(|b| b.clamp(b.default)).collect());
                    for k in 1..self.pop_size {
                        let mut v = Vec::with_capacity(dim);
                        for b in &self.bounds {
                            if b.locked {
                                v.push(b.default);
                            } else {
                                // Mix local perturbations around default (first half) & global exploration
                                let x = if k <= self.pop_size / 2 {
                                    let span = (b.max - b.min) * 0.25;
                                    b.clamp(b.default + rng.normal() * span)
                                } else {
                                    rng.gen_range_f64(b.min, b.max)
                                };
                                v.push(x);
                            }
                        }
                        init.push(v);
                    }
                    self.de_trials = init.clone();
                    return init;
                }

                // DE/current-to-best/1/bin with slight dithered F in [0.5, 0.85]
                let n = self.de_pop.len();
                let cr = 0.85;
                let mut trials = Vec::with_capacity(n);
                for i in 0..n {
                    let f = rng.gen_range_f64(0.50, 0.85);
                    let mut r1 = rng.gen_range_usize(0, n);
                    while r1 == i && n > 1 {
                        r1 = rng.gen_range_usize(0, n);
                    }
                    let mut r2 = rng.gen_range_usize(0, n);
                    while (r2 == i || r2 == r1) && n > 2 {
                        r2 = rng.gen_range_usize(0, n);
                    }
                    let j_rand = rng.gen_range_usize(0, dim);
                    let mut trial = self.de_pop[i].clone();
                    for (j, slot) in trial.iter_mut().enumerate().take(dim) {
                        if self.bounds[j].locked {
                            *slot = self.bounds[j].default;
                            continue;
                        }
                        if j == j_rand || rng.gen_bool(cr) {
                            let xi = self.de_pop[i][j];
                            let xb = self.best_vec[j];
                            let xr1 = self.de_pop[r1][j];
                            let xr2 = self.de_pop[r2][j];
                            let cand = xi + f * (xb - xi) + f * (xr1 - xr2);
                            // Reflect out-of-bounds back inside for clean boundary handling
                            let b = &self.bounds[j];
                            let reflected = if cand < b.min {
                                b.min + (b.min - cand).min(0.5 * (b.max - b.min))
                            } else if cand > b.max {
                                b.max - (cand - b.max).min(0.5 * (b.max - b.min))
                            } else {
                                cand
                            };
                            *slot = b.clamp(reflected);
                        }
                    }
                    trials.push(trial);
                }
                self.de_trials = trials.clone();
                trials
            }
            ParametricAlgo::CmaEs => {
                let mut norm_pop = Vec::with_capacity(self.pop_size);
                let mut phys_pop = Vec::with_capacity(self.pop_size);
                for k in 0..self.pop_size {
                    let mut u = Vec::with_capacity(dim);
                    let mut x = Vec::with_capacity(dim);
                    for j in 0..dim {
                        let b = &self.bounds[j];
                        if b.locked {
                            let u0 =
                                ((b.default - b.min) / (b.max - b.min).max(1e-12)).clamp(0.0, 1.0);
                            u.push(u0);
                            x.push(b.default);
                        } else if self.generation == 0 && k == 0 {
                            u.push(self.cma_mean[j]);
                            x.push(b.clamp(b.default));
                        } else {
                            let step = self.cma_sigma * self.cma_diag[j].sqrt();
                            let uj = (self.cma_mean[j] + rng.normal() * step).clamp(0.0, 1.0);
                            u.push(uj);
                            x.push(b.clamp(b.min + uj * (b.max - b.min)));
                        }
                    }
                    norm_pop.push(u);
                    phys_pop.push(x);
                }
                self.cma_last_pop = norm_pop;
                phys_pop
            }
        }
    }

    /// Supply fitness scores (higher is better) matching the last `ask()` batch.
    pub fn tell(&mut self, fitnesses: &[f64]) {
        if fitnesses.is_empty() || self.bounds.is_empty() {
            self.generation += 1;
            return;
        }

        match self.algo {
            ParametricAlgo::DifferentialEvolution => {
                if self.de_pop.is_empty() {
                    self.de_pop = self.de_trials.clone();
                    self.de_fit = fitnesses.to_vec();
                } else {
                    for (i, &fit) in fitnesses.iter().enumerate().take(self.de_pop.len()) {
                        if fit >= self.de_fit[i] {
                            self.de_fit[i] = fit;
                            self.de_pop[i] = self.de_trials[i].clone();
                        }
                    }
                }
                for (vec, &fit) in self.de_pop.iter().zip(self.de_fit.iter()) {
                    if fit > self.best_fit {
                        self.best_fit = fit;
                        self.best_vec = vec.clone();
                    }
                }
            }
            ParametricAlgo::CmaEs => {
                let dim = self.bounds.len();
                let n = self.cma_last_pop.len().min(fitnesses.len());
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| fitnesses[b].total_cmp(&fitnesses[a]));

                // Track global best in physical units
                if let Some(&top) = order.first()
                    && fitnesses[top] > self.best_fit
                {
                    self.best_fit = fitnesses[top];
                    self.best_vec = (0..dim)
                        .map(|j| {
                            let b = &self.bounds[j];
                            b.clamp(b.min + self.cma_last_pop[top][j] * (b.max - b.min))
                        })
                        .collect();
                }

                // Log-weighted elite recombination (top mu = n / 2)
                let mu = (n / 2).max(2).min(n);
                let raw_w: Vec<f64> = (0..mu)
                    .map(|r| ((mu as f64 + 0.5).ln() - ((r + 1) as f64).ln()).max(0.01))
                    .collect();
                let w_sum: f64 = raw_w.iter().sum();
                let weights: Vec<f64> = raw_w.into_iter().map(|w| w / w_sum).collect();

                let old_mean = self.cma_mean.clone();
                let mut new_mean = vec![0.0; dim];
                for (r, &idx) in order.iter().take(mu).enumerate() {
                    for (j, mean_slot) in new_mean.iter_mut().enumerate().take(dim) {
                        *mean_slot += weights[r] * self.cma_last_pop[idx][j];
                    }
                }

                // Adapt diagonal covariance & step-size sigma
                let c_cov = (2.0 / ((dim as f64 + 1.3).powi(2))).clamp(0.10, 0.35);
                let mut shift_norm2 = 0.0;
                for j in 0..dim {
                    if self.bounds[j].locked {
                        continue;
                    }
                    let mut var = 0.0;
                    for (r, &idx) in order.iter().take(mu).enumerate() {
                        let d =
                            (self.cma_last_pop[idx][j] - old_mean[j]) / self.cma_sigma.max(1e-6);
                        var += weights[r] * d * d;
                    }
                    self.cma_diag[j] =
                        ((1.0 - c_cov) * self.cma_diag[j] + c_cov * var).clamp(1e-4, 4.0);
                    let dm = (new_mean[j] - old_mean[j])
                        / (self.cma_sigma * self.cma_diag[j].sqrt()).max(1e-6);
                    shift_norm2 += dm * dm;
                }
                let expected = (dim as f64).sqrt();
                let ratio = (shift_norm2.sqrt() / expected.max(1.0)).clamp(0.4, 2.0);
                self.cma_sigma = (self.cma_sigma * (0.25 * (ratio - 1.0)).exp()).clamp(0.01, 0.35);
                self.cma_mean = new_mean;
            }
        }
        self.generation += 1;
    }
}
