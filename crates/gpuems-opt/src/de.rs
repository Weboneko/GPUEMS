//! Differential Evolution (`DE/current-to-best/1/bin`) with stratified LHS initialization,
//! dithered mutation scale `F`, and smooth boundary reflection.

use serde::{Deserialize, Serialize};

use crate::rng::Rng;
use crate::space::reflect_unit;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeOptimizer {
    pub dim: usize,
    pub pop_size: usize,
    pub cr: f64,
    pub rng: Rng,
    /// Population parameter vectors in `[0, 1]^dim`.
    pub pop_x: Vec<Vec<f64>>,
    /// Fitness for each population member (`None` until initial evaluation completes).
    pub pop_f: Vec<Option<f64>>,
    pub generation: usize,
    cursor: usize,
    pending_idx: Option<usize>,
}

impl DeOptimizer {
    /// Initialize DE from an initial LHS population (of length `pop_size >= 4`).
    pub fn new(dim: usize, init_pop: Vec<Vec<f64>>, seed: u64) -> Self {
        let pop_size = init_pop.len().max(4);
        let mut rng = Rng::new(seed);
        let mut pop_x = init_pop;
        while pop_x.len() < pop_size {
            pop_x.push((0..dim).map(|_| rng.next_f64()).collect());
        }
        Self {
            dim,
            pop_size,
            cr: 0.85,
            rng,
            pop_x,
            pop_f: vec![None; pop_size],
            generation: 0,
            cursor: 0,
            pending_idx: None,
        }
    }

    pub fn ask(&mut self) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        // Initial evaluation pass over LHS population
        if let Some(unscored) = self.pop_f.iter().position(|f| f.is_none()) {
            self.pending_idx = Some(unscored);
            return self.pop_x[unscored].clone();
        }

        let i = self.cursor % self.pop_size;
        self.pending_idx = Some(i);

        let best_idx = self.best_index();
        let r1 = self.pick_distinct(&[i, best_idx]);
        let r2 = self.pick_distinct(&[i, best_idx, r1]);
        let f_scale = self.rng.gen_range_f64(0.45, 0.85);
        let j_rand = self.rng.gen_usize(self.dim);

        let mut trial = self.pop_x[i].clone();
        for (j, tj) in trial.iter_mut().enumerate().take(self.dim) {
            if j == j_rand || self.rng.next_f64() < self.cr {
                let mutated = self.pop_x[i][j]
                    + f_scale * (self.pop_x[best_idx][j] - self.pop_x[i][j])
                    + f_scale * (self.pop_x[r1][j] - self.pop_x[r2][j]);
                *tj = reflect_unit(mutated);
            }
        }
        trial
    }

    pub fn tell(&mut self, x: Vec<f64>, fitness: f64) {
        let idx = self
            .pending_idx
            .take()
            .unwrap_or(self.cursor % self.pop_size);
        match self.pop_f[idx] {
            None => {
                self.pop_x[idx] = x;
                self.pop_f[idx] = Some(fitness);
                if self.pop_f.iter().all(|f| f.is_some()) {
                    self.generation = 1;
                    self.cursor = 0;
                }
            }
            Some(cur_f) => {
                if fitness >= cur_f {
                    self.pop_x[idx] = x;
                    self.pop_f[idx] = Some(fitness);
                }
                self.cursor += 1;
                if self.cursor >= self.pop_size {
                    self.cursor = 0;
                    self.generation += 1;
                }
            }
        }
    }

    fn best_index(&self) -> usize {
        self.pop_f
            .iter()
            .enumerate()
            .max_by(|a, b| {
                a.1.unwrap_or(f64::NEG_INFINITY)
                    .total_cmp(&b.1.unwrap_or(f64::NEG_INFINITY))
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn pick_distinct(&mut self, exclude: &[usize]) -> usize {
        for _ in 0..32 {
            let k = self.rng.gen_usize(self.pop_size);
            if !exclude.contains(&k) {
                return k;
            }
        }
        (0..self.pop_size)
            .find(|k| !exclude.contains(k))
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn de_converges_on_3d_multimodal_target() {
        let target = [0.22, 0.77, 0.41];
        let eval = |x: &[f64]| -> f64 {
            let d2: f64 = x
                .iter()
                .zip(target.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            -(d2 + 0.02 * (12.0 * x[0]).sin().powi(2))
        };
        let mut rng = Rng::new(11);
        let init: Vec<Vec<f64>> = (0..12)
            .map(|_| vec![rng.next_f64(), rng.next_f64(), rng.next_f64()])
            .collect();
        let mut de = DeOptimizer::new(3, init, 12);
        let mut best = f64::NEG_INFINITY;
        for _ in 0..160 {
            let x = de.ask();
            let f = eval(&x);
            if f > best {
                best = f;
            }
            de.tell(x, f);
        }
        assert!(best > -0.025, "DE should converge cleanly, got {best:.5}");
    }
}
