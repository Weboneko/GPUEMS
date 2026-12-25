//! Derivative-free local refinement solvers for surgical fine-mesh polishing:
//! - Bounded Nelder-Mead Simplex (continuous parameters)
//! - Adaptive Coordinate Pattern Search (discrete/stepped parameters or fast local polish)

use serde::{Deserialize, Serialize};

/// Mode for local polish refinement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PolishMode {
    /// Bounded Nelder-Mead Simplex (ideal for smooth continuous dimensions).
    NelderMead,
    /// Adaptive Coordinate Pattern Search (exact for discrete `step` parameters).
    PatternSearch,
}

/// Unified ask/tell local polish optimizer used both standalone and for Stage-3 Fine-Mesh Polish.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalPolishOptimizer {
    pub mode: PolishMode,
    pub dim: usize,
    pub center: Vec<f64>,
    pub best_x: Vec<f64>,
    pub best_f: Option<f64>,
    // Pattern-search state
    ps_step: f64,
    ps_min_step: f64,
    ps_dim: usize,
    ps_dir: i8, // +1 or -1
    ps_improved_in_cycle: bool,
    ps_eval_center: bool,
    // Nelder-Mead simplex state
    nm_vertices: Vec<(Vec<f64>, Option<f64>)>,
    nm_stage: NmStage,
    nm_centroid: Vec<f64>,
    nm_xr: Vec<f64>,
    nm_fr: f64,
    nm_shrink_idx: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum NmStage {
    Init,
    Reflect,
    Expand,
    OutsideContract,
    InsideContract,
    Shrink,
}

impl LocalPolishOptimizer {
    /// Start a local polish around `start_x` (in `[0, 1]^dim`) with initial radius `init_radius`.
    /// If `start_fitness` is `Some(f)`, the starting point is already known and won't be re-evaluated.
    pub fn new(
        mode: PolishMode,
        start_x: Vec<f64>,
        start_fitness: Option<f64>,
        init_radius: f64,
    ) -> Self {
        let dim = start_x.len();
        let rad = init_radius.clamp(0.01, 0.3);
        let clamped: Vec<f64> = start_x.iter().map(|v| v.clamp(0.0, 1.0)).collect();

        // Build initial simplex vertices: v0 = start_x, v_{j+1} = start_x +/- rad * e_j
        let mut nm_vertices = Vec::with_capacity(dim + 1);
        nm_vertices.push((clamped.clone(), start_fitness));
        for j in 0..dim {
            let mut v = clamped.clone();
            let dir = if v[j] + rad <= 1.0 { 1.0 } else { -1.0 };
            v[j] = (v[j] + dir * rad).clamp(0.0, 1.0);
            nm_vertices.push((v, None));
        }

        Self {
            mode,
            dim,
            center: clamped.clone(),
            best_x: clamped,
            best_f: start_fitness,
            ps_step: rad,
            ps_min_step: 0.002,
            ps_dim: 0,
            ps_dir: 1,
            ps_improved_in_cycle: false,
            ps_eval_center: start_fitness.is_none(),
            nm_vertices,
            nm_stage: NmStage::Init,
            nm_centroid: vec![0.0; dim],
            nm_xr: vec![0.0; dim],
            nm_fr: f64::NEG_INFINITY,
            nm_shrink_idx: 1,
        }
    }

    pub fn ask(&mut self) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        match self.mode {
            PolishMode::PatternSearch => self.ask_pattern(),
            PolishMode::NelderMead => self.ask_nm(),
        }
    }

    pub fn tell(&mut self, x: Vec<f64>, fitness: f64) {
        if self.best_f.is_none_or(|b| fitness > b) {
            self.best_f = Some(fitness);
            self.best_x = x.clone();
        }
        match self.mode {
            PolishMode::PatternSearch => self.tell_pattern(x, fitness),
            PolishMode::NelderMead => self.tell_nm(x, fitness),
        }
    }

    fn ask_pattern(&mut self) -> Vec<f64> {
        if self.ps_eval_center {
            return self.center.clone();
        }
        let mut cand = self.center.clone();
        let delta = self.ps_dir as f64 * self.ps_step;
        let next = (cand[self.ps_dim] + delta).clamp(0.0, 1.0);
        // If clamped right onto center (at boundary), flip direction immediately
        if (next - cand[self.ps_dim]).abs() < 1e-9 {
            self.ps_dir = -self.ps_dir;
            cand[self.ps_dim] = (cand[self.ps_dim] - delta).clamp(0.0, 1.0);
        } else {
            cand[self.ps_dim] = next;
        }
        cand
    }

    fn tell_pattern(&mut self, x: Vec<f64>, fitness: f64) {
        if self.ps_eval_center {
            self.ps_eval_center = false;
            self.center = x;
            self.best_f = Some(fitness);
            return;
        }
        let improved = self.best_f.is_none_or(|b| fitness >= b - 1e-12) && x == self.best_x;
        if improved {
            self.center = x;
            self.ps_improved_in_cycle = true;
            // Move to next coordinate immediately on improvement
            self.ps_dim += 1;
            self.ps_dir = 1;
        } else if self.ps_dir > 0 {
            self.ps_dir = -1;
        } else {
            self.ps_dir = 1;
            self.ps_dim += 1;
        }

        if self.ps_dim >= self.dim {
            self.ps_dim = 0;
            if !self.ps_improved_in_cycle {
                self.ps_step = (self.ps_step * 0.5).max(self.ps_min_step);
            }
            self.ps_improved_in_cycle = false;
        }
    }

    fn ask_nm(&mut self) -> Vec<f64> {
        if self.nm_stage == NmStage::Init {
            if let Some((v, _)) = self.nm_vertices.iter().find(|(_, f)| f.is_none()) {
                return v.clone();
            }
            self.prepare_reflect();
        }

        match self.nm_stage {
            NmStage::Init => self.center.clone(),
            NmStage::Reflect => self.nm_xr.clone(),
            NmStage::Expand => {
                // x_e = centroid + 2.0 * (x_r - centroid)
                (0..self.dim)
                    .map(|j| {
                        (self.nm_centroid[j] + 2.0 * (self.nm_xr[j] - self.nm_centroid[j]))
                            .clamp(0.0, 1.0)
                    })
                    .collect()
            }
            NmStage::OutsideContract => {
                // x_oc = centroid + 0.5 * (x_r - centroid)
                (0..self.dim)
                    .map(|j| {
                        (self.nm_centroid[j] + 0.5 * (self.nm_xr[j] - self.nm_centroid[j]))
                            .clamp(0.0, 1.0)
                    })
                    .collect()
            }
            NmStage::InsideContract => {
                let worst = &self.nm_vertices.last().unwrap().0;
                (0..self.dim)
                    .map(|j| {
                        (self.nm_centroid[j] + 0.5 * (worst[j] - self.nm_centroid[j]))
                            .clamp(0.0, 1.0)
                    })
                    .collect()
            }
            NmStage::Shrink => {
                let idx = self.nm_shrink_idx.min(self.nm_vertices.len() - 1);
                self.nm_vertices[idx].0.clone()
            }
        }
    }

    fn tell_nm(&mut self, x: Vec<f64>, fitness: f64) {
        match self.nm_stage {
            NmStage::Init => {
                if let Some(slot) = self.nm_vertices.iter_mut().find(|(_, f)| f.is_none()) {
                    slot.0 = x;
                    slot.1 = Some(fitness);
                }
                if self.nm_vertices.iter().all(|(_, f)| f.is_some()) {
                    self.prepare_reflect();
                }
            }
            NmStage::Reflect => {
                self.nm_xr = x;
                self.nm_fr = fitness;
                let f_best = self.nm_vertices[0].1.unwrap();
                let f_second_worst = self.nm_vertices[self.dim - 1].1.unwrap();
                let f_worst = self.nm_vertices[self.dim].1.unwrap();

                if fitness > f_best {
                    self.nm_stage = NmStage::Expand;
                } else if fitness >= f_second_worst {
                    self.nm_vertices[self.dim] = (self.nm_xr.clone(), Some(fitness));
                    self.prepare_reflect();
                } else if fitness > f_worst {
                    self.nm_stage = NmStage::OutsideContract;
                } else {
                    self.nm_stage = NmStage::InsideContract;
                }
            }
            NmStage::Expand => {
                if fitness > self.nm_fr {
                    self.nm_vertices[self.dim] = (x, Some(fitness));
                } else {
                    self.nm_vertices[self.dim] = (self.nm_xr.clone(), Some(self.nm_fr));
                }
                self.prepare_reflect();
            }
            NmStage::OutsideContract => {
                if fitness >= self.nm_fr {
                    self.nm_vertices[self.dim] = (x, Some(fitness));
                    self.prepare_reflect();
                } else {
                    self.start_shrink();
                }
            }
            NmStage::InsideContract => {
                let f_worst = self.nm_vertices[self.dim].1.unwrap();
                if fitness > f_worst {
                    self.nm_vertices[self.dim] = (x, Some(fitness));
                    self.prepare_reflect();
                } else {
                    self.start_shrink();
                }
            }
            NmStage::Shrink => {
                let idx = self.nm_shrink_idx.min(self.nm_vertices.len() - 1);
                self.nm_vertices[idx] = (x, Some(fitness));
                self.nm_shrink_idx += 1;
                if self.nm_shrink_idx >= self.nm_vertices.len() {
                    self.prepare_reflect();
                }
            }
        }
    }

    fn prepare_reflect(&mut self) {
        // Sort vertices descending by fitness (best = 0, worst = dim)
        self.nm_vertices.sort_by(|a, b| {
            b.1.unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&a.1.unwrap_or(f64::NEG_INFINITY))
        });
        let n = self.dim;
        self.nm_centroid = vec![0.0; n];
        for v in self.nm_vertices.iter().take(n) {
            for j in 0..n {
                self.nm_centroid[j] += v.0[j] / n as f64;
            }
        }
        let worst = &self.nm_vertices[n].0;
        self.nm_xr = (0..n)
            .map(|j| (self.nm_centroid[j] + (self.nm_centroid[j] - worst[j])).clamp(0.0, 1.0))
            .collect();
        self.nm_stage = NmStage::Reflect;
    }

    fn start_shrink(&mut self) {
        let best = self.nm_vertices[0].0.clone();
        for vertex in self.nm_vertices.iter_mut().skip(1) {
            for (vj, &bj) in vertex.0.iter_mut().zip(best.iter()) {
                *vj = (bj + 0.5 * (*vj - bj)).clamp(0.0, 1.0);
            }
            vertex.1 = None;
        }
        self.nm_shrink_idx = 1;
        self.nm_stage = NmStage::Shrink;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nelder_mead_and_pattern_search_polish_accurately() {
        let target = [0.54, 0.47, 0.63];
        let eval = |x: &[f64]| -> f64 {
            -x.iter()
                .zip(target.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
        };

        let start = vec![0.50, 0.50, 0.55];
        let start_f = eval(&start);

        let mut nm =
            LocalPolishOptimizer::new(PolishMode::NelderMead, start.clone(), Some(start_f), 0.08);
        for _ in 0..45 {
            let x = nm.ask();
            nm.tell(x.clone(), eval(&x));
        }
        assert!(
            nm.best_f.unwrap() > -1e-5,
            "Nelder-Mead should polish tightly, got {:?}",
            nm.best_f
        );

        let mut ps =
            LocalPolishOptimizer::new(PolishMode::PatternSearch, start, Some(start_f), 0.06);
        for _ in 0..45 {
            let x = ps.ask();
            ps.tell(x.clone(), eval(&x));
        }
        assert!(
            ps.best_f.unwrap() > -1e-4,
            "Pattern search should polish tightly, got {:?}",
            ps.best_f
        );
    }
}
