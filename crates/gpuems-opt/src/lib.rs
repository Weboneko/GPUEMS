//! Clean-room Apache-2.0 Parametric Luau Antenna Optimization & Shared FDTD Evaluator for GPUEMS.
//!
//! Tunes `ems.param(...)` variables in any existing `.luau` script using Differential Evolution
//! (`DE/current-to-best/1/bin`) or Diagonal CMA-ES, and provides the shared coarse-to-fine
//! GPU/CPU FDTD evaluator and multi-objective RF fitness scoring used by `gpuems-ml`.

pub mod evaluator;
pub mod fitness;
pub mod optimizer;
pub mod rng;

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use gpuems_core::BackendChoice;
use serde::{Deserialize, Serialize};

pub use evaluator::{EvalResult, FidelityConfig, coarsen_scene, evaluate_scene};
pub use fitness::{BandTarget, CandidateMetrics, FitnessGoal, score_candidate};
pub use optimizer::{ParamBound, ParametricAlgo, ParametricOptimizer};
pub use rng::DetRng;

/// Complete configuration for a parametric Luau evolutionary optimization run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvoConfig {
    pub backend: BackendChoice,
    pub pop_size: usize,
    pub max_generations: usize,
    pub seed: u64,
    pub goal: FitnessGoal,
    pub fidelity: FidelityConfig,
    /// Parametric optimizer algorithm (`DE/current-to-best/1/bin` or Diagonal CMA-ES).
    pub algo: ParametricAlgo,
    pub bounds: Vec<ParamBound>,
    pub luau_source: String,
}

impl Default for EvoConfig {
    fn default() -> Self {
        Self {
            backend: BackendChoice::Cuda,
            pop_size: 12,
            max_generations: 15,
            seed: 42,
            goal: FitnessGoal::default(),
            fidelity: FidelityConfig::default(),
            algo: ParametricAlgo::DifferentialEvolution,
            bounds: Vec::new(),
            luau_source: String::new(),
        }
    }
}

/// Serializable record of one evaluated parametric candidate (stored in Hall of Fame & history).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRecord {
    pub id: usize,
    pub generation: usize,
    pub candidate_idx: usize,
    pub metrics: CandidateMetrics,
    pub fine_verified: bool,
    /// Parameter values (`ems.param` overrides).
    pub params: HashMap<String, f64>,
    /// Patched Luau source ready to load directly into `3D EM` mode.
    pub luau_source: String,
    /// 2D copper rects `[x0, y0, x1, y1]` in mm + board bounds `[x0, y0, x1, y1]` for fast thumbnails.
    pub copper_rects: Vec<[f64; 4]>,
    pub board_bounds: [f64; 4],
}

/// Summary statistics recorded at the end of each completed generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStats {
    pub generation: usize,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub best_s11_db: f64,
    pub best_gain_dbi: f64,
}

/// Resumable checkpoint saved to `evo_checkpoint.json` inside the active project directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvoCheckpoint {
    pub schema_version: u32,
    pub config: EvoConfig,
    pub rng: DetRng,
    pub generation: usize,
    pub next_id: usize,
    pub history: Vec<GenerationStats>,
    pub hall_of_fame: Vec<CandidateRecord>,
    pub parametric_opt: ParametricOptimizer,
}

impl EvoCheckpoint {
    pub fn save_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| format!("serialize: {e}"))?;
        fs::write(path, json).map_err(|e| format!("write: {e}"))?;
        Ok(())
    }

    pub fn load_file(path: &Path) -> Result<Self, String> {
        let json = fs::read_to_string(path).map_err(|e| format!("read: {e}"))?;
        serde_json::from_str(&json).map_err(|e| format!("parse: {e}"))
    }
}

/// Insert a candidate into the top-`max_len` Hall of Fame (sorted descending by fitness).
pub fn update_hall_of_fame(
    hof: &mut Vec<CandidateRecord>,
    record: CandidateRecord,
    max_len: usize,
) {
    hof.push(record);
    hof.sort_by(|a, b| b.metrics.fitness.total_cmp(&a.metrics.fitness));
    hof.truncate(max_len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn de_and_cmaes_converge_on_synthetic_quadratic() {
        let bounds = vec![
            ParamBound {
                name: "x".into(),
                min: -5.0,
                max: 5.0,
                default: -3.5,
                locked: false,
                unit: "mm".into(),
            },
            ParamBound {
                name: "y".into(),
                min: -5.0,
                max: 5.0,
                default: 4.0,
                locked: false,
                unit: "mm".into(),
            },
        ];
        for algo in ParametricAlgo::ALL {
            let mut opt = ParametricOptimizer::new(algo, bounds.clone(), 12);
            let mut rng = DetRng::from_seed(12345);
            for _ in 0..35 {
                let pop = opt.ask(&mut rng);
                let fits: Vec<f64> = pop
                    .iter()
                    .map(|v| -((v[0] - 1.25).powi(2) + (v[1] + 0.75).powi(2)))
                    .collect();
                opt.tell(&fits);
            }
            assert!(
                opt.best_fit > -0.05,
                "{algo:?} failed to converge: best_fit={} vec={:?}",
                opt.best_fit,
                opt.best_vec
            );
        }
    }

    #[test]
    fn parametric_checkpoint_roundtrip() {
        let bounds = vec![ParamBound {
            name: "W".into(),
            min: 10.0,
            max: 20.0,
            default: 15.0,
            locked: false,
            unit: "mm".into(),
        }];
        let opt =
            ParametricOptimizer::new(ParametricAlgo::DifferentialEvolution, bounds.clone(), 8);
        let cfg = EvoConfig {
            bounds,
            ..EvoConfig::default()
        };
        let ckpt = EvoCheckpoint {
            schema_version: 2,
            config: cfg,
            rng: DetRng::from_seed(99),
            generation: 3,
            next_id: 25,
            history: vec![GenerationStats {
                generation: 0,
                best_fitness: 14.2,
                mean_fitness: 9.5,
                best_s11_db: -16.8,
                best_gain_dbi: 7.4,
            }],
            hall_of_fame: Vec::new(),
            parametric_opt: opt,
        };
        let tmp = std::env::temp_dir().join("gpuems_param_evo_ckpt_test.json");
        ckpt.save_file(&tmp).unwrap();
        let loaded = EvoCheckpoint::load_file(&tmp).unwrap();
        assert_eq!(loaded.generation, 3);
        assert_eq!(loaded.next_id, 25);
        let _ = std::fs::remove_file(&tmp);
    }
}
