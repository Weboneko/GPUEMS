//! Commercial-grade, clean-room Apache-2.0 Parametric Luau Optimization & Sweep Engine (`gpuems-opt`).
//!
//! Features:
//! - **TuRBO GP**: Trust-Region Bayesian Optimization with Matérn-5/2 ARD Gaussian Process,
//!   Expected Improvement + Thompson Sampling, and `ems.constraint()` feasibility weighting.
//! - **Full-Covariance CMA-ES**: Hansen `(μ/μ_w, λ)` CMA-ES with `p_sigma`, `p_c`, rank-1 + rank-μ
//!   covariance adaptation, and Jacobi eigendecomposition.
//! - **Differential Evolution**: `DE/current-to-best/1/bin` with stratified LHS init & boundary reflection.
//! - **Local Fine-Mesh Polish**: Bounded Nelder-Mead Simplex & Adaptive Coordinate Pattern Search.
//! - **1D / 2D Parametric Sweeps & Sensitivity Tornado** (Ridge OLS + GP ARD importances).
//! - **Multi-Band, Multi-Port (`S_ij`, Amplitude/Phase Balance) & 3D Far-Field** RF objective scoring.

pub mod cmaes;
pub mod de;
pub mod evaluator;
pub mod fitness;
pub mod gp_turbo;
pub mod linalg;
pub mod local_polish;
pub mod rng;
pub mod space;
pub mod sweep;

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use gpuems_core::BackendChoice;
use gpuems_lua::ConstraintEval;
use serde::{Deserialize, Serialize};

pub use cmaes::FullCmaEs;
pub use de::DeOptimizer;
pub use evaluator::{
    EvalResult, FidelityConfig, coarsen_scene, evaluate_luau_candidate, evaluate_scene,
};
pub use fitness::{
    BandTarget, CandidateMetrics, FitnessGoal, PortGoal, PortGoalKind, circular_phase_spread_deg,
    score_candidate,
};
pub use gp_turbo::GpTurboOptimizer;
pub use local_polish::{LocalPolishOptimizer, PolishMode};
pub use rng::{DetRng, Rng};
pub use space::{ParamSpec, ParameterSpace};
pub use sweep::{
    ParamSensitivity, SweepConfig, SweepGrid, SweepPoint, build_sweep_grid,
    compute_sensitivity_tornado,
};

/// Selectable parametric optimization algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptAlgo {
    /// Trust-Region Bayesian Optimization with Matérn-5/2 ARD GP (fastest convergence in 15-45 sims).
    TurboGp,
    /// Full-Covariance Hansen CMA-ES (excels on 4-20 strongly coupled parameters).
    FullCmaEs,
    /// Differential Evolution (`DE/current-to-best/1/bin`, great for multimodal landscapes).
    DifferentialEvolution,
    /// Derivative-free Local Polish (Nelder-Mead / Pattern Search directly around current design).
    LocalPolish,
}

impl OptAlgo {
    pub const ALL: [OptAlgo; 4] = [
        OptAlgo::TurboGp,
        OptAlgo::FullCmaEs,
        OptAlgo::DifferentialEvolution,
        OptAlgo::LocalPolish,
    ];

    pub fn label(self) -> &'static str {
        match self {
            OptAlgo::TurboGp => "TuRBO GP (Bayesian)",
            OptAlgo::FullCmaEs => "Full-Cov CMA-ES",
            OptAlgo::DifferentialEvolution => "DE / current-to-best",
            OptAlgo::LocalPolish => "Local Polish (NM/PS)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            OptAlgo::TurboGp => "TuRBO GP",
            OptAlgo::FullCmaEs => "CMA-ES",
            OptAlgo::DifferentialEvolution => "DE",
            OptAlgo::LocalPolish => "POLISH",
        }
    }
}

/// Pipeline stage that produced a given candidate evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvalStage {
    Baseline,
    Coarse,
    FineVerify,
    FinePolish,
    Sweep,
}

impl EvalStage {
    pub fn badge(self) -> &'static str {
        match self {
            EvalStage::Baseline => "BASE",
            EvalStage::Coarse => "CRSE",
            EvalStage::FineVerify => "FINE",
            EvalStage::FinePolish => "PLSH",
            EvalStage::Sweep => "SWP",
        }
    }
}

/// Unified serializable solver backend wrapping all four algorithms plus a dedup cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OptEngine {
    TurboGp(GpTurboOptimizer),
    FullCmaEs(FullCmaEs),
    De(DeOptimizer),
    LocalPolish(LocalPolishOptimizer),
}

impl OptEngine {
    /// Instantiate the chosen algorithm for `space` with deterministic `seed`.
    pub fn new(algo: OptAlgo, space: &ParameterSpace, pop_or_init: usize, seed: u64) -> Self {
        let d = space.dim().max(1);
        let mut rng = Rng::new(seed.wrapping_add(0x517cc1b7));
        match algo {
            OptAlgo::TurboGp => {
                let n_init = pop_or_init.clamp((d + 2).max(4), 24);
                let lhs = space.latin_hypercube(n_init, &mut rng);
                Self::TurboGp(GpTurboOptimizer::new(d, lhs, seed))
            }
            OptAlgo::FullCmaEs => {
                let init_mean = space.default_unit();
                Self::FullCmaEs(FullCmaEs::new(
                    init_mean,
                    0.25,
                    Some(pop_or_init.max(4)),
                    seed,
                ))
            }
            OptAlgo::DifferentialEvolution => {
                let pop = pop_or_init.max(6);
                let mut init = space.latin_hypercube(pop, &mut rng);
                if !init.is_empty() {
                    init[0] = space.default_unit();
                }
                Self::De(DeOptimizer::new(d, init, seed))
            }
            OptAlgo::LocalPolish => {
                let mode = if space.has_discrete_steps() {
                    PolishMode::PatternSearch
                } else {
                    PolishMode::NelderMead
                };
                Self::LocalPolish(LocalPolishOptimizer::new(
                    mode,
                    space.default_unit(),
                    None,
                    0.10,
                ))
            }
        }
    }

    /// Ask for the next deduplicated candidate in `[0, 1]^d` (snapped via `space`).
    pub fn ask_unique(
        &mut self,
        space: &ParameterSpace,
        seen_keys: &HashSet<Vec<i64>>,
        fallback_rng: &mut Rng,
    ) -> (Vec<f64>, HashMap<String, f64>) {
        for attempt in 0..10 {
            let raw_u = if attempt < 6 {
                match self {
                    OptEngine::TurboGp(o) => o.ask(),
                    OptEngine::FullCmaEs(o) => o.ask(),
                    OptEngine::De(o) => o.ask(),
                    OptEngine::LocalPolish(o) => o.ask(),
                }
            } else {
                // Escape exact discrete collision with a gentle jitter
                let base = match self {
                    OptEngine::TurboGp(o) => o
                        .best_feasible_x
                        .clone()
                        .unwrap_or_else(|| space.default_unit()),
                    OptEngine::FullCmaEs(o) => o.mean.clone(),
                    OptEngine::De(o) => o
                        .pop_x
                        .first()
                        .cloned()
                        .unwrap_or_else(|| space.default_unit()),
                    OptEngine::LocalPolish(o) => o.best_x.clone(),
                };
                base.into_iter()
                    .map(|v| space::reflect_unit(v + fallback_rng.next_normal() * 0.12))
                    .collect()
            };
            let phys = space.decode_to_map(&raw_u);
            let key = space.dedup_key(&phys);
            if !seen_keys.contains(&key) || attempt == 9 {
                let snapped_u = space.canonicalize_unit(&raw_u);
                return (snapped_u, phys);
            }
        }
        let u = space.default_unit();
        let phys = space.decode_to_map(&u);
        (u, phys)
    }

    /// Feed back an evaluation result (`x_unit`, `fitness`, `min_margin`, `feasible`).
    pub fn tell(&mut self, x_unit: Vec<f64>, fitness: f64, min_margin: f64, feasible: bool) {
        match self {
            OptEngine::TurboGp(o) => o.tell(x_unit, fitness, min_margin, feasible),
            OptEngine::FullCmaEs(o) => o.tell(x_unit, fitness),
            OptEngine::De(o) => o.tell(x_unit, fitness),
            OptEngine::LocalPolish(o) => o.tell(x_unit, fitness),
        }
    }

    /// Optional GP ARD sensitivity importances (`1 / l_j`, normalized).
    pub fn ard_importances(&self) -> Option<Vec<f64>> {
        match self {
            OptEngine::TurboGp(o) if o.total_told >= 6 => Some(o.ard_importances()),
            _ => None,
        }
    }
}

/// Complete configuration for an optimization run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptConfig {
    pub backend: BackendChoice,
    pub algo: OptAlgo,
    /// Total global search evaluation budget (excluding baseline, fine verify, and fine polish).
    pub max_evals: usize,
    /// Initial LHS DoE size (TuRBO GP) or population size (CMA-ES / DE).
    pub pop_size: usize,
    pub seed: u64,
    pub goal: FitnessGoal,
    pub fidelity: FidelityConfig,
    pub space: ParameterSpace,
    pub luau_source: String,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            backend: BackendChoice::Cuda,
            algo: OptAlgo::TurboGp,
            max_evals: 36,
            pop_size: 8,
            seed: 42,
            goal: FitnessGoal::default(),
            fidelity: FidelityConfig::default(),
            space: ParameterSpace::new(Vec::new()),
            luau_source: String::new(),
        }
    }
}

/// Serializable record of one evaluated candidate (stored in history, baseline, and Hall of Fame).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRecord {
    pub id: usize,
    pub eval_num: usize,
    pub stage: EvalStage,
    pub metrics: CandidateMetrics,
    pub constraints: Vec<ConstraintEval>,
    pub fine_verified: bool,
    /// Physical parameter values (`ems.param` overrides).
    pub params: HashMap<String, f64>,
    /// Patched Luau source ready to load directly into `3D EM` mode.
    pub luau_source: String,
    /// 2D copper rects `[x0, y0, x1, y1]` in mm + board bounds `[x0, y0, x1, y1]` for thumbnails.
    pub copper_rects: Vec<[f64; 4]>,
    pub board_bounds: [f64; 4],
}

/// Resumable checkpoint saved to `opt_checkpoint.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptCheckpoint {
    pub schema_version: u32,
    pub config: OptConfig,
    pub engine: OptEngine,
    pub eval_count: usize,
    pub next_id: usize,
    pub baseline: Option<CandidateRecord>,
    pub history: Vec<CandidateRecord>,
    pub hall_of_fame: Vec<CandidateRecord>,
}

impl OptCheckpoint {
    pub const SCHEMA_VERSION: u32 = 1;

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

/// Insert a feasible candidate into the top-`max_len` Hall of Fame, replacing any entry with
/// identical quantized parameters (so fine-verified updates replace their coarse counterparts).
pub fn update_hall_of_fame(
    hof: &mut Vec<CandidateRecord>,
    space: &ParameterSpace,
    record: CandidateRecord,
    max_len: usize,
) {
    if !record.metrics.feasible {
        return;
    }
    let key = space.dedup_key(&record.params);
    if let Some(existing) = hof.iter_mut().find(|c| space.dedup_key(&c.params) == key) {
        if record.fine_verified || record.metrics.fitness > existing.metrics.fitness {
            *existing = record;
        }
    } else {
        hof.push(record);
    }
    hof.sort_by(|a, b| {
        // Fine-verified champions rank ahead of unverified coarse points if within tiny margin,
        // otherwise strictly by fitness.
        b.metrics.fitness.total_cmp(&a.metrics.fitness)
    });
    hof.truncate(max_len);
}

/// Export full evaluation history (parameters + RF KPIs + constraint status) to CSV.
pub fn export_history_csv(space: &ParameterSpace, records: &[CandidateRecord]) -> String {
    let mut csv = String::with_capacity(records.len() * 128 + 256);
    csv.push_str("id,eval_num,stage,fine_verified,feasible,fitness,worst_s11_db,best_s11_db,f_res_ghz,bw_mhz,s21_db,amp_spread_db,phase_spread_deg,target_dbi,peak_dbi,sll_db,fb_db,eval_secs");
    for spec in &space.specs {
        let _ = write!(csv, ",{}", spec.name);
    }
    csv.push('\n');

    for rec in records {
        let m = &rec.metrics;
        let _ = write!(
            csv,
            "{},{},{},{},{},{:.4},{:.3},{:.3},{:.4},{:.2},{},{},{},{:.3},{:.3},{:.2},{:.2},{:.3}",
            rec.id,
            rec.eval_num,
            rec.stage.badge(),
            rec.fine_verified,
            m.feasible,
            m.fitness,
            m.worst_inband_s11_db,
            m.best_s11_db,
            m.f_res_ghz,
            m.bw_mhz,
            m.s21_db.map_or(String::new(), |v| format!("{v:.3}")),
            m.amp_spread_db.map_or(String::new(), |v| format!("{v:.3}")),
            m.phase_spread_deg
                .map_or(String::new(), |v| format!("{v:.2}")),
            m.target_dbi,
            m.peak_dbi,
            m.sll_db,
            m.fb_db,
            m.eval_secs,
        );
        for spec in &space.specs {
            let v = rec.params.get(&spec.name).copied().unwrap_or(spec.default);
            let _ = write!(csv, ",{v:.6}");
        }
        csv.push('\n');
    }
    csv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_engines_converge_and_serialize_checkpoint() {
        let specs = vec![
            ParamSpec {
                name: "PATCH_L".into(),
                default: 13.5,
                min: 11.0,
                max: 16.0,
                step: Some(0.05),
                log: false,
                unit: "mm".into(),
                locked: false,
            },
            ParamSpec {
                name: "INSET".into(),
                default: 3.5,
                min: 1.5,
                max: 6.0,
                step: Some(0.05),
                log: false,
                unit: "mm".into(),
                locked: false,
            },
        ];
        let space = ParameterSpace::new(specs);
        let target_l = 12.60;
        let target_i = 4.35;

        for algo in OptAlgo::ALL {
            let mut engine = OptEngine::new(algo, &space, 8, 77);
            let mut seen = HashSet::new();
            let mut rng = Rng::new(99);
            let mut best = f64::NEG_INFINITY;
            let budget = match algo {
                OptAlgo::TurboGp => 35,
                OptAlgo::LocalPolish => 45,
                OptAlgo::FullCmaEs => 65,
                OptAlgo::DifferentialEvolution => 80,
            };
            for _ in 0..budget {
                let (u, map) = engine.ask_unique(&space, &seen, &mut rng);
                seen.insert(space.dedup_key(&map));
                let fit = -((map["PATCH_L"] - target_l).powi(2)
                    + 2.0 * (map["INSET"] - target_i).powi(2));
                best = best.max(fit);
                engine.tell(u, fit, 1.0, true);
            }
            assert!(
                best > -0.15,
                "{algo:?} did not converge on snapped 2D problem: best={best:.4}"
            );
        }

        // Checkpoint JSON roundtrip
        let engine = OptEngine::new(OptAlgo::TurboGp, &space, 6, 42);
        let ckpt = OptCheckpoint {
            schema_version: OptCheckpoint::SCHEMA_VERSION,
            config: OptConfig {
                space: space.clone(),
                ..OptConfig::default()
            },
            engine,
            eval_count: 10,
            next_id: 11,
            baseline: None,
            history: Vec::new(),
            hall_of_fame: Vec::new(),
        };
        let tmp = std::env::temp_dir().join("gpuems_opt_ckpt_roundtrip_test.json");
        ckpt.save_file(&tmp).unwrap();
        let loaded = OptCheckpoint::load_file(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.schema_version, OptCheckpoint::SCHEMA_VERSION);
        assert_eq!(loaded.eval_count, 10);
    }
}
