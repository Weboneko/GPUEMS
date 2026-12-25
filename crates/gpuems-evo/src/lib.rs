//! Clean-room Apache-2.0 Evolutionary Antenna Optimization & Auto-Building engine for GPUEMS.
//!
//! Supports two unified modes accelerated by GPUEMS's CUDA/WGPU FDTD solver:
//! - **Parametric Luau Optimization**: Tunes `ems.param(...)` variables in any existing `.luau`
//!   script using Differential Evolution (`DE/current-to-best/1/bin`) or Diagonal CMA-ES.
//! - **Free-Form Planar Pixel Auto-Builder**: Synthesizes manufacturable 2D copper antennas from
//!   scratch with 2D rectangular block crossover, BFS connectivity & checkerboard DRC repair,
//!   and direct export to Luau, RS-274X Gerber/Excellon, and KiCad `.kicad_pcb`.

pub mod evaluator;
pub mod fitness;
pub mod optimizer;
pub mod pixel;
pub mod rng;

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use gpuems_core::BackendChoice;
use serde::{Deserialize, Serialize};

pub use evaluator::{EvalResult, FidelityConfig, coarsen_scene, evaluate_scene};
pub use fitness::{BandTarget, CandidateMetrics, FitnessGoal, score_candidate};
pub use optimizer::{ParamBound, ParametricAlgo, ParametricOptimizer};
pub use pixel::{PixelAntennaSpec, PixelGenome, SymmetryMode};
pub use rng::DetRng;

/// Operating mode for an evolutionary run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvoMode {
    /// Optimize continuous `ems.param(...)` variables in a user Luau script.
    ParametricLuau,
    /// Auto-build a manufacturable planar copper antenna from scratch on a 2D pixel grid.
    PixelAutoBuild,
}

/// Complete configuration for an evolutionary optimization run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvoConfig {
    pub mode: EvoMode,
    pub backend: BackendChoice,
    pub pop_size: usize,
    pub max_generations: usize,
    pub seed: u64,
    pub goal: FitnessGoal,
    pub fidelity: FidelityConfig,
    /// Parametric mode settings
    pub algo: ParametricAlgo,
    pub bounds: Vec<ParamBound>,
    pub luau_source: String,
    /// Pixel Auto-Builder settings
    pub pixel_spec: PixelAntennaSpec,
    pub pixel_mutation_rate: f64,
}

impl Default for EvoConfig {
    fn default() -> Self {
        Self {
            mode: EvoMode::ParametricLuau,
            backend: BackendChoice::Cuda,
            pop_size: 12,
            max_generations: 15,
            seed: 42,
            goal: FitnessGoal::default(),
            fidelity: FidelityConfig::default(),
            algo: ParametricAlgo::DifferentialEvolution,
            bounds: Vec::new(),
            luau_source: String::new(),
            pixel_spec: PixelAntennaSpec::default(),
            pixel_mutation_rate: 0.08,
        }
    }
}

/// Serializable record of one evaluated candidate (stored in Hall of Fame & history).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRecord {
    pub id: usize,
    pub generation: usize,
    pub candidate_idx: usize,
    pub metrics: CandidateMetrics,
    pub fine_verified: bool,
    /// Parameter values (for `ParametricLuau` mode).
    pub params: HashMap<String, f64>,
    /// Pixel copper grid (for `PixelAutoBuild` mode).
    pub pixel_genome: Option<PixelGenome>,
    /// Generated or patched Luau source ready to load directly into `3D EM` mode.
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
    pub parametric_opt: Option<ParametricOptimizer>,
    pub pixel_pop: Vec<PixelGenome>,
    pub pixel_fit: Vec<f64>,
}

impl EvoCheckpoint {
    pub fn save_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| format!("serialize: {e}"))?;
        fs::write(path, json).map_err(|e| format!("write: {e}"))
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

/// Produce the next generation of manufacturable 2D `PixelGenome`s via tournament selection,
/// elitism (top 2 preserved), 2D block crossover, and coherent morphological mutation.
pub fn evolve_pixel_generation(
    pop: &[PixelGenome],
    fits: &[f64],
    spec: &PixelAntennaSpec,
    mutation_rate: f64,
    rng: &mut DetRng,
) -> Vec<PixelGenome> {
    let n = pop.len();
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| fits[b].total_cmp(&fits[a]));

    let mut next = Vec::with_capacity(n);
    // Preserve top 2 elites unchanged
    for &idx in order.iter().take(2.min(n)) {
        next.push(pop[idx].clone());
    }

    let tournament = |rng: &mut DetRng| -> usize {
        let a = rng.gen_range_usize(0, n);
        let b = rng.gen_range_usize(0, n);
        let c = rng.gen_range_usize(0, n);
        let best_ab = if fits[a] >= fits[b] { a } else { b };
        if fits[c] > fits[best_ab] { c } else { best_ab }
    };

    while next.len() < n {
        let p1 = tournament(rng);
        let p2 = tournament(rng);
        let mut child = if rng.gen_bool(0.75) {
            pop[p1].crossover(&pop[p2], spec, rng)
        } else {
            pop[p1].clone()
        };
        child.mutate(spec, rng, mutation_rate);
        next.push(child);
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn pixel_drc_repair_removes_floating_islands_and_checkerboards() {
        let spec = PixelAntennaSpec::for_frequency(5.8, 3.0, 0.76);
        let mut g = PixelGenome::empty(10, 10);
        // Feed anchor at bottom center + a floating disconnected island at top corner
        g.set(4, 0, true);
        g.set(5, 0, true);
        g.set(4, 1, true);
        // Diagonal pinch point
        g.set(3, 2, true);
        // Floating island disconnected from feed
        g.set(0, 8, true);
        g.set(0, 9, true);

        g.repair_drc(&spec);
        // Floating island must be pruned
        assert!(!g.get(0, 8));
        assert!(!g.get(0, 9));
        // Mirror-X symmetry enforced
        for iy in 0..g.ny {
            for ix in 0..g.nx / 2 {
                assert_eq!(g.get(ix, iy), g.get(g.nx - 1 - ix, iy));
            }
        }
        // Zero diagonal checkerboard pinch-points remain
        for iy in 0..g.ny - 1 {
            for ix in 0..g.nx - 1 {
                let a = g.get(ix, iy);
                let b = g.get(ix + 1, iy);
                let c = g.get(ix, iy + 1);
                let d = g.get(ix + 1, iy + 1);
                assert!(!(a && d && !b && !c), "diagonal pinch at ({ix},{iy})");
                assert!(!(b && c && !a && !d), "diagonal pinch at ({ix},{iy})");
            }
        }

        // Merged rectangles compile to valid Luau + FDTD scene + PCB export
        let rects = g.merged_rects_mm(&spec);
        assert!(!rects.is_empty());
        let luau = g.to_luau(&spec);
        let eval = gpuems_lua::eval_scene_named(&luau, "pixel_test")
            .unwrap_or_else(|e| panic!("pixel Luau failed: {e}\n{luau}"));
        assert_eq!(eval.scene.ports.len(), 1);
        let pcb = gpuems_openems::PcbExportData::from_scene(&eval.scene).unwrap();
        assert!(pcb.has_bottom_ground);
        assert!(!pcb.top_copper.is_empty());
    }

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
    fn cpu_end_to_end_pixel_eval_and_checkpoint_roundtrip() {
        let spec = PixelAntennaSpec::for_frequency(5.8, 3.0, 0.76);
        let mut rng = DetRng::from_seed(7);
        let pop = PixelGenome::seed_population(&spec, 4, &mut rng);
        let luau = pop[0].to_luau(&spec);
        let eval = gpuems_lua::eval_scene_named(&luau, "pixel_eval").unwrap();
        let coarse = coarsen_scene(&eval.scene, 2.5, 400, -15.0);
        let goal = FitnessGoal::for_center_ghz(5.8);
        let cancel = AtomicBool::new(false);
        let res = evaluate_scene(
            &coarse,
            BackendChoice::Cpu,
            &goal,
            pop[0].perimeter_roughness(),
            false,
            &cancel,
        )
        .expect("CPU eval must succeed");
        assert!(res.metrics.steps > 0);
        assert!(res.sparam.is_some());

        // Checkpoint JSON roundtrip
        let ckpt = EvoCheckpoint {
            schema_version: 1,
            config: EvoConfig::default(),
            rng,
            generation: 2,
            next_id: 24,
            history: vec![GenerationStats {
                generation: 0,
                best_fitness: 12.3,
                mean_fitness: 8.1,
                best_s11_db: -14.5,
                best_gain_dbi: 7.2,
            }],
            hall_of_fame: Vec::new(),
            parametric_opt: None,
            pixel_pop: pop,
            pixel_fit: vec![1.0, 2.0, 3.0, 4.0],
        };
        let tmp = std::env::temp_dir().join("gpuems_evo_ckpt_test.json");
        ckpt.save_file(&tmp).unwrap();
        let loaded = EvoCheckpoint::load_file(&tmp).unwrap();
        assert_eq!(loaded.generation, 2);
        assert_eq!(loaded.pixel_pop.len(), 4);
        let _ = std::fs::remove_file(&tmp);
    }
}
