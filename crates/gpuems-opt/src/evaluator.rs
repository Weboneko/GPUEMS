//! Full-wave GPU/CPU FDTD candidate evaluator with:
//! - Instant `< 1 ms` pre-FDTD `ems.constraint(...)` feasibility screening
//! - Automatic coarse-to-fine grid scaling (preserving CPML & thin substrate Z-layers)
//! - Multi-port excitation support (single-run fast path for S_k1 + automatic extra columns when needed)

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gpuems_core::{BackendChoice, CompiledScene, Grid3D, SceneSpec};
use gpuems_gpu::{FarFieldPattern, create_backend};
use gpuems_lua::{ConstraintEval, OptEvalOutcome, eval_scene_for_opt};
use gpuems_openems::{FrequencySweep, PcbExportData, PortWaveform, SParamMatrix};
use serde::{Deserialize, Serialize};

use crate::fitness::{CandidateMetrics, FitnessGoal, score_candidate};

/// Multi-fidelity & polish settings for `Baseline -> Coarse -> Top-K Fine -> Fine Polish`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FidelityConfig {
    /// Enable fast coarse-grid screening during global search.
    pub use_coarse_search: bool,
    /// Minimum cell-step multiplier during coarse search (e.g., `1.5`).
    pub coarse_mesh_scale: f64,
    /// Energy decay stop threshold [dB] during coarse search (e.g., `-26.0`).
    pub coarse_end_db: f32,
    /// Max FDTD steps cap during coarse search.
    pub coarse_max_steps: usize,
    /// Energy decay stop threshold [dB] during fine verification & polish (e.g., `-35.0`).
    pub fine_end_db: f32,
    /// Automatically re-simulate the top `K` coarse champions on the full production mesh (`0..=8`).
    #[serde(default = "default_top_k")]
    pub top_k_fine_verify: usize,
    /// Run derivative-free local polish directly on the full fine mesh around the #1 winner (`0..=30`).
    #[serde(default = "default_polish_steps")]
    pub fine_polish_steps: usize,
}

fn default_top_k() -> usize {
    3
}

fn default_polish_steps() -> usize {
    8
}

impl Default for FidelityConfig {
    fn default() -> Self {
        Self {
            use_coarse_search: true,
            coarse_mesh_scale: 1.5,
            coarse_end_db: -26.0,
            coarse_max_steps: 14_000,
            fine_end_db: -35.0,
            top_k_fine_verify: 3,
            fine_polish_steps: 8,
        }
    }
}

/// Complete simulation output for one evaluated candidate.
#[derive(Debug, Clone)]
pub struct EvalResult {
    pub metrics: CandidateMetrics,
    pub constraints: Vec<ConstraintEval>,
    pub sparam: Option<SParamMatrix>,
    pub farfield: Option<FarFieldPattern>,
    pub pcb: Option<PcbExportData>,
    pub fine_verified: bool,
}

/// Evaluate a Luau script with parameter overrides:
/// 1. Executes Luau (`< 1 ms`) and checks `ems.constraint(...)` — rejects infeasible designs with 0 GPU sims!
/// 2. Optionally coarsens the mesh (`!fine_mode`).
/// 3. Runs GPU/CPU FDTD (plus any extra port-excitation columns required by `goal.port_goals`).
pub fn evaluate_luau_candidate(
    luau_source: &str,
    overrides: &HashMap<String, f64>,
    backend_choice: BackendChoice,
    goal: &FitnessGoal,
    fidelity: &FidelityConfig,
    fine_mode: bool,
    cancel: &AtomicBool,
) -> Result<EvalResult, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let t0 = Instant::now();
    let outcome = eval_scene_for_opt(luau_source, "opt_candidate.luau", overrides)
        .map_err(|e| format!("Luau error: {e}"))?;

    match outcome {
        OptEvalOutcome::Infeasible {
            constraints,
            violation,
            ..
        } => {
            let metrics =
                CandidateMetrics::infeasible(&constraints, violation, t0.elapsed().as_secs_f64());
            Ok(EvalResult {
                metrics,
                constraints,
                sparam: None,
                farfield: None,
                pcb: None,
                fine_verified: fine_mode,
            })
        }
        OptEvalOutcome::Feasible(eval_out) => {
            let mut scene = if !fine_mode && fidelity.use_coarse_search {
                coarsen_scene(
                    &eval_out.scene,
                    fidelity.coarse_mesh_scale,
                    fidelity.coarse_max_steps,
                    fidelity.coarse_end_db,
                )
            } else {
                let mut s = eval_out.scene.clone();
                s.sim.end_energy_db = s.sim.end_energy_db.min(fidelity.fine_end_db);
                s
            };
            // Ensure NF2FF is active if the user requests far-field goals and scene has CPML
            if scene.nf2ff.is_none() && goal.w_gain > 0.0 {
                let f0 = goal.primary_f0_ghz() * 1e9;
                if matches!(
                    scene.boundaries.zmax,
                    gpuems_core::BoundaryType::Cpml { .. }
                ) {
                    scene.nf2ff = Some(gpuems_core::Nf2ffSpec {
                        freqs_hz: vec![f0],
                        margin_cells: 2,
                    });
                }
            }
            evaluate_scene(
                &scene,
                backend_choice,
                goal,
                &eval_out.constraints,
                fine_mode || !fidelity.use_coarse_search,
                cancel,
            )
        }
    }
}

/// Coarsen a `SceneSpec`'s rectilinear grid for rapid screening while strictly
/// preserving domain bounds, CPML thickness, and thin substrate Z-layers.
pub fn coarsen_scene(scene: &SceneSpec, scale: f64, max_steps: usize, end_db: f32) -> SceneSpec {
    let mut out = scene.clone();
    out.sim.max_steps = out.sim.max_steps.min(max_steps.max(1000));
    out.sim.end_energy_db = out.sim.end_energy_db.max(end_db);

    if scale <= 1.05 {
        return out;
    }

    let pml_x = pml_count(scene.boundaries.xmin).max(pml_count(scene.boundaries.xmax));
    let pml_y = pml_count(scene.boundaries.ymin).max(pml_count(scene.boundaries.ymax));
    let pml_z = pml_count(scene.boundaries.zmin).max(pml_count(scene.boundaries.zmax));

    let x = thin_axis(&scene.grid.x, scale, (pml_x * 2 + 12).max(24));
    let y = thin_axis(&scene.grid.y, scale, (pml_y * 2 + 12).max(24));
    let z = thin_axis_preserve_thin(&scene.grid.z, scale, (pml_z * 2 + 12).max(24));

    if let Ok(new_grid) = Grid3D::from_lines(x, y, z) {
        out.grid = new_grid;
    }
    out
}

fn pml_count(b: gpuems_core::BoundaryType) -> usize {
    match b {
        gpuems_core::BoundaryType::Cpml { cells } => cells,
        _ => 0,
    }
}

fn thin_axis(lines: &[f64], scale: f64, min_lines: usize) -> Vec<f64> {
    if lines.len() <= min_lines {
        return lines.to_vec();
    }
    let avg_step = (lines[lines.len() - 1] - lines[0]) / (lines.len() - 1) as f64;
    let min_gap = avg_step * scale * 0.55;
    let mut out = Vec::with_capacity(lines.len());
    out.push(lines[0]);
    for &v in &lines[1..lines.len() - 1] {
        if v - *out.last().unwrap() >= min_gap {
            out.push(v);
        }
    }
    let last = lines[lines.len() - 1];
    if last - *out.last().unwrap() < min_gap * 0.25 && out.len() > 2 {
        out.pop();
    }
    out.push(last);
    if out.len() < min_lines {
        lines.to_vec()
    } else {
        out
    }
}

/// Thin Z-axis in coarse air regions while preserving fine substrate layers (`dz <= 0.36 mm`).
fn thin_axis_preserve_thin(lines: &[f64], scale: f64, min_lines: usize) -> Vec<f64> {
    if lines.len() <= min_lines {
        return lines.to_vec();
    }
    let mut out = Vec::with_capacity(lines.len());
    out.push(lines[0]);
    for i in 1..lines.len() - 1 {
        let prev = *out.last().unwrap();
        let cur = lines[i];
        let local_dz = (lines[i] - lines[i - 1]).min(lines[i + 1] - lines[i]);
        if local_dz <= 0.36e-3 || cur - prev >= local_dz * scale {
            out.push(cur);
        }
    }
    out.push(lines[lines.len() - 1]);
    if out.len() < min_lines {
        lines.to_vec()
    } else {
        out
    }
}

/// Run a full-wave FDTD simulation of `scene` on `backend_choice` and score it against `goal`.
pub fn evaluate_scene(
    scene: &SceneSpec,
    backend_choice: BackendChoice,
    goal: &FitnessGoal,
    constraints: &[ConstraintEval],
    fine_verified: bool,
    cancel: &AtomicBool,
) -> Result<EvalResult, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }

    let t0 = Instant::now();
    let mut total_steps = 0usize;
    let mut last_energy_db = 0.0f32;
    let mut sparam_mat: Option<SParamMatrix> = None;
    let mut farfield: Option<FarFieldPattern> = None;

    let req_cols = if scene.ports.is_empty() {
        vec![0usize]
    } else {
        goal.required_source_ports(scene.ports.len())
    };

    for (run_idx, &exc_col) in req_cols.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let mut run_scene = scene.clone();
        if !run_scene.ports.is_empty() && req_cols.len() > 1 {
            // Excite only column `exc_col` cleanly for multi-column S-parameter extraction
            for (pi, p) in run_scene.ports.iter_mut().enumerate() {
                p.excite = pi == exc_col;
            }
        }
        let compiled =
            CompiledScene::compile(&run_scene).map_err(|e| format!("compile failed: {e}"))?;
        let mut backend = create_backend(backend_choice, compiled.clone())
            .map_err(|e| format!("backend error: {e}"))?;

        let mut step = 0usize;
        let batch = 250usize;
        while step < compiled.sim.max_steps {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let to_run = batch.min(compiled.sim.max_steps - step);
            let stats = backend
                .step_batch(to_run)
                .map_err(|e| format!("FDTD step failed: {e}"))?;
            step = stats.step;
            last_energy_db = stats.energy_db;
            if stats.converged {
                break;
            }
        }
        total_steps += step;

        let ports = backend.port_histories();
        if !ports.is_empty() {
            let wfs: Vec<PortWaveform<'_>> = ports
                .iter()
                .map(|p| PortWaveform {
                    id: p.id,
                    resistance: p.resistance,
                    voltage: &p.voltage,
                    current: &p.current,
                })
                .collect();
            let sweep = FrequencySweep {
                f_start_hz: goal.sweep_start_ghz * 1e9,
                f_stop_hz: goal.sweep_stop_ghz * 1e9,
                num_points: 121,
                r0: ports[0].resistance,
            };
            if let Some(ref mut mat) = sparam_mat {
                mat.fill_column_from_waveforms(&wfs, exc_col, compiled.dt);
            } else {
                sparam_mat = Some(SParamMatrix::from_single_excitation(
                    &wfs,
                    exc_col,
                    compiled.dt,
                    sweep,
                ));
            }
        }

        if run_idx == 0 {
            farfield = backend.compute_farfield(0).ok().flatten();
        }
    }

    let eval_secs = t0.elapsed().as_secs_f64();
    let metrics = score_candidate(
        goal,
        sparam_mat.as_ref(),
        farfield.as_ref(),
        constraints,
        eval_secs,
        total_steps,
        last_energy_db,
    );
    let pcb = PcbExportData::from_scene(scene).ok();

    Ok(EvalResult {
        metrics,
        constraints: constraints.to_vec(),
        sparam: sparam_mat,
        farfield,
        pcb,
        fine_verified,
    })
}
