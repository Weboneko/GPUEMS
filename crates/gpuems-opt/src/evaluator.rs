//! Full-wave GPU/CPU FDTD candidate evaluator with automatic coarse-to-fine grid scaling.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gpuems_core::{BackendChoice, CompiledScene, Grid3D, SceneSpec};
use gpuems_gpu::{FarFieldPattern, create_backend};
use gpuems_openems::{FrequencySweep, PcbExportData, PortWaveform, SParamMatrix};
use serde::{Deserialize, Serialize};

use crate::fitness::{CandidateMetrics, FitnessGoal, score_candidate};

/// Two-fidelity evaluation settings: fast coarse search + high-accuracy fine verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FidelityConfig {
    /// Enable fast coarse-grid screening during evolutionary search.
    pub use_coarse_search: bool,
    /// Minimum cell-step multiplier during coarse search (e.g., `1.6`).
    pub coarse_mesh_scale: f64,
    /// Energy decay stop threshold [dB] during coarse search (e.g., `-26.0`).
    pub coarse_end_db: f32,
    /// Max FDTD steps cap during coarse search.
    pub coarse_max_steps: usize,
    /// Energy decay stop threshold [dB] during fine verification (e.g., `-35.0`).
    pub fine_end_db: f32,
}

impl Default for FidelityConfig {
    fn default() -> Self {
        Self {
            use_coarse_search: true,
            coarse_mesh_scale: 1.5,
            coarse_end_db: -26.0,
            coarse_max_steps: 14_000,
            fine_end_db: -35.0,
        }
    }
}

/// Complete simulation output for one evaluated candidate.
#[derive(Debug, Clone)]
pub struct EvalResult {
    pub metrics: CandidateMetrics,
    pub sparam: Option<SParamMatrix>,
    pub farfield: Option<FarFieldPattern>,
    pub pcb: Option<PcbExportData>,
    pub fine_verified: bool,
}

/// Coarsen a `SceneSpec`'s rectilinear grid for rapid evolutionary screening while strictly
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

/// Thin Z-axis in coarse air regions while preserving fine substrate layers (`dz < 0.35 mm`).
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
        // Keep substrate & copper interface lines untouched (`<= 0.35 mm` spacing)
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
    roughness: f64,
    fine_verified: bool,
    cancel: &AtomicBool,
) -> Result<EvalResult, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    let compiled = CompiledScene::compile(scene).map_err(|e| format!("compile failed: {e}"))?;
    let mut backend = create_backend(backend_choice, compiled.clone())
        .map_err(|e| format!("backend error: {e}"))?;

    let t0 = Instant::now();
    let mut step = 0usize;
    let mut last_energy_db = 0.0f32;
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
    let eval_secs = t0.elapsed().as_secs_f64();

    // Extract broadband S11 around target band(s)
    let ports = backend.port_histories();
    let sparam = if !ports.is_empty() {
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
        Some(SParamMatrix::from_single_excitation(
            &wfs,
            0,
            compiled.dt,
            sweep,
        ))
    } else {
        None
    };

    // Extract far-field directivity at primary frequency
    let farfield = backend.compute_farfield(0).ok().flatten();
    let metrics = score_candidate(
        goal,
        sparam.as_ref(),
        farfield.as_ref(),
        roughness,
        eval_secs,
        step,
        last_energy_db,
    );
    let pcb = PcbExportData::from_scene(scene).ok();

    Ok(EvalResult {
        metrics,
        sparam,
        farfield,
        pcb,
        fine_verified,
    })
}
