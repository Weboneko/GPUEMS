use gpuems_core::{BackendChoice, FieldQuantity, SlicePlane};

use crate::error::SolverResult;

/// 2D extracted field slice ready for GPU colormap visualization.
#[derive(Debug, Clone)]
pub struct FieldSlice2D {
    pub plane: SlicePlane,
    pub index: usize,
    pub quantity: FieldQuantity,
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
    pub min_val: f32,
    pub max_val: f32,
}

/// Telemetry returned after a batch of FDTD timesteps.
#[derive(Debug, Clone, Copy)]
pub struct StepStats {
    pub step: usize,
    pub sim_time_s: f64,
    pub energy: f64,
    pub energy_db: f32,
    pub mcells_per_sec: f64,
    pub converged: bool,
}

/// Active backend identification for UI status bar and logging.
#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub kind: BackendChoice,
    pub device_name: String,
}

/// Recorded time-domain samples for a point probe.
#[derive(Debug, Clone)]
pub struct ProbeHistory {
    pub name: String,
    pub samples: Vec<f32>,
}

/// Recorded time-domain voltage `V(t)` and magnetic-loop current `I(t)` waveforms for a lumped port.
#[derive(Debug, Clone)]
pub struct PortHistory {
    pub id: u32,
    pub resistance: f64,
    pub excite: bool,
    pub voltage: Vec<f32>,
    pub current: Vec<f32>,
}

/// Portable FDTD solver backend interface (implemented by CPU ref and CubeCL CUDA/WGPU/HIP).
pub trait SolverBackend: Send {
    fn info(&self) -> BackendInfo;

    /// Advance the FDTD solver by `steps` timesteps (batched for minimal host sync).
    fn step_batch(&mut self, steps: usize) -> SolverResult<StepStats>;

    /// Extract a 2D field slice for live preview rendering.
    fn read_slice(
        &self,
        plane: SlicePlane,
        index: usize,
        quantity: FieldQuantity,
    ) -> SolverResult<FieldSlice2D>;

    /// Read full 3D electric field arrays (unpadded `nx * ny * nz`) for VTR export / parity checks.
    fn read_full_e_field(&self) -> SolverResult<(Vec<f32>, Vec<f32>, Vec<f32>)>;

    /// Compute 3D far-field radiation pattern from accumulated Huygens surface DFT (if enabled).
    fn compute_farfield(
        &self,
        freq_idx: usize,
    ) -> SolverResult<Option<crate::nf2ff::FarFieldPattern>>;

    fn probe_histories(&self) -> &[ProbeHistory];
    fn port_histories(&self) -> &[PortHistory];
    fn current_step(&self) -> usize;
    fn dt(&self) -> f64;
    fn reset(&mut self) -> SolverResult<()>;
}
