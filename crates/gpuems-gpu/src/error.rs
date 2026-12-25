use gpuems_core::CoreError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SolverError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("requested backend '{0}' is not available in this build or on this machine: {1}")]
    BackendUnavailable(String, String),

    #[error("invalid slice index {index} for plane {plane:?} (max {max})")]
    InvalidSliceIndex {
        plane: gpuems_core::SlicePlane,
        index: usize,
        max: usize,
    },

    #[error("GPU execution error: {0}")]
    Gpu(String),
}

pub type SolverResult<T> = Result<T, SolverError>;
