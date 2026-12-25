use thiserror::Error;

/// Core domain and compilation errors.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid grid along {axis}-axis: {reason}")]
    InvalidGrid { axis: char, reason: String },

    #[error("unknown material '{0}' referenced by primitive")]
    UnknownMaterial(String),

    #[error("material table overflow: exceeded 256 unique Yee material entries")]
    MaterialLutOverflow,

    #[error("invalid scene configuration: {0}")]
    InvalidScene(String),

    #[error("project IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("project JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("unsupported project schema_version {found} (supported: {supported})")]
    UnsupportedSchema { found: u32, supported: u32 },
}

pub type CoreResult<T> = Result<T, CoreError>;
