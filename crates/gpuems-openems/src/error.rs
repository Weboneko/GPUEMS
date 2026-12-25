use thiserror::Error;

#[derive(Debug, Error)]
pub enum OpenEmsError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("external tool '{tool}' not found (install OpenEMS or set its path in project JSON)")]
    BinaryNotFound { tool: String },

    #[error("external tool '{tool}' failed with exit code {code:?}")]
    ProcessFailed { tool: String, code: Option<i32> },

    #[error("invalid field array length: expected {expected}, got {actual}")]
    InvalidFieldLength { expected: usize, actual: usize },

    #[error("invalid PCB export geometry: {0}")]
    InvalidExport(String),
}

pub type OpenEmsResult<T> = Result<T, OpenEmsError>;
