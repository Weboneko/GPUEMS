use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

/// Current JSON project schema version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Compute backend preference persisted in project JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendChoice {
    #[default]
    Cuda,
    Wgpu,
    Rocm,
    Cpu,
}

impl BackendChoice {
    pub const ALL: [Self; 4] = [Self::Cuda, Self::Wgpu, Self::Rocm, Self::Cpu];

    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Wgpu => "WGPU",
            Self::Rocm => "ROCm",
            Self::Cpu => "CPU",
        }
    }
}

/// Optional OpenEMS external CLI tool paths (process-boundary interop).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpenEmsConfig {
    /// Optional path to `openEMS` executable (otherwise resolved from `PATH`).
    #[serde(default)]
    pub openems_bin: Option<String>,
    /// Optional path to `nf2ff` executable (otherwise resolved from `PATH`).
    #[serde(default)]
    pub nf2ff_bin: Option<String>,
}

/// Initial workspace mode when opening a project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectMode {
    #[default]
    Em3d,
    Schematic,
}

/// Optional named Luau script variant inside a project folder (e.g. different mesh or taper variants).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectVariant {
    pub label: String,
    /// Relative path to the `.luau` / `.lua` script inside the project directory.
    pub script: String,
    #[serde(default)]
    pub description: String,
}

/// Versioned JSON project file (`*.gpuems.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Relative path to the entry `.luau` / `.lua` script.
    pub entry_script: String,
    /// Optional relative path to a saved Qucs-style RF schematic JSON (e.g. `schematic.json`).
    #[serde(default)]
    pub schematic_file: Option<String>,
    /// Optional relative directory scanned for project-local custom `*.part.json` definitions.
    #[serde(default = "default_parts_dir")]
    pub parts_dir: String,
    #[serde(default)]
    pub default_mode: ProjectMode,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional additional Luau script variants inside this project folder.
    #[serde(default)]
    pub variants: Vec<ProjectVariant>,
    #[serde(default)]
    pub backend: BackendChoice,
    /// Relative output directory for field dumps, CSX XML, and Touchstone files.
    #[serde(default = "default_output_dir")]
    pub output_dir: String,
    #[serde(default)]
    pub openems: OpenEmsConfig,
}

fn default_output_dir() -> String {
    "sim_out".into()
}

fn default_parts_dir() -> String {
    "parts".into()
}

impl ProjectFile {
    pub fn new(name: impl Into<String>, entry_script: impl Into<String>) -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: name.into(),
            description: String::new(),
            entry_script: entry_script.into(),
            schematic_file: None,
            parts_dir: default_parts_dir(),
            default_mode: ProjectMode::Em3d,
            tags: Vec::new(),
            variants: Vec::new(),
            backend: BackendChoice::Cuda,
            output_dir: default_output_dir(),
            openems: OpenEmsConfig::default(),
        }
    }

    /// Load and validate a `*.gpuems.json` project file from disk.
    pub fn load(path: &Path) -> CoreResult<Self> {
        let raw = fs::read_to_string(path)?;
        let project: Self = serde_json::from_str(&raw)?;
        if project.schema_version != PROJECT_SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchema {
                found: project.schema_version,
                supported: PROJECT_SCHEMA_VERSION,
            });
        }
        Ok(project)
    }

    /// Save this project as pretty-printed JSON.
    pub fn save(&self, path: &Path) -> CoreResult<()> {
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Resolve `entry_script` relative to the project file's parent directory.
    pub fn resolve_script_path(&self, project_file_path: &Path) -> PathBuf {
        let root = project_file_path.parent().unwrap_or_else(|| Path::new("."));
        root.join(&self.entry_script)
    }

    /// Resolve an arbitrary relative path (such as a variant script) inside the project folder.
    pub fn resolve_relative(&self, project_file_path: &Path, rel: &str) -> PathBuf {
        let root = project_file_path.parent().unwrap_or_else(|| Path::new("."));
        root.join(rel)
    }

    /// Resolve optional `schematic_file` relative to the project file's parent directory.
    pub fn resolve_schematic_path(&self, project_file_path: &Path) -> Option<PathBuf> {
        let rel = self.schematic_file.as_deref()?;
        if rel.trim().is_empty() {
            return None;
        }
        Some(self.resolve_relative(project_file_path, rel))
    }

    /// Resolve `parts_dir` relative to the project file's parent directory.
    pub fn resolve_parts_dir(&self, project_file_path: &Path) -> PathBuf {
        self.resolve_relative(project_file_path, &self.parts_dir)
    }

    /// Resolve `output_dir` relative to the project file's parent directory.
    pub fn resolve_output_dir(&self, project_file_path: &Path) -> PathBuf {
        let root = project_file_path.parent().unwrap_or_else(|| Path::new("."));
        root.join(&self.output_dir)
    }
}
