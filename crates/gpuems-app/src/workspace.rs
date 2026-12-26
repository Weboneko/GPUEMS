use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use gpuems_core::{BackendChoice, ProjectFile, ProjectMode};
use gpuems_qucs::Schematic;
use serde::{Deserialize, Serialize};

const MAX_RECENT_PROJECTS: usize = 12;

/// Minimal blank Luau script written when creating a brand-new project.
pub const BLANK_LUAU_SCRIPT: &str = r#"-- GPUEMS Simulation Script (Luau)
-- Units in millimeters (unit = 1e-3).

ems.name("New Simulation")

ems.grid({
    x = ems.linspace(-20, 20, 48),
    y = ems.linspace(-20, 20, 48),
    z = ems.linspace(-20, 20, 48),
    unit = 1e-3,
})

ems.boundaries({
    xmin = "cpml", xmax = "cpml",
    ymin = "cpml", ymax = "cpml",
    zmin = "cpml", zmax = "cpml",
    pml_cells = 8,
})

ems.excite_gaussian({ f0 = 2.4e9, fc = 1.5e9 })

ems.lumped_port({
    id = 1,
    r = 50.0,
    axis = "z",
    start = { 0, 0, -1.0 },
    stop  = { 0, 0,  1.0 },
    excite = true,
    amplitude = 1.0,
})

ems.probe({ name = "center_ez", pos = { 8, 0, 0 }, field = "ez" })
ems.sim({ max_steps = 1500, end_energy_db = -40 })

print("Loaded blank simulation project")
"#;

/// Metadata summary for a discovered `*.gpuems.json` project on disk.
#[derive(Debug, Clone)]
pub struct ProjectCard {
    pub path: PathBuf,
    pub project: ProjectFile,
    pub has_schematic: bool,
    pub custom_parts_count: usize,
    pub is_recent: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WorkspaceStateFile {
    #[serde(default)]
    workspace_dirs: Vec<PathBuf>,
    #[serde(default)]
    recent_projects: Vec<PathBuf>,
    #[serde(default)]
    last_project: Option<PathBuf>,
}

/// Manages workspace folders, project discovery, recent MRU list, and project creation.
pub struct WorkspaceManager {
    config_path: PathBuf,
    pub workspace_dirs: Vec<PathBuf>,
    pub recent_projects: Vec<PathBuf>,
    pub last_project: Option<PathBuf>,
    pub cards: Vec<ProjectCard>,
}

impl WorkspaceManager {
    pub fn load() -> Self {
        let config_path = default_workspace_config_path();
        let saved: WorkspaceStateFile = fs::read_to_string(&config_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let mut mgr = Self {
            config_path,
            workspace_dirs: saved
                .workspace_dirs
                .into_iter()
                .filter(|d| !is_build_target_dir(d))
                .collect(),
            recent_projects: saved
                .recent_projects
                .into_iter()
                .filter(|p| p.exists())
                .collect(),
            last_project: saved.last_project.filter(|p| p.exists()),
            cards: Vec::new(),
        };

        mgr.seed_default_dirs();
        mgr.rescan();
        mgr
    }

    fn seed_default_dirs(&mut self) {
        let mut candidates = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("examples"));
            candidates.push(cwd.join("projects"));
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent().map(Path::to_path_buf);
            for _ in 0..4 {
                if let Some(dir) = cur {
                    candidates.push(dir.join("examples"));
                    candidates.push(dir.join("projects"));
                    cur = dir.parent().map(Path::to_path_buf);
                }
            }
        }

        let mut changed = false;
        for c in candidates {
            if c.is_dir() && !is_build_target_dir(&c) {
                let norm = canonical_or_self(&c);
                if !self
                    .workspace_dirs
                    .iter()
                    .any(|d| canonical_or_self(d) == norm)
                {
                    self.workspace_dirs.push(norm);
                    changed = true;
                }
            }
        }
        if changed {
            self.save();
        }
    }

    pub fn save(&self) {
        if let Some(parent) = self.config_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = WorkspaceStateFile {
            workspace_dirs: self.workspace_dirs.clone(),
            recent_projects: self.recent_projects.clone(),
            last_project: self.last_project.clone(),
        };
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            let _ = fs::write(&self.config_path, json);
        }
    }

    pub fn add_workspace_dir(&mut self, dir: PathBuf) {
        let norm = canonical_or_self(&dir);
        if !self
            .workspace_dirs
            .iter()
            .any(|d| canonical_or_self(d) == norm)
        {
            self.workspace_dirs.push(norm);
            self.save();
            self.rescan();
        }
    }

    pub fn remove_workspace_dir(&mut self, idx: usize) {
        if idx < self.workspace_dirs.len() {
            self.workspace_dirs.remove(idx);
            self.save();
            self.rescan();
        }
    }

    pub fn record_recent(&mut self, project_path: &Path) {
        let norm = canonical_or_self(project_path);
        self.recent_projects
            .retain(|p| canonical_or_self(p) != norm);
        self.recent_projects.insert(0, norm.clone());
        self.recent_projects.truncate(MAX_RECENT_PROJECTS);
        self.last_project = Some(norm);
        self.save();
        self.rescan();
    }

    /// Rescan all configured workspace roots and recent project paths.
    pub fn rescan(&mut self) {
        let mut seen = HashSet::new();
        let mut cards = Vec::new();

        // Recent projects first
        let recent_set: HashSet<PathBuf> = self
            .recent_projects
            .iter()
            .map(|p| canonical_or_self(p))
            .collect();

        for p in &self.recent_projects {
            let norm = canonical_or_self(p);
            if seen.insert(norm.clone())
                && let Some(card) = load_project_card(&norm, true)
            {
                cards.push(card);
            }
        }

        // Workspace folders
        let mut discovered = Vec::new();
        for dir in &self.workspace_dirs {
            scan_dir_for_projects(dir, 0, 3, &mut discovered);
        }
        discovered.sort();
        for p in discovered {
            let norm = canonical_or_self(&p);
            if seen.insert(norm.clone()) {
                let is_recent = recent_set.contains(&norm);
                if let Some(card) = load_project_card(&norm, is_recent) {
                    cards.push(card);
                }
            }
        }

        self.cards = cards;
    }

    /// Create a brand-new blank project folder on disk and return the path to `project.gpuems.json`.
    pub fn create_blank_project(
        &mut self,
        parent_dir: &Path,
        name: &str,
        default_mode: ProjectMode,
        backend: BackendChoice,
    ) -> Result<PathBuf, String> {
        let trimmed = name.trim();
        let clean_name = if trimmed.is_empty() {
            "Untitled Project"
        } else {
            trimmed
        };
        let slug = sanitize_slug(clean_name);
        let proj_dir = unique_child_dir(parent_dir, &slug);
        fs::create_dir_all(proj_dir.join("parts"))
            .map_err(|e| format!("Failed to create project folder: {e}"))?;

        let mut proj = ProjectFile::new(clean_name, "scene.luau");
        proj.default_mode = default_mode;
        proj.backend = backend;
        proj.schematic_file = Some("schematic.json".into());

        let proj_path = proj_dir.join("project.gpuems.json");
        proj.save(&proj_path)
            .map_err(|e| format!("Failed to write project.gpuems.json: {e}"))?;

        let script = BLANK_LUAU_SCRIPT.replace("New Simulation", clean_name);
        fs::write(proj_dir.join("scene.luau"), script)
            .map_err(|e| format!("Failed to write scene.luau: {e}"))?;

        let blank_sch = Schematic {
            name: clean_name.to_owned(),
            ..Schematic::default()
        };
        let sch_json = serde_json::to_string_pretty(&blank_sch)
            .map_err(|e| format!("Failed to serialize schematic.json: {e}"))?;
        fs::write(proj_dir.join("schematic.json"), sch_json)
            .map_err(|e| format!("Failed to write schematic.json: {e}"))?;

        self.add_workspace_dir(parent_dir.to_path_buf());
        self.record_recent(&proj_path);
        Ok(proj_path)
    }

    /// Duplicate an existing project folder into a sibling folder and return the new `project.gpuems.json`.
    pub fn duplicate_project(&mut self, src_project_json: &Path) -> Result<PathBuf, String> {
        let src_dir = src_project_json
            .parent()
            .ok_or_else(|| "Invalid project path".to_owned())?;
        let parent = src_dir
            .parent()
            .ok_or_else(|| "Cannot determine parent directory".to_owned())?;
        let mut proj = ProjectFile::load(src_project_json)
            .map_err(|e| format!("Failed to read source project: {e}"))?;
        let new_name = format!("{} Copy", proj.name);
        let dest_dir = unique_child_dir(parent, &sanitize_slug(&new_name));
        copy_dir_skip_outputs(src_dir, &dest_dir)
            .map_err(|e| format!("Failed to copy project files: {e}"))?;

        proj.name = new_name;
        let dest_json = dest_dir.join(
            src_project_json
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("project.gpuems.json"),
        );
        proj.save(&dest_json)
            .map_err(|e| format!("Failed to update copied project JSON: {e}"))?;
        self.rescan();
        Ok(dest_json)
    }
}

fn load_project_card(path: &Path, is_recent: bool) -> Option<ProjectCard> {
    let project = ProjectFile::load(path).ok()?;
    let has_schematic = project
        .resolve_schematic_path(path)
        .is_some_and(|p| p.is_file());
    let parts_dir = project.resolve_parts_dir(path);
    let custom_parts_count = count_part_json_files(&parts_dir);
    Some(ProjectCard {
        path: path.to_path_buf(),
        project,
        has_schematic,
        custom_parts_count,
        is_recent,
    })
}

fn count_part_json_files(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            e.path()
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".part.json"))
        })
        .count()
}

fn scan_dir_for_projects(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if matches!(
                name,
                "target" | ".git" | "sim_out" | "node_modules" | "parts"
            ) {
                continue;
            }
            scan_dir_for_projects(&path, depth + 1, max_depth, out);
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".gpuems.json"))
        {
            out.push(path);
        }
    }
}

fn copy_dir_skip_outputs(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        if name.to_str().is_some_and(|n| n == "sim_out" || n == ".git") {
            continue;
        }
        let target = dst.join(name);
        if path.is_dir() {
            copy_dir_skip_outputs(&path, &target)?;
        } else {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

fn unique_child_dir(parent: &Path, slug: &str) -> PathBuf {
    let first = parent.join(slug);
    if !first.exists() {
        return first;
    }
    for n in 2..=999 {
        let cand = parent.join(format!("{slug}_{n}"));
        if !cand.exists() {
            return cand;
        }
    }
    parent.join(format!("{slug}_new"))
}

fn sanitize_slug(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == ' ' || ch == '-' || ch == '_') && !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "gpuems_project".into()
    } else {
        trimmed.to_owned()
    }
}

fn is_build_target_dir(path: &Path) -> bool {
    path.components()
        .any(|c| c.as_os_str().eq_ignore_ascii_case("target"))
}

fn canonical_or_self(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn default_workspace_config_path() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("GPUEMS").join("workspace.json");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("gpuems")
            .join("workspace.json");
    }
    PathBuf::from("gpuems_workspace.json")
}
