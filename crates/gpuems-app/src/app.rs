use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui::{self, CornerRadius, Frame, Margin, RichText, Stroke};
use gpuems_core::{BackendChoice, ProjectFile, ProjectMode, SceneSpec};
use gpuems_gpu::{BackendInfo, FarFieldPattern, StepStats};
use gpuems_lua::eval_scene_named;
use gpuems_openems::{PcbExportData, SParamMatrix, export_gerber_package, export_kicad_pcb};
use gpuems_qucs::Schematic;

use crate::console::{ConsolePanel, LogLevel};
use crate::editor::LuauEditor;
use crate::plots::{SParamPlotView, farfield_polar_ui};
use crate::preview_worker::PreviewWorker;
use crate::projects_ui::{ProjectHubAction, ProjectsHub};
use crate::schematic_ui::{SchematicAction, SchematicWorkspace};
use crate::synth_ui::{SynthAction, SynthWorkspace};
use crate::theme::{ACCENT, BG, BG_DARK, BORDER, OK, TEXT, TEXT_MUTED, accent_button, apply_theme};
use crate::viewport::{FieldSliceGpuState, FieldViewport};
use crate::viewport3d::{Scene3DGpuState, Viewport3D};
use crate::worker::{SolverWorker, WorkerCmd, WorkerEvent};
use crate::workspace::{BLANK_LUAU_SCRIPT, WorkspaceManager};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Projects,
    Schematic,
    Em3D,
    Synthesis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewTab {
    Slice2D,
    View3D,
    FarField,
    SParams,
}

pub struct GpuemsApp {
    mode: AppMode,
    workspace: WorkspaceManager,
    projects_hub: ProjectsHub,

    project: ProjectFile,
    project_path: Option<PathBuf>,
    active_variant: usize,
    active_script_rel: String,
    backend: BackendChoice,
    running: bool,
    preview_tab: PreviewTab,

    schematic_ws: SchematicWorkspace,
    synth_ws: SynthWorkspace,
    editor: LuauEditor,
    viewport: FieldViewport,
    viewport3d: Viewport3D,
    sparam_plot: SParamPlotView,
    sparam_matrix: Option<SParamMatrix>,
    farfield_pattern: Option<FarFieldPattern>,
    console: ConsolePanel,
    worker: SolverWorker,
    preview_worker: PreviewWorker,
    auto_preview: bool,
    preview_gen: u64,
    last_editor_rev: u64,
    pending_preview_since: Option<Instant>,
    preview_in_flight: bool,
    scene_needs_gpu_compile: bool,
    last_live_telemetry: (bool, bool),

    active_scene: Option<SceneSpec>,
    backend_info: Option<BackendInfo>,
    last_stats: Option<StepStats>,
    dt_ps: f64,
}

impl GpuemsApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_theme(&cc.egui_ctx);

        // Register custom wgpu 2D field-slice and 3D scene pipelines in egui_wgpu resources.
        if let Some(render_state) = &cc.wgpu_render_state {
            let gpu_state =
                FieldSliceGpuState::new(&render_state.device, render_state.target_format);
            let scene3d_state =
                Scene3DGpuState::new(&render_state.device, render_state.target_format);
            let mut renderer = render_state.renderer.write();
            renderer.callback_resources.insert(gpu_state);
            renderer.callback_resources.insert(scene3d_state);
        }

        let workspace = WorkspaceManager::load();
        let mut console = ConsolePanel::default();
        console.push(
            LogLevel::Info,
            "GPUEMS v0.1.0-alpha initialized (Apache-2.0 | CubeCL CUDA/WGPU + Luau + OpenEMS Interop)",
        );

        let worker = SolverWorker::spawn(cc.egui_ctx.clone());
        let preview_worker = PreviewWorker::spawn(Some(cc.egui_ctx.clone()));
        let synth_ws = SynthWorkspace::new(cc.egui_ctx.clone());
        let project = ProjectFile::new("Untitled Project", "scene.luau");

        let mut app = Self {
            mode: AppMode::Projects,
            workspace,
            projects_hub: ProjectsHub::default(),
            project,
            project_path: None,
            active_variant: 0,
            active_script_rel: "scene.luau".into(),
            backend: BackendChoice::Cuda,
            running: false,
            preview_tab: PreviewTab::Slice2D,
            schematic_ws: SchematicWorkspace::default(),
            synth_ws,
            editor: LuauEditor::new(BLANK_LUAU_SCRIPT.to_owned(), "scene.luau"),
            viewport: FieldViewport::default(),
            viewport3d: Viewport3D::default(),
            sparam_plot: SParamPlotView::default(),
            sparam_matrix: None,
            farfield_pattern: None,
            console,
            worker,
            preview_worker,
            auto_preview: true,
            preview_gen: 0,
            last_editor_rev: 0,
            pending_preview_since: None,
            preview_in_flight: false,
            scene_needs_gpu_compile: false,
            last_live_telemetry: (false, false),
            active_scene: None,
            backend_info: None,
            last_stats: None,
            dt_ps: 0.0,
        };

        // Resume last opened project if available; otherwise stay on the Projects Hub.
        if let Some(last) = app.workspace.last_project.clone()
            && last.is_file()
        {
            app.open_project_path(&last);
        }

        app
    }

    fn compile_and_load(&mut self, auto_run: bool) {
        self.editor.clear_error();
        self.pending_preview_since = None;
        self.last_editor_rev = self.editor.revision;
        match eval_scene_named(&self.editor.source, &self.editor.file_label) {
            Ok(eval) => {
                self.scene_needs_gpu_compile = false;
                for line in eval.logs {
                    self.console.push(LogLevel::Lua, line);
                }
                self.worker.send(WorkerCmd::LoadScene {
                    scene: Box::new(eval.scene),
                    backend: self.backend,
                    auto_run,
                });
            }
            Err(err) => {
                let msg = err.to_string();
                self.editor.set_error(err.line(), msg.clone());
                self.console.push(LogLevel::Error, msg);
            }
        }
    }

    fn drain_preview_events(&mut self) {
        while let Some(out) = self.preview_worker.try_recv() {
            if out.generation < self.preview_gen {
                continue;
            }
            self.preview_in_flight = false;
            match out.result {
                Ok(scene) => {
                    self.editor.clear_error();
                    let primitives: Vec<_> = scene
                        .primitives
                        .iter()
                        .map(|p| {
                            let is_pec = scene
                                .materials
                                .iter()
                                .find(|m| m.name == p.material)
                                .is_some_and(|m| m.pec);
                            (p.clone(), is_pec)
                        })
                        .collect();
                    self.viewport3d.update_scene_preserve_camera(&scene);
                    self.viewport
                        .update_scene_metadata_preserve_view(scene.grid.clone(), primitives);
                }
                Err((line, msg)) => {
                    // Show inline diagnostic while keeping the last valid 3D mesh visible
                    self.editor.set_error(line, msg);
                }
            }
        }
    }

    fn tick_live_preview(&mut self, ctx: &egui::Context) {
        if self.editor.revision != self.last_editor_rev {
            self.last_editor_rev = self.editor.revision;
            self.scene_needs_gpu_compile = true;
            if self.auto_preview && !self.running {
                if self.editor.immediate_preview {
                    self.editor.immediate_preview = false;
                    self.pending_preview_since = None;
                    self.dispatch_preview();
                } else {
                    self.pending_preview_since = Some(Instant::now());
                    ctx.request_repaint_after(Duration::from_millis(210));
                }
            }
        }

        if let Some(since) = self.pending_preview_since {
            if !self.auto_preview || self.running {
                self.pending_preview_since = None;
            } else if since.elapsed() >= Duration::from_millis(200) {
                self.pending_preview_since = None;
                self.dispatch_preview();
            } else {
                let rem = Duration::from_millis(200).saturating_sub(since.elapsed());
                ctx.request_repaint_after(rem + Duration::from_millis(10));
            }
        }
    }

    fn dispatch_preview(&mut self) {
        self.preview_gen = self.preview_gen.wrapping_add(1);
        self.preview_in_flight = true;
        self.preview_worker.request(
            self.preview_gen,
            self.editor.source.clone(),
            self.editor.file_label.clone(),
        );
    }

    fn sync_live_telemetry(&mut self) {
        let auto_ff = self.mode == AppMode::Em3D
            && (self.preview_tab == PreviewTab::FarField
                || (self.preview_tab == PreviewTab::View3D && self.viewport3d.show_farfield));
        let auto_sp = self.mode == AppMode::Em3D && self.preview_tab == PreviewTab::SParams;
        let next = (auto_ff, auto_sp);
        if next != self.last_live_telemetry {
            self.last_live_telemetry = next;
            self.worker.send(WorkerCmd::SetLiveTelemetry {
                auto_farfield: auto_ff,
                auto_sparams: auto_sp,
            });
        }
    }

    fn open_project_path(&mut self, path: &Path) {
        let proj = match ProjectFile::load(path) {
            Ok(p) => p,
            Err(e) => {
                self.console.push(
                    LogLevel::Error,
                    format!("Failed to load project {}: {e}", path.display()),
                );
                return;
            }
        };

        let script_rel = proj
            .variants
            .first()
            .map(|v| v.script.clone())
            .unwrap_or_else(|| proj.entry_script.clone());
        let script_path = proj.resolve_relative(path, &script_rel);

        let src = match fs::read_to_string(&script_path) {
            Ok(s) => s,
            Err(e) => {
                self.console.push(
                    LogLevel::Error,
                    format!("Failed to read script {}: {e}", script_path.display()),
                );
                return;
            }
        };

        // Load optional schematic JSON if present in this project
        if let Some(sch_path) = proj.resolve_schematic_path(path)
            && sch_path.is_file()
        {
            match fs::read_to_string(&sch_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<Schematic>(&raw).ok())
            {
                Some(sch) => self.schematic_ws.load_schematic(sch),
                None => self.console.push(
                    LogLevel::Warn,
                    format!("Could not parse schematic {}", sch_path.display()),
                ),
            }
        } else {
            self.schematic_ws.load_schematic(Schematic {
                name: proj.name.clone(),
                ..Schematic::default()
            });
        }

        self.backend = proj.backend;
        self.active_variant = 0;
        self.active_script_rel = script_rel.clone();
        self.editor.set_source(src, script_rel);
        self.running = false;
        self.schematic_ws
            .set_project_parts_dir(Some(proj.resolve_parts_dir(path)));

        let target_mode = match proj.default_mode {
            ProjectMode::Em3d => AppMode::Em3D,
            ProjectMode::Schematic => AppMode::Schematic,
        };
        self.console.push(
            LogLevel::Info,
            format!("Opened project '{}' ({})", proj.name, path.display()),
        );
        self.project = proj;
        self.project_path = Some(path.to_path_buf());
        self.workspace.record_recent(path);
        self.mode = target_mode;
        self.compile_and_load(false);
    }

    fn switch_variant(&mut self, idx: usize) {
        let Some(variant) = self.project.variants.get(idx).cloned() else {
            return;
        };
        let Some(proj_path) = &self.project_path else {
            return;
        };
        let script_path = self.project.resolve_relative(proj_path, &variant.script);
        match fs::read_to_string(&script_path) {
            Ok(src) => {
                self.active_variant = idx;
                self.active_script_rel = variant.script.clone();
                self.editor.set_source(src, variant.script);
                self.running = false;
                self.console.push(
                    LogLevel::Info,
                    format!("Switched to variant '{}'", variant.label),
                );
                self.compile_and_load(false);
            }
            Err(e) => {
                self.console.push(
                    LogLevel::Error,
                    format!(
                        "Failed to load variant '{}' ({}): {e}",
                        variant.label,
                        script_path.display()
                    ),
                );
            }
        }
    }

    fn open_project_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("GPUEMS Project", &["json"])
            .pick_file()
        else {
            return;
        };
        self.open_project_path(&path);
    }

    fn save_project(&mut self, save_as: bool) {
        let target = if !save_as && let Some(p) = &self.project_path {
            p.clone()
        } else {
            let Some(p) = rfd::FileDialog::new()
                .set_file_name("project.gpuems.json")
                .add_filter("GPUEMS Project", &["json"])
                .save_file()
            else {
                return;
            };
            p
        };

        self.project.backend = self.backend;
        if self.schematic_ws.modified && self.project.schematic_file.is_none() {
            self.project.schematic_file = Some("schematic.json".into());
        }

        if let Err(e) = self.project.save(&target) {
            self.console
                .push(LogLevel::Error, format!("Failed to save project JSON: {e}"));
            return;
        }

        let script_rel = if self.active_script_rel.is_empty() {
            self.project.entry_script.clone()
        } else {
            self.active_script_rel.clone()
        };
        let script_path = self.project.resolve_relative(&target, &script_rel);
        if let Err(e) = fs::write(&script_path, &self.editor.source) {
            self.console
                .push(LogLevel::Error, format!("Failed to save Luau script: {e}"));
            return;
        }

        if let Some(sch_path) = self.project.resolve_schematic_path(&target)
            && let Ok(sch_json) = serde_json::to_string_pretty(&self.schematic_ws.schematic)
            && let Err(e) = fs::write(&sch_path, sch_json)
        {
            self.console.push(
                LogLevel::Error,
                format!("Failed to save schematic JSON: {e}"),
            );
            return;
        }

        self.editor.dirty = false;
        self.schematic_ws.modified = false;
        self.project_path = Some(target.clone());
        self.workspace.record_recent(&target);
        self.console.push(
            LogLevel::Info,
            format!("Saved project -> {}", target.display()),
        );
    }

    fn export_csx_xml(&mut self) {
        let Some(scene) = &self.active_scene else {
            self.console
                .push(LogLevel::Warn, "Compile a scene before exporting CSX XML.");
            return;
        };
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("simulation.xml")
            .add_filter("OpenEMS CSX XML", &["xml"])
            .save_file()
        else {
            return;
        };
        match gpuems_openems::export_csx_xml(scene, &path) {
            Ok(()) => self.console.push(
                LogLevel::Info,
                format!("Exported OpenEMS CSX XML -> {}", path.display()),
            ),
            Err(e) => self
                .console
                .push(LogLevel::Error, format!("CSX XML export failed: {e}")),
        }
    }

    fn export_snp(&mut self) {
        let Some(scene) = &self.active_scene else {
            self.console.push(
                LogLevel::Warn,
                "Compile a scene before exporting Touchstone .sNp.",
            );
            return;
        };
        let n_ports = scene.ports.len().max(1);
        let ext = format!("s{n_ports}p");
        let default_name = format!("sparam.{ext}");
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("Touchstone S-Parameters", &[ext.as_str(), "s2p", "s1p"])
            .save_file()
        else {
            return;
        };
        self.worker.send(WorkerCmd::ExportSnp(path));
    }

    fn export_fast_snp(&mut self, mat: &SParamMatrix) {
        let ext = mat.file_extension();
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!("schematic.{ext}"))
            .add_filter("Touchstone S-Parameters", &[ext.as_str(), "s2p", "s1p"])
            .save_file()
        {
            match mat.export_file(&path) {
                Ok(()) => self.console.push(
                    LogLevel::Info,
                    format!("Exported analytical Touchstone -> {}", path.display()),
                ),
                Err(e) => self
                    .console
                    .push(LogLevel::Error, format!("Touchstone export failed: {e}")),
            }
        }
    }

    fn export_vtr(&mut self) {
        if self.active_scene.is_none() {
            self.console
                .push(LogLevel::Warn, "Compile a scene before exporting VTR.");
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("efield.vtr")
            .add_filter("VTK RectilinearGrid", &["vtr"])
            .save_file()
        else {
            return;
        };
        self.worker.send(WorkerCmd::ExportVtr(path));
    }

    fn active_pcb_export_data(&mut self) -> Option<PcbExportData> {
        match self.mode {
            AppMode::Schematic => {
                let lay = self.schematic_ws.layout_preview();
                if lay.boxes.is_empty() {
                    self.console.push(
                        LogLevel::Warn,
                        "Add microstrip/antenna components in Schematic Mode before exporting PCB.",
                    );
                    return None;
                }
                Some(lay.to_pcb_export_data(
                    &self.schematic_ws.schematic.name,
                    self.schematic_ws.schematic.substrate.h_mm,
                ))
            }
            AppMode::Em3D | AppMode::Projects | AppMode::Synthesis => {
                let Some(scene) = self.active_scene.as_ref() else {
                    self.console.push(
                        LogLevel::Warn,
                        "Compile a 3D EM scene (or switch to Schematic Mode) before exporting PCB.",
                    );
                    return None;
                };
                match PcbExportData::from_scene(scene) {
                    Ok(data) => Some(data),
                    Err(e) => {
                        self.console
                            .push(LogLevel::Error, format!("PCB extraction failed: {e}"));
                        None
                    }
                }
            }
        }
    }

    fn export_kicad_pcb_dialog(&mut self) {
        let Some(data) = self.active_pcb_export_data() else {
            return;
        };
        self.export_kicad_pcb_data(&data);
    }

    fn export_kicad_pcb_data(&mut self, data: &PcbExportData) {
        let default_name = format!(
            "{}.kicad_pcb",
            data.name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                })
                .collect::<String>()
        );
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("KiCad PCB", &["kicad_pcb"])
            .save_file()
        {
            match export_kicad_pcb(data, &path) {
                Ok(()) => self.console.push(
                    LogLevel::Info,
                    format!(
                        "Exported KiCad PCB ({} F.Cu regions, {} vias, {} ports) -> {}",
                        data.top_copper.len(),
                        data.vias.len(),
                        data.ports.len(),
                        path.display()
                    ),
                ),
                Err(e) => self
                    .console
                    .push(LogLevel::Error, format!("KiCad PCB export failed: {e}")),
            }
        }
    }

    fn export_gerber_dialog(&mut self) {
        let Some(data) = self.active_pcb_export_data() else {
            return;
        };
        self.export_gerber_data(&data);
    }

    fn export_gerber_data(&mut self, data: &PcbExportData) {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Select Output Folder for RS-274X Gerber + Excellon Package")
            .pick_folder()
        {
            match export_gerber_package(data, &dir) {
                Ok(files) => self.console.push(
                    LogLevel::Info,
                    format!(
                        "Exported {} Gerber/Excellon CAM files ({} F.Cu regions, {} vias) -> {}",
                        files.len(),
                        data.top_copper.len(),
                        data.vias.len(),
                        dir.display()
                    ),
                ),
                Err(e) => self
                    .console
                    .push(LogLevel::Error, format!("Gerber export failed: {e}")),
            }
        }
    }

    fn drain_worker_events(&mut self) {
        // Coalesce queued Frame/SliceOnly events so only the freshest slice uploads per UI frame.
        let mut latest_frame = None;
        let mut latest_slice_only = None;

        while let Some(ev) = self.worker.try_recv() {
            match ev {
                WorkerEvent::Loaded {
                    info,
                    scene,
                    primitives,
                    dt,
                    auto_run,
                } => {
                    self.viewport
                        .set_scene_metadata(scene.grid.clone(), primitives);
                    self.viewport3d.set_scene(&scene);
                    self.active_scene = Some(*scene);
                    self.backend_info = Some(info);
                    self.dt_ps = dt * 1e12;
                    self.last_stats = None;
                    self.sparam_matrix = None;
                    self.farfield_pattern = None;
                    self.running = auto_run;
                    latest_frame = None;
                    latest_slice_only = None;
                }
                WorkerEvent::Frame { stats, slice } => {
                    latest_frame = Some((stats, slice));
                }
                WorkerEvent::SliceOnly(slice) => {
                    latest_slice_only = Some(slice);
                }
                WorkerEvent::SParamsReady(mat) => {
                    self.sparam_matrix = Some(mat);
                }
                WorkerEvent::FarFieldReady(pat) => {
                    self.viewport3d.set_farfield_pattern(&pat);
                    self.farfield_pattern = Some(pat);
                }
                WorkerEvent::Log(lvl, msg) => {
                    self.console.push(lvl, msg);
                }
                WorkerEvent::Finished => {
                    self.running = false;
                }
            }
        }

        if let Some((stats, slice)) = latest_frame {
            self.last_stats = Some(stats);
            self.viewport.update_slice(slice);
        } else if let Some(slice) = latest_slice_only {
            self.viewport.update_slice(slice);
        }
    }

    fn handle_schematic_action(&mut self, act: SchematicAction) {
        match act {
            SchematicAction::None => {}
            SchematicAction::CompileTo3dEm { luau_source, name } => {
                let fname = format!("{}.luau", name.to_ascii_lowercase().replace(' ', "_"));
                self.active_script_rel = fname.clone();
                self.editor.set_source(luau_source, fname);
                self.editor.dirty = true;
                self.mode = AppMode::Em3D;
                self.preview_tab = PreviewTab::View3D;
                self.compile_and_load(false);
            }
            SchematicAction::ExportFastSnp(mat) => {
                self.export_fast_snp(&mat);
            }
        }
    }

    fn top_toolbar(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("GPUEMS")
                            .color(ACCENT)
                            .family(egui::FontFamily::Name("bold".into()))
                            .size(14.5),
                    );
                    ui.separator();

                    // Compact menu dropdowns (zero topbar clutter)
                    let mut open_recent: Option<PathBuf> = None;
                    let mut do_open_dialog = false;
                    let mut do_save = false;
                    let mut do_save_as = false;
                    let mut do_new_project = false;

                    ui.menu_button("PROJECT", |ui| {
                        if ui.button("Projects Hub  [Ctrl+Shift+P]").clicked() {
                            self.mode = AppMode::Projects;
                            self.workspace.rescan();
                            ui.close();
                        }
                        if ui.button("New Blank Project...").clicked() {
                            do_new_project = true;
                            ui.close();
                        }
                        if ui.button("Open Project...  [Ctrl+O]").clicked() {
                            do_open_dialog = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Save Project  [Ctrl+S]").clicked() {
                            do_save = true;
                            ui.close();
                        }
                        if ui.button("Save Project As...  [Ctrl+Shift+S]").clicked() {
                            do_save_as = true;
                            ui.close();
                        }
                        if !self.workspace.recent_projects.is_empty() {
                            ui.separator();
                            ui.label(RichText::new("RECENT").color(TEXT_MUTED).small());
                            for p in self.workspace.recent_projects.iter().take(6) {
                                let lbl = p
                                    .parent()
                                    .and_then(|d| d.file_name())
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("project");
                                if ui
                                    .button(lbl)
                                    .on_hover_text(p.display().to_string())
                                    .clicked()
                                {
                                    open_recent = Some(p.clone());
                                    ui.close();
                                }
                            }
                        }
                    });

                    ui.menu_button("EDIT", |ui| match self.mode {
                        AppMode::Em3D => {
                            if ui
                                .add_enabled(
                                    self.editor.can_undo(),
                                    egui::Button::new("Undo  [Ctrl+Z]"),
                                )
                                .clicked()
                            {
                                self.editor.undo();
                                ui.close();
                            }
                            if ui
                                .add_enabled(
                                    self.editor.can_redo(),
                                    egui::Button::new("Redo  [Ctrl+Shift+Z]"),
                                )
                                .clicked()
                            {
                                self.editor.redo();
                                ui.close();
                            }
                            ui.separator();
                            if ui.button("Compile + Load  [Ctrl+Enter]").clicked() {
                                self.compile_and_load(true);
                                ui.close();
                            }
                        }
                        AppMode::Schematic => {
                            if ui
                                .add_enabled(
                                    self.schematic_ws.can_undo(),
                                    egui::Button::new("Undo  [Ctrl+Z]"),
                                )
                                .clicked()
                            {
                                self.schematic_ws.undo();
                                ui.close();
                            }
                            if ui
                                .add_enabled(
                                    self.schematic_ws.can_redo(),
                                    egui::Button::new("Redo  [Ctrl+Shift+Z]"),
                                )
                                .clicked()
                            {
                                self.schematic_ws.redo();
                                ui.close();
                            }
                            ui.separator();
                            if ui.button("Rotate Selected 90°  [R]").clicked() {
                                self.schematic_ws.rotate_selected();
                                ui.close();
                            }
                            if ui.button("Delete Selected  [Del]").clicked() {
                                self.schematic_ws.delete_selected();
                                ui.close();
                            }
                            if ui.button("Clear Schematic").clicked() {
                                self.schematic_ws.clear_schematic();
                                ui.close();
                            }
                        }
                        AppMode::Projects => {
                            if ui.button("Rescan Workspace Folders").clicked() {
                                self.workspace.rescan();
                                ui.close();
                            }
                        }
                        AppMode::Synthesis => {
                            if ui.button("Scan Active Luau ems.param()").clicked() {
                                self.synth_ws.sync_from_luau(&self.editor.source, true);
                                ui.close();
                            }
                        }
                    });

                    let mut backend_changed = false;
                    ui.menu_button(format!("SOLVER ({})", self.backend.label()), |ui| {
                        ui.label(RichText::new("COMPUTE BACKEND").color(TEXT_MUTED).small());
                        for b in BackendChoice::ALL {
                            if ui.selectable_label(self.backend == b, b.label()).clicked() {
                                if self.backend != b {
                                    self.backend = b;
                                    backend_changed = true;
                                }
                                ui.close();
                            }
                        }
                        ui.separator();
                        if ui.button("Sweep All Ports (Full S-Matrix)").clicked() {
                            self.mode = AppMode::Em3D;
                            self.preview_tab = PreviewTab::SParams;
                            self.running = true;
                            self.worker.send(WorkerCmd::SweepAllPorts {
                                backend: self.backend,
                            });
                            ui.close();
                        }
                        if ui.button("Compute NF2FF Far-Field").clicked() {
                            self.mode = AppMode::Em3D;
                            self.preview_tab = PreviewTab::FarField;
                            self.worker.send(WorkerCmd::ComputeFarField);
                            ui.close();
                        }
                        if ui.button("Refresh S-Parameters").clicked() {
                            self.mode = AppMode::Em3D;
                            self.preview_tab = PreviewTab::SParams;
                            self.worker.send(WorkerCmd::ComputeSParams);
                            ui.close();
                        }
                    });

                    let mut do_export_snp = false;
                    let mut do_export_csx = false;
                    let mut do_export_vtr = false;
                    let mut do_export_fast_snp = false;
                    let mut do_export_kicad = false;
                    let mut do_export_gerber = false;
                    ui.menu_button("EXPORT", |ui| {
                        if ui.button("3D EM Touchstone (.sNp)...").clicked() {
                            do_export_snp = true;
                            ui.close();
                        }
                        if ui.button("OpenEMS CSX XML (.xml)...").clicked() {
                            do_export_csx = true;
                            ui.close();
                        }
                        if ui.button("VTK Field Volume (.vtr)...").clicked() {
                            do_export_vtr = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("KiCad PCB (.kicad_pcb)...").clicked() {
                            do_export_kicad = true;
                            ui.close();
                        }
                        if ui.button("Gerber + Drill Package (Folder)...").clicked() {
                            do_export_gerber = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Schematic Analytical (.sNp)...").clicked() {
                            do_export_fast_snp = true;
                            ui.close();
                        }
                    });

                    if do_new_project {
                        self.mode = AppMode::Projects;
                        self.projects_hub
                            .open_new_project_form(self.workspace.workspace_dirs.first().cloned());
                    }
                    if do_open_dialog {
                        self.open_project_dialog();
                    }
                    if let Some(p) = open_recent {
                        self.open_project_path(&p);
                    }
                    if do_save {
                        self.save_project(false);
                    }
                    if do_save_as {
                        self.save_project(true);
                    }
                    if backend_changed {
                        self.running = false;
                        self.compile_and_load(false);
                    }
                    if do_export_snp {
                        self.export_snp();
                    }
                    if do_export_csx {
                        self.export_csx_xml();
                    }
                    if do_export_vtr {
                        self.export_vtr();
                    }
                    if do_export_fast_snp {
                        let mat = self.schematic_ws.fast_sparam().clone();
                        self.export_fast_snp(&mat);
                    }
                    if do_export_kicad {
                        self.export_kicad_pcb_dialog();
                    }
                    if do_export_gerber {
                        self.export_gerber_dialog();
                    }

                    ui.separator();

                    // Top-level mode switch
                    if accent_button(ui, "PROJECTS", self.mode == AppMode::Projects).clicked() {
                        self.mode = AppMode::Projects;
                        self.workspace.rescan();
                    }
                    if accent_button(ui, "SCHEMATIC", self.mode == AppMode::Schematic).clicked() {
                        self.mode = AppMode::Schematic;
                    }
                    if accent_button(ui, "3D EM", self.mode == AppMode::Em3D).clicked() {
                        self.mode = AppMode::Em3D;
                    }
                    if accent_button(ui, "SYNTHESIS", self.mode == AppMode::Synthesis).clicked() {
                        self.mode = AppMode::Synthesis;
                        self.synth_ws.sync_from_luau(&self.editor.source, false);
                    }

                    // Right-aligned compact transport only (telemetry lives in bottom status bar!)
                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| match self.mode {
                            AppMode::Em3D => {
                                if accent_button(ui, "RESET", false).clicked() {
                                    self.running = false;
                                    self.last_stats = None;
                                    self.worker.send(WorkerCmd::Reset);
                                }
                                if accent_button(ui, "STEP", false).clicked() {
                                    self.running = false;
                                    if self.scene_needs_gpu_compile {
                                        self.compile_and_load(false);
                                    }
                                    self.worker.send(WorkerCmd::StepOnce);
                                }
                                let run_label = if self.running { "PAUSE" } else { "RUN" };
                                if accent_button(ui, run_label, self.running).clicked() {
                                    if !self.running && self.scene_needs_gpu_compile {
                                        self.compile_and_load(true);
                                    } else {
                                        self.running = !self.running;
                                        self.worker.send(WorkerCmd::SetRunning(self.running));
                                    }
                                }
                            }
                            AppMode::Schematic => {
                                if accent_button(ui, "COMPILE -> 3D EM", true).clicked() {
                                    let act = self.schematic_ws.compile_action();
                                    self.handle_schematic_action(act);
                                }
                            }
                            AppMode::Projects => {
                                if accent_button(ui, "+ NEW PROJECT", false).clicked() {
                                    self.projects_hub.open_new_project_form(
                                        self.workspace.workspace_dirs.first().cloned(),
                                    );
                                }
                            }
                            AppMode::Synthesis => {
                                if self.synth_ws.running {
                                    if accent_button(ui, "STOP", false).clicked() {
                                        self.synth_ws.stop_run();
                                    }
                                    let lbl = if self.synth_ws.paused {
                                        "RESUME"
                                    } else {
                                        "PAUSE"
                                    };
                                    if accent_button(ui, lbl, self.synth_ws.paused).clicked() {
                                        self.synth_ws.toggle_pause();
                                    }
                                } else if accent_button(ui, "START SYNTH", true).clicked() {
                                    let proj_dir = self
                                        .project_path
                                        .as_deref()
                                        .and_then(Path::parent)
                                        .map(Path::to_path_buf);
                                    self.synth_ws.start_active_run(
                                        self.backend,
                                        &self.editor.source,
                                        proj_dir,
                                    );
                                }
                            }
                        },
                    );
                });
            });
    }

    fn bottom_status_bar(&self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let dirty_mark = if self.editor.dirty || self.schematic_ws.modified {
                        "*"
                    } else {
                        ""
                    };
                    let left_reserve = 330.0;
                    let left_w = (ui.available_width() - left_reserve).max(120.0);
                    let mut left_txt = format!("PROJECT: {}{}", self.project.name, dirty_mark);
                    if let Some(v) = self.project.variants.get(self.active_variant) {
                        left_txt.push_str(&format!("  [{}]", v.label));
                    }
                    if let Some(info) = &self.backend_info {
                        left_txt.push_str(&format!(
                            "  |  {}: {}",
                            self.backend.label(),
                            info.device_name
                        ));
                    }
                    ui.add_sized(
                        [left_w, 16.0],
                        egui::Label::new(RichText::new(&left_txt).color(ACCENT).small())
                            .truncate()
                            .halign(egui::Align::LEFT),
                    )
                    .on_hover_text(&left_txt);

                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| match self.mode {
                            AppMode::Em3D => {
                                if let Some(st) = &self.last_stats {
                                    let speed = if st.mcells_per_sec >= 1000.0 {
                                        format!("{:.2} GC/s", st.mcells_per_sec / 1000.0)
                                    } else {
                                        format!("{:.1} MC/s", st.mcells_per_sec)
                                    };
                                    ui.label(RichText::new(speed).color(OK).small());
                                    ui.label(
                                        RichText::new(format!(
                                            "STEP {:>5} | {:>6.2} ns | {:>5.1} dB",
                                            st.step,
                                            st.sim_time_s * 1e9,
                                            st.energy_db,
                                        ))
                                        .color(TEXT)
                                        .small(),
                                    );
                                } else {
                                    ui.label(
                                        RichText::new(format!("READY | dt={:.3} ps", self.dt_ps))
                                            .color(TEXT_MUTED)
                                            .small(),
                                    );
                                }
                            }
                            AppMode::Schematic => {
                                ui.label(
                                    RichText::new(self.schematic_ws.status_summary())
                                        .color(OK)
                                        .small(),
                                );
                            }
                            AppMode::Projects => {
                                ui.label(
                                    RichText::new(format!(
                                        "{} workspace projects | {} folders",
                                        self.workspace.cards.len(),
                                        self.workspace.workspace_dirs.len()
                                    ))
                                    .color(TEXT_MUTED)
                                    .small(),
                                );
                            }
                            AppMode::Synthesis => {
                                ui.label(
                                    RichText::new(self.synth_ws.status_summary())
                                        .color(if self.synth_ws.running {
                                            OK
                                        } else {
                                            TEXT_MUTED
                                        })
                                        .small(),
                                );
                            }
                        },
                    );
                });
            });
    }
}

impl eframe::App for GpuemsApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain_worker_events();
        self.drain_preview_events();
        self.synth_ws.drain_events();
        self.sync_live_telemetry();

        // Global shortcuts (most-specific Shift combos checked first)
        let (ctrl_shift_s, ctrl_s, ctrl_o, ctrl_shift_p, ctrl_enter) = ui.input_mut(|i| {
            let save_as = i.consume_key(
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                egui::Key::S,
            );
            let save = !save_as && i.consume_key(egui::Modifiers::COMMAND, egui::Key::S);
            let open = i.consume_key(egui::Modifiers::COMMAND, egui::Key::O);
            let hub = i.consume_key(
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                egui::Key::P,
            );
            let run = i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter);
            (save_as, save, open, hub, run)
        });
        if ctrl_shift_s {
            self.save_project(true);
        } else if ctrl_s {
            self.save_project(false);
        }
        if ctrl_o {
            self.open_project_dialog();
        }
        if ctrl_shift_p {
            self.mode = AppMode::Projects;
            self.workspace.rescan();
        }
        if ctrl_enter && self.mode == AppMode::Em3D {
            self.compile_and_load(true);
        }

        // Top Toolbar (Menus + Modes + Compact Transport)
        egui::Panel::top("top_toolbar")
            .frame(Frame::new().fill(BG).inner_margin(Margin::ZERO))
            .show(ui, |ui| {
                self.top_toolbar(ui);
            });

        // Dedicated Bottom Status Bar (Active Project + Solver Telemetry — never clips topbar)
        egui::Panel::bottom("bottom_status_bar")
            .frame(Frame::new().fill(BG_DARK).inner_margin(Margin::ZERO))
            .show(ui, |ui| {
                self.bottom_status_bar(ui);
            });

        // Active Full-Screen Mode
        match self.mode {
            AppMode::Projects => {
                let act = self.projects_hub.ui(
                    ui,
                    &mut self.workspace,
                    self.project_path.as_deref(),
                    self.backend,
                );
                match act {
                    ProjectHubAction::None => {}
                    ProjectHubAction::OpenProject(path) => self.open_project_path(&path),
                    ProjectHubAction::OpenProjectDialog => self.open_project_dialog(),
                    ProjectHubAction::CreateBlankProject {
                        parent_dir,
                        name,
                        default_mode,
                        backend,
                    } => {
                        match self.workspace.create_blank_project(
                            &parent_dir,
                            &name,
                            default_mode,
                            backend,
                        ) {
                            Ok(path) => self.open_project_path(&path),
                            Err(e) => self.console.push(LogLevel::Error, e),
                        }
                    }
                    ProjectHubAction::DuplicateProject(src) => {
                        match self.workspace.duplicate_project(&src) {
                            Ok(copy_path) => self.console.push(
                                LogLevel::Info,
                                format!("Duplicated project -> {}", copy_path.display()),
                            ),
                            Err(e) => self.console.push(LogLevel::Error, e),
                        }
                    }
                }
            }
            AppMode::Schematic => {
                let act = self.schematic_ws.ui(ui);
                self.handle_schematic_action(act);
            }
            AppMode::Synthesis => {
                let proj_dir = self
                    .project_path
                    .as_deref()
                    .and_then(Path::parent)
                    .map(Path::to_path_buf);
                let act = self
                    .synth_ws
                    .ui(ui, self.backend, &self.editor.source, proj_dir);
                match act {
                    SynthAction::None => {}
                    SynthAction::ApplyTo3dEm { luau_source, name } => {
                        self.editor.set_source(luau_source, format!("{name}.luau"));
                        self.editor.dirty = true;
                        self.mode = AppMode::Em3D;
                        self.preview_tab = PreviewTab::View3D;
                        self.compile_and_load(false);
                    }
                    SynthAction::ExportKicad(pcb) => self.export_kicad_pcb_data(&pcb),
                    SynthAction::ExportGerber(pcb) => self.export_gerber_data(&pcb),
                }
            }
            AppMode::Em3D => {
                // Left Pane: Luau Script Editor
                let mut reload_triggered = false;
                let mut switch_var = None;
                let variants = self.project.variants.clone();
                let active_var = self.active_variant;
                egui::Panel::left("left_editor")
                    .resizable(true)
                    .default_size(500.0)
                    .min_size(280.0)
                    .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
                    .show(ui, |ui| {
                        let (reload, picked) = self.editor.ui(ui, &variants, active_var);
                        reload_triggered = reload;
                        switch_var = picked;
                    });
                if let Some(idx) = switch_var {
                    self.switch_variant(idx);
                } else if reload_triggered {
                    self.compile_and_load(true);
                } else {
                    self.tick_live_preview(ui.ctx());
                }

                // Right Pane: Top = wgpu Simulation Preview, Bottom = Console
                egui::CentralPanel::default()
                    .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
                    .show(ui, |ui| {
                        egui::Panel::bottom("right_console")
                            .resizable(true)
                            .default_size(200.0)
                            .min_size(100.0)
                            .frame(Frame::new().fill(BG).inner_margin(Margin::ZERO))
                            .show(ui, |ui| {
                                self.console.ui(ui);
                            });

                        egui::CentralPanel::default()
                            .frame(Frame::new().fill(BG).inner_margin(Margin::ZERO))
                            .show(ui, |ui| {
                                // Preview tab switcher strip
                                Frame::new()
                                    .fill(BG)
                                    .stroke(Stroke::new(1.0, BORDER))
                                    .corner_radius(CornerRadius::ZERO)
                                    .inner_margin(Margin::symmetric(8, 3))
                                    .show(ui, |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            if accent_button(
                                                ui,
                                                "2D SLICE",
                                                self.preview_tab == PreviewTab::Slice2D,
                                            )
                                            .clicked()
                                            {
                                                self.preview_tab = PreviewTab::Slice2D;
                                            }
                                            if accent_button(
                                                ui,
                                                "3D VIEW",
                                                self.preview_tab == PreviewTab::View3D,
                                            )
                                            .clicked()
                                            {
                                                self.preview_tab = PreviewTab::View3D;
                                            }
                                            if accent_button(
                                                ui,
                                                "FAR-FIELD",
                                                self.preview_tab == PreviewTab::FarField,
                                            )
                                            .clicked()
                                            {
                                                self.preview_tab = PreviewTab::FarField;
                                                self.worker.send(WorkerCmd::ComputeFarField);
                                            }
                                            if accent_button(
                                                ui,
                                                "S-PARAMS / SMITH",
                                                self.preview_tab == PreviewTab::SParams,
                                            )
                                            .clicked()
                                            {
                                                self.preview_tab = PreviewTab::SParams;
                                                self.worker.send(WorkerCmd::ComputeSParams);
                                            }
                                            if self.preview_tab == PreviewTab::FarField
                                                && accent_button(ui, "COMPUTE NF2FF", false)
                                                    .clicked()
                                            {
                                                self.worker.send(WorkerCmd::ComputeFarField);
                                            }
                                            if self.preview_tab == PreviewTab::SParams
                                                && accent_button(ui, "REFRESH S(f)", false)
                                                    .clicked()
                                            {
                                                self.worker.send(WorkerCmd::ComputeSParams);
                                            }
                                            ui.separator();
                                            let live_lbl = if self.preview_in_flight {
                                                "LIVE 3D..."
                                            } else {
                                                "LIVE 3D"
                                            };
                                            if accent_button(ui, live_lbl, self.auto_preview)
                                                .on_hover_text("Automatically update 3D geometry preview as you edit Luau")
                                                .clicked()
                                            {
                                                self.auto_preview = !self.auto_preview;
                                                if self.auto_preview && !self.running {
                                                    self.dispatch_preview();
                                                }
                                            }
                                        });
                                    });

                                match self.preview_tab {
                                    PreviewTab::Slice2D => {
                                        if self.viewport.ui(ui) {
                                            self.worker.send(WorkerCmd::SetSlice {
                                                plane: self.viewport.plane,
                                                index: self.viewport.slice_index,
                                                quantity: self.viewport.quantity,
                                            });
                                        }
                                    }
                                    PreviewTab::View3D => {
                                        let changed = self.viewport3d.ui(
                                            ui,
                                            &mut self.viewport.plane,
                                            &mut self.viewport.slice_index,
                                            &mut self.viewport.quantity,
                                            self.viewport.colormap,
                                            self.viewport.log_scale,
                                            self.viewport.db_floor,
                                            self.viewport.peak_display_scale,
                                            self.viewport.slice_data.as_ref(),
                                        );
                                        if changed {
                                            self.worker.send(WorkerCmd::SetSlice {
                                                plane: self.viewport.plane,
                                                index: self.viewport.slice_index,
                                                quantity: self.viewport.quantity,
                                            });
                                        }
                                    }
                                    PreviewTab::FarField => {
                                        farfield_polar_ui(ui, self.farfield_pattern.as_ref());
                                    }
                                    PreviewTab::SParams => {
                                        self.sparam_plot.ui(
                                            ui,
                                            self.sparam_matrix.as_ref(),
                                            "3D EM S-PARAMETERS",
                                        );
                                    }
                                }
                            });
                    });
            }
        }
    }
}
