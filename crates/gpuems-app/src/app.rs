use std::fs;
use std::path::PathBuf;

use eframe::egui::{self, CornerRadius, Frame, Margin, RichText, Stroke};
use gpuems_core::{BackendChoice, ProjectFile, SceneSpec};
use gpuems_gpu::{BackendInfo, FarFieldPattern, StepStats};
use gpuems_lua::{PRESETS, eval_scene_named};

use crate::console::{ConsolePanel, LogLevel};
use crate::editor::LuauEditor;
use crate::plots::{SParamPlotView, farfield_polar_ui};
use crate::schematic_ui::{SchematicAction, SchematicWorkspace};
use crate::theme::{ACCENT, BG, BORDER, OK, TEXT, TEXT_MUTED, accent_button, apply_theme};
use crate::viewport::{FieldSliceGpuState, FieldViewport};
use crate::viewport3d::{Scene3DGpuState, Viewport3D};
use crate::worker::{SolverWorker, WorkerCmd, WorkerEvent};
use gpuems_openems::SParamMatrix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Em3D,
    Schematic,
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
    project: ProjectFile,
    project_path: Option<PathBuf>,
    selected_preset: usize,
    backend: BackendChoice,
    running: bool,
    preview_tab: PreviewTab,

    schematic_ws: SchematicWorkspace,
    editor: LuauEditor,
    viewport: FieldViewport,
    viewport3d: Viewport3D,
    sparam_plot: SParamPlotView,
    sparam_matrix: Option<SParamMatrix>,
    farfield_pattern: Option<FarFieldPattern>,
    console: ConsolePanel,
    worker: SolverWorker,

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

        let initial_preset = PRESETS[0];
        let mut console = ConsolePanel::default();
        console.push(
            LogLevel::Info,
            "GPUEMS v0.1.0 initialized (Apache-2.0 | CubeCL CUDA/WGPU + Luau + OpenEMS Interop)",
        );

        let worker = SolverWorker::spawn(cc.egui_ctx.clone());
        let project = ProjectFile::new(initial_preset.label, format!("{}.luau", initial_preset.id));

        let mut app = Self {
            mode: AppMode::Em3D,
            project,
            project_path: None,
            selected_preset: 0,
            backend: BackendChoice::Cuda,
            running: false,
            preview_tab: PreviewTab::Slice2D,
            schematic_ws: SchematicWorkspace::default(),
            editor: LuauEditor::new(
                initial_preset.source.to_owned(),
                format!("{}.luau", initial_preset.id),
            ),
            viewport: FieldViewport::default(),
            viewport3d: Viewport3D::default(),
            sparam_plot: SParamPlotView::default(),
            sparam_matrix: None,
            farfield_pattern: None,
            console,
            worker,
            active_scene: None,
            backend_info: None,
            last_stats: None,
            dt_ps: 0.0,
        };

        // Compile and load default preset on startup so the user can hit RUN immediately.
        app.compile_and_load(false);
        app
    }

    fn compile_and_load(&mut self, auto_run: bool) {
        self.editor.clear_error();
        match eval_scene_named(&self.editor.source, &self.editor.file_label) {
            Ok(eval) => {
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

    fn load_preset(&mut self, idx: usize) {
        self.selected_preset = idx;
        let preset = PRESETS[idx];
        self.project = ProjectFile::new(preset.label, format!("{}.luau", preset.id));
        self.project.backend = self.backend;
        self.project_path = None;
        self.editor
            .set_source(preset.source.to_owned(), format!("{}.luau", preset.id));
        self.running = false;
        self.compile_and_load(false);
    }

    fn open_project_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("GPUEMS Project", &["json"])
            .pick_file()
        else {
            return;
        };
        match ProjectFile::load(&path) {
            Ok(proj) => {
                let script_path = proj.resolve_script_path(&path);
                match fs::read_to_string(&script_path) {
                    Ok(src) => {
                        self.backend = proj.backend;
                        self.editor.set_source(src, proj.entry_script.clone());
                        self.console.push(
                            LogLevel::Info,
                            format!("Opened project '{}' ({})", proj.name, path.display()),
                        );
                        self.project = proj;
                        self.project_path = Some(path);
                        self.compile_and_load(false);
                    }
                    Err(e) => self.console.push(
                        LogLevel::Error,
                        format!("Failed to read entry script {}: {e}", script_path.display()),
                    ),
                }
            }
            Err(e) => self.console.push(
                LogLevel::Error,
                format!("Failed to load project {}: {e}", path.display()),
            ),
        }
    }

    fn save_project(&mut self) {
        let target = if let Some(p) = &self.project_path {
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
        if let Err(e) = self.project.save(&target) {
            self.console
                .push(LogLevel::Error, format!("Failed to save project JSON: {e}"));
            return;
        }
        let script_path = self.project.resolve_script_path(&target);
        if let Err(e) = fs::write(&script_path, &self.editor.source) {
            self.console
                .push(LogLevel::Error, format!("Failed to save Luau script: {e}"));
            return;
        }
        self.editor.dirty = false;
        self.project_path = Some(target.clone());
        self.console.push(
            LogLevel::Info,
            format!(
                "Saved project -> {} and {}",
                target.display(),
                script_path.display()
            ),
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

    fn drain_worker_events(&mut self) {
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
                }
                WorkerEvent::Frame { stats, slice } => {
                    self.last_stats = Some(stats);
                    self.viewport.update_slice(slice);
                }
                WorkerEvent::SliceOnly(slice) => {
                    self.viewport.update_slice(slice);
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
    }

    fn top_toolbar(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("GPUEMS")
                            .color(ACCENT)
                            .family(egui::FontFamily::Name("bold".into()))
                            .size(15.0),
                    );
                    ui.separator();

                    // Top-level mode switch: [SCHEMATIC MODE | 3D EM MODE]
                    if accent_button(ui, "SCHEMATIC MODE", self.mode == AppMode::Schematic)
                        .clicked()
                    {
                        self.mode = AppMode::Schematic;
                    }
                    if accent_button(ui, "3D EM MODE", self.mode == AppMode::Em3D).clicked() {
                        self.mode = AppMode::Em3D;
                    }
                    ui.separator();

                    if self.mode == AppMode::Schematic {
                        ui.label(
                            RichText::new("QUCS-STYLE RF EDITOR  |  LIVE <2ms ANALYTICAL PREVIEW  |  1-CLICK COMPILE TO LUAU & CUDA")
                                .color(TEXT_MUTED)
                                .small(),
                        );
                        return;
                    }

                    if accent_button(ui, "OPEN", false).clicked() {
                        self.open_project_dialog();
                    }
                    if accent_button(ui, "SAVE", false).clicked() {
                        self.save_project();
                    }

                    ui.separator();

                    // Preset switcher
                    let current_preset_label = PRESETS[self.selected_preset].label;
                    egui::ComboBox::from_id_salt("preset_combo")
                        .selected_text(current_preset_label)
                        .width(230.0)
                        .show_ui(ui, |ui| {
                            for (idx, preset) in PRESETS.iter().enumerate() {
                                if ui
                                    .selectable_label(self.selected_preset == idx, preset.label)
                                    .clicked()
                                {
                                    self.load_preset(idx);
                                }
                            }
                        });

                    // Backend switcher
                    let prev_backend = self.backend;
                    egui::ComboBox::from_id_salt("backend_combo")
                        .selected_text(format!("BACKEND: {}", self.backend.label()))
                        .width(120.0)
                        .show_ui(ui, |ui| {
                            for b in BackendChoice::ALL {
                                ui.selectable_value(&mut self.backend, b, b.label());
                            }
                        });
                    if self.backend != prev_backend {
                        self.running = false;
                        self.compile_and_load(false);
                    }

                    ui.separator();

                    // Run / Pause / Step / Reset
                    let run_label = if self.running { "PAUSE" } else { "RUN" };
                    if accent_button(ui, run_label, self.running).clicked() {
                        self.running = !self.running;
                        self.worker.send(WorkerCmd::SetRunning(self.running));
                    }
                    if accent_button(ui, "STEP", false).clicked() {
                        self.running = false;
                        self.worker.send(WorkerCmd::StepOnce);
                    }
                    if accent_button(ui, "RESET", false).clicked() {
                        self.running = false;
                        self.last_stats = None;
                        self.worker.send(WorkerCmd::Reset);
                    }

                    ui.separator();

                    if accent_button(ui, "SWEEP PORTS", false).clicked() {
                        self.running = true;
                        self.worker.send(WorkerCmd::SweepAllPorts {
                            backend: self.backend,
                        });
                    }
                    if accent_button(ui, "EXPORT .sNp", false).clicked() {
                        self.export_snp();
                    }
                    if accent_button(ui, "EXPORT CSX", false).clicked() {
                        self.export_csx_xml();
                    }
                    if accent_button(ui, "EXPORT VTR", false).clicked() {
                        self.export_vtr();
                    }

                    // Live telemetry on right
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(st) = &self.last_stats {
                            let speed = if st.mcells_per_sec >= 1000.0 {
                                format!("{:.2} GC/s", st.mcells_per_sec / 1000.0)
                            } else {
                                format!("{:.1} MC/s", st.mcells_per_sec)
                            };
                            ui.label(RichText::new(speed).color(OK));
                            ui.label(
                                RichText::new(format!(
                                    "STEP {:>5} | {:>6.2} ns | {:>5.1} dB",
                                    st.step,
                                    st.sim_time_s * 1e9,
                                    st.energy_db,
                                ))
                                .color(TEXT),
                            );
                        } else if let Some(info) = &self.backend_info {
                            ui.label(
                                RichText::new(format!(
                                    "READY | {} | dt={:.2} ps",
                                    info.device_name, self.dt_ps
                                ))
                                .color(TEXT_MUTED),
                            );
                        }
                    });
                });
            });
    }
}

impl eframe::App for GpuemsApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain_worker_events();

        // Global keyboard shortcuts (Ctrl+Enter = Compile & Run, Ctrl+S = Save)
        let (ctrl_enter, ctrl_s) = ui.input(|i| {
            (
                i.modifiers.command && i.key_pressed(egui::Key::Enter),
                i.modifiers.command && i.key_pressed(egui::Key::S),
            )
        });
        if ctrl_enter {
            self.compile_and_load(true);
        }
        if ctrl_s {
            self.save_project();
        }

        // Top Toolbar
        egui::Panel::top("top_toolbar")
            .frame(Frame::new().fill(BG).inner_margin(Margin::ZERO))
            .show(ui, |ui| {
                self.top_toolbar(ui);
            });

        // Full-screen SCHEMATIC MODE when selected in top bar
        if self.mode == AppMode::Schematic {
            match self.schematic_ws.ui(ui) {
                SchematicAction::None => {}
                SchematicAction::CompileTo3dEm { luau_source, name } => {
                    let fname = format!("{}.luau", name.to_ascii_lowercase().replace(' ', "_"));
                    self.editor.set_source(luau_source, fname);
                    self.mode = AppMode::Em3D;
                    self.preview_tab = PreviewTab::View3D;
                    self.compile_and_load(false);
                }
                SchematicAction::ExportFastSnp(mat) => {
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
            }
            return;
        }

        // Left Pane: Luau Script Editor
        let mut reload_triggered = false;
        egui::Panel::left("left_editor")
            .resizable(true)
            .default_size(520.0)
            .min_size(280.0)
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                reload_triggered = self.editor.ui(ui);
            });
        if reload_triggered {
            self.compile_and_load(true);
        }

        // Right Pane: Top = wgpu Simulation Preview, Bottom = Console
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                egui::Panel::bottom("right_console")
                    .resizable(true)
                    .default_size(210.0)
                    .min_size(110.0)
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
                                ui.horizontal(|ui| {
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
                                        && accent_button(ui, "COMPUTE NF2FF", false).clicked()
                                    {
                                        self.worker.send(WorkerCmd::ComputeFarField);
                                    }
                                    if self.preview_tab == PreviewTab::SParams
                                        && accent_button(ui, "REFRESH S(f)", false).clicked()
                                    {
                                        self.worker.send(WorkerCmd::ComputeSParams);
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
