//! Interactive `SYNTHESIS` desktop workspace (`#212121` / `#ffab40` / `0px` corners / IBM Plex Mono).
//!
//! Two unified modes accelerated by GPUEMS's CUDA/WGPU FDTD solver:
//! 1. **ML SYNTHESIS (In-House Generalized ML + FDTD Loopback)**:
//!    - Instant 1-shot planar antenna generation (`32x32` copper grid) from a generalized `.gpuml`
//!      model blob in `<50 ms`.
//!    - Closed-loop FDTD Loopback with uncertainty-guided UCB acquisition and live Test-Time Online
//!      Adaptation (bounded strictly within the 2 GB RAM cap).
//! 2. **PARAMETRIC LUAU (Evolutionary `ems.param` Tuning)**:
//!    - Differential Evolution (`DE/current-to-best/1/bin`) & Diagonal CMA-ES over user-authored
//!      `ems.param(...)` Luau scripts.

use std::collections::HashMap;
use std::path::PathBuf;

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use gpuems_core::BackendChoice;
use gpuems_evo::{
    BandTarget, CandidateRecord, EvoCheckpoint, EvoConfig, FitnessGoal, GenerationStats,
    ParamBound, ParametricAlgo, update_hall_of_fame,
};
use gpuems_gpu::FarFieldPattern;
use gpuems_lua::eval_scene_named;
use gpuems_ml::{
    BlobPrecision, MlCandidateRecord, MlIterationStats, MlSynthConfig, PlanarAntennaSpec,
    SymmetryMode, update_ml_hall_of_fame,
};
use gpuems_openems::{PcbExportData, SParamMatrix};

use crate::plots::{SParamPlotView, farfield_polar_ui};
use crate::synth_worker::{SynthCmd, SynthEvent, SynthWorker};
use crate::theme::{
    ACCENT, ACCENT_DARK, BG, BG_DARK, BG_ELEVATED, BORDER, ERR, OK, TEXT, TEXT_MUTED, accent_button,
};

/// Active synthesis paradigm inside the `SYNTHESIS` tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynthMode {
    /// In-house generalized ML antenna synthesizer + FDTD test-time loopback.
    MlLoopback,
    /// Luau-based parametric optimization (`ems.param(...)` with DE / CMA-ES).
    ParametricLuau,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SynthInspectorTab {
    Convergence,
    SParams,
    FarField,
    Copper2D,
}

/// Actions bubbled up to `GpuemsApp` from the `SYNTHESIS` workspace.
pub enum SynthAction {
    None,
    ApplyTo3dEm { luau_source: String, name: String },
    ExportKicad(PcbExportData),
    ExportGerber(PcbExportData),
}

pub struct SynthWorkspace {
    pub mode: SynthMode,
    pub ml_config: MlSynthConfig,
    pub param_config: EvoConfig,
    worker: SynthWorker,
    pub running: bool,
    pub paused: bool,
    pub status_line: String,
    last_error: Option<String>,

    // --- ML Model & Loopback State ---
    model_banner: String,
    model_name: String,
    model_params: usize,
    model_trained_samples: usize,
    model_val_mae_db: f32,
    ram_mb: f64,
    max_ram_mb: f64,
    ml_iter: usize,
    ml_max_iters: usize,
    ml_history: Vec<MlIterationStats>,
    ml_hof: Vec<MlCandidateRecord>,
    ml_records: Vec<MlCandidateRecord>,
    ml_selected_id: Option<usize>,
    ml_auto_follow: bool,
    ml_cached: HashMap<usize, (Option<SParamMatrix>, Option<FarFieldPattern>)>,
    show_prob_heatmap: bool,

    // --- Parametric Luau State ---
    param_gen: usize,
    param_cand: usize,
    param_pop: usize,
    param_history: Vec<GenerationStats>,
    param_hof: Vec<CandidateRecord>,
    param_records: Vec<CandidateRecord>,
    param_selected_id: Option<usize>,
    param_auto_follow: bool,
    param_cached: HashMap<usize, (Option<SParamMatrix>, Option<FarFieldPattern>)>,

    inspector_tab: SynthInspectorTab,
    plot_view: SParamPlotView,
    synced_luau_hash: u64,
}

impl SynthWorkspace {
    pub fn new(ctx: egui::Context) -> Self {
        let ml_config = MlSynthConfig::default();
        let model_banner = if let Some(p) = &ml_config.model_blob_path {
            format!("Blob ready: {}", p.display())
        } else {
            "Fresh 32x32 in-RAM model (load a .gpuml blob or start live loopback)".into()
        };
        let max_ram_mb = ml_config.max_ram_mb as f64;
        Self {
            mode: SynthMode::MlLoopback,
            ml_config,
            param_config: EvoConfig::default(),
            worker: SynthWorker::spawn(ctx),
            running: false,
            paused: false,
            status_line: "READY — click 1-SHOT INSTANT or START ML LOOPBACK".into(),
            last_error: None,
            model_banner,
            model_name: "fresh_32x32_online".into(),
            model_params: 0,
            model_trained_samples: 0,
            model_val_mae_db: 0.0,
            ram_mb: 0.0,
            max_ram_mb,
            ml_iter: 0,
            ml_max_iters: 24,
            ml_history: Vec::new(),
            ml_hof: Vec::new(),
            ml_records: Vec::new(),
            ml_selected_id: None,
            ml_auto_follow: true,
            ml_cached: HashMap::new(),
            show_prob_heatmap: false,
            param_gen: 0,
            param_cand: 0,
            param_pop: 12,
            param_history: Vec::new(),
            param_hof: Vec::new(),
            param_records: Vec::new(),
            param_selected_id: None,
            param_auto_follow: true,
            param_cached: HashMap::new(),
            inspector_tab: SynthInspectorTab::Convergence,
            plot_view: SParamPlotView::default(),
            synced_luau_hash: 0,
        }
    }

    /// Sync tunable `ems.param(...)` declarations from the active 3D EM Luau editor script.
    pub fn sync_from_luau(&mut self, source: &str, force: bool) {
        let h = hash_str(source);
        if !force && h == self.synced_luau_hash {
            return;
        }
        self.synced_luau_hash = h;
        self.param_config.luau_source = source.to_owned();
        if let Ok(eval) = eval_scene_named(source, "synth_scan.luau") {
            let old_locks: HashMap<String, (f64, f64, bool)> = self
                .param_config
                .bounds
                .iter()
                .map(|b| (b.name.clone(), (b.min, b.max, b.locked)))
                .collect();
            self.param_config.bounds = eval
                .params
                .iter()
                .map(|d| {
                    let mut b = ParamBound::from_decl(d);
                    if !force
                        && let Some(&(lo, hi, locked)) = old_locks.get(&b.name)
                        && lo < hi
                    {
                        b.min = lo;
                        b.max = hi;
                        b.locked = locked;
                    }
                    b
                })
                .collect();
            if let gpuems_core::ExcitationSpec::Gaussian { f0, .. } = eval.scene.excitation
                && f0 > 1e7
                && self.param_hof.is_empty()
            {
                self.param_config.goal = FitnessGoal::for_center_ghz(f0 * 1e-9);
            }
        }
    }

    pub fn drain_events(&mut self) {
        while let Some(ev) = self.worker.try_recv() {
            match ev {
                SynthEvent::MlModelLoaded {
                    note,
                    model_name,
                    grid_res,
                    total_params,
                    trained_samples,
                    val_s11_mae_db,
                    ram_mb,
                    max_ram_mb,
                } => {
                    self.model_banner = note;
                    self.model_name = model_name;
                    self.ml_config.spec.grid_res = grid_res;
                    self.model_params = total_params;
                    self.model_trained_samples = trained_samples;
                    self.model_val_mae_db = val_s11_mae_db;
                    self.ram_mb = ram_mb;
                    self.max_ram_mb = max_ram_mb;
                }
                SynthEvent::MlProgress {
                    iteration,
                    max_iterations,
                    status,
                    ram_mb,
                } => {
                    self.ml_iter = iteration;
                    self.ml_max_iters = max_iterations;
                    self.status_line = status;
                    self.ram_mb = ram_mb;
                }
                SynthEvent::MlInstantBatch {
                    records,
                    elapsed_ms,
                    ram_mb,
                } => {
                    self.ram_mb = ram_mb;
                    self.ml_hof.clear();
                    self.ml_records.clear();
                    self.ml_cached.clear();
                    for rec in records {
                        self.ingest_ml_candidate(rec, None, None);
                    }
                    self.status_line = format!(
                        "1-Shot ML Synthesis: {} proposals in {elapsed_ms:.1} ms",
                        self.ml_records.len()
                    );
                }
                SynthEvent::MlCandidateEvaluated {
                    record,
                    sparam,
                    farfield,
                    stats,
                } => {
                    self.ram_mb = stats.ram_mb;
                    self.model_val_mae_db = stats.surrogate_s11_mae_db;
                    self.ml_history.push(stats);
                    self.ingest_ml_candidate(*record, sparam, farfield);
                }
                SynthEvent::MlFineVerified {
                    record,
                    sparam,
                    farfield,
                } => {
                    let id = record.id;
                    self.ml_cached.insert(id, (sparam, farfield));
                    if let Some(slot) = self.ml_hof.iter_mut().find(|r| r.id == id) {
                        *slot = (*record).clone();
                    }
                    if let Some(slot) = self.ml_records.iter_mut().find(|r| r.id == id) {
                        *slot = (*record).clone();
                    }
                    self.ml_hof.sort_by(|a, b| {
                        b.fdtd_verified
                            .cmp(&a.fdtd_verified)
                            .then_with(|| b.metrics.fitness.total_cmp(&a.metrics.fitness))
                    });
                    if self.ml_auto_follow {
                        self.ml_selected_id = self.ml_hof.first().map(|r| r.id);
                    } else {
                        self.ml_selected_id = Some(id);
                    }
                    self.status_line = format!(
                        "Fine-verified ML #{id}: S11={:.2} dB | Gain={:.2} dBi",
                        record.metrics.worst_inband_s11_db, record.metrics.target_dbi
                    );
                }
                SynthEvent::MlBlobSaved { path, size_mb } => {
                    self.ml_config.model_blob_path = Some(path.clone());
                    self.model_banner =
                        format!("Saved .gpuml blob ({size_mb:.2} MB) -> {}", path.display());
                    self.status_line = format!("Saved adapted .gpuml ({size_mb:.2} MB)");
                }
                SynthEvent::ParamProgress {
                    generation,
                    candidate_idx,
                    pop_size,
                    status,
                } => {
                    self.param_gen = generation;
                    self.param_cand = candidate_idx;
                    self.param_pop = pop_size;
                    self.status_line = status;
                }
                SynthEvent::ParamCandidateEvaluated {
                    record,
                    sparam,
                    farfield,
                } => {
                    self.ingest_param_candidate(*record, sparam, farfield);
                }
                SynthEvent::ParamGenerationComplete { stats } => {
                    self.param_history.push(stats);
                    if self.param_auto_follow
                        && let Some(best) = self.param_hof.first()
                    {
                        self.param_selected_id = Some(best.id);
                    }
                }
                SynthEvent::ParamFineVerified {
                    record,
                    sparam,
                    farfield,
                } => {
                    let id = record.id;
                    self.param_cached.insert(id, (sparam, farfield));
                    if let Some(slot) = self.param_hof.iter_mut().find(|r| r.id == id) {
                        *slot = (*record).clone();
                    }
                    if let Some(slot) = self.param_records.iter_mut().find(|r| r.id == id) {
                        *slot = (*record).clone();
                    }
                    self.param_hof
                        .sort_by(|a, b| b.metrics.fitness.total_cmp(&a.metrics.fitness));
                    if self.param_auto_follow {
                        self.param_selected_id = self.param_hof.first().map(|r| r.id);
                    } else {
                        self.param_selected_id = Some(id);
                    }
                    self.status_line = format!(
                        "Fine-verified #{id}: S11={:.2} dB | Gain={:.2} dBi",
                        record.metrics.worst_inband_s11_db, record.metrics.target_dbi
                    );
                }
                SynthEvent::Finished { reason } => {
                    self.running = false;
                    self.paused = false;
                    self.status_line = reason;
                }
                SynthEvent::Error(msg) => {
                    self.last_error = Some(msg);
                    if self.ml_hof.is_empty() && self.param_hof.is_empty() {
                        self.running = false;
                    }
                }
            }
        }
    }

    pub fn status_summary(&self) -> String {
        match self.mode {
            SynthMode::MlLoopback => {
                if let Some(best) = self.ml_hof.first() {
                    format!(
                        "ML {} | Best Fit {:.1} | S11 {:.1} dB | D {:.2} dBi | RAM {:.0}/{:.0} MB",
                        if self.running { "LOOPBACK" } else { "IDLE" },
                        best.metrics.fitness,
                        best.metrics.worst_inband_s11_db,
                        best.metrics.target_dbi,
                        self.ram_mb,
                        self.max_ram_mb
                    )
                } else {
                    format!("ML SYNTH: {}", self.status_line)
                }
            }
            SynthMode::ParametricLuau => {
                if let Some(best) = self.param_hof.first() {
                    format!(
                        "LUAU PARAM {} | Best Fit {:.1} | S11 {:.1} dB | Gain {:.2} dBi",
                        if self.running { "RUNNING" } else { "IDLE" },
                        best.metrics.fitness,
                        best.metrics.worst_inband_s11_db,
                        best.metrics.target_dbi,
                    )
                } else {
                    format!("LUAU PARAM: {}", self.status_line)
                }
            }
        }
    }

    pub fn start_active_run(
        &mut self,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
    ) {
        match self.mode {
            SynthMode::MlLoopback => self.start_ml_loopback(backend),
            SynthMode::ParametricLuau => self.start_param_run(backend, luau_source, project_dir),
        }
    }

    pub fn start_ml_instant(&mut self, backend: BackendChoice) {
        self.ml_config.backend = backend;
        self.running = true;
        self.paused = false;
        self.last_error = None;
        self.ml_auto_follow = true;
        self.status_line = "Running 1-shot ML synthesis...".into();
        self.worker.send(SynthCmd::MlInstantPropose {
            config: Box::new(self.ml_config.clone()),
        });
    }

    pub fn start_ml_loopback(&mut self, backend: BackendChoice) {
        self.ml_config.backend = backend;
        self.running = true;
        self.paused = false;
        self.last_error = None;
        self.ml_history.clear();
        self.ml_hof.clear();
        self.ml_records.clear();
        self.ml_cached.clear();
        self.ml_selected_id = None;
        self.ml_auto_follow = true;
        self.status_line = "Starting ML FDTD Loopback...".into();
        self.worker.send(SynthCmd::MlStartLoopback {
            config: Box::new(self.ml_config.clone()),
        });
    }

    pub fn start_param_run(
        &mut self,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
    ) {
        self.sync_from_luau(luau_source, false);
        self.param_config.backend = backend;
        self.running = true;
        self.paused = false;
        self.last_error = None;
        self.param_history.clear();
        self.param_hof.clear();
        self.param_records.clear();
        self.param_cached.clear();
        self.param_selected_id = None;
        self.param_auto_follow = true;
        self.status_line = "Starting Parametric Luau optimization...".into();
        let ckpt_path = project_dir.map(|d| d.join("evo_checkpoint.json"));
        self.worker.send(SynthCmd::ParamStartFresh {
            config: Box::new(self.param_config.clone()),
            checkpoint_path: ckpt_path,
        });
    }

    pub fn stop_run(&mut self) {
        self.worker.stop();
        self.running = false;
        self.paused = false;
        self.status_line = "Stopping...".into();
    }

    pub fn toggle_pause(&mut self) {
        if self.running {
            self.paused = !self.paused;
            self.worker.set_paused(self.paused);
        }
    }

    fn load_gpuml_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("GPUEMS ML Model Blob", &["gpuml"])
            .pick_file()
        {
            self.ml_config.model_blob_path = Some(path.clone());
            self.model_banner = format!("Selected blob: {}", path.display());
            self.status_line = "Blob selected — click 1-SHOT INSTANT or START ML LOOPBACK".into();
        }
    }

    fn save_gpuml_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("antenna_32x32_adapted.gpuml")
            .add_filter("GPUEMS ML Model Blob", &["gpuml"])
            .save_file()
        {
            self.worker.send(SynthCmd::MlSaveAdaptedBlob {
                path,
                precision: BlobPrecision::Fp16,
            });
        }
    }

    fn load_param_checkpoint_dialog(&mut self, project_dir: Option<PathBuf>) {
        let mut dlg = rfd::FileDialog::new().add_filter("GPUEMS Parametric Checkpoint", &["json"]);
        if let Some(d) = &project_dir {
            dlg = dlg.set_directory(d);
        }
        let Some(path) = dlg.pick_file() else {
            return;
        };
        match EvoCheckpoint::load_file(&path) {
            Ok(ckpt) => {
                self.param_config = ckpt.config.clone();
                self.param_history = ckpt.history.clone();
                self.param_hof = ckpt.hall_of_fame.clone();
                self.param_auto_follow = true;
                self.param_selected_id = self.param_hof.first().map(|r| r.id);
                self.running = true;
                self.paused = false;
                self.last_error = None;
                self.status_line = format!("Resuming checkpoint from Gen {}...", ckpt.generation);
                self.worker.send(SynthCmd::ParamResumeCheckpoint {
                    checkpoint: Box::new(ckpt),
                    checkpoint_path: Some(path),
                });
            }
            Err(e) => {
                self.last_error = Some(format!("Failed to load checkpoint: {e}"));
            }
        }
    }

    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
    ) -> SynthAction {
        let mut action = SynthAction::None;

        egui::Panel::left("synth_left_dock")
            .resizable(true)
            .default_size(350.0)
            .min_size(300.0)
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("synth_left_scroll")
                    .show(ui, |ui| {
                        self.left_controls(ui, backend, luau_source, project_dir.clone());
                    });
            });

        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                egui::Panel::bottom("synth_history_table")
                    .resizable(true)
                    .default_size(195.0)
                    .min_size(110.0)
                    .frame(Frame::new().fill(BG_DARK).inner_margin(Margin::ZERO))
                    .show(ui, |ui| {
                        self.candidate_table_ui(ui);
                    });

                egui::CentralPanel::default()
                    .frame(Frame::new().fill(BG).inner_margin(Margin::ZERO))
                    .show(ui, |ui| {
                        action = self.hall_of_fame_and_inspector(ui, backend);
                    });
            });

        action
    }

    fn left_controls(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
    ) {
        // 1. Mode Switch & Run Controls
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(RichText::new("ANTENNA SYNTHESIS ENGINE").color(ACCENT).small());
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    if accent_button(ui, "ML LOOPBACK", self.mode == SynthMode::MlLoopback)
                        .clicked()
                    {
                        self.mode = SynthMode::MlLoopback;
                    }
                    if accent_button(
                        ui,
                        "PARAMETRIC LUAU",
                        self.mode == SynthMode::ParametricLuau,
                    )
                    .clicked()
                    {
                        self.mode = SynthMode::ParametricLuau;
                        self.sync_from_luau(luau_source, false);
                    }
                });

                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| match self.mode {
                    SynthMode::MlLoopback => {
                        if !self.running {
                            if accent_button(ui, "START ML LOOPBACK", true).clicked() {
                                self.start_ml_loopback(backend);
                            }
                            if accent_button(ui, "1-SHOT INSTANT", false)
                                .on_hover_text(
                                    "Generate top designs instantly (<50 ms) using the neural model without FDTD",
                                )
                                .clicked()
                            {
                                self.start_ml_instant(backend);
                            }
                        } else {
                            let p_lbl = if self.paused { "RESUME" } else { "PAUSE" };
                            if accent_button(ui, p_lbl, self.paused).clicked() {
                                self.toggle_pause();
                            }
                            if accent_button(ui, "STOP", false).clicked() {
                                self.stop_run();
                            }
                        }
                    }
                    SynthMode::ParametricLuau => {
                        if !self.running {
                            if accent_button(ui, "START OPTIMIZER", true).clicked() {
                                self.start_param_run(backend, luau_source, project_dir.clone());
                            }
                            if accent_button(ui, "RESUME JSON", false).clicked() {
                                self.load_param_checkpoint_dialog(project_dir.clone());
                            }
                        } else {
                            let p_lbl = if self.paused { "RESUME" } else { "PAUSE" };
                            if accent_button(ui, p_lbl, self.paused).clicked() {
                                self.toggle_pause();
                            }
                            if accent_button(ui, "STOP", false).clicked() {
                                self.stop_run();
                            }
                        }
                    }
                });

                ui.add_space(3.0);
                ui.label(
                    RichText::new(&self.status_line)
                        .color(if self.running { OK } else { TEXT_MUTED })
                        .small(),
                );
                if let Some(err) = &self.last_error {
                    ui.label(RichText::new(err).color(ERR).small());
                }
            });

        ui.add_space(4.0);

        // 2. Mode-Specific Configuration
        match self.mode {
            SynthMode::MlLoopback => {
                // Model Blob & RAM Status Card
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("IN-HOUSE ML MODEL (.GPUML)").color(ACCENT).small());
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if accent_button(ui, "SAVE", false)
                                    .on_hover_text("Save adapted in-RAM weights as a .gpuml blob")
                                    .clicked()
                                {
                                    self.save_gpuml_dialog();
                                }
                                if accent_button(ui, "LOAD", false)
                                    .on_hover_text("Load a pre-trained generalized .gpuml blob")
                                    .clicked()
                                {
                                    self.load_gpuml_dialog();
                                }
                            });
                        });
                        ui.label(RichText::new(&self.model_banner).color(TEXT).small());
                        if self.model_params > 0 {
                            ui.label(
                                RichText::new(format!(
                                    "{} | {:.2}M params | {} samples | MAE {:.2} dB | RAM {:.1}/{:.0} MB",
                                    self.model_name,
                                    self.model_params as f64 / 1e6,
                                    self.model_trained_samples,
                                    self.model_val_mae_db,
                                    self.ram_mb,
                                    self.max_ram_mb
                                ))
                                .color(OK)
                                .small(),
                            );
                        }
                    });

                ui.add_space(4.0);

                // Planar Substrate & Canvas Spec
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("ANTENNA & SUBSTRATE SPEC")
                                    .color(ACCENT)
                                    .small(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if accent_button(ui, "AUTO-SIZE", false)
                                        .on_hover_text(
                                            "Auto-size canvas for primary target f0 and substrate",
                                        )
                                        .clicked()
                                    {
                                        let f0 = self.ml_config.goal.primary_f0_ghz();
                                        let er = self.ml_config.spec.eps_r;
                                        let h = self.ml_config.spec.h_mm;
                                        let res = self.ml_config.spec.grid_res;
                                        self.ml_config.spec =
                                            PlanarAntennaSpec::for_frequency(f0, er, h);
                                        self.ml_config.spec.grid_res = res;
                                    }
                                },
                            );
                        });
                        let sp = &mut self.ml_config.spec;
                        drag_row(ui, "f0 [GHz]", &mut sp.f0_ghz, 0.05, 0.3..=77.0);
                        drag_row(ui, "eps_r", &mut sp.eps_r, 0.05, 1.0..=20.0);
                        drag_row(ui, "h [mm]", &mut sp.h_mm, 0.02, 0.08..=6.0);
                        drag_row(ui, "tan_d", &mut sp.tan_d, 0.0005, 0.0001..=0.05);
                        drag_row(ui, "Canvas W [mm]", &mut sp.canvas_w_mm, 0.5, 2.5..=220.0);
                        drag_row(ui, "Canvas H [mm]", &mut sp.canvas_h_mm, 0.5, 2.5..=220.0);
                        let (px, py) = sp.pixel_size_mm();
                        ui.label(
                            RichText::new(format!(
                                "Neural Grid: {}x{}  ({px:.2} x {py:.2} mm/px | Feed {:.2} mm)",
                                sp.grid_res,
                                sp.grid_res,
                                sp.feed_width_mm()
                            ))
                            .color(OK)
                            .small(),
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Symmetry").color(TEXT_MUTED).small());
                            for sym in SymmetryMode::ALL {
                                if accent_button(ui, sym.label(), sp.symmetry == sym).clicked() {
                                    sp.symmetry = sym;
                                }
                            }
                        });
                        ui.checkbox(&mut sp.allow_parasitics, "Allow parasitic copper elements");
                    });

                ui.add_space(4.0);
                // Shared RF Goals editor
                let mut goal = self.ml_config.goal.clone();
                let preset = rf_goals_panel(ui, &mut goal);
                self.ml_config.goal = goal;
                if let Some(f0) = preset {
                    let er = self.ml_config.spec.eps_r;
                    let h = self.ml_config.spec.h_mm;
                    let res = self.ml_config.spec.grid_res;
                    self.ml_config.spec = PlanarAntennaSpec::for_frequency(f0, er, h);
                    self.ml_config.spec.grid_res = res;
                }

                ui.add_space(4.0);
                // Loopback Budget & Fidelity
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.label(RichText::new("LOOPBACK & FIDELITY").color(ACCENT).small());
                        ui.horizontal(|ui| {
                            if accent_button(ui, "FAST (12 iter)", false).clicked() {
                                self.ml_config.max_iterations = 12;
                                self.ml_config.proposal_pool = 10;
                                self.ml_config.refine_steps = 12;
                            }
                            if accent_button(ui, "DEEP (40 iter)", false).clicked() {
                                self.ml_config.max_iterations = 40;
                                self.ml_config.proposal_pool = 16;
                                self.ml_config.refine_steps = 20;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Iters").color(TEXT_MUTED).small());
                            ui.add(
                                egui::DragValue::new(&mut self.ml_config.max_iterations)
                                    .range(1..=200),
                            );
                            ui.label(RichText::new("Pool").color(TEXT_MUTED).small());
                            ui.add(
                                egui::DragValue::new(&mut self.ml_config.proposal_pool)
                                    .range(4..=48),
                            );
                            ui.label(RichText::new("Refine").color(TEXT_MUTED).small());
                            ui.add(
                                egui::DragValue::new(&mut self.ml_config.refine_steps)
                                    .range(0..=40),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Max RAM [MB]").color(TEXT_MUTED).small());
                            ui.add(
                                egui::DragValue::new(&mut self.ml_config.max_ram_mb)
                                    .range(128..=2048),
                            );
                            ui.label(RichText::new("Seed").color(TEXT_MUTED).small());
                            ui.add(egui::DragValue::new(&mut self.ml_config.seed));
                        });
                        ui.checkbox(
                            &mut self.ml_config.fidelity.use_coarse_search,
                            "Coarse-to-Fine GPU screening (auto fine-verifies #1)",
                        );
                    });
            }
            SynthMode::ParametricLuau => {
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("LUAU PARAMETERS").color(ACCENT).small());
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if accent_button(ui, "SCAN", false)
                                    .on_hover_text("Re-scan active Luau script for ems.param() calls")
                                    .clicked()
                                {
                                    self.sync_from_luau(luau_source, true);
                                }
                            });
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Algorithm").color(TEXT_MUTED).small());
                            for algo in ParametricAlgo::ALL {
                                if accent_button(ui, algo.label(), self.param_config.algo == algo)
                                    .clicked()
                                {
                                    self.param_config.algo = algo;
                                }
                            }
                        });
                        ui.add_space(3.0);
                        if self.param_config.bounds.is_empty() {
                            ui.label(
                                RichText::new(
                                    "No ems.param(name, default, {min, max}) found in active script.",
                                )
                                .color(TEXT_MUTED)
                                .small(),
                            );
                        } else {
                            for b in &mut self.param_config.bounds {
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut b.locked, "")
                                        .on_hover_text("Lock parameter at default value");
                                    ui.add_sized(
                                        [86.0, 16.0],
                                        egui::Label::new(RichText::new(&b.name).color(TEXT).small())
                                            .truncate()
                                            .halign(egui::Align::LEFT),
                                    );
                                    ui.add(egui::DragValue::new(&mut b.min).speed(0.05).prefix("lo:"));
                                    ui.add(egui::DragValue::new(&mut b.max).speed(0.05).prefix("hi:"));
                                    if b.max <= b.min + 1e-4 {
                                        b.max = b.min + 0.1;
                                    }
                                });
                            }
                        }
                    });

                ui.add_space(4.0);
                let mut goal = self.param_config.goal.clone();
                let _ = rf_goals_panel(ui, &mut goal);
                self.param_config.goal = goal;

                ui.add_space(4.0);
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.label(RichText::new("BUDGET & FIDELITY").color(ACCENT).small());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Pop").color(TEXT_MUTED).small());
                            ui.add(
                                egui::DragValue::new(&mut self.param_config.pop_size).range(4..=64),
                            );
                            ui.label(RichText::new("Gens").color(TEXT_MUTED).small());
                            ui.add(
                                egui::DragValue::new(&mut self.param_config.max_generations)
                                    .range(1..=200),
                            );
                            ui.label(RichText::new("Seed").color(TEXT_MUTED).small());
                            ui.add(egui::DragValue::new(&mut self.param_config.seed));
                        });
                        ui.checkbox(
                            &mut self.param_config.fidelity.use_coarse_search,
                            "Coarse-to-Fine GPU screening (auto fine-verifies #1)",
                        );
                    });
            }
        }
    }

    fn hall_of_fame_and_inspector(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
    ) -> SynthAction {
        match self.mode {
            SynthMode::MlLoopback => self.ml_hof_and_inspector(ui, backend),
            SynthMode::ParametricLuau => self.param_hof_and_inspector(ui, backend),
        }
    }

    fn ml_hof_and_inspector(&mut self, ui: &mut egui::Ui, backend: BackendChoice) -> SynthAction {
        let mut action = SynthAction::None;

        // Top Hall-of-Fame Gallery
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("ML HALL OF FAME (TOP SYNTHESIZED ANTENNAS)").color(ACCENT).small());
                    if self.running {
                        let frac = (self.ml_iter as f32) / self.ml_max_iters.max(1) as f32;
                        ui.label(
                            RichText::new(format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0)))
                                .color(OK)
                                .small(),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, "AUTO-TARGET #1", self.ml_auto_follow).clicked() {
                            self.ml_auto_follow = !self.ml_auto_follow;
                            if self.ml_auto_follow {
                                self.ml_selected_id = self.ml_hof.first().map(|r| r.id);
                            }
                        }
                    });
                });
                ui.add_space(4.0);
                if self.ml_hof.is_empty() {
                    ui.label(
                        RichText::new("Click 1-SHOT INSTANT for immediate neural synthesis or START ML LOOPBACK for FDTD-verified active learning.")
                            .color(TEXT_MUTED)
                            .small(),
                    );
                } else {
                    let hof_clone = self.ml_hof.clone();
                    egui::ScrollArea::horizontal()
                        .id_salt("ml_hof_scroll")
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for (rank, rec) in hof_clone.iter().take(6).enumerate() {
                                    let sel = self.ml_selected_id == Some(rec.id);
                                    let badge = if rec.fine_verified {
                                        "FINE"
                                    } else if rec.fdtd_verified {
                                        "CRSE"
                                    } else {
                                        "1-SHOT"
                                    };
                                    if paint_hof_card(
                                        ui,
                                        rank + 1,
                                        badge,
                                        &rec.metrics,
                                        &rec.copper_rects,
                                        rec.board_bounds,
                                        sel,
                                    )
                                    .clicked()
                                    {
                                        self.select_ml_candidate(rec.id);
                                    }
                                }
                            });
                        });
                }
            });

        ui.add_space(4.0);

        let sel_clone = self.selected_ml_record().cloned();
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    inspector_tabs_ui(ui, &mut self.inspector_tab);
                    if self.inspector_tab == SynthInspectorTab::Copper2D {
                        ui.separator();
                        if accent_button(ui, "PROB HEATMAP", self.show_prob_heatmap).clicked() {
                            self.show_prob_heatmap = !self.show_prob_heatmap;
                        }
                    }
                    if let Some(rec) = &sel_clone {
                        ui.separator();
                        if accent_button(ui, "APPLY -> 3D EM", true).clicked() {
                            action = SynthAction::ApplyTo3dEm {
                                luau_source: rec.luau_source.clone(),
                                name: format!("ml_antenna_{}", rec.id),
                            };
                        }
                        if !self.running && accent_button(ui, "VERIFY FINE", false).clicked() {
                            self.running = true;
                            self.status_line = format!("Fine-verifying ML #{}...", rec.id);
                            self.worker.send(SynthCmd::MlVerifyFine {
                                record: Box::new(rec.clone()),
                                backend,
                                goal: self.ml_config.goal.clone(),
                            });
                        }
                        if accent_button(ui, "KICAD", false).clicked()
                            && let Ok(eval) = eval_scene_named(&rec.luau_source, "ml_export.luau")
                            && let Ok(pcb) = PcbExportData::from_scene(&eval.scene)
                        {
                            action = SynthAction::ExportKicad(pcb);
                        }
                        if accent_button(ui, "GERBER", false).clicked()
                            && let Ok(eval) = eval_scene_named(&rec.luau_source, "ml_export.luau")
                            && let Ok(pcb) = PcbExportData::from_scene(&eval.scene)
                        {
                            action = SynthAction::ExportGerber(pcb);
                        }
                    }
                });
            });

        let cached = self
            .ml_selected_id
            .and_then(|id| self.ml_cached.get(&id).cloned());
        match self.inspector_tab {
            SynthInspectorTab::Convergence => self.paint_ml_convergence_plot(ui),
            SynthInspectorTab::SParams => {
                if let Some((Some(sp), _)) = &cached {
                    self.plot_view.ui(ui, Some(sp), "FDTD VERIFIED S11");
                } else if let Some(rec) = &sel_clone {
                    paint_surrogate_s11_preview(ui, rec);
                } else {
                    self.plot_view.ui(ui, None, "ML SURROGATE / FDTD S11");
                }
            }
            SynthInspectorTab::FarField => {
                let ff = cached.as_ref().and_then(|(_, f)| f.as_ref());
                farfield_polar_ui(ui, ff);
            }
            SynthInspectorTab::Copper2D => {
                self.paint_ml_copper(ui, sel_clone.as_ref());
            }
        }
        action
    }

    fn param_hof_and_inspector(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
    ) -> SynthAction {
        let mut action = SynthAction::None;

        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("PARAMETRIC LUAU HALL OF FAME").color(ACCENT).small());
                    if self.running {
                        let frac = (self.param_gen as f32 * self.param_pop as f32
                            + self.param_cand as f32)
                            / (self.param_config.max_generations.max(1) * self.param_pop.max(1))
                                as f32;
                        ui.label(
                            RichText::new(format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0)))
                                .color(OK)
                                .small(),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, "AUTO-TARGET #1", self.param_auto_follow).clicked() {
                            self.param_auto_follow = !self.param_auto_follow;
                            if self.param_auto_follow {
                                self.param_selected_id = self.param_hof.first().map(|r| r.id);
                            }
                        }
                    });
                });
                ui.add_space(4.0);
                if self.param_hof.is_empty() {
                    ui.label(
                        RichText::new("Click START OPTIMIZER to tune ems.param() variables in the active 3D EM Luau script.")
                            .color(TEXT_MUTED)
                            .small(),
                    );
                } else {
                    let hof_clone = self.param_hof.clone();
                    egui::ScrollArea::horizontal()
                        .id_salt("param_hof_scroll")
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for (rank, rec) in hof_clone.iter().take(6).enumerate() {
                                    let sel = self.param_selected_id == Some(rec.id);
                                    let badge = if rec.fine_verified { "FINE" } else { "CRSE" };
                                    if paint_hof_card(
                                        ui,
                                        rank + 1,
                                        badge,
                                        &rec.metrics,
                                        &rec.copper_rects,
                                        rec.board_bounds,
                                        sel,
                                    )
                                    .clicked()
                                    {
                                        self.select_param_candidate(rec.id);
                                    }
                                }
                            });
                        });
                }
            });

        ui.add_space(4.0);

        let sel_clone = self.selected_param_record().cloned();
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    inspector_tabs_ui(ui, &mut self.inspector_tab);
                    if let Some(rec) = &sel_clone {
                        ui.separator();
                        if accent_button(ui, "APPLY -> 3D EM", true).clicked() {
                            action = SynthAction::ApplyTo3dEm {
                                luau_source: rec.luau_source.clone(),
                                name: format!("tuned_cand_{}", rec.id),
                            };
                        }
                        if !self.running && accent_button(ui, "VERIFY FINE", false).clicked() {
                            self.running = true;
                            self.status_line = format!("Fine-verifying #{}...", rec.id);
                            self.worker.send(SynthCmd::ParamVerifyFine {
                                record: Box::new(rec.clone()),
                                backend,
                                goal: self.param_config.goal.clone(),
                            });
                        }
                        if accent_button(ui, "KICAD", false).clicked()
                            && let Ok(eval) =
                                eval_scene_named(&rec.luau_source, "param_export.luau")
                            && let Ok(pcb) = PcbExportData::from_scene(&eval.scene)
                        {
                            action = SynthAction::ExportKicad(pcb);
                        }
                        if accent_button(ui, "GERBER", false).clicked()
                            && let Ok(eval) =
                                eval_scene_named(&rec.luau_source, "param_export.luau")
                            && let Ok(pcb) = PcbExportData::from_scene(&eval.scene)
                        {
                            action = SynthAction::ExportGerber(pcb);
                        }
                    }
                });
            });

        let cached = self
            .param_selected_id
            .and_then(|id| self.param_cached.get(&id).cloned());
        match self.inspector_tab {
            SynthInspectorTab::Convergence => self.paint_param_convergence_plot(ui),
            SynthInspectorTab::SParams => {
                let sp = cached.as_ref().and_then(|(s, _)| s.as_ref());
                self.plot_view.ui(ui, sp, "CANDIDATE S11");
            }
            SynthInspectorTab::FarField => {
                let ff = cached.as_ref().and_then(|(_, f)| f.as_ref());
                farfield_polar_ui(ui, ff);
            }
            SynthInspectorTab::Copper2D => {
                paint_simple_copper(ui, sel_clone.as_ref());
            }
        }
        action
    }

    fn paint_ml_convergence_plot(&self, ui: &mut egui::Ui) {
        let avail = ui.available_size().max(Vec2::new(200.0, 140.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);
        p.rect_filled(rect, CornerRadius::ZERO, BG_DARK);
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );

        if self.ml_history.is_empty() {
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "ML LOOPBACK CONVERGENCE & SURROGATE MAE APPEAR AFTER ITERATION 1",
                egui::FontId::monospace(11.0),
                TEXT_MUTED,
            );
            return;
        }

        let plot = Rect::from_min_max(
            rect.min + Vec2::new(50.0, 24.0),
            rect.max - Vec2::new(18.0, 24.0),
        );
        p.rect_stroke(
            plot,
            CornerRadius::ZERO,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );

        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for h in &self.ml_history {
            lo = lo.min(h.current_fitness).min(h.best_fitness);
            hi = hi.max(h.current_fitness).max(h.best_fitness);
        }
        if (hi - lo).abs() < 1e-3 {
            lo -= 1.0;
            hi += 1.0;
        }
        let n = self.ml_history.len().max(2);
        let map = |idx: usize, val: f64| -> Pos2 {
            let tx = idx as f32 / (n - 1).max(1) as f32;
            let ty = ((val - lo) / (hi - lo)) as f32;
            Pos2::new(
                plot.left() + tx * plot.width(),
                plot.bottom() - ty * plot.height(),
            )
        };

        let cur_pts: Vec<Pos2> = self
            .ml_history
            .iter()
            .enumerate()
            .map(|(i, h)| map(i, h.current_fitness))
            .collect();
        let best_pts: Vec<Pos2> = self
            .ml_history
            .iter()
            .enumerate()
            .map(|(i, h)| map(i, h.best_fitness))
            .collect();
        for w in cur_pts.windows(2) {
            p.line_segment([w[0], w[1]], Stroke::new(1.2, TEXT_MUTED));
        }
        for w in best_pts.windows(2) {
            p.line_segment([w[0], w[1]], Stroke::new(2.0, ACCENT));
        }
        for &pt in &best_pts {
            p.rect_filled(
                Rect::from_center_size(pt, Vec2::splat(4.0)),
                CornerRadius::ZERO,
                ACCENT,
            );
        }

        let last = self.ml_history.last().unwrap();
        p.text(
            Pos2::new(plot.left(), rect.top() + 5.0),
            egui::Align2::LEFT_TOP,
            format!(
                "ML LOOPBACK FITNESS [ORANGE: BEST | GRAY: EVAL]   |   SURROGATE MAE: {:.2} dB   UNC: {:.2} dB",
                last.surrogate_s11_mae_db, last.surrogate_uncertainty_db
            ),
            egui::FontId::monospace(10.0),
            ACCENT,
        );
        p.text(
            Pos2::new(plot.left() - 4.0, plot.top()),
            egui::Align2::RIGHT_TOP,
            format!("{hi:.1}"),
            egui::FontId::monospace(9.5),
            TEXT_MUTED,
        );
        p.text(
            Pos2::new(plot.left() - 4.0, plot.bottom()),
            egui::Align2::RIGHT_BOTTOM,
            format!("{lo:.1}"),
            egui::FontId::monospace(9.5),
            TEXT_MUTED,
        );
    }

    fn paint_param_convergence_plot(&self, ui: &mut egui::Ui) {
        let avail = ui.available_size().max(Vec2::new(200.0, 140.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);
        p.rect_filled(rect, CornerRadius::ZERO, BG_DARK);
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );
        if self.param_history.is_empty() {
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "PARAMETRIC CONVERGENCE CURVE APPEARS AFTER GENERATION 1",
                egui::FontId::monospace(11.0),
                TEXT_MUTED,
            );
            return;
        }
        let plot = Rect::from_min_max(
            rect.min + Vec2::new(48.0, 22.0),
            rect.max - Vec2::new(16.0, 24.0),
        );
        p.rect_stroke(
            plot,
            CornerRadius::ZERO,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for h in &self.param_history {
            lo = lo.min(h.mean_fitness).min(h.best_fitness);
            hi = hi.max(h.mean_fitness).max(h.best_fitness);
        }
        if (hi - lo).abs() < 1e-3 {
            lo -= 1.0;
            hi += 1.0;
        }
        let n = self.param_history.len().max(2);
        let map = |idx: usize, val: f64| -> Pos2 {
            let tx = idx as f32 / (n - 1).max(1) as f32;
            let ty = ((val - lo) / (hi - lo)) as f32;
            Pos2::new(
                plot.left() + tx * plot.width(),
                plot.bottom() - ty * plot.height(),
            )
        };
        let mean_pts: Vec<Pos2> = self
            .param_history
            .iter()
            .enumerate()
            .map(|(i, h)| map(i, h.mean_fitness))
            .collect();
        let best_pts: Vec<Pos2> = self
            .param_history
            .iter()
            .enumerate()
            .map(|(i, h)| map(i, h.best_fitness))
            .collect();
        for w in mean_pts.windows(2) {
            p.line_segment([w[0], w[1]], Stroke::new(1.5, TEXT_MUTED));
        }
        for w in best_pts.windows(2) {
            p.line_segment([w[0], w[1]], Stroke::new(2.0, ACCENT));
        }
        p.text(
            Pos2::new(plot.left(), rect.top() + 5.0),
            egui::Align2::LEFT_TOP,
            "PARAMETRIC FITNESS vs GENERATION  [ORANGE: BEST | GRAY: MEAN]",
            egui::FontId::monospace(10.0),
            ACCENT,
        );
    }

    fn paint_ml_copper(&self, ui: &mut egui::Ui, rec: Option<&MlCandidateRecord>) {
        let avail = ui.available_size().max(Vec2::new(200.0, 140.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);
        p.rect_filled(rect, CornerRadius::ZERO, BG_DARK);
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Inside,
        );
        if let Some(rec) = rec {
            if self.show_prob_heatmap && !rec.prob_map.is_empty() {
                draw_prob_heatmap(&p, rect.shrink(22.0), rec.copper_grid.res, &rec.prob_map);
            } else {
                draw_copper_rects(&p, rect.shrink(20.0), &rec.copper_rects, rec.board_bounds);
            }
            p.text(
                rect.left_bottom() + Vec2::new(8.0, -6.0),
                egui::Align2::LEFT_BOTTOM,
                format!(
                    "#{} | {}x{} grid ({} rects) | S11={:.2} dB @ {:.3} GHz | D={:.2} dBi | SurrMAE={:.2} dB | Unc={:.2} dB",
                    rec.id,
                    rec.copper_grid.res,
                    rec.copper_grid.res,
                    rec.copper_rects.len(),
                    rec.metrics.worst_inband_s11_db,
                    rec.metrics.f_res_ghz,
                    rec.metrics.target_dbi,
                    rec.surrogate_s11_mae_db,
                    rec.surrogate_uncertainty_db
                ),
                egui::FontId::monospace(10.0),
                TEXT_MUTED,
            );
        }
    }

    fn candidate_table_ui(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(5))
            .show(ui, |ui| match self.mode {
                SynthMode::MlLoopback => {
                    ui.label(
                        RichText::new(format!(
                            "ML LOOPBACK EVALUATION LOG ({} designs)",
                            self.ml_records.len()
                        ))
                        .color(ACCENT)
                        .small(),
                    );
                    egui::ScrollArea::vertical()
                        .id_salt("ml_table_scroll")
                        .show(ui, |ui| {
                            let mut picked = None;
                            for rec in self.ml_records.iter().rev() {
                                let sel = self.ml_selected_id == Some(rec.id);
                                let tag = if rec.fine_verified {
                                    "FINE"
                                } else if rec.fdtd_verified {
                                    "CRSE"
                                } else {
                                    "1SHT"
                                };
                                let line = format!(
                                    "#{:<3} IT{:<2} [{tag}] Fit:{:>6.2} (pred {:>5.1}) | S11:{:>6.2} dB | D:{:>5.2} dBi | MAE:{:>4.1}dB Unc:{:>4.1}dB | {:.1}s",
                                    rec.id,
                                    rec.iteration + 1,
                                    rec.metrics.fitness,
                                    rec.surrogate_pred_fitness,
                                    rec.metrics.worst_inband_s11_db,
                                    rec.metrics.target_dbi,
                                    rec.surrogate_s11_mae_db,
                                    rec.surrogate_uncertainty_db,
                                    rec.metrics.eval_secs,
                                );
                                if ui.selectable_label(sel, RichText::new(line).small()).clicked() {
                                    picked = Some(rec.id);
                                }
                            }
                            if let Some(id) = picked {
                                self.select_ml_candidate(id);
                            }
                        });
                }
                SynthMode::ParametricLuau => {
                    ui.label(
                        RichText::new(format!(
                            "PARAMETRIC EVALUATION HISTORY ({} candidates)",
                            self.param_records.len()
                        ))
                        .color(ACCENT)
                        .small(),
                    );
                    egui::ScrollArea::vertical()
                        .id_salt("param_table_scroll")
                        .show(ui, |ui| {
                            let mut picked = None;
                            for rec in self.param_records.iter().rev() {
                                let sel = self.param_selected_id == Some(rec.id);
                                let tag = if rec.fine_verified { "FINE" } else { "CRSE" };
                                let line = format!(
                                    "#{:<3} G{:<2} C{:<2} [{tag}] Fit:{:>6.2} | S11:{:>6.2} dB (f={:.3}G) | BW:{:>4.0}M | D:{:>5.2} dBi | F/B:{:>4.1} | {:.1}s",
                                    rec.id,
                                    rec.generation + 1,
                                    rec.candidate_idx + 1,
                                    rec.metrics.fitness,
                                    rec.metrics.worst_inband_s11_db,
                                    rec.metrics.f_res_ghz,
                                    rec.metrics.bw_mhz,
                                    rec.metrics.target_dbi,
                                    rec.metrics.fb_db,
                                    rec.metrics.eval_secs,
                                );
                                if ui.selectable_label(sel, RichText::new(line).small()).clicked() {
                                    picked = Some(rec.id);
                                }
                            }
                            if let Some(id) = picked {
                                self.select_param_candidate(id);
                            }
                        });
                }
            });
    }

    fn selected_ml_record(&self) -> Option<&MlCandidateRecord> {
        let id = self.ml_selected_id?;
        self.ml_hof
            .iter()
            .find(|r| r.id == id)
            .or_else(|| self.ml_records.iter().find(|r| r.id == id))
    }

    fn selected_param_record(&self) -> Option<&CandidateRecord> {
        let id = self.param_selected_id?;
        self.param_hof
            .iter()
            .find(|r| r.id == id)
            .or_else(|| self.param_records.iter().find(|r| r.id == id))
    }

    fn ingest_ml_candidate(
        &mut self,
        record: MlCandidateRecord,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    ) {
        let id = record.id;
        if sparam.is_some() || farfield.is_some() {
            self.ml_cached.insert(id, (sparam, farfield));
        }
        update_ml_hall_of_fame(&mut self.ml_hof, record.clone(), 8);
        self.ml_records.push(record);
        if self.ml_records.len() > 256 {
            self.ml_records.remove(0);
        }
        if self.ml_auto_follow || self.ml_selected_id.is_none() {
            self.ml_selected_id = self.ml_hof.first().map(|r| r.id);
        }
    }

    fn select_ml_candidate(&mut self, id: usize) {
        self.ml_selected_id = Some(id);
        self.ml_auto_follow = self.ml_hof.first().is_some_and(|best| best.id == id);
    }

    fn ingest_param_candidate(
        &mut self,
        record: CandidateRecord,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    ) {
        let id = record.id;
        self.param_cached.insert(id, (sparam, farfield));
        update_hall_of_fame(&mut self.param_hof, record.clone(), 8);
        self.param_records.push(record);
        if self.param_records.len() > 256 {
            self.param_records.remove(0);
        }
        if self.param_auto_follow || self.param_selected_id.is_none() {
            self.param_selected_id = self.param_hof.first().map(|r| r.id);
        }
    }

    fn select_param_candidate(&mut self, id: usize) {
        self.param_selected_id = Some(id);
        self.param_auto_follow = self.param_hof.first().is_some_and(|best| best.id == id);
    }
}

fn inspector_tabs_ui(ui: &mut egui::Ui, tab: &mut SynthInspectorTab) {
    if accent_button(ui, "CONVERGENCE", *tab == SynthInspectorTab::Convergence).clicked() {
        *tab = SynthInspectorTab::Convergence;
    }
    if accent_button(ui, "S-PARAMS", *tab == SynthInspectorTab::SParams).clicked() {
        *tab = SynthInspectorTab::SParams;
    }
    if accent_button(ui, "FAR-FIELD", *tab == SynthInspectorTab::FarField).clicked() {
        *tab = SynthInspectorTab::FarField;
    }
    if accent_button(ui, "COPPER 2D", *tab == SynthInspectorTab::Copper2D).clicked() {
        *tab = SynthInspectorTab::Copper2D;
    }
}

fn rf_goals_panel(ui: &mut egui::Ui, goal: &mut FitnessGoal) -> Option<f64> {
    let mut picked_f0 = None;
    Frame::new()
        .fill(BG_DARK)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("RF GOALS & BANDS").color(ACCENT).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if accent_button(ui, "+ BAND", false).clicked() {
                        goal.bands.push(BandTarget::single_freq(2.45, 0.05, -15.0));
                    }
                });
            });
            ui.horizontal_wrapped(|ui| {
                if accent_button(ui, "2.4G", false).clicked() {
                    *goal = FitnessGoal::for_center_ghz(2.45);
                    picked_f0 = Some(2.45);
                }
                if accent_button(ui, "5.8G", false).clicked() {
                    *goal = FitnessGoal::for_center_ghz(5.8);
                    picked_f0 = Some(5.8);
                }
                if accent_button(ui, "DUAL 2.4+5.8", false).clicked() {
                    let mut g = FitnessGoal::for_center_ghz(5.8);
                    g.bands = vec![
                        BandTarget::single_freq(2.45, 0.04, -15.0),
                        BandTarget::single_freq(5.80, 0.06, -15.0),
                    ];
                    g.sweep_start_ghz = 2.0;
                    g.sweep_stop_ghz = 6.5;
                    *goal = g;
                    picked_f0 = Some(2.45);
                }
            });
            let mut remove_idx = None;
            let band_count = goal.bands.len();
            for (bi, b) in goal.bands.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("B{}", bi + 1)).color(ACCENT).small());
                    ui.add(
                        egui::DragValue::new(&mut b.f_start_ghz)
                            .speed(0.02)
                            .range(0.1..=80.0),
                    );
                    ui.label("-");
                    ui.add(
                        egui::DragValue::new(&mut b.f_stop_ghz)
                            .speed(0.02)
                            .range(0.1..=80.0),
                    );
                    ui.add(
                        egui::DragValue::new(&mut b.target_s11_db)
                            .speed(0.5)
                            .range(-35.0..=-6.0)
                            .suffix("dB"),
                    );
                    if band_count > 1 && accent_button(ui, "X", false).clicked() {
                        remove_idx = Some(bi);
                    }
                });
            }
            if let Some(ri) = remove_idx {
                goal.bands.remove(ri);
            }
            drag_row(
                ui,
                "Target Theta°",
                &mut goal.target_theta_deg,
                1.0,
                0.0..=75.0,
            );
            drag_row(ui, "W S11", &mut goal.w_s11, 0.05, 0.0..=5.0);
            drag_row(ui, "W Gain", &mut goal.w_gain, 0.05, 0.0..=5.0);
            drag_row(ui, "W BW", &mut goal.w_bw, 0.05, 0.0..=5.0);
            drag_row(ui, "W SLL/FB", &mut goal.w_sll, 0.05, 0.0..=5.0);
        });
    picked_f0
}

fn paint_surrogate_s11_preview(ui: &mut egui::Ui, rec: &MlCandidateRecord) {
    let avail = ui.available_size().max(Vec2::new(200.0, 140.0));
    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, CornerRadius::ZERO, BG_DARK);
    p.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, BORDER),
        egui::StrokeKind::Inside,
    );
    if rec.pred_s11_freqs_ghz.len() < 2 {
        return;
    }
    let plot = Rect::from_min_max(
        rect.min + Vec2::new(48.0, 24.0),
        rect.max - Vec2::new(16.0, 24.0),
    );
    p.rect_stroke(
        plot,
        CornerRadius::ZERO,
        Stroke::new(1.0, BORDER),
        egui::StrokeKind::Inside,
    );
    let f0 = *rec.pred_s11_freqs_ghz.first().unwrap();
    let f1 = (*rec.pred_s11_freqs_ghz.last().unwrap()).max(f0 + 0.05);
    let map = |f: f64, db: f64| -> Pos2 {
        let tx = ((f - f0) / (f1 - f0)).clamp(0.0, 1.0) as f32;
        let ty = ((db.clamp(-40.0, 0.0) + 40.0) / 40.0) as f32;
        Pos2::new(
            plot.left() + tx * plot.width(),
            plot.bottom() - ty * plot.height(),
        )
    };
    // -10 dB reference line
    let y10 = map(f0, -10.0).y;
    p.line_segment(
        [Pos2::new(plot.left(), y10), Pos2::new(plot.right(), y10)],
        Stroke::new(1.0, BORDER),
    );
    let pts: Vec<Pos2> = rec
        .pred_s11_freqs_ghz
        .iter()
        .zip(rec.pred_s11_db.iter())
        .map(|(&f, &db)| map(f, db))
        .collect();
    for w in pts.windows(2) {
        p.line_segment([w[0], w[1]], Stroke::new(2.0, ACCENT));
    }
    p.text(
        Pos2::new(plot.left(), rect.top() + 5.0),
        egui::Align2::LEFT_TOP,
        format!(
            "SURROGATE PREDICTED S11 (1-SHOT PREVIEW)  |  UNCERTAINTY: {:.2} dB  |  CLICK VERIFY FINE FOR FDTD",
            rec.surrogate_uncertainty_db
        ),
        egui::FontId::monospace(10.0),
        ACCENT,
    );
    p.text(
        Pos2::new(plot.left() - 4.0, plot.top()),
        egui::Align2::RIGHT_TOP,
        "0 dB",
        egui::FontId::monospace(9.5),
        TEXT_MUTED,
    );
    p.text(
        Pos2::new(plot.left() - 4.0, plot.bottom()),
        egui::Align2::RIGHT_BOTTOM,
        "-40 dB",
        egui::FontId::monospace(9.5),
        TEXT_MUTED,
    );
}

fn paint_simple_copper(ui: &mut egui::Ui, rec: Option<&CandidateRecord>) {
    let avail = ui.available_size().max(Vec2::new(200.0, 140.0));
    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, CornerRadius::ZERO, BG_DARK);
    p.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, BORDER),
        egui::StrokeKind::Inside,
    );
    if let Some(rec) = rec {
        draw_copper_rects(&p, rect.shrink(18.0), &rec.copper_rects, rec.board_bounds);
    }
}

fn paint_hof_card(
    ui: &mut egui::Ui,
    rank: usize,
    badge: &str,
    metrics: &gpuems_evo::CandidateMetrics,
    copper: &[[f64; 4]],
    board: [f64; 4],
    selected: bool,
) -> egui::Response {
    let size = Vec2::new(142.0, 108.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let p = ui.painter().with_clip_rect(rect);

    let fill = if selected {
        ACCENT_DARK
    } else if resp.hovered() {
        Color32::from_rgb(0x2a, 0x2a, 0x2a)
    } else {
        BG_ELEVATED
    };
    let border = if selected || resp.hovered() {
        ACCENT
    } else {
        BORDER
    };
    p.rect_filled(rect, CornerRadius::ZERO, fill);
    p.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(if selected { 1.5 } else { 1.0 }, border),
        egui::StrokeKind::Inside,
    );

    let thumb = Rect::from_min_max(
        rect.min + Vec2::new(5.0, 16.0),
        Pos2::new(rect.right() - 5.0, rect.bottom() - 26.0),
    );
    draw_copper_rects(&p, thumb, copper, board);

    p.text(
        rect.min + Vec2::new(5.0, 3.0),
        egui::Align2::LEFT_TOP,
        format!("#{rank} Fit {:.1} [{badge}]", metrics.fitness),
        egui::FontId::monospace(9.5),
        ACCENT,
    );
    p.text(
        Pos2::new(rect.left() + 5.0, rect.bottom() - 22.0),
        egui::Align2::LEFT_TOP,
        format!(
            "S11:{:.1}dB  D:{:.1}dBi",
            metrics.worst_inband_s11_db, metrics.target_dbi
        ),
        egui::FontId::monospace(9.0),
        TEXT,
    );
    p.text(
        Pos2::new(rect.left() + 5.0, rect.bottom() - 11.0),
        egui::Align2::LEFT_TOP,
        format!("f:{:.3}G  BW:{:.0}M", metrics.f_res_ghz, metrics.bw_mhz),
        egui::FontId::monospace(9.0),
        TEXT_MUTED,
    );
    resp
}

fn draw_copper_rects(p: &egui::Painter, rect: Rect, copper: &[[f64; 4]], board: [f64; 4]) {
    let dx = (board[2] - board[0]).max(1.0);
    let dy = (board[3] - board[1]).max(1.0);
    let scale = (rect.width() / dx as f32).min(rect.height() / dy as f32);
    let cx = 0.5 * (board[0] + board[2]);
    let cy = 0.5 * (board[1] + board[3]);
    let map = |x: f64, y: f64| -> Pos2 {
        Pos2::new(
            rect.center().x + ((x - cx) as f32) * scale,
            rect.center().y - ((y - cy) as f32) * scale,
        )
    };
    let sb = Rect::from_two_pos(map(board[0], board[3]), map(board[2], board[1]));
    p.rect_filled(sb, CornerRadius::ZERO, Color32::from_rgb(0x19, 0x2f, 0x20));
    p.rect_stroke(
        sb,
        CornerRadius::ZERO,
        Stroke::new(0.8, OK),
        egui::StrokeKind::Inside,
    );
    for r in copper {
        let cr = Rect::from_two_pos(map(r[0], r[3]), map(r[2], r[1]));
        p.rect_filled(cr, CornerRadius::ZERO, ACCENT);
    }
}

fn draw_prob_heatmap(p: &egui::Painter, rect: Rect, res: usize, probs: &[f32]) {
    if res == 0 || probs.len() != res * res {
        return;
    }
    let side = rect.width().min(rect.height());
    let box_rect = Rect::from_center_size(rect.center(), Vec2::splat(side));
    let cell = side / res as f32;
    for iy in 0..res {
        for ix in 0..res {
            let v = probs[iy * res + ix].clamp(0.0, 1.0);
            // Dark charcoal (#212121) -> #ffab40 copper accent ramp
            let r = (33.0 + v * (255.0 - 33.0)) as u8;
            let g = (33.0 + v * (171.0 - 33.0)) as u8;
            let b = (33.0 + v * (64.0 - 33.0)) as u8;
            let x0 = box_rect.left() + ix as f32 * cell;
            let y0 = box_rect.bottom() - (iy + 1) as f32 * cell;
            p.rect_filled(
                Rect::from_min_size(Pos2::new(x0, y0), Vec2::splat(cell + 0.5)),
                CornerRadius::ZERO,
                Color32::from_rgb(r, g, b),
            );
        }
    }
    p.rect_stroke(
        box_rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, ACCENT),
        egui::StrokeKind::Inside,
    );
}

fn drag_row(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f64,
    speed: f64,
    range: std::ops::RangeInclusive<f64>,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{label:<14}"))
                .small()
                .color(TEXT_MUTED),
        );
        ui.add(egui::DragValue::new(val).speed(speed).range(range));
    });
}

fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_evo::CandidateMetrics;
    use gpuems_ml::CopperGrid;

    fn mock_ml_rec(id: usize, fitness: f64) -> MlCandidateRecord {
        MlCandidateRecord {
            id,
            iteration: 0,
            metrics: CandidateMetrics {
                fitness,
                ..CandidateMetrics::default()
            },
            fdtd_verified: true,
            fine_verified: false,
            surrogate_pred_fitness: fitness as f32,
            surrogate_s11_mae_db: 1.2,
            surrogate_uncertainty_db: 0.8,
            pred_s11_freqs_ghz: Vec::new(),
            pred_s11_db: Vec::new(),
            copper_grid: CopperGrid::empty(32),
            prob_map: Vec::new(),
            luau_source: String::new(),
            copper_rects: Vec::new(),
            board_bounds: [-10.0, -10.0, 10.0, 10.0],
        }
    }

    #[test]
    fn ml_hof_auto_targets_best_until_user_inspects_other() {
        let mut ws = SynthWorkspace::new(egui::Context::default());
        ws.ingest_ml_candidate(mock_ml_rec(1, 5.0), None, None);
        assert_eq!(ws.ml_selected_id, Some(1));
        assert!(ws.ml_auto_follow);

        ws.ingest_ml_candidate(mock_ml_rec(2, 12.5), None, None);
        assert_eq!(ws.ml_selected_id, Some(2));

        ws.ingest_ml_candidate(mock_ml_rec(3, 8.0), None, None);
        assert_eq!(ws.ml_selected_id, Some(2));

        ws.select_ml_candidate(3);
        assert!(!ws.ml_auto_follow);
        assert_eq!(ws.ml_selected_id, Some(3));

        ws.ingest_ml_candidate(mock_ml_rec(4, 20.0), None, None);
        assert_eq!(ws.ml_selected_id, Some(3));

        ws.select_ml_candidate(4);
        assert!(ws.ml_auto_follow);
        ws.ingest_ml_candidate(mock_ml_rec(5, 25.0), None, None);
        assert_eq!(ws.ml_selected_id, Some(5));
    }
}
