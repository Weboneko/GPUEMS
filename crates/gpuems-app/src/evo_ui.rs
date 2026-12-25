//! Interactive `EVOLVE` desktop workspace (`#212121` / `#ffab40` / `0px` corners / IBM Plex Mono)
//! for Parametric Luau Optimization and Free-Form Planar Pixel Antenna Auto-Building.

use std::collections::HashMap;
use std::path::PathBuf;

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use gpuems_core::BackendChoice;
use gpuems_evo::{
    BandTarget, CandidateRecord, EvoCheckpoint, EvoConfig, EvoMode, GenerationStats, ParamBound,
    ParametricAlgo, PixelAntennaSpec, SymmetryMode, update_hall_of_fame,
};
use gpuems_gpu::FarFieldPattern;
use gpuems_lua::eval_scene_named;
use gpuems_openems::{PcbExportData, SParamMatrix};

use crate::evo_worker::{EvoCmd, EvoEvent, EvoWorker};
use crate::plots::{SParamPlotView, farfield_polar_ui};
use crate::theme::{
    ACCENT, ACCENT_DARK, BG, BG_DARK, BG_ELEVATED, BORDER, ERR, OK, TEXT, TEXT_MUTED, accent_button,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvoInspectorTab {
    Convergence,
    SParams,
    FarField,
    Copper2D,
}

/// Actions bubbled up to `GpuemsApp` from the `EVOLVE` workspace.
pub enum EvoAction {
    None,
    ApplyTo3dEm { luau_source: String, name: String },
    ExportKicad(PcbExportData),
    ExportGerber(PcbExportData),
}

pub struct EvoWorkspace {
    pub config: EvoConfig,
    worker: EvoWorker,
    pub running: bool,
    pub paused: bool,
    pub status_line: String,
    last_error: Option<String>,
    current_gen: usize,
    current_cand: usize,
    current_pop: usize,

    history: Vec<GenerationStats>,
    hall_of_fame: Vec<CandidateRecord>,
    all_records: Vec<CandidateRecord>,
    selected_id: Option<usize>,
    auto_follow_best: bool,
    cached_results: HashMap<usize, (Option<SParamMatrix>, Option<FarFieldPattern>)>,

    inspector_tab: EvoInspectorTab,
    plot_view: SParamPlotView,
    synced_luau_hash: u64,
}

impl EvoWorkspace {
    pub fn new(ctx: egui::Context) -> Self {
        Self {
            config: EvoConfig::default(),
            worker: EvoWorker::spawn(ctx),
            running: false,
            paused: false,
            status_line: "READY — scan Luau ems.param() or switch to PIXEL AUTO-BUILD".into(),
            last_error: None,
            current_gen: 0,
            current_cand: 0,
            current_pop: 12,
            history: Vec::new(),
            hall_of_fame: Vec::new(),
            all_records: Vec::new(),
            selected_id: None,
            auto_follow_best: true,
            cached_results: HashMap::new(),
            inspector_tab: EvoInspectorTab::Convergence,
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
        self.config.luau_source = source.to_owned();
        if let Ok(eval) = eval_scene_named(source, "evo_scan.luau") {
            let old_locks: HashMap<String, (f64, f64, bool)> = self
                .config
                .bounds
                .iter()
                .map(|b| (b.name.clone(), (b.min, b.max, b.locked)))
                .collect();
            self.config.bounds = eval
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
            // Auto-sync primary target frequency from script excitation
            if let gpuems_core::ExcitationSpec::Gaussian { f0, .. } = eval.scene.excitation
                && f0 > 1e7
                && self.hall_of_fame.is_empty()
            {
                self.config.goal = gpuems_evo::FitnessGoal::for_center_ghz(f0 * 1e-9);
            }
        }
    }

    pub fn drain_events(&mut self) {
        while let Some(ev) = self.worker.try_recv() {
            match ev {
                EvoEvent::Progress {
                    generation,
                    candidate_idx,
                    pop_size,
                    status,
                } => {
                    self.current_gen = generation;
                    self.current_cand = candidate_idx;
                    self.current_pop = pop_size;
                    self.status_line = status;
                }
                EvoEvent::CandidateEvaluated {
                    record,
                    sparam,
                    farfield,
                } => {
                    self.ingest_candidate(*record, sparam, farfield);
                }
                EvoEvent::GenerationComplete { stats } => {
                    self.history.push(stats);
                    if self.auto_follow_best
                        && let Some(best) = self.hall_of_fame.first()
                    {
                        self.selected_id = Some(best.id);
                    }
                }
                EvoEvent::FineVerified {
                    record,
                    sparam,
                    farfield,
                } => {
                    let id = record.id;
                    self.cached_results.insert(id, (sparam, farfield));
                    if let Some(slot) = self.hall_of_fame.iter_mut().find(|r| r.id == id) {
                        *slot = (*record).clone();
                    }
                    if let Some(slot) = self.all_records.iter_mut().find(|r| r.id == id) {
                        *slot = (*record).clone();
                    }
                    self.hall_of_fame
                        .sort_by(|a, b| b.metrics.fitness.total_cmp(&a.metrics.fitness));
                    if self.auto_follow_best {
                        self.selected_id = self.hall_of_fame.first().map(|r| r.id);
                    } else {
                        self.selected_id = Some(id);
                    }
                    self.status_line = format!(
                        "Fine-verified #{id}: S11={:.2} dB | Gain={:.2} dBi",
                        record.metrics.worst_inband_s11_db, record.metrics.target_dbi
                    );
                }
                EvoEvent::Finished { reason } => {
                    self.running = false;
                    self.paused = false;
                    self.status_line = reason;
                }
                EvoEvent::Error(msg) => {
                    self.last_error = Some(msg);
                    if self.hall_of_fame.is_empty() && self.all_records.is_empty() {
                        self.running = false;
                    }
                }
            }
        }
    }

    pub fn status_summary(&self) -> String {
        if let Some(best) = self.hall_of_fame.first() {
            format!(
                "EVO {} | Best Fit {:.1} | S11 {:.1} dB | Gain {:.2} dBi",
                if self.running { "RUNNING" } else { "IDLE" },
                best.metrics.fitness,
                best.metrics.worst_inband_s11_db,
                best.metrics.target_dbi,
            )
        } else {
            format!("EVO: {}", self.status_line)
        }
    }

    pub fn start_run(
        &mut self,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
    ) {
        if self.config.mode == EvoMode::ParametricLuau {
            self.sync_from_luau(luau_source, false);
        }
        self.config.backend = backend;
        self.running = true;
        self.paused = false;
        self.last_error = None;
        self.history.clear();
        self.hall_of_fame.clear();
        self.all_records.clear();
        self.cached_results.clear();
        self.selected_id = None;
        self.auto_follow_best = true;
        self.status_line = "Starting evolution...".into();
        let ckpt_path = project_dir.map(|d| d.join("evo_checkpoint.json"));
        self.worker.send(EvoCmd::StartFresh {
            config: Box::new(self.config.clone()),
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

    fn selected_record(&self) -> Option<&CandidateRecord> {
        let id = self.selected_id?;
        self.hall_of_fame
            .iter()
            .find(|r| r.id == id)
            .or_else(|| self.all_records.iter().find(|r| r.id == id))
    }

    fn load_checkpoint_dialog(&mut self, project_dir: Option<PathBuf>) {
        let mut dlg = rfd::FileDialog::new().add_filter("GPUEMS Evo Checkpoint", &["json"]);
        if let Some(d) = &project_dir {
            dlg = dlg.set_directory(d);
        }
        let Some(path) = dlg.pick_file() else {
            return;
        };
        match EvoCheckpoint::load_file(&path) {
            Ok(ckpt) => {
                self.config = ckpt.config.clone();
                self.history = ckpt.history.clone();
                self.hall_of_fame = ckpt.hall_of_fame.clone();
                self.auto_follow_best = true;
                self.selected_id = self.hall_of_fame.first().map(|r| r.id);
                self.running = true;
                self.paused = false;
                self.last_error = None;
                self.status_line = format!("Resuming checkpoint from Gen {}...", ckpt.generation);
                self.worker.send(EvoCmd::ResumeCheckpoint {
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
    ) -> EvoAction {
        let mut action = EvoAction::None;

        // Left Control Dock
        egui::Panel::left("evo_left_dock")
            .resizable(true)
            .default_size(340.0)
            .min_size(290.0)
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("evo_left_scroll")
                    .show(ui, |ui| {
                        self.left_controls(ui, backend, luau_source, project_dir.clone());
                    });
            });

        // Right Workspace: Hall of Fame + Inspector Tabs + Live Candidate Table
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                // Bottom: Live Evaluation Log Table
                egui::Panel::bottom("evo_history_table")
                    .resizable(true)
                    .default_size(195.0)
                    .min_size(110.0)
                    .frame(Frame::new().fill(BG_DARK).inner_margin(Margin::ZERO))
                    .show(ui, |ui| {
                        self.candidate_table_ui(ui);
                    });

                // Top + Main: Hall of Fame Strip + Selected Inspector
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
        // Mode & Run Controls
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("EVOLUTIONARY SYNTHESIS")
                        .color(ACCENT)
                        .small(),
                );
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    if accent_button(
                        ui,
                        "PARAMETRIC LUAU",
                        self.config.mode == EvoMode::ParametricLuau,
                    )
                    .clicked()
                    {
                        self.config.mode = EvoMode::ParametricLuau;
                        self.sync_from_luau(luau_source, false);
                    }
                    if accent_button(
                        ui,
                        "PIXEL AUTO-BUILD",
                        self.config.mode == EvoMode::PixelAutoBuild,
                    )
                    .clicked()
                    {
                        self.config.mode = EvoMode::PixelAutoBuild;
                    }
                });

                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    if !self.running {
                        if accent_button(ui, "START EVOLUTION", true).clicked() {
                            self.start_run(backend, luau_source, project_dir.clone());
                        }
                        if accent_button(ui, "RESUME JSON", false).clicked() {
                            self.load_checkpoint_dialog(project_dir.clone());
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

        // Mode-Specific Genome Panel
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| match self.config.mode {
                EvoMode::ParametricLuau => {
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
                            if accent_button(ui, algo.label(), self.config.algo == algo).clicked() {
                                self.config.algo = algo;
                            }
                        }
                    });
                    ui.add_space(3.0);
                    if self.config.bounds.is_empty() {
                        ui.label(
                            RichText::new(
                                "No ems.param(name, default, {min, max}) found in active script.",
                            )
                            .color(TEXT_MUTED)
                            .small(),
                        );
                    } else {
                        for b in &mut self.config.bounds {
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
                }
                EvoMode::PixelAutoBuild => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("PIXEL AUTO-BUILDER").color(ACCENT).small());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if accent_button(ui, "AUTO-SIZE", false)
                                .on_hover_text("Size canvas automatically for primary target f0")
                                .clicked()
                            {
                                let f0 = self.config.goal.primary_f0_ghz();
                                let er = self.config.pixel_spec.eps_r;
                                let h = self.config.pixel_spec.h_mm;
                                self.config.pixel_spec = PixelAntennaSpec::for_frequency(f0, er, h);
                            }
                        });
                    });
                    let sp = &mut self.config.pixel_spec;
                    drag_row(ui, "f0 [GHz]", &mut sp.f0_ghz, 0.05, 0.3..=60.0);
                    drag_row(ui, "eps_r", &mut sp.eps_r, 0.05, 1.0..=20.0);
                    drag_row(ui, "h [mm]", &mut sp.h_mm, 0.02, 0.1..=6.0);
                    drag_row(ui, "Canvas W [mm]", &mut sp.canvas_w_mm, 0.5, 4.0..=140.0);
                    drag_row(ui, "Canvas H [mm]", &mut sp.canvas_h_mm, 0.5, 4.0..=140.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Grid Nx x Ny").color(TEXT_MUTED).small());
                        ui.add(egui::DragValue::new(&mut sp.nx).range(6..=20));
                        ui.label("x");
                        ui.add(egui::DragValue::new(&mut sp.ny).range(6..=20));
                        let (px, py) = sp.pixel_size_mm();
                        ui.label(
                            RichText::new(format!("({px:.2}x{py:.2} mm)"))
                                .color(OK)
                                .small(),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Symmetry").color(TEXT_MUTED).small());
                        for sym in SymmetryMode::ALL {
                            if accent_button(ui, sym.label(), sp.symmetry == sym).clicked() {
                                sp.symmetry = sym;
                            }
                        }
                    });
                    ui.checkbox(&mut sp.allow_parasitics, "Allow parasitic islands");
                }
            });

        ui.add_space(4.0);

        // Frequency Bands & RF Goals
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
                            self.config
                                .goal
                                .bands
                                .push(BandTarget::single_freq(2.45, 0.05, -15.0));
                        }
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    if accent_button(ui, "2.4G", false).clicked() {
                        self.config.goal = gpuems_evo::FitnessGoal::for_center_ghz(2.45);
                        self.config.pixel_spec = PixelAntennaSpec::for_frequency(
                            2.45,
                            self.config.pixel_spec.eps_r,
                            self.config.pixel_spec.h_mm,
                        );
                    }
                    if accent_button(ui, "5.8G", false).clicked() {
                        self.config.goal = gpuems_evo::FitnessGoal::for_center_ghz(5.8);
                        self.config.pixel_spec = PixelAntennaSpec::for_frequency(
                            5.8,
                            self.config.pixel_spec.eps_r,
                            self.config.pixel_spec.h_mm,
                        );
                    }
                    if accent_button(ui, "DUAL 2.4+5.8", false).clicked() {
                        let mut g = gpuems_evo::FitnessGoal::for_center_ghz(5.8);
                        g.bands = vec![
                            BandTarget::single_freq(2.45, 0.04, -15.0),
                            BandTarget::single_freq(5.80, 0.06, -15.0),
                        ];
                        g.sweep_start_ghz = 2.0;
                        g.sweep_stop_ghz = 6.5;
                        self.config.goal = g;
                    }
                });
                let mut remove_idx = None;
                let band_count = self.config.goal.bands.len();
                for (bi, b) in self.config.goal.bands.iter_mut().enumerate() {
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
                    self.config.goal.bands.remove(ri);
                }

                let g = &mut self.config.goal;
                drag_row(
                    ui,
                    "Target Theta°",
                    &mut g.target_theta_deg,
                    1.0,
                    0.0..=75.0,
                );
                drag_row(ui, "W S11", &mut g.w_s11, 0.05, 0.0..=5.0);
                drag_row(ui, "W Gain", &mut g.w_gain, 0.05, 0.0..=5.0);
                drag_row(ui, "W BW", &mut g.w_bw, 0.05, 0.0..=5.0);
                drag_row(ui, "W SLL/FB", &mut g.w_sll, 0.05, 0.0..=5.0);
            });

        ui.add_space(4.0);

        // Run Budget & Two-Fidelity Settings
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(RichText::new("BUDGET & FIDELITY").color(ACCENT).small());
                ui.horizontal(|ui| {
                    if accent_button(ui, "QUICK (12x15)", false).clicked() {
                        self.config.pop_size = 12;
                        self.config.max_generations = 15;
                        self.config.fidelity.use_coarse_search = true;
                    }
                    if accent_button(ui, "DEEP (24x60)", false).clicked() {
                        self.config.pop_size = 24;
                        self.config.max_generations = 60;
                        self.config.fidelity.use_coarse_search = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Pop").color(TEXT_MUTED).small());
                    ui.add(egui::DragValue::new(&mut self.config.pop_size).range(4..=64));
                    ui.label(RichText::new("Gens").color(TEXT_MUTED).small());
                    ui.add(egui::DragValue::new(&mut self.config.max_generations).range(1..=200));
                    ui.label(RichText::new("Seed").color(TEXT_MUTED).small());
                    ui.add(egui::DragValue::new(&mut self.config.seed));
                });
                ui.checkbox(
                    &mut self.config.fidelity.use_coarse_search,
                    "Coarse-to-Fine GPU screening (auto fine-verifies winner)",
                );
                if self.config.fidelity.use_coarse_search {
                    drag_row(
                        ui,
                        "Coarse scale",
                        &mut self.config.fidelity.coarse_mesh_scale,
                        0.05,
                        1.0..=3.0,
                    );
                }
            });
    }

    fn hall_of_fame_and_inspector(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
    ) -> EvoAction {
        let mut action = EvoAction::None;

        // Top Hall-of-Fame Copper Gallery
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("HALL OF FAME (TOP DESIGNS)").color(ACCENT).small());
                    if self.running {
                        let frac = (self.current_gen as f32 * self.current_pop as f32
                            + self.current_cand as f32)
                            / (self.config.max_generations.max(1) * self.current_pop.max(1)) as f32;
                        ui.label(
                            RichText::new(format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0)))
                                .color(OK)
                                .small(),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, "AUTO-TARGET #1", self.auto_follow_best)
                            .on_hover_text(
                                "Automatically keep inspector locked onto the #1 best design",
                            )
                            .clicked()
                        {
                            self.auto_follow_best = !self.auto_follow_best;
                            if self.auto_follow_best {
                                self.selected_id = self.hall_of_fame.first().map(|r| r.id);
                            }
                        }
                    });
                });
                ui.add_space(4.0);
                if self.hall_of_fame.is_empty() {
                    ui.label(
                        RichText::new("Click START EVOLUTION to evolve parametric Luau designs or auto-build a manufacturable planar antenna on GPU.")
                            .color(TEXT_MUTED)
                            .small(),
                    );
                } else {
                    let hof_clone = self.hall_of_fame.clone();
                    egui::ScrollArea::horizontal()
                        .id_salt("evo_hof_scroll")
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for (rank, rec) in hof_clone.iter().take(6).enumerate() {
                                    let selected = self.selected_id == Some(rec.id);
                                    if paint_hof_card(ui, rank + 1, rec, selected).clicked() {
                                        self.select_candidate(rec.id);
                                    }
                                }
                            });
                        });
                }
            });

        ui.add_space(4.0);

        // Inspector Toolbar & Actions for Selected Candidate
        let sel_clone = self.selected_record().cloned();
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if accent_button(
                        ui,
                        "CONVERGENCE",
                        self.inspector_tab == EvoInspectorTab::Convergence,
                    )
                    .clicked()
                    {
                        self.inspector_tab = EvoInspectorTab::Convergence;
                    }
                    if accent_button(
                        ui,
                        "S-PARAMS",
                        self.inspector_tab == EvoInspectorTab::SParams,
                    )
                    .clicked()
                    {
                        self.inspector_tab = EvoInspectorTab::SParams;
                    }
                    if accent_button(
                        ui,
                        "FAR-FIELD",
                        self.inspector_tab == EvoInspectorTab::FarField,
                    )
                    .clicked()
                    {
                        self.inspector_tab = EvoInspectorTab::FarField;
                    }
                    if accent_button(
                        ui,
                        "COPPER 2D",
                        self.inspector_tab == EvoInspectorTab::Copper2D,
                    )
                    .clicked()
                    {
                        self.inspector_tab = EvoInspectorTab::Copper2D;
                    }

                    if let Some(rec) = &sel_clone {
                        ui.separator();
                        if accent_button(ui, "APPLY -> 3D EM", true).clicked() {
                            action = EvoAction::ApplyTo3dEm {
                                luau_source: rec.luau_source.clone(),
                                name: format!("evolved_cand_{}", rec.id),
                            };
                        }
                        if !self.running && accent_button(ui, "VERIFY FINE", false).clicked() {
                            self.running = true;
                            self.status_line = format!("Fine-verifying #{}...", rec.id);
                            self.worker.send(EvoCmd::VerifyFine {
                                record: Box::new(rec.clone()),
                                backend,
                                goal: self.config.goal.clone(),
                            });
                        }
                        if accent_button(ui, "KICAD", false).clicked()
                            && let Ok(eval) = eval_scene_named(&rec.luau_source, "evo_export.luau")
                            && let Ok(pcb) = PcbExportData::from_scene(&eval.scene)
                        {
                            action = EvoAction::ExportKicad(pcb);
                        }
                        if accent_button(ui, "GERBER", false).clicked()
                            && let Ok(eval) = eval_scene_named(&rec.luau_source, "evo_export.luau")
                            && let Ok(pcb) = PcbExportData::from_scene(&eval.scene)
                        {
                            action = EvoAction::ExportGerber(pcb);
                        }
                    }
                });
            });

        // Inspector Body
        let cached = self
            .selected_id
            .and_then(|id| self.cached_results.get(&id).cloned());
        match self.inspector_tab {
            EvoInspectorTab::Convergence => self.paint_convergence_plot(ui),
            EvoInspectorTab::SParams => {
                let sp = cached.as_ref().and_then(|(s, _)| s.as_ref());
                self.plot_view.ui(ui, sp, "CANDIDATE S11");
            }
            EvoInspectorTab::FarField => {
                let ff = cached.as_ref().and_then(|(_, f)| f.as_ref());
                farfield_polar_ui(ui, ff);
            }
            EvoInspectorTab::Copper2D => {
                self.paint_selected_copper(ui, sel_clone.as_ref());
            }
        }

        action
    }

    fn paint_convergence_plot(&self, ui: &mut egui::Ui) {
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

        if self.history.is_empty() {
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "CONVERGENCE CURVE APPEARS AFTER GENERATION 1",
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
        for h in &self.history {
            lo = lo.min(h.mean_fitness).min(h.best_fitness);
            hi = hi.max(h.mean_fitness).max(h.best_fitness);
        }
        if (hi - lo).abs() < 1e-3 {
            lo -= 1.0;
            hi += 1.0;
        }
        let n = self.history.len().max(2);
        let map = |idx: usize, val: f64| -> Pos2 {
            let tx = idx as f32 / (n - 1).max(1) as f32;
            let ty = ((val - lo) / (hi - lo)) as f32;
            Pos2::new(
                plot.left() + tx * plot.width(),
                plot.bottom() - ty * plot.height(),
            )
        };

        let mean_pts: Vec<Pos2> = self
            .history
            .iter()
            .enumerate()
            .map(|(i, h)| map(i, h.mean_fitness))
            .collect();
        let best_pts: Vec<Pos2> = self
            .history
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
        for &pt in &best_pts {
            p.rect_filled(
                Rect::from_center_size(pt, Vec2::splat(4.0)),
                CornerRadius::ZERO,
                ACCENT,
            );
        }

        p.text(
            Pos2::new(plot.left(), rect.top() + 5.0),
            egui::Align2::LEFT_TOP,
            "FITNESS vs GENERATION  [ORANGE: BEST | GRAY: MEAN]",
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

    fn paint_selected_copper(&self, ui: &mut egui::Ui, rec: Option<&CandidateRecord>) {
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
            p.text(
                rect.left_bottom() + Vec2::new(8.0, -6.0),
                egui::Align2::LEFT_BOTTOM,
                format!(
                    "#{} | {} copper rects | S11={:.2} dB @ {:.3} GHz | Gain={:.2} dBi | F/B={:.1} dB",
                    rec.id,
                    rec.copper_rects.len(),
                    rec.metrics.worst_inband_s11_db,
                    rec.metrics.f_res_ghz,
                    rec.metrics.target_dbi,
                    rec.metrics.fb_db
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
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "EVALUATION HISTORY ({} candidates)",
                        self.all_records.len()
                    ))
                    .color(ACCENT)
                    .small(),
                );
                egui::ScrollArea::vertical()
                    .id_salt("evo_table_scroll")
                    .show(ui, |ui| {
                        let mut picked = None;
                        for rec in self.all_records.iter().rev() {
                            let sel = self.selected_id == Some(rec.id);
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
                            if ui
                                .selectable_label(sel, RichText::new(line).small())
                                .clicked()
                            {
                                picked = Some(rec.id);
                            }
                        }
                        if let Some(id) = picked {
                            self.select_candidate(id);
                        }
                    });
            });
    }

    fn ingest_candidate(
        &mut self,
        record: CandidateRecord,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    ) {
        let id = record.id;
        self.cached_results.insert(id, (sparam, farfield));
        update_hall_of_fame(&mut self.hall_of_fame, record.clone(), 8);
        self.all_records.push(record);
        if self.all_records.len() > 256 {
            self.all_records.remove(0);
        }
        if self.auto_follow_best || self.selected_id.is_none() {
            self.selected_id = self.hall_of_fame.first().map(|r| r.id);
        }
    }

    fn select_candidate(&mut self, id: usize) {
        self.selected_id = Some(id);
        // Selecting #1 keeps/re-enables auto-follow; selecting another pauses it for manual inspection
        self.auto_follow_best = self.hall_of_fame.first().is_some_and(|best| best.id == id);
    }
}

fn paint_hof_card(
    ui: &mut egui::Ui,
    rank: usize,
    rec: &CandidateRecord,
    selected: bool,
) -> egui::Response {
    let size = Vec2::new(138.0, 108.0);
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
    draw_copper_rects(&p, thumb, &rec.copper_rects, rec.board_bounds);

    let badge = if rec.fine_verified { "FINE" } else { "CRSE" };
    p.text(
        rect.min + Vec2::new(5.0, 3.0),
        egui::Align2::LEFT_TOP,
        format!("#{rank}  Fit {:.1} [{badge}]", rec.metrics.fitness),
        egui::FontId::monospace(9.5),
        ACCENT,
    );
    p.text(
        Pos2::new(rect.left() + 5.0, rect.bottom() - 22.0),
        egui::Align2::LEFT_TOP,
        format!(
            "S11:{:.1}dB  D:{:.1}dBi",
            rec.metrics.worst_inband_s11_db, rec.metrics.target_dbi
        ),
        egui::FontId::monospace(9.0),
        TEXT,
    );
    p.text(
        Pos2::new(rect.left() + 5.0, rect.bottom() - 11.0),
        egui::Align2::LEFT_TOP,
        format!(
            "f:{:.3}G  BW:{:.0}M",
            rec.metrics.f_res_ghz, rec.metrics.bw_mhz
        ),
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
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_evo::CandidateMetrics;

    fn mock_rec(id: usize, fitness: f64) -> CandidateRecord {
        CandidateRecord {
            id,
            generation: 0,
            candidate_idx: id,
            metrics: CandidateMetrics {
                fitness,
                ..CandidateMetrics::default()
            },
            fine_verified: false,
            params: HashMap::new(),
            pixel_genome: None,
            luau_source: String::new(),
            copper_rects: Vec::new(),
            board_bounds: [-10.0, -10.0, 10.0, 10.0],
        }
    }

    #[test]
    fn hof_auto_targets_best_design_until_user_inspects_other() {
        let mut ws = EvoWorkspace::new(egui::Context::default());
        ws.ingest_candidate(mock_rec(1, 5.0), None, None);
        assert_eq!(ws.selected_id, Some(1));
        assert!(ws.auto_follow_best);

        // Better candidate arrives -> immediately auto-targets #2
        ws.ingest_candidate(mock_rec(2, 12.5), None, None);
        assert_eq!(ws.selected_id, Some(2));

        // Worse candidate arrives -> stays locked onto best (#2)
        ws.ingest_candidate(mock_rec(3, 8.0), None, None);
        assert_eq!(ws.selected_id, Some(2));

        // User clicks non-#1 candidate (#3) -> pauses auto-follow
        ws.select_candidate(3);
        assert!(!ws.auto_follow_best);
        assert_eq!(ws.selected_id, Some(3));

        // New #1 champion (#4) arrives -> respects user inspection of #3
        ws.ingest_candidate(mock_rec(4, 20.0), None, None);
        assert_eq!(ws.selected_id, Some(3));

        // Clicking #1 (#4) re-enables auto-follow
        ws.select_candidate(4);
        assert!(ws.auto_follow_best);
        ws.ingest_candidate(mock_rec(5, 25.0), None, None);
        assert_eq!(ws.selected_id, Some(5));
    }
}
