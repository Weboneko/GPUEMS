//! Commercial-grade `OPTIMIZE` workspace UI (`wgpu` + `egui`):
//! - Left dock: TuRBO GP / Full-Cov CMA-ES / DE / Local Polish + 1D/2D Sweep, auto-scanned
//!   `ems.param()` bounds/locks/log/step, multi-band S11 + multi-port S_ij + Far-Field RF goals,
//!   and automated Coarse -> Top-K Fine -> Fine Polish pipeline controls.
//! - Right workspace: Baseline + Top-8 Hall of Fame strip, Convergence curve, Baseline-vs-Champion
//!   S-Param/Smith & Far-Field overlays, Parameter Diff + Sensitivity Tornado, Interactive Pareto
//!   Scatter / 1D-2D Sweep Heatmap, 2D Copper preview, and clickable Evaluation History table.

use std::collections::HashMap;
use std::path::PathBuf;

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2,
};
use gpuems_core::BackendChoice;
use gpuems_gpu::FarFieldPattern;
use gpuems_lua::{OptEvalOutcome, eval_scene, eval_scene_for_opt};
use gpuems_openems::{PcbExportData, SParamMatrix};
use gpuems_opt::{
    BandTarget, CandidateRecord, EvalStage, FidelityConfig, FitnessGoal, OptAlgo, OptCheckpoint,
    OptConfig, ParamSpec, ParameterSpace, PortGoal, PortGoalKind, SweepConfig,
    compute_sensitivity_tornado, export_history_csv, update_hall_of_fame,
};

use crate::opt_worker::{OptCmd, OptEvent, OptWorker, RunKind};
use crate::plots::{SParamPlotView, farfield_polar_ui_with_baseline};
use crate::theme::{ACCENT, BG, BG_DARK, BORDER, ERR, OK, TEXT, TEXT_MUTED, accent_button};

const BG_ELEV: Color32 = Color32::from_rgb(0x2a, 0x2a, 0x2a);

const CYAN: Color32 = Color32::from_rgb(0x4f, 0xc3, 0xf7);
const PURPLE: Color32 = Color32::from_rgb(0xce, 0x93, 0xd8);
const GOLD: Color32 = Color32::from_rgb(0xff, 0xd5, 0x4f);

/// Action returned from `OptimizeWorkspace::ui` to `GpuemsApp`.
pub enum OptimizeAction {
    None,
    ApplyTo3dEm { luau_source: String, name: String },
    ExportKicad(Box<PcbExportData>),
    ExportGerber(Box<PcbExportData>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkMode {
    Optimize,
    Sweep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    Convergence,
    SParams,
    FarField,
    ParamsSens,
    ParetoSweep,
    Copper2D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomTab {
    EvalTable,
    Log,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KpiKind {
    Fitness,
    WorstS11,
    FreqRes,
    Gain,
    Bandwidth,
    S21,
}

impl KpiKind {
    const ALL: [KpiKind; 6] = [
        KpiKind::Fitness,
        KpiKind::WorstS11,
        KpiKind::FreqRes,
        KpiKind::Gain,
        KpiKind::Bandwidth,
        KpiKind::S21,
    ];

    fn label(self) -> &'static str {
        match self {
            KpiKind::Fitness => "Fitness",
            KpiKind::WorstS11 => "S11 [dB]",
            KpiKind::FreqRes => "f_res [GHz]",
            KpiKind::Gain => "Gain [dBi]",
            KpiKind::Bandwidth => "BW [MHz]",
            KpiKind::S21 => "S21 [dB]",
        }
    }

    fn extract(self, r: &CandidateRecord) -> f64 {
        match self {
            KpiKind::Fitness => r.metrics.fitness,
            KpiKind::WorstS11 => r.metrics.worst_inband_s11_db,
            KpiKind::FreqRes => r.metrics.f_res_ghz,
            KpiKind::Gain => r.metrics.target_dbi,
            KpiKind::Bandwidth => r.metrics.bw_mhz,
            KpiKind::S21 => r.metrics.s21_db.unwrap_or(-60.0),
        }
    }

    fn lower_is_better(self) -> bool {
        matches!(self, KpiKind::WorstS11)
    }
}

struct CachedEvalData {
    sparam: Option<SParamMatrix>,
    farfield: Option<FarFieldPattern>,
    pcb: Option<PcbExportData>,
}

#[derive(Default)]
struct SweepState {
    xs: Vec<f64>,
    ys: Vec<f64>,
    param_x: String,
    param_y: Option<String>,
    /// Keyed by `(ix, iy)` -> `CandidateRecord.id`.
    grid_ids: HashMap<(usize, usize), usize>,
    records: HashMap<usize, CandidateRecord>,
}

pub struct OptimizeWorkspace {
    worker: OptWorker,
    work_mode: WorkMode,
    inspector_tab: InspectorTab,
    bottom_tab: BottomTab,

    // Active run status
    pub running: bool,
    pub paused: bool,
    active_kind: Option<RunKind>,
    phase_stage: EvalStage,
    phase_message: String,
    progress_done: usize,
    progress_total: usize,
    eta_secs: f64,

    // Configuration
    algo: OptAlgo,
    max_evals: usize,
    pop_size: usize,
    seed: u64,
    goal: FitnessGoal,
    fidelity: FidelityConfig,
    space: ParameterSpace,
    sweep_cfg: SweepConfig,
    detected_ports: usize,
    last_scanned_source_hash: u64,
    scan_error: Option<String>,

    // Undo snapshot before last `APPLY -> 3D EM`
    undo_source: Option<String>,

    // Results & inspection
    baseline: Option<CandidateRecord>,
    history: Vec<CandidateRecord>,
    hall_of_fame: Vec<CandidateRecord>,
    cached_data: HashMap<usize, CachedEvalData>,
    selected_id: Option<usize>,
    auto_follow_best: bool,
    ard_importances: Option<Vec<f64>>,
    sweep_state: SweepState,

    // Plot controls
    sparam_view: SParamPlotView,
    sens_kpi: KpiKind,
    pareto_x: KpiKind,
    pareto_y: KpiKind,
    sweep_kpi: KpiKind,
    logs: Vec<String>,
}

impl OptimizeWorkspace {
    pub fn new(ctx: egui::Context) -> Self {
        Self {
            worker: OptWorker::spawn(ctx),
            work_mode: WorkMode::Optimize,
            inspector_tab: InspectorTab::Convergence,
            bottom_tab: BottomTab::EvalTable,
            running: false,
            paused: false,
            active_kind: None,
            phase_stage: EvalStage::Baseline,
            phase_message: "Ready — scan active Luau script and press START".into(),
            progress_done: 0,
            progress_total: 0,
            eta_secs: 0.0,
            algo: OptAlgo::TurboGp,
            max_evals: 32,
            pop_size: 8,
            seed: 42,
            goal: FitnessGoal::default(),
            fidelity: FidelityConfig::default(),
            space: ParameterSpace::new(Vec::new()),
            sweep_cfg: SweepConfig::default(),
            detected_ports: 1,
            last_scanned_source_hash: 0,
            scan_error: None,
            undo_source: None,
            baseline: None,
            history: Vec::new(),
            hall_of_fame: Vec::new(),
            cached_data: HashMap::new(),
            selected_id: None,
            auto_follow_best: true,
            ard_importances: None,
            sweep_state: SweepState::default(),
            sparam_view: SParamPlotView::default(),
            sens_kpi: KpiKind::Fitness,
            pareto_x: KpiKind::WorstS11,
            pareto_y: KpiKind::Gain,
            sweep_kpi: KpiKind::WorstS11,
            logs: Vec::new(),
        }
    }

    pub fn status_summary(&self) -> String {
        if self.running {
            let state = if self.paused { "PAUSED" } else { "RUNNING" };
            let eta = if self.eta_secs > 1.0 && !self.paused {
                format!(" | ETA {:.0}s", self.eta_secs)
            } else {
                String::new()
            };
            format!(
                "OPT [{state}] {} {}/{}{eta}",
                self.phase_stage.badge(),
                self.progress_done,
                self.progress_total.max(1)
            )
        } else if let Some(top) = self.hall_of_fame.first() {
            format!(
                "OPT CHAMPION #{} [{}] | Fit {:.2} | S11 {:.1} dB @ {:.3} GHz | Gain {:.2} dBi",
                top.id,
                top.stage.badge(),
                top.metrics.fitness,
                top.metrics.worst_inband_s11_db,
                top.metrics.f_res_ghz,
                top.metrics.target_dbi,
            )
        } else {
            format!("OPT READY | {} params", self.space.dim())
        }
    }

    /// Scan `ems.param(...)`, excitation center frequency, and port count from the active Luau script.
    pub fn sync_from_luau(&mut self, source: &str, force: bool) {
        let h = hash_str(source);
        if !force && h == self.last_scanned_source_hash {
            return;
        }
        self.last_scanned_source_hash = h;
        self.scan_error = None;

        let res = eval_scene_for_opt(source, "active_scan.luau", &HashMap::new());
        match res {
            Ok(OptEvalOutcome::Feasible(out)) => {
                self.detected_ports = out.scene.ports.len().max(1);
                let prev_locks: HashMap<String, bool> = self
                    .space
                    .specs
                    .iter()
                    .map(|s| (s.name.clone(), s.locked))
                    .collect();
                let specs: Vec<ParamSpec> = out
                    .params
                    .iter()
                    .map(|p| {
                        let mut ps = ParamSpec::from(p);
                        if let Some(&lck) = prev_locks.get(&ps.name) {
                            ps.locked = lck;
                        }
                        ps
                    })
                    .collect();
                self.space = ParameterSpace::new(specs);

                // Auto-populate sweep param X if empty or stale
                if !self
                    .space
                    .specs
                    .iter()
                    .any(|s| s.name == self.sweep_cfg.param_x)
                {
                    self.sweep_cfg.param_x = self
                        .space
                        .specs
                        .first()
                        .map(|s| s.name.clone())
                        .unwrap_or_default();
                }

                // Auto-sync frequency band from script excitation if this is a fresh script
                if self.history.is_empty() {
                    if let Some(f0_hz) = out.scene.nf2ff.as_ref().and_then(|n| n.freqs_hz.first()) {
                        let f0_ghz = (*f0_hz * 1e-9).clamp(0.05, 120.0);
                        self.goal = FitnessGoal::for_center_ghz(f0_ghz);
                    } else if let gpuems_core::ExcitationSpec::Gaussian { f0, .. } =
                        out.scene.excitation
                    {
                        let f0_ghz = (f0 * 1e-9).clamp(0.05, 120.0);
                        self.goal = FitnessGoal::for_center_ghz(f0_ghz);
                    }
                }
            }
            Ok(OptEvalOutcome::Infeasible { params, .. }) => {
                let specs: Vec<ParamSpec> = params.iter().map(ParamSpec::from).collect();
                self.space = ParameterSpace::new(specs);
                self.scan_error = Some(
                    "Default parameters currently violate an ems.constraint(); optimizer will search for feasible points."
                        .into(),
                );
            }
            Err(e) => {
                // Fallback plain eval for clearer error message
                if let Err(e2) = eval_scene(source) {
                    self.scan_error = Some(format!("{e2}"));
                } else {
                    self.scan_error = Some(format!("{e}"));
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
        self.sync_from_luau(luau_source, false);
        if self.space.specs.is_empty() {
            self.push_log("ERROR: Active script declares no ems.param(...) variables.");
            return;
        }
        let config = self.build_config(backend, luau_source);
        match self.work_mode {
            WorkMode::Optimize => {
                if config.space.dim() == 0 {
                    self.push_log(
                        "ERROR: All parameters are locked. Unlock at least one parameter.",
                    );
                    return;
                }
                self.clear_run_state();
                let ckpt_path = project_dir.map(|d| d.join("opt_checkpoint.json"));
                self.running = true;
                self.paused = false;
                self.worker.send(OptCmd::StartOptimize {
                    config,
                    checkpoint_path: ckpt_path,
                });
            }
            WorkMode::Sweep => {
                if self.sweep_cfg.param_x.is_empty() {
                    self.push_log("ERROR: Select a sweep parameter first.");
                    return;
                }
                self.sweep_state = SweepState::default();
                self.inspector_tab = InspectorTab::ParetoSweep;
                self.running = true;
                self.paused = false;
                self.worker.send(OptCmd::StartSweep {
                    config,
                    sweep: self.sweep_cfg.clone(),
                });
            }
        }
    }

    pub fn stop_run(&mut self) {
        self.worker.request_stop();
        self.paused = false;
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        self.worker.set_paused(self.paused);
    }

    pub fn drain_events(&mut self) {
        for ev in self.worker.poll() {
            match ev {
                OptEvent::Started { kind, total_est } => {
                    self.running = true;
                    self.active_kind = Some(kind);
                    self.progress_done = 0;
                    self.progress_total = total_est;
                    self.eta_secs = 0.0;
                }
                OptEvent::Phase { stage, message } => {
                    self.phase_stage = stage;
                    self.phase_message = message.clone();
                    self.push_log(&format!("── {message}"));
                }
                OptEvent::BaselineReady {
                    record,
                    sparam,
                    farfield,
                    pcb,
                } => {
                    let rec = *record;
                    let id = rec.id;
                    self.cached_data.insert(
                        id,
                        CachedEvalData {
                            sparam,
                            farfield,
                            pcb,
                        },
                    );
                    self.baseline = Some(rec);
                    if self.selected_id.is_none() {
                        self.selected_id = Some(id);
                    }
                    self.progress_done = self.progress_done.max(1);
                }
                OptEvent::CandidateDone {
                    record,
                    sparam,
                    farfield,
                    pcb,
                    ard_importances,
                    eval_done,
                    eval_total,
                    eta_secs,
                } => {
                    let rec = *record;
                    let id = rec.id;
                    self.cached_data.insert(
                        id,
                        CachedEvalData {
                            sparam,
                            farfield,
                            pcb,
                        },
                    );
                    if ard_importances.is_some() {
                        self.ard_importances = ard_importances;
                    }
                    self.progress_done = eval_done;
                    self.progress_total = eval_total;
                    self.eta_secs = eta_secs;
                    update_hall_of_fame(&mut self.hall_of_fame, &self.space, rec.clone(), 8);
                    self.history.push(rec);
                    if self.auto_follow_best
                        && let Some(top) = self.hall_of_fame.first()
                    {
                        self.selected_id = Some(top.id);
                    }
                }
                OptEvent::SweepGridReady {
                    xs,
                    ys,
                    param_x,
                    param_y,
                } => {
                    self.sweep_state = SweepState {
                        xs,
                        ys,
                        param_x,
                        param_y,
                        grid_ids: HashMap::new(),
                        records: HashMap::new(),
                    };
                }
                OptEvent::SweepPointDone {
                    ix,
                    iy,
                    record,
                    sparam,
                    farfield,
                    pcb,
                    done,
                    total,
                } => {
                    let rec = *record;
                    let id = 100_000 + rec.id;
                    let mut stored = rec;
                    stored.id = id;
                    self.cached_data.insert(
                        id,
                        CachedEvalData {
                            sparam,
                            farfield,
                            pcb,
                        },
                    );
                    self.sweep_state.grid_ids.insert((ix, iy), id);
                    self.sweep_state.records.insert(id, stored);
                    self.progress_done = done;
                    self.progress_total = total;
                    if self.selected_id.is_none() || self.auto_follow_best {
                        self.selected_id = Some(id);
                    }
                }
                OptEvent::Log(msg) => self.push_log(&msg),
                OptEvent::Finished(msg) => {
                    self.running = false;
                    self.paused = false;
                    self.eta_secs = 0.0;
                    self.phase_message = msg.clone();
                    self.push_log(&format!("DONE: {msg}"));
                }
                OptEvent::Error(err) => {
                    self.running = false;
                    self.paused = false;
                    self.eta_secs = 0.0;
                    self.phase_message = format!("ERROR: {err}");
                    self.push_log(&format!("ERROR: {err}"));
                }
            }
        }
    }

    fn build_config(&self, backend: BackendChoice, luau_source: &str) -> OptConfig {
        OptConfig {
            backend,
            algo: self.algo,
            max_evals: self.max_evals,
            pop_size: self.pop_size,
            seed: self.seed,
            goal: self.goal.clone(),
            fidelity: self.fidelity.clone(),
            space: self.space.clone(),
            luau_source: luau_source.to_owned(),
        }
    }

    fn clear_run_state(&mut self) {
        self.baseline = None;
        self.history.clear();
        self.hall_of_fame.clear();
        self.cached_data.clear();
        self.selected_id = None;
        self.ard_importances = None;
        self.progress_done = 0;
        self.progress_total = 0;
        self.eta_secs = 0.0;
    }

    fn push_log(&mut self, msg: &str) {
        self.logs.push(msg.to_owned());
        if self.logs.len() > 400 {
            let excess = self.logs.len() - 400;
            self.logs.drain(0..excess);
        }
    }

    fn find_record(&self, id: usize) -> Option<&CandidateRecord> {
        if let Some(ref b) = self.baseline
            && b.id == id
        {
            return Some(b);
        }
        if let Some(r) = self.hall_of_fame.iter().find(|c| c.id == id) {
            return Some(r);
        }
        if let Some(r) = self.history.iter().rev().find(|c| c.id == id) {
            return Some(r);
        }
        self.sweep_state.records.get(&id)
    }

    fn selected_record(&self) -> Option<&CandidateRecord> {
        self.selected_id
            .and_then(|id| self.find_record(id))
            .or_else(|| self.hall_of_fame.first())
            .or(self.baseline.as_ref())
    }

    /// Render the complete `OPTIMIZE` workspace.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
    ) -> OptimizeAction {
        self.sync_from_luau(luau_source, false);
        let mut action = OptimizeAction::None;

        // ── LEFT DOCK: Solver, Parameters, Goals, Fidelity, Transport ──
        egui::Panel::left("opt_left_dock")
            .resizable(true)
            .default_size(340.0)
            .min_size(290.0)
            .max_size(460.0)
            .frame(
                Frame::new()
                    .fill(BG)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("opt_left_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.left_dock_ui(
                            ui,
                            backend,
                            luau_source,
                            project_dir.clone(),
                            &mut action,
                        );
                    });
            });

        // ── RIGHT WORKSPACE: Hall of Fame + Inspector Tabs + Action Bar + History ──
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG_DARK)
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(6)),
            )
            .show(ui, |ui| {
                self.hall_of_fame_strip(ui);
                ui.add_space(4.0);

                // Bottom evaluation log/table panel
                egui::Panel::bottom("opt_bottom_panel")
                    .resizable(true)
                    .default_size(165.0)
                    .min_size(95.0)
                    .max_size(320.0)
                    .frame(
                        Frame::new()
                            .fill(BG)
                            .stroke(Stroke::new(1.0, BORDER))
                            .corner_radius(CornerRadius::ZERO)
                            .inner_margin(Margin::same(4)),
                    )
                    .show(ui, |ui| {
                        self.bottom_panel_ui(ui);
                    });

                // Center inspector + action bar
                egui::CentralPanel::default()
                    .frame(
                        Frame::new()
                            .fill(BG_DARK)
                            .corner_radius(CornerRadius::ZERO)
                            .inner_margin(Margin::same(0)),
                    )
                    .show(ui, |ui| {
                        self.inspector_tabs_header(ui);
                        ui.add_space(3.0);

                        // Reserve height for bottom action bar
                        let action_h = 34.0;
                        let body_h = (ui.available_height() - action_h - 6.0).max(160.0);
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), body_h),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                self.inspector_body_ui(ui);
                            },
                        );

                        ui.add_space(4.0);
                        self.action_bar_ui(ui, backend, luau_source, &mut action);
                    });
            });

        action
    }

    fn left_dock_ui(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
        luau_source: &str,
        project_dir: Option<PathBuf>,
        action: &mut OptimizeAction,
    ) {
        // Mode switch: OPTIMIZE vs SWEEP
        ui.horizontal(|ui| {
            if accent_button(ui, "OPTIMIZE", self.work_mode == WorkMode::Optimize).clicked() {
                self.work_mode = WorkMode::Optimize;
            }
            if accent_button(ui, "1D / 2D SWEEP", self.work_mode == WorkMode::Sweep).clicked() {
                self.work_mode = WorkMode::Sweep;
                self.inspector_tab = InspectorTab::ParetoSweep;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("RESCAN").clicked() {
                    self.sync_from_luau(luau_source, true);
                }
            });
        });

        ui.add_space(6.0);

        // ── SECTION 1: Solver or Sweep Settings ──
        section_box(
            ui,
            if self.work_mode == WorkMode::Optimize {
                "SOLVER ENGINE"
            } else {
                "PARAMETRIC SWEEP GRID"
            },
            |ui| match self.work_mode {
                WorkMode::Optimize => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("ALGO").color(TEXT_MUTED).small());
                        egui::ComboBox::from_id_salt("opt_algo_combo")
                            .selected_text(self.algo.label())
                            .width(210.0)
                            .show_ui(ui, |ui| {
                                for a in OptAlgo::ALL {
                                    ui.selectable_value(&mut self.algo, a, a.label());
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("EVALS").color(TEXT_MUTED).small());
                        ui.add(egui::DragValue::new(&mut self.max_evals).range(4..=500));
                        let pop_lbl = match self.algo {
                            OptAlgo::TurboGp => "INIT LHS",
                            _ => "POP",
                        };
                        ui.label(RichText::new(pop_lbl).color(TEXT_MUTED).small());
                        ui.add(egui::DragValue::new(&mut self.pop_size).range(4..=64));
                        ui.label(RichText::new("SEED").color(TEXT_MUTED).small());
                        ui.add(egui::DragValue::new(&mut self.seed).range(1..=999_999));
                    });
                }
                WorkMode::Sweep => {
                    let names: Vec<String> =
                        self.space.specs.iter().map(|s| s.name.clone()).collect();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("PARAM X").color(TEXT_MUTED).small());
                        egui::ComboBox::from_id_salt("sweep_px")
                            .selected_text(&self.sweep_cfg.param_x)
                            .width(145.0)
                            .show_ui(ui, |ui| {
                                for n in &names {
                                    ui.selectable_value(&mut self.sweep_cfg.param_x, n.clone(), n);
                                }
                            });
                        ui.label(RichText::new("N").color(TEXT_MUTED).small());
                        ui.add(egui::DragValue::new(&mut self.sweep_cfg.steps_x).range(2..=41));
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("PARAM Y").color(TEXT_MUTED).small());
                        let y_label = self
                            .sweep_cfg
                            .param_y
                            .as_deref()
                            .unwrap_or("NONE (1D CURVE)");
                        egui::ComboBox::from_id_salt("sweep_py")
                            .selected_text(y_label)
                            .width(145.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.sweep_cfg.param_y,
                                    None,
                                    "NONE (1D CURVE)",
                                );
                                for n in &names {
                                    if n != &self.sweep_cfg.param_x {
                                        ui.selectable_value(
                                            &mut self.sweep_cfg.param_y,
                                            Some(n.clone()),
                                            n,
                                        );
                                    }
                                }
                            });
                        if self.sweep_cfg.param_y.is_some() {
                            ui.label(RichText::new("M").color(TEXT_MUTED).small());
                            ui.add(egui::DragValue::new(&mut self.sweep_cfg.steps_y).range(2..=25));
                        }
                    });
                    ui.checkbox(&mut self.sweep_cfg.use_coarse, "Fast Coarse Mesh");
                }
            },
        );

        ui.add_space(5.0);

        // ── SECTION 2: Multi-Fidelity Pipeline (Optimize Mode) ──
        if self.work_mode == WorkMode::Optimize {
            section_box(ui, "MULTI-FIDELITY & POLISH", |ui| {
                ui.checkbox(
                    &mut self.fidelity.use_coarse_search,
                    "Coarse-to-Fine Screening",
                );
                if self.fidelity.use_coarse_search {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("SCALE").color(TEXT_MUTED).small());
                        ui.add(
                            egui::DragValue::new(&mut self.fidelity.coarse_mesh_scale)
                                .range(1.0..=2.5)
                                .speed(0.05)
                                .fixed_decimals(2),
                        );
                        ui.label(RichText::new("STOP dB").color(TEXT_MUTED).small());
                        ui.add(
                            egui::DragValue::new(&mut self.fidelity.coarse_end_db)
                                .range(-45.0..=-18.0)
                                .speed(0.5),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("AUTO FINE TOP-K").color(TEXT_MUTED).small());
                        ui.add(
                            egui::DragValue::new(&mut self.fidelity.top_k_fine_verify).range(0..=8),
                        );
                    });
                }
                ui.horizontal(|ui| {
                    ui.label(RichText::new("FINE POLISH STEPS").color(TEXT_MUTED).small());
                    ui.add(
                        egui::DragValue::new(&mut self.fidelity.fine_polish_steps).range(0..=24),
                    );
                    ui.label(RichText::new("FINE dB").color(TEXT_MUTED).small());
                    ui.add(
                        egui::DragValue::new(&mut self.fidelity.fine_end_db)
                            .range(-55.0..=-25.0)
                            .speed(0.5),
                    );
                });
            });
            ui.add_space(5.0);
        }

        // ── SECTION 3: Auto-Scanned ems.param() Variables ──
        let best_params = self.hall_of_fame.first().map(|c| c.params.clone());
        section_box(
            ui,
            &format!(
                "LUAU PARAMETERS ({} active / {})",
                self.space.dim(),
                self.space.specs.len()
            ),
            |ui| {
                if let Some(ref err) = self.scan_error {
                    ui.label(RichText::new(err).color(ERR).small());
                }
                if self.space.specs.is_empty() {
                    ui.label(
                        RichText::new(
                            "No ems.param() calls found in active script.\nAdd tunable variables:\n\
                             local L = ems.param(\"PATCH_L\", 13.6, { min=11.5, max=16.0, step=0.05, unit=\"mm\" })\n\
                             ems.constraint(\"min_gap\", gap - 0.15)",
                        )
                        .color(TEXT_MUTED)
                        .small(),
                    );
                } else {
                    for spec in &mut self.space.specs {
                        Frame::new()
                            .fill(BG_DARK)
                            .stroke(Stroke::new(1.0, BORDER))
                            .corner_radius(CornerRadius::ZERO)
                            .inner_margin(Margin::symmetric(5, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let mut active = !spec.locked;
                                    if ui.checkbox(&mut active, "").changed() {
                                        spec.locked = !active;
                                    }
                                    ui.label(
                                        RichText::new(&spec.name)
                                            .color(if spec.locked { TEXT_MUTED } else { ACCENT })
                                            .small(),
                                    );
                                    if spec.log {
                                        badge(ui, "LOG", CYAN);
                                    }
                                    if let Some(st) = spec.step {
                                        badge(ui, &format!("Δ{st:.2}"), PURPLE);
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if let Some(ref bp) = best_params
                                                && let Some(&bv) = bp.get(&spec.name)
                                            {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{:.2}→{:.2}{}",
                                                        spec.default, bv, spec.unit
                                                    ))
                                                    .color(OK)
                                                    .small(),
                                                );
                                            } else {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{:.2}{}",
                                                        spec.default, spec.unit
                                                    ))
                                                    .color(TEXT_MUTED)
                                                    .small(),
                                                );
                                            }
                                        },
                                    );
                                });
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("MIN").color(TEXT_MUTED).small());
                                    ui.add(
                                        egui::DragValue::new(&mut spec.min)
                                            .speed(0.05)
                                            .fixed_decimals(3),
                                    );
                                    ui.label(RichText::new("MAX").color(TEXT_MUTED).small());
                                    ui.add(
                                        egui::DragValue::new(&mut spec.max)
                                            .speed(0.05)
                                            .fixed_decimals(3),
                                    );
                                    if spec.max <= spec.min {
                                        spec.max = spec.min + 0.1;
                                    }
                                    if spec.log && spec.min <= 0.0 {
                                        spec.min = 1e-4;
                                    }
                                });
                            });
                    }
                }
            },
        );

        ui.add_space(5.0);

        // ── SECTION 4: RF Goals Builder (S11 Multi-Band, Multi-Port S_ij, Far-Field) ──
        section_box(ui, "RF OBJECTIVES & WEIGHTS", |ui| {
            // Sweep window
            ui.horizontal(|ui| {
                ui.label(RichText::new("SWEEP GHz").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.sweep_start_ghz)
                        .range(0.05..=120.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
                ui.label(RichText::new("..").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.sweep_stop_ghz)
                        .range(0.1..=140.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
                if self.goal.sweep_stop_ghz <= self.goal.sweep_start_ghz {
                    self.goal.sweep_stop_ghz = self.goal.sweep_start_ghz + 0.5;
                }
            });

            // S11 Bands
            ui.horizontal(|ui| {
                ui.label(RichText::new("S11 BANDS").color(ACCENT).small());
                if ui.small_button("+ BAND").clicked() {
                    let f0 = self.goal.primary_f0_ghz();
                    self.goal
                        .bands
                        .push(BandTarget::single_freq(f0, 0.05, -18.0));
                }
            });
            let mut remove_band = None;
            let n_bands = self.goal.bands.len();
            for (bi, b) in self.goal.bands.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut b.f_start_ghz)
                            .range(0.05..=120.0)
                            .speed(0.02)
                            .fixed_decimals(2),
                    );
                    ui.label(RichText::new("-").color(TEXT_MUTED).small());
                    ui.add(
                        egui::DragValue::new(&mut b.f_stop_ghz)
                            .range(0.05..=120.0)
                            .speed(0.02)
                            .fixed_decimals(2),
                    );
                    ui.label(RichText::new("≤").color(TEXT_MUTED).small());
                    ui.add(
                        egui::DragValue::new(&mut b.target_s11_db)
                            .range(-45.0..=-5.0)
                            .speed(0.5)
                            .suffix("dB"),
                    );
                    if n_bands > 1 && ui.small_button("×").clicked() {
                        remove_band = Some(bi);
                    }
                });
            }
            if let Some(bi) = remove_band {
                self.goal.bands.remove(bi);
            }

            ui.separator();

            // Multi-Port S_ij Goals
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("MULTI-PORT ({}p)", self.detected_ports))
                        .color(CYAN)
                        .small(),
                );
                let f0 = self.goal.primary_f0_ghz();
                let bw = 0.05;
                if ui.small_button("+ S21 IL").clicked() {
                    self.goal.port_goals.push(PortGoal {
                        label: "S21 Passband".into(),
                        f_start_ghz: (f0 - bw).max(0.05),
                        f_stop_ghz: f0 + bw,
                        weight: 1.0,
                        kind: PortGoalKind::TransmissionMin {
                            rx_port: 2,
                            tx_port: 1,
                            target_db: -1.0,
                        },
                    });
                }
                if ui.small_button("+ ISO").clicked() {
                    self.goal.port_goals.push(PortGoal {
                        label: "S21 Isolation".into(),
                        f_start_ghz: (f0 - bw).max(0.05),
                        f_stop_ghz: f0 + bw,
                        weight: 1.0,
                        kind: PortGoalKind::IsolationMax {
                            rx_port: 2,
                            tx_port: 1,
                            target_db: -20.0,
                        },
                    });
                }
                if ui.small_button("+ AMP BAL").clicked() {
                    let outs: Vec<usize> = (2..=self.detected_ports.max(3)).collect();
                    self.goal.port_goals.push(PortGoal {
                        label: "Amp Balance".into(),
                        f_start_ghz: (f0 - bw).max(0.05),
                        f_stop_ghz: f0 + bw,
                        weight: 1.0,
                        kind: PortGoalKind::AmplitudeBalance {
                            rx_ports: outs,
                            tx_port: 1,
                            max_spread_db: 0.5,
                        },
                    });
                }
                if ui.small_button("+ PH BAL").clicked() {
                    let outs: Vec<usize> = (2..=self.detected_ports.max(3)).collect();
                    self.goal.port_goals.push(PortGoal {
                        label: "Phase Balance".into(),
                        f_start_ghz: (f0 - bw).max(0.05),
                        f_stop_ghz: f0 + bw,
                        weight: 1.0,
                        kind: PortGoalKind::PhaseBalance {
                            rx_ports: outs,
                            tx_port: 1,
                            max_spread_deg: 5.0,
                        },
                    });
                }
            });

            let mut remove_pg = None;
            for (pi, pg) in self.goal.port_goals.iter_mut().enumerate() {
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(4, 2))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(pg.summary()).color(CYAN).small());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("×").clicked() {
                                        remove_pg = Some(pi);
                                    }
                                },
                            );
                        });
                        ui.horizontal(|ui| match &mut pg.kind {
                            PortGoalKind::TransmissionMin {
                                rx_port,
                                tx_port,
                                target_db,
                            }
                            | PortGoalKind::IsolationMax {
                                rx_port,
                                tx_port,
                                target_db,
                            } => {
                                ui.label(RichText::new("RX").color(TEXT_MUTED).small());
                                ui.add(egui::DragValue::new(rx_port).range(1..=64));
                                ui.label(RichText::new("TX").color(TEXT_MUTED).small());
                                ui.add(egui::DragValue::new(tx_port).range(1..=64));
                                ui.label(RichText::new("TGT").color(TEXT_MUTED).small());
                                ui.add(
                                    egui::DragValue::new(target_db)
                                        .range(-60.0..=0.0)
                                        .speed(0.5)
                                        .suffix("dB"),
                                );
                            }
                            PortGoalKind::AmplitudeBalance {
                                tx_port,
                                max_spread_db,
                                ..
                            } => {
                                ui.label(RichText::new("TX").color(TEXT_MUTED).small());
                                ui.add(egui::DragValue::new(tx_port).range(1..=64));
                                ui.label(RichText::new("MAX Δ").color(TEXT_MUTED).small());
                                ui.add(
                                    egui::DragValue::new(max_spread_db)
                                        .range(0.05..=6.0)
                                        .speed(0.05)
                                        .suffix("dB"),
                                );
                            }
                            PortGoalKind::PhaseBalance {
                                tx_port,
                                max_spread_deg,
                                ..
                            } => {
                                ui.label(RichText::new("TX").color(TEXT_MUTED).small());
                                ui.add(egui::DragValue::new(tx_port).range(1..=64));
                                ui.label(RichText::new("MAX Δ").color(TEXT_MUTED).small());
                                ui.add(
                                    egui::DragValue::new(max_spread_deg)
                                        .range(0.5..=90.0)
                                        .speed(0.5)
                                        .suffix("°"),
                                );
                            }
                        });
                    });
            }
            if let Some(pi) = remove_pg {
                self.goal.port_goals.remove(pi);
            }

            ui.separator();

            // Far-field & Weights
            ui.horizontal(|ui| {
                ui.label(RichText::new("θ°").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.target_theta_deg)
                        .range(0.0..=90.0)
                        .speed(1.0),
                );
                ui.label(RichText::new("SLL").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.max_sll_db)
                        .range(-35.0..=0.0)
                        .speed(0.5)
                        .suffix("dB"),
                );
                ui.label(RichText::new("F/B").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.min_fb_db)
                        .range(0.0..=40.0)
                        .speed(0.5)
                        .suffix("dB"),
                );
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("W: S11").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.w_s11)
                        .range(0.0..=5.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
                ui.label(RichText::new("BW").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.w_bw)
                        .range(0.0..=5.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
                ui.label(RichText::new("GAIN").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.w_gain)
                        .range(0.0..=5.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("W: SLL").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.w_sll)
                        .range(0.0..=5.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
                ui.label(RichText::new("PORT").color(TEXT_MUTED).small());
                ui.add(
                    egui::DragValue::new(&mut self.goal.w_ports)
                        .range(0.0..=5.0)
                        .speed(0.05)
                        .fixed_decimals(2),
                );
            });
        });

        ui.add_space(6.0);

        // ── SECTION 5: Run / Resume / Undo Controls ──
        ui.horizontal_wrapped(|ui| {
            if self.running {
                if accent_button(ui, "STOP", false).clicked() {
                    self.stop_run();
                }
                let lbl = if self.paused { "RESUME" } else { "PAUSE" };
                if accent_button(ui, lbl, self.paused).clicked() {
                    self.toggle_pause();
                }
            } else {
                let run_lbl = match self.work_mode {
                    WorkMode::Optimize => "RUN OPTIMIZE",
                    WorkMode::Sweep => "RUN SWEEP",
                };
                if accent_button(ui, run_lbl, true).clicked() {
                    self.start_active_run(backend, luau_source, project_dir.clone());
                }
                if ui.button("RESUME JSON").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("GPUEMS Opt Checkpoint", &["json"])
                        .pick_file()
                {
                    match OptCheckpoint::load_file(&path) {
                        Ok(ckpt) => {
                            self.algo = ckpt.config.algo;
                            self.max_evals = ckpt.config.max_evals;
                            self.pop_size = ckpt.config.pop_size;
                            self.seed = ckpt.config.seed;
                            self.goal = ckpt.config.goal.clone();
                            self.fidelity = ckpt.config.fidelity.clone();
                            self.space = ckpt.config.space.clone();
                            self.baseline = ckpt.baseline.clone();
                            self.history = ckpt.history.clone();
                            self.hall_of_fame = ckpt.hall_of_fame.clone();
                            self.running = true;
                            self.paused = false;
                            self.worker.send(OptCmd::ResumeOptimize {
                                checkpoint: Box::new(ckpt),
                                checkpoint_path: Some(path),
                            });
                        }
                        Err(e) => self.push_log(&format!("Checkpoint load failed: {e}")),
                    }
                }
            }
            if let Some(prev) = self.undo_source.clone()
                && ui.button("UNDO APPLY").clicked()
            {
                self.undo_source = None;
                *action = OptimizeAction::ApplyTo3dEm {
                    luau_source: prev,
                    name: "restored_pre_opt".into(),
                };
            }
        });
    }

    fn hall_of_fame_strip(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                // Header + progress bar
                ui.horizontal(|ui| {
                    badge(ui, self.phase_stage.badge(), ACCENT);
                    ui.label(RichText::new(&self.phase_message).color(TEXT).small());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.checkbox(&mut self.auto_follow_best, "FOLLOW #1");
                        if self.progress_total > 0 {
                            let eta = if self.running && self.eta_secs > 1.0 {
                                format!(" | ETA {:.0}s", self.eta_secs)
                            } else {
                                String::new()
                            };
                            ui.label(
                                RichText::new(format!(
                                    "{}/{}{eta}",
                                    self.progress_done, self.progress_total
                                ))
                                .color(ACCENT)
                                .small(),
                            );
                        }
                    });
                });

                if self.progress_total > 0 {
                    let frac =
                        (self.progress_done as f32 / self.progress_total as f32).clamp(0.0, 1.0);
                    let (bar_rect, _) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), 4.0),
                        egui::Sense::hover(),
                    );
                    ui.painter()
                        .rect_filled(bar_rect, CornerRadius::ZERO, BG_DARK);
                    let fill = Rect::from_min_size(
                        bar_rect.min,
                        Vec2::new(bar_rect.width() * frac, bar_rect.height()),
                    );
                    ui.painter().rect_filled(fill, CornerRadius::ZERO, ACCENT);
                }

                ui.add_space(4.0);

                // Baseline + Top-8 Hall of Fame cards
                if self.baseline.is_none() && self.hall_of_fame.is_empty() {
                    ui.label(
                        RichText::new(
                            "HALL OF FAME — Baseline and top verified champions appear here live.",
                        )
                        .color(TEXT_MUTED)
                        .small(),
                    );
                    return;
                }

                let mut clicked_id = None;
                let selected = self.selected_id;
                egui::ScrollArea::horizontal()
                    .id_salt("opt_hof_scroll")
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if let Some(ref base) = self.baseline
                                && hof_card(ui, base, None, selected == Some(base.id))
                            {
                                clicked_id = Some(base.id);
                            }
                            for (rank, cand) in self.hall_of_fame.iter().enumerate() {
                                if hof_card(ui, cand, Some(rank + 1), selected == Some(cand.id)) {
                                    clicked_id = Some(cand.id);
                                }
                            }
                        });
                    });
                if let Some(id) = clicked_id {
                    self.selected_id = Some(id);
                    self.auto_follow_best = false;
                }
            });
    }

    fn inspector_tabs_header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let tabs = [
                (InspectorTab::Convergence, "CONVERGENCE"),
                (InspectorTab::SParams, "S-PARAMS (VS BASE)"),
                (InspectorTab::FarField, "FAR-FIELD (VS BASE)"),
                (InspectorTab::ParamsSens, "PARAMS & SENSITIVITY"),
                (
                    InspectorTab::ParetoSweep,
                    if self.work_mode == WorkMode::Sweep {
                        "SWEEP PLOT"
                    } else {
                        "PARETO / SWEEP"
                    },
                ),
                (InspectorTab::Copper2D, "COPPER 2D"),
            ];
            for (t, lbl) in tabs {
                if accent_button(ui, lbl, self.inspector_tab == t).clicked() {
                    self.inspector_tab = t;
                }
            }
        });
    }

    fn inspector_body_ui(&mut self, ui: &mut egui::Ui) {
        match self.inspector_tab {
            InspectorTab::Convergence => self.convergence_tab_ui(ui),
            InspectorTab::SParams => {
                let sel_id = self.selected_record().map(|r| r.id);
                let base_id = self.baseline.as_ref().map(|b| b.id);
                let cur_mat = sel_id
                    .and_then(|id| self.cached_data.get(&id))
                    .and_then(|d| d.sparam.as_ref());
                let base_mat = if base_id != sel_id {
                    base_id
                        .and_then(|id| self.cached_data.get(&id))
                        .and_then(|d| d.sparam.as_ref())
                } else {
                    None
                };
                let title = match self.selected_record() {
                    Some(r) => format!(
                        "S-PARAMETERS — #{} [{}] (S11={:.1} dB @ {:.3} GHz)",
                        r.id,
                        r.stage.badge(),
                        r.metrics.worst_inband_s11_db,
                        r.metrics.f_res_ghz
                    ),
                    None => "S-PARAMETERS".into(),
                };
                self.sparam_view
                    .ui_with_baseline(ui, cur_mat, base_mat, &title);
            }
            InspectorTab::FarField => {
                let sel_id = self.selected_record().map(|r| r.id);
                let base_id = self.baseline.as_ref().map(|b| b.id);
                let cur_ff = sel_id
                    .and_then(|id| self.cached_data.get(&id))
                    .and_then(|d| d.farfield.as_ref());
                let base_ff = if base_id != sel_id {
                    base_id
                        .and_then(|id| self.cached_data.get(&id))
                        .and_then(|d| d.farfield.as_ref())
                } else {
                    None
                };
                farfield_polar_ui_with_baseline(ui, cur_ff, base_ff);
            }
            InspectorTab::ParamsSens => self.params_and_sensitivity_tab_ui(ui),
            InspectorTab::ParetoSweep => {
                if self.work_mode == WorkMode::Sweep
                    || !self.sweep_state.records.is_empty() && self.history.is_empty()
                {
                    self.sweep_tab_ui(ui);
                } else {
                    self.pareto_tab_ui(ui);
                }
            }
            InspectorTab::Copper2D => self.copper_2d_tab_ui(ui),
        }
    }

    fn convergence_tab_ui(&self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("OPTIMIZATION CONVERGENCE").color(ACCENT));
                    ui.separator();
                    badge(ui, "BEST", ACCENT);
                    badge(ui, "CRSE", CYAN);
                    badge(ui, "FINE", OK);
                    badge(ui, "PLSH", GOLD);
                    badge(ui, "CNSTR", ERR);
                });
                let avail = ui.available_size().max(Vec2::new(220.0, 120.0));
                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::hover());
                let p = ui.painter().with_clip_rect(rect);

                let plot = Rect::from_min_max(
                    rect.min + Vec2::new(52.0, 14.0),
                    rect.max - Vec2::new(14.0, 24.0),
                );
                p.rect_filled(
                    plot,
                    CornerRadius::ZERO,
                    Color32::from_rgb(0x14, 0x14, 0x14),
                );
                p.rect_stroke(
                    plot,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, BORDER),
                    StrokeKind::Outside,
                );

                let feas_fits: Vec<f64> = self
                    .history
                    .iter()
                    .filter(|r| r.metrics.feasible)
                    .map(|r| r.metrics.fitness)
                    .chain(
                        self.baseline
                            .iter()
                            .filter(|b| b.metrics.feasible)
                            .map(|b| b.metrics.fitness),
                    )
                    .collect();

                if self.history.is_empty() || feas_fits.is_empty() {
                    p.text(
                        plot.center(),
                        egui::Align2::CENTER_CENTER,
                        "RUN AN OPTIMIZATION TO SEE LIVE CONVERGENCE",
                        egui::FontId::monospace(12.0),
                        TEXT_MUTED,
                    );
                    return;
                }

                let mut y_min = feas_fits.iter().copied().fold(f64::INFINITY, f64::min);
                let mut y_max = feas_fits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let span = (y_max - y_min).max(2.0);
                y_min -= span * 0.10;
                y_max += span * 0.12;

                let n = self.history.len();
                let to_x = |i: usize| -> f32 {
                    let frac = if n <= 1 {
                        0.5
                    } else {
                        i as f32 / (n - 1) as f32
                    };
                    plot.left() + frac * plot.width()
                };
                let to_y = |v: f64| -> f32 {
                    let ny = ((y_max - v) / (y_max - y_min)).clamp(0.0, 1.0) as f32;
                    plot.top() + ny * plot.height()
                };

                // Grid lines
                let grid_s = Stroke::new(1.0, Color32::from_rgb(0x26, 0x26, 0x26));
                for k in 0..=4 {
                    let frac = k as f32 / 4.0;
                    let y = plot.top() + frac * plot.height();
                    let val = y_max - (y_max - y_min) * frac as f64;
                    p.line_segment(
                        [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
                        grid_s,
                    );
                    p.text(
                        Pos2::new(plot.left() - 6.0, y),
                        egui::Align2::RIGHT_CENTER,
                        format!("{val:.1}"),
                        egui::FontId::monospace(10.0),
                        TEXT_MUTED,
                    );
                }

                // Baseline horizontal reference line
                if let Some(ref b) = self.baseline
                    && b.metrics.feasible
                {
                    let by = to_y(b.metrics.fitness);
                    p.line_segment(
                        [Pos2::new(plot.left(), by), Pos2::new(plot.right(), by)],
                        Stroke::new(1.2, Color32::from_rgb(0x88, 0x88, 0x88)),
                    );
                    p.text(
                        Pos2::new(plot.right() - 4.0, by - 4.0),
                        egui::Align2::RIGHT_BOTTOM,
                        format!("BASE {:.2}", b.metrics.fitness),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                }

                // Running best curve + individual stage points
                let mut best_so_far = f64::NEG_INFINITY;
                let mut best_line = Vec::with_capacity(n);
                for (i, rec) in self.history.iter().enumerate() {
                    let x = to_x(i);
                    if rec.metrics.feasible {
                        let y = to_y(rec.metrics.fitness);
                        let col = match rec.stage {
                            EvalStage::FineVerify => OK,
                            EvalStage::FinePolish => GOLD,
                            _ => CYAN,
                        };
                        p.circle_filled(Pos2::new(x, y), 3.0, col);
                        if rec.metrics.fitness > best_so_far {
                            best_so_far = rec.metrics.fitness;
                        }
                    } else {
                        // Draw red X along bottom for rejected constraint candidate
                        let y = plot.bottom() - 6.0;
                        p.line_segment(
                            [Pos2::new(x - 3.0, y - 3.0), Pos2::new(x + 3.0, y + 3.0)],
                            Stroke::new(1.3, ERR),
                        );
                        p.line_segment(
                            [Pos2::new(x - 3.0, y + 3.0), Pos2::new(x + 3.0, y - 3.0)],
                            Stroke::new(1.3, ERR),
                        );
                    }
                    if best_so_far.is_finite() {
                        best_line.push(Pos2::new(x, to_y(best_so_far)));
                    }
                }
                if best_line.len() >= 2 {
                    p.add(egui::Shape::line(best_line, Stroke::new(2.2, ACCENT)));
                }

                // Hover tooltip
                if let Some(hp) = resp.hover_pos()
                    && plot.contains(hp)
                    && n > 0
                {
                    let frac = ((hp.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
                    let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
                    let rec = &self.history[idx];
                    let x = to_x(idx);
                    p.line_segment(
                        [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                        Stroke::new(1.0, ACCENT),
                    );
                    let txt = if rec.metrics.feasible {
                        format!(
                            "#{} [{}] Fit={:.2} | S11={:.1}dB @ {:.3}GHz | Gain={:.2}dBi",
                            rec.id,
                            rec.stage.badge(),
                            rec.metrics.fitness,
                            rec.metrics.worst_inband_s11_db,
                            rec.metrics.f_res_ghz,
                            rec.metrics.target_dbi,
                        )
                    } else {
                        format!(
                            "#{} [CNSTR] Violated ({:.3}) — 0ms GPU",
                            rec.id, rec.metrics.constraint_violation
                        )
                    };
                    p.text(
                        Pos2::new(plot.left() + 6.0, plot.top() + 10.0),
                        egui::Align2::LEFT_CENTER,
                        txt,
                        egui::FontId::monospace(10.5),
                        TEXT,
                    );
                }
            });
    }

    fn params_and_sensitivity_tab_ui(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size().max(Vec2::new(320.0, 140.0));
        let half_w = ((avail.x - 8.0) * 0.5).max(160.0);

        ui.horizontal_top(|ui| {
            // LEFT HALF: Side-by-side Baseline vs Selected Parameter Diff Table + Score Breakdown
            ui.allocate_ui_with_layout(
                Vec2::new(half_w, avail.y),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    Frame::new()
                        .fill(BG)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("BASELINE VS. SELECTED PARAMETER DIFF")
                                    .color(ACCENT),
                            );
                            egui::ScrollArea::vertical()
                                .id_salt("opt_param_diff_scroll")
                                .show(ui, |ui| {
                                    let sel = self.selected_record().cloned();
                                    let base = self.baseline.clone();
                                    egui::Grid::new("param_diff_grid")
                                        .striped(true)
                                        .min_col_width(48.0)
                                        .show(ui, |ui| {
                                            for h in ["PARAM", "BASE", "SELECTED", "DELTA"] {
                                                ui.label(RichText::new(h).color(TEXT_MUTED).small());
                                            }
                                            ui.end_row();

                                            for spec in &self.space.specs {
                                                let bv = base
                                                    .as_ref()
                                                    .and_then(|b| b.params.get(&spec.name).copied())
                                                    .unwrap_or(spec.default);
                                                let sv = sel
                                                    .as_ref()
                                                    .and_then(|s| s.params.get(&spec.name).copied())
                                                    .unwrap_or(spec.default);
                                                let dv = sv - bv;
                                                ui.label(
                                                    RichText::new(&spec.name).color(TEXT).small(),
                                                );
                                                ui.label(
                                                    RichText::new(format!("{bv:.3}{}", spec.unit))
                                                        .color(TEXT_MUTED)
                                                        .small(),
                                                );
                                                ui.label(
                                                    RichText::new(format!("{sv:.3}{}", spec.unit))
                                                        .color(ACCENT)
                                                        .small(),
                                                );
                                                let dcol = if dv.abs() < 1e-6 {
                                                    TEXT_MUTED
                                                } else {
                                                    OK
                                                };
                                                ui.label(
                                                    RichText::new(format!("{dv:+.3}"))
                                                        .color(dcol)
                                                        .small(),
                                                );
                                                ui.end_row();
                                            }
                                        });

                                    if let Some(ref s) = sel {
                                        ui.add_space(8.0);
                                        ui.label(
                                            RichText::new("FITNESS BREAKDOWN & CONSTRAINTS")
                                                .color(CYAN)
                                                .small(),
                                        );
                                        for (lbl, val) in &s.metrics.breakdown {
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new(lbl).color(TEXT_MUTED).small());
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        let col = if *val >= 0.0 { OK } else { ERR };
                                                        ui.label(
                                                            RichText::new(format!("{val:+.2}"))
                                                                .color(col)
                                                                .small(),
                                                        );
                                                    },
                                                );
                                            });
                                        }
                                        for c in &s.constraints {
                                            ui.horizontal(|ui| {
                                                let tag = if c.satisfied { "PASS" } else { "FAIL" };
                                                let col = if c.satisfied { OK } else { ERR };
                                                badge(ui, tag, col);
                                                ui.label(
                                                    RichText::new(format!(
                                                        "{}: margin {:+.3}",
                                                        c.name, c.margin
                                                    ))
                                                    .color(TEXT)
                                                    .small(),
                                                );
                                            });
                                        }
                                    }
                                });
                        });
                },
            );

            // RIGHT HALF: Sensitivity Tornado Chart
            ui.allocate_ui_with_layout(
                Vec2::new(half_w, avail.y),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    Frame::new()
                        .fill(BG)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("SENSITIVITY TORNADO").color(ACCENT));
                                egui::ComboBox::from_id_salt("sens_kpi_combo")
                                    .selected_text(self.sens_kpi.label())
                                    .width(105.0)
                                    .show_ui(ui, |ui| {
                                        for k in KpiKind::ALL {
                                            ui.selectable_value(&mut self.sens_kpi, k, k.label());
                                        }
                                    });
                            });

                            let feas: Vec<&CandidateRecord> = self
                                .history
                                .iter()
                                .filter(|r| r.metrics.feasible)
                                .collect();
                            if feas.len() < 4 || self.space.dim() == 0 {
                                ui.label(
                                    RichText::new(
                                        "Need >= 4 feasible evaluations to compute Sensitivity Tornado.",
                                    )
                                    .color(TEXT_MUTED)
                                    .small(),
                                );
                                return;
                            }

                            let xs: Vec<Vec<f64>> = feas
                                .iter()
                                .map(|r| self.space.encode_map(&r.params))
                                .collect();
                            let ys: Vec<f64> =
                                feas.iter().map(|r| self.sens_kpi.extract(r)).collect();
                            let ard = if self.sens_kpi == KpiKind::Fitness {
                                self.ard_importances.as_deref()
                            } else {
                                None
                            };
                            let tornado = compute_sensitivity_tornado(&self.space, &xs, &ys, ard);

                            ui.label(
                                RichText::new(
                                    "LEFT (CYAN) = NEGATIVE SLOPE  |  RIGHT (AMBER) = POSITIVE SLOPE",
                                )
                                .color(TEXT_MUTED)
                                .small(),
                            );
                            ui.add_space(4.0);

                            egui::ScrollArea::vertical()
                                .id_salt("opt_tornado_scroll")
                                .show(ui, |ui| {
                                    for item in &tornado {
                                        let row_h = 22.0;
                                        let (rect, _) = ui.allocate_exact_size(
                                            Vec2::new(ui.available_width(), row_h),
                                            egui::Sense::hover(),
                                        );
                                        let p = ui.painter();
                                        let name_w = 100.0;
                                        let slope_w = 80.0;
                                        let bar_rect = Rect::from_min_max(
                                            Pos2::new(rect.left() + name_w, rect.top() + 3.0),
                                            Pos2::new(
                                                (rect.right() - slope_w).max(rect.left() + name_w + 40.0),
                                                rect.bottom() - 3.0,
                                            ),
                                        );
                                        p.text(
                                            Pos2::new(rect.left() + 2.0, rect.center().y),
                                            egui::Align2::LEFT_CENTER,
                                            &item.name,
                                            egui::FontId::monospace(10.5),
                                            TEXT,
                                        );
                                        p.rect_filled(bar_rect, CornerRadius::ZERO, BG_DARK);
                                        let cx = bar_rect.center().x;
                                        p.line_segment(
                                            [
                                                Pos2::new(cx, bar_rect.top()),
                                                Pos2::new(cx, bar_rect.bottom()),
                                            ],
                                            Stroke::new(1.0, BORDER),
                                        );
                                        let half = bar_rect.width() * 0.48;
                                        let mag = item.importance as f32 * half;
                                        let (x0, x1, col) = if item.signed_effect >= 0.0 {
                                            (cx, cx + mag, ACCENT)
                                        } else {
                                            (cx - mag, cx, CYAN)
                                        };
                                        p.rect_filled(
                                            Rect::from_min_max(
                                                Pos2::new(x0, bar_rect.top() + 2.0),
                                                Pos2::new(x1, bar_rect.bottom() - 2.0),
                                            ),
                                            CornerRadius::ZERO,
                                            col,
                                        );
                                        p.text(
                                            Pos2::new(rect.right() - 2.0, rect.center().y),
                                            egui::Align2::RIGHT_CENTER,
                                            format!("{:+.2}/{}", item.physical_slope, item.unit),
                                            egui::FontId::monospace(9.5),
                                            TEXT_MUTED,
                                        );
                                    }
                                });
                        });
                },
            );
        });
    }

    fn pareto_tab_ui(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("PARETO TRADEOFF EXPLORER").color(ACCENT));
                    ui.separator();
                    ui.label(RichText::new("X:").color(TEXT_MUTED).small());
                    egui::ComboBox::from_id_salt("pareto_x")
                        .selected_text(self.pareto_x.label())
                        .width(95.0)
                        .show_ui(ui, |ui| {
                            for k in KpiKind::ALL {
                                ui.selectable_value(&mut self.pareto_x, k, k.label());
                            }
                        });
                    ui.label(RichText::new("Y:").color(TEXT_MUTED).small());
                    egui::ComboBox::from_id_salt("pareto_y")
                        .selected_text(self.pareto_y.label())
                        .width(95.0)
                        .show_ui(ui, |ui| {
                            for k in KpiKind::ALL {
                                ui.selectable_value(&mut self.pareto_y, k, k.label());
                            }
                        });
                    ui.label(
                        RichText::new("CLICK ANY POINT TO INSPECT")
                            .color(TEXT_MUTED)
                            .small(),
                    );
                });

                let avail = ui.available_size().max(Vec2::new(220.0, 120.0));
                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click());
                let p = ui.painter().with_clip_rect(rect);

                let plot = Rect::from_min_max(
                    rect.min + Vec2::new(56.0, 14.0),
                    rect.max - Vec2::new(16.0, 26.0),
                );
                p.rect_filled(
                    plot,
                    CornerRadius::ZERO,
                    Color32::from_rgb(0x14, 0x14, 0x14),
                );
                p.rect_stroke(
                    plot,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, BORDER),
                    StrokeKind::Outside,
                );

                let pts: Vec<(usize, f64, f64, EvalStage)> = self
                    .history
                    .iter()
                    .filter(|r| r.metrics.feasible)
                    .map(|r| {
                        (
                            r.id,
                            self.pareto_x.extract(r),
                            self.pareto_y.extract(r),
                            r.stage,
                        )
                    })
                    .collect();

                if pts.is_empty() {
                    p.text(
                        plot.center(),
                        egui::Align2::CENTER_CENTER,
                        "NO FEASIBLE EVALUATIONS YET",
                        egui::FontId::monospace(12.0),
                        TEXT_MUTED,
                    );
                    return;
                }

                let mut x_min = pts.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);
                let mut x_max = pts.iter().map(|t| t.1).fold(f64::NEG_INFINITY, f64::max);
                let mut y_min = pts.iter().map(|t| t.2).fold(f64::INFINITY, f64::min);
                let mut y_max = pts.iter().map(|t| t.2).fold(f64::NEG_INFINITY, f64::max);
                if let Some(ref b) = self.baseline
                    && b.metrics.feasible
                {
                    let bx = self.pareto_x.extract(b);
                    let by = self.pareto_y.extract(b);
                    x_min = x_min.min(bx);
                    x_max = x_max.max(bx);
                    y_min = y_min.min(by);
                    y_max = y_max.max(by);
                }
                let x_pad = (x_max - x_min).max(1.0) * 0.1;
                let y_pad = (y_max - y_min).max(1.0) * 0.1;
                x_min -= x_pad;
                x_max += x_pad;
                y_min -= y_pad;
                y_max += y_pad;

                let to_pos = |vx: f64, vy: f64| -> Pos2 {
                    let nx = ((vx - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
                    let ny = ((y_max - vy) / (y_max - y_min)).clamp(0.0, 1.0) as f32;
                    Pos2::new(
                        plot.left() + nx * plot.width(),
                        plot.top() + ny * plot.height(),
                    )
                };

                // Axis ticks
                let grid_s = Stroke::new(1.0, Color32::from_rgb(0x26, 0x26, 0x26));
                for k in 0..=4 {
                    let f = k as f32 / 4.0;
                    let gx = plot.left() + f * plot.width();
                    let gy = plot.top() + f * plot.height();
                    p.line_segment(
                        [Pos2::new(gx, plot.top()), Pos2::new(gx, plot.bottom())],
                        grid_s,
                    );
                    p.line_segment(
                        [Pos2::new(plot.left(), gy), Pos2::new(plot.right(), gy)],
                        grid_s,
                    );
                    let xv = x_min + (x_max - x_min) * f as f64;
                    let yv = y_max - (y_max - y_min) * f as f64;
                    p.text(
                        Pos2::new(gx, plot.bottom() + 4.0),
                        egui::Align2::CENTER_TOP,
                        format!("{xv:.1}"),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                    p.text(
                        Pos2::new(plot.left() - 6.0, gy),
                        egui::Align2::RIGHT_CENTER,
                        format!("{yv:.1}"),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                }

                // Compute non-dominated Pareto mask
                let x_low = self.pareto_x.lower_is_better();
                let y_low = self.pareto_y.lower_is_better();
                let is_pareto = |i: usize| -> bool {
                    let (_, xi, yi, _) = pts[i];
                    !pts.iter().enumerate().any(|(j, &(_, xj, yj, _))| {
                        if i == j {
                            return false;
                        }
                        let x_better = if x_low { xj <= xi } else { xj >= xi };
                        let y_better = if y_low { yj <= yi } else { yj >= yi };
                        let strict = if x_low { xj < xi } else { xj > xi }
                            || if y_low { yj < yi } else { yj > yi };
                        x_better && y_better && strict
                    })
                };

                // Baseline marker (white diamond)
                if let Some(ref b) = self.baseline
                    && b.metrics.feasible
                {
                    let bp = to_pos(self.pareto_x.extract(b), self.pareto_y.extract(b));
                    let d = 5.5;
                    p.add(egui::Shape::closed_line(
                        vec![
                            Pos2::new(bp.x, bp.y - d),
                            Pos2::new(bp.x + d, bp.y),
                            Pos2::new(bp.x, bp.y + d),
                            Pos2::new(bp.x - d, bp.y),
                        ],
                        Stroke::new(1.5, Color32::WHITE),
                    ));
                }

                let mut closest_click: Option<(usize, f32)> = None;
                for (i, &(id, vx, vy, stage)) in pts.iter().enumerate() {
                    let pos = to_pos(vx, vy);
                    let pareto = is_pareto(i);
                    let sel = self.selected_id == Some(id);
                    let col = if pareto {
                        ACCENT
                    } else if stage == EvalStage::FineVerify || stage == EvalStage::FinePolish {
                        OK
                    } else {
                        CYAN
                    };
                    p.circle_filled(pos, if pareto { 4.5 } else { 3.2 }, col);
                    if sel {
                        p.circle_stroke(pos, 7.0, Stroke::new(1.5, Color32::WHITE));
                    }
                    if resp.clicked()
                        && let Some(cp) = resp.interact_pointer_pos()
                    {
                        let d2 = pos.distance_sq(cp);
                        if d2 < 225.0 && closest_click.is_none_or(|(_, best)| d2 < best) {
                            closest_click = Some((id, d2));
                        }
                    }
                }
                if let Some((id, _)) = closest_click {
                    self.selected_id = Some(id);
                    self.auto_follow_best = false;
                }
            });
    }

    fn sweep_tab_ui(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("1D / 2D PARAMETRIC SWEEP").color(ACCENT));
                    ui.separator();
                    ui.label(RichText::new("KPI:").color(TEXT_MUTED).small());
                    egui::ComboBox::from_id_salt("sweep_kpi")
                        .selected_text(self.sweep_kpi.label())
                        .width(105.0)
                        .show_ui(ui, |ui| {
                            for k in KpiKind::ALL {
                                ui.selectable_value(&mut self.sweep_kpi, k, k.label());
                            }
                        });
                    if !self.sweep_state.param_x.is_empty() {
                        ui.label(
                            RichText::new(format!(
                                "X={} ({}) {}",
                                self.sweep_state.param_x,
                                self.sweep_state.xs.len(),
                                self.sweep_state
                                    .param_y
                                    .as_deref()
                                    .map(|y| format!("× Y={y} ({})", self.sweep_state.ys.len()))
                                    .unwrap_or_default()
                            ))
                            .color(TEXT_MUTED)
                            .small(),
                        );
                    }
                });

                let avail = ui.available_size().max(Vec2::new(220.0, 120.0));
                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click());
                let p = ui.painter().with_clip_rect(rect);

                let plot = Rect::from_min_max(
                    rect.min + Vec2::new(56.0, 16.0),
                    rect.max - Vec2::new(16.0, 28.0),
                );
                p.rect_filled(
                    plot,
                    CornerRadius::ZERO,
                    Color32::from_rgb(0x14, 0x14, 0x14),
                );
                p.rect_stroke(
                    plot,
                    CornerRadius::ZERO,
                    Stroke::new(1.0, BORDER),
                    StrokeKind::Outside,
                );

                if self.sweep_state.xs.is_empty() {
                    p.text(
                        plot.center(),
                        egui::Align2::CENTER_CENTER,
                        "SWITCH TO '1D / 2D SWEEP' IN LEFT DOCK AND PRESS 'RUN SWEEP'",
                        egui::FontId::monospace(11.5),
                        TEXT_MUTED,
                    );
                    return;
                }

                let vals: Vec<f64> = self
                    .sweep_state
                    .records
                    .values()
                    .filter(|r| r.metrics.feasible)
                    .map(|r| self.sweep_kpi.extract(r))
                    .collect();
                if vals.is_empty() {
                    p.text(
                        plot.center(),
                        egui::Align2::CENTER_CENTER,
                        "SWEEPING...",
                        egui::FontId::monospace(12.0),
                        ACCENT,
                    );
                    return;
                }
                let v_min = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let v_max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let v_span = (v_max - v_min).max(1e-6);

                if self.sweep_state.ys.is_empty() {
                    // ── 1D Sweep Curve ──
                    let nx = self.sweep_state.xs.len();
                    let mut curve = Vec::new();
                    for ix in 0..nx {
                        let px = plot.left() + (ix as f32 / (nx - 1).max(1) as f32) * plot.width();
                        if let Some(&id) = self.sweep_state.grid_ids.get(&(ix, 0))
                            && let Some(rec) = self.sweep_state.records.get(&id)
                            && rec.metrics.feasible
                        {
                            let v = self.sweep_kpi.extract(rec);
                            let ny = ((v_max - v) / v_span).clamp(0.0, 1.0) as f32;
                            let py = plot.top() + ny * plot.height();
                            let pos = Pos2::new(px, py);
                            curve.push(pos);
                            p.circle_filled(pos, 4.0, ACCENT);
                            if self.selected_id == Some(id) {
                                p.circle_stroke(pos, 7.0, Stroke::new(1.5, Color32::WHITE));
                            }
                            if resp.clicked()
                                && resp
                                    .interact_pointer_pos()
                                    .is_some_and(|cp| pos.distance_sq(cp) < 256.0)
                            {
                                self.selected_id = Some(id);
                                self.auto_follow_best = false;
                            }
                        }
                        if ix == 0 || ix == nx - 1 || ix == nx / 2 {
                            p.text(
                                Pos2::new(px, plot.bottom() + 4.0),
                                egui::Align2::CENTER_TOP,
                                format!("{:.2}", self.sweep_state.xs[ix]),
                                egui::FontId::monospace(9.5),
                                TEXT_MUTED,
                            );
                        }
                    }
                    if curve.len() >= 2 {
                        p.add(egui::Shape::line(curve, Stroke::new(2.0, ACCENT)));
                    }
                    p.text(
                        Pos2::new(plot.left() - 6.0, plot.top() + 4.0),
                        egui::Align2::RIGHT_TOP,
                        format!("{v_max:.2}"),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                    p.text(
                        Pos2::new(plot.left() - 6.0, plot.bottom() - 4.0),
                        egui::Align2::RIGHT_BOTTOM,
                        format!("{v_min:.2}"),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                } else {
                    // ── 2D Sweep Heatmap ──
                    let nx = self.sweep_state.xs.len();
                    let ny = self.sweep_state.ys.len();
                    let cw = plot.width() / nx as f32;
                    let ch = plot.height() / ny as f32;

                    for iy in 0..ny {
                        for ix in 0..nx {
                            let cell = Rect::from_min_size(
                                Pos2::new(
                                    plot.left() + ix as f32 * cw,
                                    plot.bottom() - (iy + 1) as f32 * ch,
                                ),
                                Vec2::new(cw, ch),
                            );
                            if let Some(&id) = self.sweep_state.grid_ids.get(&(ix, iy))
                                && let Some(rec) = self.sweep_state.records.get(&id)
                            {
                                let col = if rec.metrics.feasible {
                                    let mut t = ((self.sweep_kpi.extract(rec) - v_min) / v_span)
                                        .clamp(0.0, 1.0);
                                    if self.sweep_kpi.lower_is_better() {
                                        t = 1.0 - t;
                                    }
                                    heat_color(t as f32)
                                } else {
                                    Color32::from_rgb(0x45, 0x18, 0x18)
                                };
                                p.rect_filled(cell, CornerRadius::ZERO, col);
                                p.rect_stroke(
                                    cell,
                                    CornerRadius::ZERO,
                                    Stroke::new(
                                        if self.selected_id == Some(id) {
                                            2.0
                                        } else {
                                            0.5
                                        },
                                        if self.selected_id == Some(id) {
                                            Color32::WHITE
                                        } else {
                                            BG_DARK
                                        },
                                    ),
                                    StrokeKind::Inside,
                                );
                                if resp.clicked()
                                    && resp
                                        .interact_pointer_pos()
                                        .is_some_and(|cp| cell.contains(cp))
                                {
                                    self.selected_id = Some(id);
                                    self.auto_follow_best = false;
                                }
                                if resp.hover_pos().is_some_and(|hp| cell.contains(hp)) {
                                    p.text(
                                        Pos2::new(plot.left() + 4.0, rect.top() + 8.0),
                                        egui::Align2::LEFT_CENTER,
                                        format!(
                                            "{}={:.2}, {}={:.2} => {} = {:.2}",
                                            self.sweep_state.param_x,
                                            self.sweep_state.xs[ix],
                                            self.sweep_state.param_y.as_deref().unwrap_or("Y"),
                                            self.sweep_state.ys[iy],
                                            self.sweep_kpi.label(),
                                            self.sweep_kpi.extract(rec)
                                        ),
                                        egui::FontId::monospace(10.0),
                                        TEXT,
                                    );
                                }
                            }
                        }
                    }
                    // Axis end labels
                    p.text(
                        Pos2::new(plot.left(), plot.bottom() + 4.0),
                        egui::Align2::LEFT_TOP,
                        format!("{:.2}", self.sweep_state.xs[0]),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                    p.text(
                        Pos2::new(plot.right(), plot.bottom() + 4.0),
                        egui::Align2::RIGHT_TOP,
                        format!("{:.2}", self.sweep_state.xs[nx - 1]),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                    p.text(
                        Pos2::new(plot.left() - 4.0, plot.bottom()),
                        egui::Align2::RIGHT_BOTTOM,
                        format!("{:.2}", self.sweep_state.ys[0]),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                    p.text(
                        Pos2::new(plot.left() - 4.0, plot.top()),
                        egui::Align2::RIGHT_TOP,
                        format!("{:.2}", self.sweep_state.ys[ny - 1]),
                        egui::FontId::monospace(9.5),
                        TEXT_MUTED,
                    );
                }
            });
    }

    fn copper_2d_tab_ui(&self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                let Some(rec) = self.selected_record() else {
                    ui.label(
                        RichText::new("SELECT A CANDIDATE TO INSPECT ITS 2D TOP-COPPER LAYOUT")
                            .color(TEXT_MUTED),
                    );
                    return;
                };
                let [bx0, by0, bx1, by1] = rec.board_bounds;
                ui.label(
                    RichText::new(format!(
                        "TOP COPPER — #{} [{}] | Board {:.1} × {:.1} mm | {} copper primitives",
                        rec.id,
                        rec.stage.badge(),
                        (bx1 - bx0).abs(),
                        (by1 - by0).abs(),
                        rec.copper_rects.len()
                    ))
                    .color(ACCENT),
                );
                let avail = ui.available_size().max(Vec2::new(180.0, 140.0));
                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                paint_copper_preview(ui.painter(), rect, &rec.copper_rects, rec.board_bounds);
            });
    }

    fn action_bar_ui(
        &mut self,
        ui: &mut egui::Ui,
        backend: BackendChoice,
        luau_source: &str,
        action: &mut OptimizeAction,
    ) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                let sel = self.selected_record().cloned();
                ui.horizontal_wrapped(|ui| {
                    let has_sel = sel.is_some();
                    if ui
                        .add_enabled(has_sel, egui::Button::new("APPLY -> 3D EM"))
                        .clicked()
                        && let Some(ref r) = sel
                    {
                        self.undo_source = Some(luau_source.to_owned());
                        *action = OptimizeAction::ApplyTo3dEm {
                            luau_source: r.luau_source.clone(),
                            name: format!("opt_cand_{}", r.id),
                        };
                    }
                    if ui
                        .add_enabled(has_sel && !self.running, egui::Button::new("VERIFY FINE"))
                        .clicked()
                        && let Some(r) = sel.clone()
                    {
                        let cfg = self.build_config(backend, luau_source);
                        self.running = true;
                        self.worker.send(OptCmd::VerifyFine {
                            record: Box::new(r),
                            config: cfg,
                        });
                    }
                    if ui
                        .add_enabled(
                            has_sel && !self.running,
                            egui::Button::new("POLISH FINE (8)"),
                        )
                        .clicked()
                        && let Some(r) = sel.clone()
                    {
                        let cfg = self.build_config(backend, luau_source);
                        self.running = true;
                        self.worker.send(OptCmd::PolishFine {
                            record: Box::new(r),
                            config: cfg,
                            steps: 8,
                        });
                    }

                    let sel_pcb = sel
                        .as_ref()
                        .and_then(|r| self.cached_data.get(&r.id))
                        .and_then(|d| d.pcb.clone());
                    if ui
                        .add_enabled(sel_pcb.is_some(), egui::Button::new("KICAD"))
                        .clicked()
                        && let Some(pcb) = sel_pcb.clone()
                    {
                        *action = OptimizeAction::ExportKicad(Box::new(pcb));
                    }
                    if ui
                        .add_enabled(sel_pcb.is_some(), egui::Button::new("GERBER"))
                        .clicked()
                        && let Some(pcb) = sel_pcb
                    {
                        *action = OptimizeAction::ExportGerber(Box::new(pcb));
                    }
                    if ui
                        .add_enabled(!self.history.is_empty(), egui::Button::new("EXPORT CSV"))
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .set_file_name("gpuems_opt_results.csv")
                            .add_filter("CSV", &["csv"])
                            .save_file()
                    {
                        let mut all = Vec::new();
                        if let Some(ref b) = self.baseline {
                            all.push(b.clone());
                        }
                        all.extend(self.history.iter().cloned());
                        let csv = export_history_csv(&self.space, &all);
                        match std::fs::write(&path, csv) {
                            Ok(()) => self.push_log(&format!("Exported CSV: {}", path.display())),
                            Err(e) => self.push_log(&format!("CSV export failed: {e}")),
                        }
                    }
                });
            });
    }

    fn bottom_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if accent_button(
                ui,
                &format!("EVAL TABLE ({})", self.history.len()),
                self.bottom_tab == BottomTab::EvalTable,
            )
            .clicked()
            {
                self.bottom_tab = BottomTab::EvalTable;
            }
            if accent_button(
                ui,
                &format!("LOG ({})", self.logs.len()),
                self.bottom_tab == BottomTab::Log,
            )
            .clicked()
            {
                self.bottom_tab = BottomTab::Log;
            }
        });
        ui.add_space(3.0);

        match self.bottom_tab {
            BottomTab::EvalTable => {
                let mut picked = None;
                let selected = self.selected_id;
                egui::ScrollArea::vertical()
                    .id_salt("opt_eval_table_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Grid::new("opt_eval_table")
                            .striped(true)
                            .min_col_width(54.0)
                            .show(ui, |ui| {
                                for h in [
                                    "ID", "STAGE", "FIT", "S11 dB", "F_RES", "BW MHz", "GAIN",
                                    "S21 dB", "AMP Δ", "PH Δ", "TIME",
                                ] {
                                    ui.label(RichText::new(h).color(TEXT_MUTED).small());
                                }
                                ui.end_row();

                                // Show Baseline first, then newest evaluations on top
                                let rows: Vec<&CandidateRecord> = self
                                    .baseline
                                    .iter()
                                    .chain(self.history.iter().rev())
                                    .collect();
                                for rec in rows {
                                    let is_sel = selected == Some(rec.id);
                                    let id_txt = if is_sel {
                                        format!("▶ #{}", rec.id)
                                    } else {
                                        format!("#{}", rec.id)
                                    };
                                    if ui
                                        .selectable_label(
                                            is_sel,
                                            RichText::new(id_txt)
                                                .color(if is_sel { ACCENT } else { TEXT })
                                                .small(),
                                        )
                                        .clicked()
                                    {
                                        picked = Some(rec.id);
                                    }
                                    if rec.metrics.feasible {
                                        let scol = match rec.stage {
                                            EvalStage::Baseline => TEXT_MUTED,
                                            EvalStage::FineVerify => OK,
                                            EvalStage::FinePolish => GOLD,
                                            _ => CYAN,
                                        };
                                        ui.label(
                                            RichText::new(rec.stage.badge()).color(scol).small(),
                                        );
                                        ui.label(
                                            RichText::new(format!("{:.2}", rec.metrics.fitness))
                                                .color(ACCENT)
                                                .small(),
                                        );
                                        ui.label(
                                            RichText::new(format!(
                                                "{:.1}",
                                                rec.metrics.worst_inband_s11_db
                                            ))
                                            .color(TEXT)
                                            .small(),
                                        );
                                        ui.label(
                                            RichText::new(format!("{:.3}G", rec.metrics.f_res_ghz))
                                                .color(TEXT)
                                                .small(),
                                        );
                                        ui.label(
                                            RichText::new(format!("{:.0}", rec.metrics.bw_mhz))
                                                .color(TEXT)
                                                .small(),
                                        );
                                        ui.label(
                                            RichText::new(format!("{:.2}", rec.metrics.target_dbi))
                                                .color(TEXT)
                                                .small(),
                                        );
                                        ui.label(
                                            RichText::new(
                                                rec.metrics
                                                    .s21_db
                                                    .map_or("--".into(), |v| format!("{v:.1}")),
                                            )
                                            .color(CYAN)
                                            .small(),
                                        );
                                        ui.label(
                                            RichText::new(
                                                rec.metrics
                                                    .amp_spread_db
                                                    .map_or("--".into(), |v| format!("{v:.2}")),
                                            )
                                            .color(TEXT)
                                            .small(),
                                        );
                                        ui.label(
                                            RichText::new(
                                                rec.metrics
                                                    .phase_spread_deg
                                                    .map_or("--".into(), |v| format!("{v:.1}°")),
                                            )
                                            .color(TEXT)
                                            .small(),
                                        );
                                    } else {
                                        ui.label(RichText::new("CNSTR").color(ERR).small());
                                        ui.label(
                                            RichText::new(format!(
                                                "VIOL {:.2}",
                                                rec.metrics.constraint_violation
                                            ))
                                            .color(ERR)
                                            .small(),
                                        );
                                        for _ in 0..7 {
                                            ui.label(RichText::new("--").color(TEXT_MUTED).small());
                                        }
                                    }
                                    ui.label(
                                        RichText::new(format!("{:.2}s", rec.metrics.eval_secs))
                                            .color(TEXT_MUTED)
                                            .small(),
                                    );
                                    ui.end_row();
                                }
                            });
                    });
                if let Some(id) = picked {
                    self.selected_id = Some(id);
                    self.auto_follow_best = false;
                }
            }
            BottomTab::Log => {
                egui::ScrollArea::vertical()
                    .id_salt("opt_log_scroll")
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for line in &self.logs {
                            let col = if line.starts_with("ERROR") {
                                ERR
                            } else if line.starts_with("DONE") {
                                OK
                            } else if line.starts_with("──") {
                                ACCENT
                            } else {
                                TEXT
                            };
                            ui.label(RichText::new(line).color(col).small());
                        }
                    });
            }
        }
    }
}

fn section_box(ui: &mut egui::Ui, title: &str, body: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(BG_ELEV)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.label(RichText::new(title).color(ACCENT).small());
            ui.add_space(3.0);
            body(ui);
        });
}

fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    Frame::new()
        .fill(BG_DARK)
        .stroke(Stroke::new(1.0, color))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(4, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(color).size(9.5));
        });
}

fn hof_card(ui: &mut egui::Ui, rec: &CandidateRecord, rank: Option<usize>, selected: bool) -> bool {
    let border_col = if selected {
        ACCENT
    } else if rank == Some(1) {
        OK
    } else {
        BORDER
    };
    let resp = Frame::new()
        .fill(if selected { BG_ELEV } else { BG_DARK })
        .stroke(Stroke::new(if selected { 1.6 } else { 1.0 }, border_col))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(5))
        .show(ui, |ui| {
            ui.set_width(142.0);
            ui.horizontal(|ui| {
                let title = match rank {
                    Some(r) => format!("#{r}"),
                    None => "BASE".into(),
                };
                ui.label(
                    RichText::new(title)
                        .color(if rank == Some(1) { ACCENT } else { TEXT })
                        .small(),
                );
                let scol = match rec.stage {
                    EvalStage::Baseline => TEXT_MUTED,
                    EvalStage::FineVerify => OK,
                    EvalStage::FinePolish => GOLD,
                    _ => CYAN,
                };
                badge(ui, rec.stage.badge(), scol);
            });
            let (thumb, _) = ui.allocate_exact_size(Vec2::new(130.0, 52.0), egui::Sense::hover());
            paint_copper_preview(ui.painter(), thumb, &rec.copper_rects, rec.board_bounds);
            ui.label(
                RichText::new(format!(
                    "Fit {:.1} | S11 {:.1}dB",
                    rec.metrics.fitness, rec.metrics.worst_inband_s11_db
                ))
                .color(ACCENT)
                .size(10.0),
            );
            ui.label(
                RichText::new(format!(
                    "{:.3}G | {:.1}dBi",
                    rec.metrics.f_res_ghz, rec.metrics.target_dbi
                ))
                .color(TEXT_MUTED)
                .size(9.5),
            );
        })
        .response;
    resp.interact(egui::Sense::click()).clicked()
}

fn paint_copper_preview(painter: &egui::Painter, rect: Rect, rects: &[[f64; 4]], bounds: [f64; 4]) {
    painter.rect_filled(
        rect,
        CornerRadius::ZERO,
        Color32::from_rgb(0x14, 0x1e, 0x17),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, BORDER),
        StrokeKind::Inside,
    );
    let [bx0, by0, bx1, by1] = bounds;
    let bw = (bx1 - bx0).abs().max(1e-3) as f32;
    let bh = (by1 - by0).abs().max(1e-3) as f32;
    let inner = rect.shrink(4.0);
    if !inner.is_positive() {
        return;
    }
    let scale = (inner.width() / bw).min(inner.height() / bh);
    let ox = inner.center().x - 0.5 * bw * scale;
    let oy = inner.center().y + 0.5 * bh * scale;

    for &[x0, y0, x1, y1] in rects {
        let sx0 = ox + (x0 as f32 - bx0 as f32) * scale;
        let sx1 = ox + (x1 as f32 - bx0 as f32) * scale;
        let sy0 = oy - (y1 as f32 - by0 as f32) * scale;
        let sy1 = oy - (y0 as f32 - by0 as f32) * scale;
        let r = Rect::from_min_max(
            Pos2::new(sx0.min(sx1), sy0.min(sy1)),
            Pos2::new(sx0.max(sx1), sy0.max(sy1)),
        );
        painter.rect_filled(r, CornerRadius::ZERO, ACCENT);
    }
}

/// Dark-theme scientific heatmap ramp (`#182230` -> `#2d7a78` -> `#ffab40`).
fn heat_color(t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        let u = t * 2.0;
        Color32::from_rgb(
            (24.0 + u * (45.0 - 24.0)) as u8,
            (34.0 + u * (122.0 - 34.0)) as u8,
            (48.0 + u * (120.0 - 48.0)) as u8,
        )
    } else {
        let u = (t - 0.5) * 2.0;
        Color32::from_rgb(
            (45.0 + u * (255.0 - 45.0)) as u8,
            (122.0 + u * (171.0 - 122.0)) as u8,
            (120.0 + u * (64.0 - 120.0)) as u8,
        )
    }
}

fn hash_str(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
