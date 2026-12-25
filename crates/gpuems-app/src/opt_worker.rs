//! Background multi-fidelity Luau optimization, fine-mesh polish, and 1D/2D parametric sweep worker.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use gpuems_gpu::FarFieldPattern;
use gpuems_lua::patch_luau_param_defaults;
use gpuems_openems::{PcbExportData, SParamMatrix};
use gpuems_opt::{
    CandidateRecord, EvalStage, LocalPolishOptimizer, OptCheckpoint, OptConfig, OptEngine,
    PolishMode, Rng, SweepConfig, build_sweep_grid, evaluate_luau_candidate, update_hall_of_fame,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunKind {
    Optimize,
    Sweep,
    FineVerify,
    FinePolish,
}

pub enum OptCmd {
    StartOptimize {
        config: OptConfig,
        checkpoint_path: Option<PathBuf>,
    },
    ResumeOptimize {
        checkpoint: Box<OptCheckpoint>,
        checkpoint_path: Option<PathBuf>,
    },
    StartSweep {
        config: OptConfig,
        sweep: SweepConfig,
    },
    VerifyFine {
        record: Box<CandidateRecord>,
        config: OptConfig,
    },
    PolishFine {
        record: Box<CandidateRecord>,
        config: OptConfig,
        steps: usize,
    },
}

pub enum OptEvent {
    Started {
        kind: RunKind,
        total_est: usize,
    },
    Phase {
        stage: EvalStage,
        message: String,
    },
    BaselineReady {
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
        pcb: Option<PcbExportData>,
    },
    CandidateDone {
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
        pcb: Option<PcbExportData>,
        ard_importances: Option<Vec<f64>>,
        eval_done: usize,
        eval_total: usize,
        eta_secs: f64,
    },
    SweepGridReady {
        xs: Vec<f64>,
        ys: Vec<f64>,
        param_x: String,
        param_y: Option<String>,
    },
    SweepPointDone {
        ix: usize,
        iy: usize,
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
        pcb: Option<PcbExportData>,
        done: usize,
        total: usize,
    },
    Log(String),
    Finished(String),
    Error(String),
}

pub struct OptWorker {
    tx: Sender<OptCmd>,
    rx: Receiver<OptEvent>,
    pub cancel: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
}

impl OptWorker {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<OptCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<OptEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let pause = Arc::new(AtomicBool::new(false));

        let c_flag = Arc::clone(&cancel);
        let p_flag = Arc::clone(&pause);

        thread::Builder::new()
            .name("gpuems-opt-worker".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    c_flag.store(false, Ordering::Relaxed);
                    p_flag.store(false, Ordering::Relaxed);
                    match cmd {
                        OptCmd::StartOptimize {
                            config,
                            checkpoint_path,
                        } => {
                            let engine = OptEngine::new(
                                config.algo,
                                &config.space,
                                config.pop_size,
                                config.seed,
                            );
                            let ckpt = OptCheckpoint {
                                schema_version: OptCheckpoint::SCHEMA_VERSION,
                                config,
                                engine,
                                eval_count: 0,
                                next_id: 1,
                                baseline: None,
                                history: Vec::new(),
                                hall_of_fame: Vec::new(),
                            };
                            run_optimize(ckpt, checkpoint_path, &ev_tx, &ctx, &c_flag, &p_flag);
                        }
                        OptCmd::ResumeOptimize {
                            checkpoint,
                            checkpoint_path,
                        } => {
                            run_optimize(
                                *checkpoint,
                                checkpoint_path,
                                &ev_tx,
                                &ctx,
                                &c_flag,
                                &p_flag,
                            );
                        }
                        OptCmd::StartSweep { config, sweep } => {
                            run_sweep(config, sweep, &ev_tx, &ctx, &c_flag, &p_flag);
                        }
                        OptCmd::VerifyFine { record, config } => {
                            run_verify_fine(*record, config, &ev_tx, &ctx, &c_flag);
                        }
                        OptCmd::PolishFine {
                            record,
                            config,
                            steps,
                        } => {
                            run_standalone_polish(
                                *record, config, steps, &ev_tx, &ctx, &c_flag, &p_flag,
                            );
                        }
                    }
                }
            })
            .expect("spawn opt worker");

        Self {
            tx: cmd_tx,
            rx: ev_rx,
            cancel,
            pause,
        }
    }

    pub fn send(&self, cmd: OptCmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn poll(&self) -> Vec<OptEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn request_stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.pause.store(false, Ordering::Relaxed);
    }

    pub fn set_paused(&self, paused: bool) {
        self.pause.store(paused, Ordering::Relaxed);
    }
}

fn emit(tx: &Sender<OptEvent>, ctx: &egui::Context, ev: OptEvent) {
    let _ = tx.send(ev);
    ctx.request_repaint();
}

fn wait_if_paused(pause: &AtomicBool, cancel: &AtomicBool) -> bool {
    while pause.load(Ordering::Relaxed) {
        if cancel.load(Ordering::Relaxed) {
            return true;
        }
        thread::sleep(Duration::from_millis(80));
    }
    cancel.load(Ordering::Relaxed)
}

fn extract_copper(pcb: Option<&PcbExportData>) -> (Vec<[f64; 4]>, [f64; 4]) {
    if let Some(p) = pcb {
        let rects = p
            .top_copper
            .iter()
            .map(|r| [r.x0, r.y0, r.x1, r.y1])
            .collect();
        (
            rects,
            [
                p.board_min[0],
                p.board_min[1],
                p.board_max[0],
                p.board_max[1],
            ],
        )
    } else {
        (Vec::new(), [-10.0, -10.0, 10.0, 10.0])
    }
}

fn build_record(
    id: usize,
    eval_num: usize,
    stage: EvalStage,
    params: HashMap<String, f64>,
    base_luau: &str,
    eval: &gpuems_opt::EvalResult,
) -> CandidateRecord {
    let (copper_rects, board_bounds) = extract_copper(eval.pcb.as_ref());
    let luau_source = patch_luau_param_defaults(base_luau, &params);
    CandidateRecord {
        id,
        eval_num,
        stage,
        metrics: eval.metrics.clone(),
        constraints: eval.constraints.clone(),
        fine_verified: eval.fine_verified,
        params,
        luau_source,
        copper_rects,
        board_bounds,
    }
}

fn run_optimize(
    mut ckpt: OptCheckpoint,
    checkpoint_path: Option<PathBuf>,
    tx: &Sender<OptEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
    pause: &AtomicBool,
) {
    let dim = ckpt.config.space.dim();
    if dim == 0 {
        emit(
            tx,
            ctx,
            OptEvent::Error("No unlocked ems.param() variables to optimize.".into()),
        );
        return;
    }

    let fine_k = if ckpt.config.fidelity.use_coarse_search {
        ckpt.config.fidelity.top_k_fine_verify
    } else {
        0
    };
    let polish_n = ckpt.config.fidelity.fine_polish_steps;
    let total_est = 1 + ckpt.config.max_evals + fine_k + polish_n;
    emit(
        tx,
        ctx,
        OptEvent::Started {
            kind: RunKind::Optimize,
            total_est,
        },
    );

    let mut done_overall = ckpt.eval_count + usize::from(ckpt.baseline.is_some());
    let mut sum_secs = 0.0f64;
    let mut timed_evals = 0usize;

    // Build deduplication cache from any resumed history
    let mut seen_keys: HashSet<Vec<i64>> = ckpt
        .history
        .iter()
        .map(|r| ckpt.config.space.dedup_key(&r.params))
        .collect();
    let mut fallback_rng = Rng::new(ckpt.config.seed.wrapping_add(0x9e3779b9));

    // ── STAGE 0: Baseline Evaluation (exact unmodified script defaults on production mesh) ──
    if ckpt.baseline.is_none() {
        if wait_if_paused(pause, cancel) {
            emit(
                tx,
                ctx,
                OptEvent::Finished("Stopped before baseline.".into()),
            );
            return;
        }
        emit(
            tx,
            ctx,
            OptEvent::Phase {
                stage: EvalStage::Baseline,
                message: "Evaluating exact Baseline (full production mesh)...".into(),
            },
        );
        let base_params = ckpt.config.space.default_map();
        match evaluate_luau_candidate(
            &ckpt.config.luau_source,
            &base_params,
            ckpt.config.backend,
            &ckpt.config.goal,
            &ckpt.config.fidelity,
            true, // Always evaluate baseline on full fine mesh for true apples-to-apples overlay!
            cancel,
        ) {
            Ok(eval) => {
                let rec = build_record(
                    0,
                    0,
                    EvalStage::Baseline,
                    base_params,
                    &ckpt.config.luau_source,
                    &eval,
                );
                emit(
                    tx,
                    ctx,
                    OptEvent::Log(format!(
                        "[BASE] Fit={:.2} | S11={:.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s)",
                        rec.metrics.fitness,
                        rec.metrics.worst_inband_s11_db,
                        rec.metrics.f_res_ghz,
                        rec.metrics.target_dbi,
                        rec.metrics.eval_secs,
                    )),
                );
                ckpt.baseline = Some(rec.clone());
                done_overall += 1;
                emit(
                    tx,
                    ctx,
                    OptEvent::BaselineReady {
                        record: Box::new(rec),
                        sparam: eval.sparam,
                        farfield: eval.farfield,
                        pcb: eval.pcb,
                    },
                );
                // If searching directly on fine mesh, also seed engine with baseline!
                if !ckpt.config.fidelity.use_coarse_search {
                    let u = ckpt.config.space.default_unit();
                    seen_keys.insert(
                        ckpt.config
                            .space
                            .dedup_key(&ckpt.config.space.default_map()),
                    );
                    ckpt.engine.tell(
                        u,
                        eval.metrics.fitness,
                        eval.metrics.min_constraint_margin,
                        eval.metrics.feasible,
                    );
                }
            }
            Err(e) if e == "cancelled" => {
                emit(tx, ctx, OptEvent::Finished("Stopped by user.".into()));
                return;
            }
            Err(e) => {
                emit(tx, ctx, OptEvent::Error(format!("Baseline failed: {e}")));
                return;
            }
        }
    }

    // ── STAGE 1: Global Parametric Search (TuRBO GP / Full CMA-ES / DE / Local Polish) ──
    let search_fine = !ckpt.config.fidelity.use_coarse_search;
    let search_stage = if search_fine {
        EvalStage::FineVerify
    } else {
        EvalStage::Coarse
    };
    emit(
        tx,
        ctx,
        OptEvent::Phase {
            stage: search_stage,
            message: format!(
                "{} search ({} evals, {})",
                ckpt.config.algo.label(),
                ckpt.config.max_evals,
                if search_fine {
                    "FINE mesh"
                } else {
                    "COARSE screen"
                }
            ),
        },
    );

    while ckpt.eval_count < ckpt.config.max_evals {
        if wait_if_paused(pause, cancel) {
            save_ckpt(&ckpt, checkpoint_path.as_deref());
            emit(
                tx,
                ctx,
                OptEvent::Finished("Stopped by user (checkpoint saved).".into()),
            );
            return;
        }

        let (u_vec, params) =
            ckpt.engine
                .ask_unique(&ckpt.config.space, &seen_keys, &mut fallback_rng);
        seen_keys.insert(ckpt.config.space.dedup_key(&params));

        let t0 = Instant::now();
        match evaluate_luau_candidate(
            &ckpt.config.luau_source,
            &params,
            ckpt.config.backend,
            &ckpt.config.goal,
            &ckpt.config.fidelity,
            search_fine,
            cancel,
        ) {
            Ok(eval) => {
                let dt = t0.elapsed().as_secs_f64();
                if eval.metrics.feasible {
                    sum_secs += dt;
                    timed_evals += 1;
                }
                ckpt.engine.tell(
                    u_vec,
                    eval.metrics.fitness,
                    eval.metrics.min_constraint_margin,
                    eval.metrics.feasible,
                );
                ckpt.eval_count += 1;
                done_overall += 1;
                let id = ckpt.next_id;
                ckpt.next_id += 1;

                let rec = build_record(
                    id,
                    ckpt.eval_count,
                    search_stage,
                    params,
                    &ckpt.config.luau_source,
                    &eval,
                );

                if rec.metrics.feasible {
                    emit(
                        tx,
                        ctx,
                        OptEvent::Log(format!(
                            "[#{id} {}] Fit={:.2} | S11={:.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s)",
                            search_stage.badge(),
                            rec.metrics.fitness,
                            rec.metrics.worst_inband_s11_db,
                            rec.metrics.f_res_ghz,
                            rec.metrics.target_dbi,
                            rec.metrics.eval_secs,
                        )),
                    );
                } else {
                    emit(
                        tx,
                        ctx,
                        OptEvent::Log(format!(
                            "[#{id} CNSTR] Rejected pre-FDTD (violation={:.3}, 0ms GPU)",
                            rec.metrics.constraint_violation
                        )),
                    );
                }

                update_hall_of_fame(&mut ckpt.hall_of_fame, &ckpt.config.space, rec.clone(), 8);
                ckpt.history.push(rec.clone());
                if ckpt.eval_count.is_multiple_of(3) {
                    save_ckpt(&ckpt, checkpoint_path.as_deref());
                }

                let avg_s = if timed_evals > 0 {
                    sum_secs / timed_evals as f64
                } else {
                    1.0
                };
                let rem = total_est.saturating_sub(done_overall);
                emit(
                    tx,
                    ctx,
                    OptEvent::CandidateDone {
                        record: Box::new(rec),
                        sparam: eval.sparam,
                        farfield: eval.farfield,
                        pcb: eval.pcb,
                        ard_importances: ckpt.engine.ard_importances(),
                        eval_done: done_overall,
                        eval_total: total_est,
                        eta_secs: avg_s * rem as f64,
                    },
                );
            }
            Err(e) if e == "cancelled" => {
                save_ckpt(&ckpt, checkpoint_path.as_deref());
                emit(
                    tx,
                    ctx,
                    OptEvent::Finished("Stopped by user (checkpoint saved).".into()),
                );
                return;
            }
            Err(e) => {
                emit(tx, ctx, OptEvent::Error(format!("Evaluation failed: {e}")));
                return;
            }
        }
    }

    // ── STAGE 2: Automatic Top-K Fine-Mesh Verification ──
    if ckpt.config.fidelity.use_coarse_search && fine_k > 0 && !ckpt.hall_of_fame.is_empty() {
        let to_verify: Vec<CandidateRecord> = ckpt
            .hall_of_fame
            .iter()
            .filter(|c| !c.fine_verified && c.metrics.feasible)
            .take(fine_k)
            .cloned()
            .collect();

        if !to_verify.is_empty() {
            emit(
                tx,
                ctx,
                OptEvent::Phase {
                    stage: EvalStage::FineVerify,
                    message: format!(
                        "Fine-mesh verification of Top-{} coarse champions...",
                        to_verify.len()
                    ),
                },
            );

            for cand in to_verify {
                if wait_if_paused(pause, cancel) {
                    save_ckpt(&ckpt, checkpoint_path.as_deref());
                    emit(
                        tx,
                        ctx,
                        OptEvent::Finished("Stopped during fine verify.".into()),
                    );
                    return;
                }
                match evaluate_luau_candidate(
                    &ckpt.config.luau_source,
                    &cand.params,
                    ckpt.config.backend,
                    &ckpt.config.goal,
                    &ckpt.config.fidelity,
                    true,
                    cancel,
                ) {
                    Ok(eval) => {
                        let id = ckpt.next_id;
                        ckpt.next_id += 1;
                        done_overall += 1;
                        let rec = build_record(
                            id,
                            done_overall,
                            EvalStage::FineVerify,
                            cand.params.clone(),
                            &ckpt.config.luau_source,
                            &eval,
                        );
                        emit(
                            tx,
                            ctx,
                            OptEvent::Log(format!(
                                "[#{id} FINE] Verified #{}: Fit={:.2} | S11={:.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s)",
                                cand.id,
                                rec.metrics.fitness,
                                rec.metrics.worst_inband_s11_db,
                                rec.metrics.f_res_ghz,
                                rec.metrics.target_dbi,
                                rec.metrics.eval_secs,
                            )),
                        );
                        update_hall_of_fame(
                            &mut ckpt.hall_of_fame,
                            &ckpt.config.space,
                            rec.clone(),
                            8,
                        );
                        ckpt.history.push(rec.clone());
                        let rem = total_est.saturating_sub(done_overall);
                        emit(
                            tx,
                            ctx,
                            OptEvent::CandidateDone {
                                record: Box::new(rec),
                                sparam: eval.sparam,
                                farfield: eval.farfield,
                                pcb: eval.pcb,
                                ard_importances: ckpt.engine.ard_importances(),
                                eval_done: done_overall,
                                eval_total: total_est,
                                eta_secs: eval.metrics.eval_secs * rem as f64,
                            },
                        );
                    }
                    Err(e) if e == "cancelled" => {
                        save_ckpt(&ckpt, checkpoint_path.as_deref());
                        emit(tx, ctx, OptEvent::Finished("Stopped by user.".into()));
                        return;
                    }
                    Err(e) => {
                        emit(tx, ctx, OptEvent::Log(format!("[FINE] Error: {e}")));
                    }
                }
            }
        }
    }

    // ── STAGE 3: Automatic Fine-Mesh Local Polish around #1 Champion ──
    if polish_n > 0
        && let Some(champ) = ckpt
            .hall_of_fame
            .iter()
            .find(|c| c.fine_verified && c.metrics.feasible)
            .or_else(|| ckpt.hall_of_fame.first())
            .cloned()
    {
        emit(
            tx,
            ctx,
            OptEvent::Phase {
                stage: EvalStage::FinePolish,
                message: format!(
                    "Fine-mesh local polish ({polish_n} steps around #{})...",
                    champ.id
                ),
            },
        );
        let mode = if ckpt.config.space.has_discrete_steps() {
            PolishMode::PatternSearch
        } else {
            PolishMode::NelderMead
        };
        let start_u = ckpt.config.space.encode_map(&champ.params);
        let mut polisher =
            LocalPolishOptimizer::new(mode, start_u, Some(champ.metrics.fitness), 0.055);
        let mut polish_seen: HashSet<Vec<i64>> = HashSet::new();
        polish_seen.insert(ckpt.config.space.dedup_key(&champ.params));

        for step_i in 0..polish_n {
            if wait_if_paused(pause, cancel) {
                save_ckpt(&ckpt, checkpoint_path.as_deref());
                emit(tx, ctx, OptEvent::Finished("Stopped during polish.".into()));
                return;
            }
            let raw_u = polisher.ask();
            let params = ckpt.config.space.decode_to_map(&raw_u);
            let snapped_u = ckpt.config.space.canonicalize_unit(&raw_u);
            let key = ckpt.config.space.dedup_key(&params);
            if polish_seen.contains(&key) {
                // Tell identical score without re-simulating so polisher shrinks/advances
                polisher.tell(snapped_u, champ.metrics.fitness - 1e-6);
                continue;
            }
            polish_seen.insert(key);

            match evaluate_luau_candidate(
                &ckpt.config.luau_source,
                &params,
                ckpt.config.backend,
                &ckpt.config.goal,
                &ckpt.config.fidelity,
                true,
                cancel,
            ) {
                Ok(eval) => {
                    polisher.tell(snapped_u, eval.metrics.fitness);
                    let id = ckpt.next_id;
                    ckpt.next_id += 1;
                    done_overall += 1;
                    let rec = build_record(
                        id,
                        done_overall,
                        EvalStage::FinePolish,
                        params,
                        &ckpt.config.luau_source,
                        &eval,
                    );
                    emit(
                        tx,
                        ctx,
                        OptEvent::Log(format!(
                            "[#{id} PLSH {}/{}] Fit={:.2} | S11={:.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s)",
                            step_i + 1,
                            polish_n,
                            rec.metrics.fitness,
                            rec.metrics.worst_inband_s11_db,
                            rec.metrics.f_res_ghz,
                            rec.metrics.target_dbi,
                            rec.metrics.eval_secs,
                        )),
                    );
                    update_hall_of_fame(&mut ckpt.hall_of_fame, &ckpt.config.space, rec.clone(), 8);
                    ckpt.history.push(rec.clone());
                    let rem = polish_n.saturating_sub(step_i + 1);
                    emit(
                        tx,
                        ctx,
                        OptEvent::CandidateDone {
                            record: Box::new(rec),
                            sparam: eval.sparam,
                            farfield: eval.farfield,
                            pcb: eval.pcb,
                            ard_importances: ckpt.engine.ard_importances(),
                            eval_done: done_overall,
                            eval_total: total_est,
                            eta_secs: eval.metrics.eval_secs * rem as f64,
                        },
                    );
                }
                Err(e) if e == "cancelled" => {
                    save_ckpt(&ckpt, checkpoint_path.as_deref());
                    emit(tx, ctx, OptEvent::Finished("Stopped by user.".into()));
                    return;
                }
                Err(e) => {
                    emit(tx, ctx, OptEvent::Log(format!("[PLSH] Error: {e}")));
                }
            }
        }
    }

    save_ckpt(&ckpt, checkpoint_path.as_deref());
    let summary = if let Some(top) = ckpt.hall_of_fame.first() {
        format!(
            "Complete! Champion #{}: Fit={:.2} | S11={:.1} dB @ {:.3} GHz | Gain={:.2} dBi",
            top.id,
            top.metrics.fitness,
            top.metrics.worst_inband_s11_db,
            top.metrics.f_res_ghz,
            top.metrics.target_dbi
        )
    } else {
        "Optimization complete.".into()
    };
    emit(tx, ctx, OptEvent::Finished(summary));
}

fn run_sweep(
    config: OptConfig,
    sweep: SweepConfig,
    tx: &Sender<OptEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
    pause: &AtomicBool,
) {
    let grid = match build_sweep_grid(&config.space, &sweep) {
        Ok(g) => g,
        Err(e) => {
            emit(tx, ctx, OptEvent::Error(e));
            return;
        }
    };
    let (xs, ys, points) = (grid.xs, grid.ys, grid.points);
    let total = points.len();
    emit(
        tx,
        ctx,
        OptEvent::Started {
            kind: RunKind::Sweep,
            total_est: total,
        },
    );
    emit(
        tx,
        ctx,
        OptEvent::SweepGridReady {
            xs,
            ys,
            param_x: sweep.param_x.clone(),
            param_y: sweep.param_y.clone(),
        },
    );
    emit(
        tx,
        ctx,
        OptEvent::Phase {
            stage: EvalStage::Sweep,
            message: format!("Parametric sweep ({total} points)..."),
        },
    );

    let mut fidelity = config.fidelity.clone();
    fidelity.use_coarse_search = sweep.use_coarse;

    for (idx, pt) in points.into_iter().enumerate() {
        if wait_if_paused(pause, cancel) {
            emit(tx, ctx, OptEvent::Finished("Sweep stopped by user.".into()));
            return;
        }
        match evaluate_luau_candidate(
            &config.luau_source,
            &pt.params,
            config.backend,
            &config.goal,
            &fidelity,
            !sweep.use_coarse,
            cancel,
        ) {
            Ok(eval) => {
                let rec = build_record(
                    idx + 1,
                    idx + 1,
                    EvalStage::Sweep,
                    pt.params,
                    &config.luau_source,
                    &eval,
                );
                emit(
                    tx,
                    ctx,
                    OptEvent::SweepPointDone {
                        ix: pt.ix,
                        iy: pt.iy,
                        record: Box::new(rec),
                        sparam: eval.sparam,
                        farfield: eval.farfield,
                        pcb: eval.pcb,
                        done: idx + 1,
                        total,
                    },
                );
            }
            Err(e) if e == "cancelled" => {
                emit(tx, ctx, OptEvent::Finished("Sweep stopped by user.".into()));
                return;
            }
            Err(e) => {
                emit(tx, ctx, OptEvent::Error(format!("Sweep failed: {e}")));
                return;
            }
        }
    }
    emit(
        tx,
        ctx,
        OptEvent::Finished(format!("Sweep complete ({total} points).")),
    );
}

fn run_verify_fine(
    record: CandidateRecord,
    config: OptConfig,
    tx: &Sender<OptEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
) {
    emit(
        tx,
        ctx,
        OptEvent::Started {
            kind: RunKind::FineVerify,
            total_est: 1,
        },
    );
    emit(
        tx,
        ctx,
        OptEvent::Phase {
            stage: EvalStage::FineVerify,
            message: format!("Fine-mesh verification of #{}...", record.id),
        },
    );
    match evaluate_luau_candidate(
        &config.luau_source,
        &record.params,
        config.backend,
        &config.goal,
        &config.fidelity,
        true,
        cancel,
    ) {
        Ok(eval) => {
            let rec = build_record(
                record.id,
                record.eval_num,
                EvalStage::FineVerify,
                record.params,
                &config.luau_source,
                &eval,
            );
            emit(
                tx,
                ctx,
                OptEvent::Log(format!(
                    "[FINE #{}] Fit={:.2} | S11={:.1} dB @ {:.3} GHz | Gain={:.2} dBi ({:.2}s)",
                    rec.id,
                    rec.metrics.fitness,
                    rec.metrics.worst_inband_s11_db,
                    rec.metrics.f_res_ghz,
                    rec.metrics.target_dbi,
                    rec.metrics.eval_secs,
                )),
            );
            emit(
                tx,
                ctx,
                OptEvent::CandidateDone {
                    record: Box::new(rec),
                    sparam: eval.sparam,
                    farfield: eval.farfield,
                    pcb: eval.pcb,
                    ard_importances: None,
                    eval_done: 1,
                    eval_total: 1,
                    eta_secs: 0.0,
                },
            );
            emit(
                tx,
                ctx,
                OptEvent::Finished("Fine verification complete.".into()),
            );
        }
        Err(e) => emit(tx, ctx, OptEvent::Error(format!("Fine verify failed: {e}"))),
    }
}

fn run_standalone_polish(
    record: CandidateRecord,
    config: OptConfig,
    steps: usize,
    tx: &Sender<OptEvent>,
    ctx: &egui::Context,
    cancel: &AtomicBool,
    pause: &AtomicBool,
) {
    let n = steps.clamp(2, 30);
    emit(
        tx,
        ctx,
        OptEvent::Started {
            kind: RunKind::FinePolish,
            total_est: n,
        },
    );
    emit(
        tx,
        ctx,
        OptEvent::Phase {
            stage: EvalStage::FinePolish,
            message: format!("Fine-mesh polish around #{} ({n} steps)...", record.id),
        },
    );
    let mode = if config.space.has_discrete_steps() {
        PolishMode::PatternSearch
    } else {
        PolishMode::NelderMead
    };
    let start_u = config.space.encode_map(&record.params);
    let mut polisher = LocalPolishOptimizer::new(
        mode,
        start_u,
        record.fine_verified.then_some(record.metrics.fitness),
        0.055,
    );
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    if record.fine_verified {
        seen.insert(config.space.dedup_key(&record.params));
    }

    for i in 0..n {
        if wait_if_paused(pause, cancel) {
            emit(
                tx,
                ctx,
                OptEvent::Finished("Polish stopped by user.".into()),
            );
            return;
        }
        let raw_u = polisher.ask();
        let params = config.space.decode_to_map(&raw_u);
        let snapped_u = config.space.canonicalize_unit(&raw_u);
        let key = config.space.dedup_key(&params);
        if seen.contains(&key) {
            polisher.tell(snapped_u, record.metrics.fitness - 1e-6);
            continue;
        }
        seen.insert(key);

        match evaluate_luau_candidate(
            &config.luau_source,
            &params,
            config.backend,
            &config.goal,
            &config.fidelity,
            true,
            cancel,
        ) {
            Ok(eval) => {
                polisher.tell(snapped_u, eval.metrics.fitness);
                let rec = build_record(
                    record.id * 100 + i + 1,
                    i + 1,
                    EvalStage::FinePolish,
                    params,
                    &config.luau_source,
                    &eval,
                );
                emit(
                    tx,
                    ctx,
                    OptEvent::CandidateDone {
                        record: Box::new(rec),
                        sparam: eval.sparam,
                        farfield: eval.farfield,
                        pcb: eval.pcb,
                        ard_importances: None,
                        eval_done: i + 1,
                        eval_total: n,
                        eta_secs: eval.metrics.eval_secs * (n - i - 1) as f64,
                    },
                );
            }
            Err(e) if e == "cancelled" => {
                emit(tx, ctx, OptEvent::Finished("Polish stopped.".into()));
                return;
            }
            Err(e) => {
                emit(tx, ctx, OptEvent::Error(format!("Polish failed: {e}")));
                return;
            }
        }
    }
    emit(
        tx,
        ctx,
        OptEvent::Finished("Fine-mesh polish complete.".into()),
    );
}

fn save_ckpt(ckpt: &OptCheckpoint, path: Option<&Path>) {
    if let Some(p) = path {
        let _ = ckpt.save_file(p);
    }
}
