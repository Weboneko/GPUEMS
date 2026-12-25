//! Dedicated background thread powering the `SYNTHESIS` workspace:
//! - **ML Synthesis & FDTD Loopback**: Instant 1-shot inference (<50 ms), active-learning GPU/CPU
//!   FDTD loopback with live Test-Time Online Adaptation, and `.gpuml` blob saving/loading.
//! - **Parametric Luau Evolution**: DE / Diagonal CMA-ES tuning of `ems.param(...)` Luau scripts.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use gpuems_core::BackendChoice;
use gpuems_evo::{
    CandidateMetrics, CandidateRecord, DetRng, EvoCheckpoint, EvoConfig, FitnessGoal,
    GenerationStats, ParametricOptimizer, coarsen_scene, evaluate_scene, update_hall_of_fame,
};
use gpuems_gpu::FarFieldPattern;
use gpuems_lua::{eval_scene_named, eval_scene_with_params, patch_luau_param_defaults};
use gpuems_ml::{
    AntennaMlModel, BlobPrecision, FdtdSample, MlCandidateRecord, MlIterationStats,
    MlLoopbackEngine, MlSynthConfig, encode_fdtd_target, update_ml_hall_of_fame,
};
use gpuems_openems::{PcbExportData, SParamMatrix};

pub enum SynthCmd {
    // --- ML Synthesis & Loopback ---
    MlInstantPropose {
        config: Box<MlSynthConfig>,
    },
    MlStartLoopback {
        config: Box<MlSynthConfig>,
    },
    MlVerifyFine {
        record: Box<MlCandidateRecord>,
        backend: BackendChoice,
        goal: FitnessGoal,
    },
    MlSaveAdaptedBlob {
        path: PathBuf,
        precision: BlobPrecision,
    },
    // --- Parametric Luau Evolution ---
    ParamStartFresh {
        config: Box<EvoConfig>,
        checkpoint_path: Option<PathBuf>,
    },
    ParamResumeCheckpoint {
        checkpoint: Box<EvoCheckpoint>,
        checkpoint_path: Option<PathBuf>,
    },
    ParamVerifyFine {
        record: Box<CandidateRecord>,
        backend: BackendChoice,
        goal: FitnessGoal,
    },
}

pub enum SynthEvent {
    // --- ML Synthesis Events ---
    MlModelLoaded {
        note: String,
        model_name: String,
        grid_res: usize,
        total_params: usize,
        trained_samples: usize,
        val_s11_mae_db: f32,
        ram_mb: f64,
        max_ram_mb: f64,
    },
    MlProgress {
        iteration: usize,
        max_iterations: usize,
        status: String,
        ram_mb: f64,
    },
    MlInstantBatch {
        records: Vec<MlCandidateRecord>,
        elapsed_ms: f64,
        ram_mb: f64,
    },
    MlCandidateEvaluated {
        record: Box<MlCandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
        stats: MlIterationStats,
    },
    MlFineVerified {
        record: Box<MlCandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    },
    MlBlobSaved {
        path: PathBuf,
        size_mb: f64,
    },
    // --- Parametric Luau Events ---
    ParamProgress {
        generation: usize,
        candidate_idx: usize,
        pop_size: usize,
        status: String,
    },
    ParamCandidateEvaluated {
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    },
    ParamGenerationComplete {
        stats: GenerationStats,
    },
    ParamFineVerified {
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    },
    // --- Shared ---
    Finished {
        reason: String,
    },
    Error(String),
}

pub struct SynthWorker {
    tx: Sender<SynthCmd>,
    rx: Receiver<SynthEvent>,
    cancel: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

impl SynthWorker {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<SynthCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<SynthEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let paused_bg = Arc::clone(&paused);

        thread::Builder::new()
            .name("gpuems-synth-worker".into())
            .spawn(move || {
                // Keep the latest adapted ML model in worker RAM so `SAVE .GPUML` exports it anytime.
                let mut last_ml_model: Option<AntennaMlModel> = None;

                while let Ok(cmd) = cmd_rx.recv() {
                    cancel_bg.store(false, Ordering::Relaxed);
                    match cmd {
                        SynthCmd::MlInstantPropose { config } => {
                            if let Some(m) = run_ml_instant(&config, &ev_tx, &ctx) {
                                last_ml_model = Some(m);
                            }
                        }
                        SynthCmd::MlStartLoopback { config } => {
                            if let Some(m) =
                                run_ml_loopback(&config, &ev_tx, &cancel_bg, &paused_bg, &ctx)
                            {
                                last_ml_model = Some(m);
                            }
                        }
                        SynthCmd::MlVerifyFine {
                            record,
                            backend,
                            goal,
                        } => {
                            run_ml_fine_verify(*record, backend, &goal, &ev_tx, &cancel_bg, &ctx);
                        }
                        SynthCmd::MlSaveAdaptedBlob { path, precision } => {
                            if let Some(model) = &last_ml_model {
                                match model.save_blob(&path, precision) {
                                    Ok(()) => {
                                        let size_mb = std::fs::metadata(&path)
                                            .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                                            .unwrap_or(0.0);
                                        let _ =
                                            ev_tx.send(SynthEvent::MlBlobSaved { path, size_mb });
                                    }
                                    Err(e) => {
                                        let _ = ev_tx.send(SynthEvent::Error(format!(
                                            "Failed to save .gpuml blob: {e}"
                                        )));
                                    }
                                }
                            } else {
                                let _ = ev_tx.send(SynthEvent::Error(
                                    "No ML model loaded yet — run 1-Shot or ML Loopback first."
                                        .into(),
                                ));
                            }
                            ctx.request_repaint();
                        }
                        SynthCmd::ParamStartFresh {
                            config,
                            checkpoint_path,
                        } => {
                            let ckpt = build_initial_param_checkpoint(*config);
                            run_param_loop(
                                ckpt,
                                checkpoint_path,
                                &ev_tx,
                                &cancel_bg,
                                &paused_bg,
                                &ctx,
                            );
                        }
                        SynthCmd::ParamResumeCheckpoint {
                            checkpoint,
                            checkpoint_path,
                        } => {
                            run_param_loop(
                                *checkpoint,
                                checkpoint_path,
                                &ev_tx,
                                &cancel_bg,
                                &paused_bg,
                                &ctx,
                            );
                        }
                        SynthCmd::ParamVerifyFine {
                            record,
                            backend,
                            goal,
                        } => {
                            run_param_fine_verify(
                                *record, backend, &goal, &ev_tx, &cancel_bg, &ctx,
                            );
                        }
                    }
                }
            })
            .expect("failed to spawn gpuems-synth-worker");

        Self {
            tx: cmd_tx,
            rx: ev_rx,
            cancel,
            paused,
        }
    }

    pub fn send(&self, cmd: SynthCmd) {
        self.cancel.store(false, Ordering::Relaxed);
        self.paused.store(false, Ordering::Relaxed);
        let _ = self.tx.send(cmd);
    }

    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.paused.store(false, Ordering::Relaxed);
    }

    pub fn set_paused(&self, p: bool) {
        self.paused.store(p, Ordering::Relaxed);
    }

    pub fn try_recv(&self) -> Option<SynthEvent> {
        self.rx.try_recv().ok()
    }
}

fn wait_if_paused(paused: &AtomicBool, cancel: &AtomicBool) -> bool {
    while paused.load(Ordering::Relaxed) {
        if cancel.load(Ordering::Relaxed) {
            return true;
        }
        thread::sleep(Duration::from_millis(60));
    }
    cancel.load(Ordering::Relaxed)
}

fn emit_model_info(eng: &MlLoopbackEngine, note: String, ev_tx: &Sender<SynthEvent>) {
    let _ = ev_tx.send(SynthEvent::MlModelLoaded {
        note,
        model_name: eng.model.header.name.clone(),
        grid_res: eng.model.header.grid_res,
        total_params: eng.model.total_params(),
        trained_samples: eng.model.header.trained_samples,
        val_s11_mae_db: eng.model.header.val_s11_mae_db,
        ram_mb: eng.budget.total_mb(),
        max_ram_mb: eng.budget.max_mb(),
    });
}

fn run_ml_instant(
    cfg: &MlSynthConfig,
    ev_tx: &Sender<SynthEvent>,
    ctx: &egui::Context,
) -> Option<AntennaMlModel> {
    let (mut eng, note) = MlLoopbackEngine::from_config(cfg);
    emit_model_info(&eng, note, ev_tx);

    let t0 = Instant::now();
    let proposals = eng.propose_instant(
        &cfg.spec,
        &cfg.goal,
        cfg.proposal_pool.clamp(4, 16),
        cfg.refine_steps,
        0.15,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut records = Vec::with_capacity(proposals.len().min(6));
    for (idx, p) in proposals.into_iter().take(6).enumerate() {
        let best_s11 = p.pred_s11_db.iter().copied().fold(0.0f64, f64::min);
        let metrics = CandidateMetrics {
            fitness: p.predicted_fitness as f64,
            worst_inband_s11_db: best_s11,
            best_s11_db: best_s11,
            f_res_ghz: cfg.goal.primary_f0_ghz(),
            target_dbi: p.pred_gain_dbi,
            peak_dbi: p.pred_gain_dbi,
            roughness: p.copper_grid.perimeter_roughness(),
            ..CandidateMetrics::default()
        };
        records.push(MlCandidateRecord {
            id: idx + 1,
            iteration: 0,
            metrics,
            fdtd_verified: false,
            fine_verified: false,
            surrogate_pred_fitness: p.predicted_fitness,
            surrogate_s11_mae_db: 0.0,
            surrogate_uncertainty_db: p.uncertainty_db,
            pred_s11_freqs_ghz: p.pred_s11_freqs_ghz,
            pred_s11_db: p.pred_s11_db,
            copper_grid: p.copper_grid,
            prob_map: p.prob_map,
            luau_source: p.luau_source,
            copper_rects: p.copper_rects,
            board_bounds: p.board_bounds,
        });
    }

    let _ = ev_tx.send(SynthEvent::MlInstantBatch {
        records,
        elapsed_ms,
        ram_mb: eng.budget.total_mb(),
    });
    let _ = ev_tx.send(SynthEvent::Finished {
        reason: format!(
            "1-Shot ML Synthesis completed in {elapsed_ms:.1} ms (unverified preview)."
        ),
    });
    ctx.request_repaint();
    Some(eng.model)
}

fn run_ml_loopback(
    cfg: &MlSynthConfig,
    ev_tx: &Sender<SynthEvent>,
    cancel: &AtomicBool,
    paused: &AtomicBool,
    ctx: &egui::Context,
) -> Option<AntennaMlModel> {
    let (mut eng, note) = MlLoopbackEngine::from_config(cfg);
    emit_model_info(&eng, note, ev_tx);
    ctx.request_repaint();

    let max_iters = cfg.max_iterations.max(1);
    let use_coarse = cfg.fidelity.use_coarse_search;
    let mut hof: Vec<MlCandidateRecord> = Vec::new();
    let mut best_fit = f64::NEG_INFINITY;
    let mut best_s11 = 0.0f64;
    let mut best_gain = 0.0f64;
    let mut next_id = 1usize;

    for it in 0..max_iters {
        if wait_if_paused(paused, cancel) {
            let _ = ev_tx.send(SynthEvent::Finished {
                reason: "ML Loopback stopped by user.".into(),
            });
            ctx.request_repaint();
            return Some(eng.model);
        }

        let _ = ev_tx.send(SynthEvent::MlProgress {
            iteration: it,
            max_iterations: max_iters,
            status: format!(
                "Iter {}/{max_iters} | ML proposing & refining ({} pool)...",
                it + 1,
                cfg.proposal_pool
            ),
            ram_mb: eng.budget.total_mb(),
        });
        ctx.request_repaint();

        let prop = eng.propose_next_for_fdtd(cfg);

        let _ = ev_tx.send(SynthEvent::MlProgress {
            iteration: it,
            max_iterations: max_iters,
            status: format!(
                "Iter {}/{max_iters} | Running {} FDTD ({})...",
                it + 1,
                cfg.backend.label(),
                if use_coarse { "coarse" } else { "fine" }
            ),
            ram_mb: eng.budget.total_mb(),
        });
        ctx.request_repaint();

        let eval = match eval_scene_named(&prop.luau_source, "ml_candidate.luau") {
            Ok(e) => e,
            Err(e) => {
                let _ = ev_tx.send(SynthEvent::Error(format!("ML Luau error: {e}")));
                continue;
            }
        };
        let sim_scene = if use_coarse {
            coarsen_scene(
                &eval.scene,
                cfg.fidelity.coarse_mesh_scale,
                cfg.fidelity.coarse_max_steps,
                cfg.fidelity.coarse_end_db,
            )
        } else {
            eval.scene.clone()
        };

        match evaluate_scene(
            &sim_scene,
            cfg.backend,
            &cfg.goal,
            prop.copper_grid.perimeter_roughness(),
            !use_coarse,
            cancel,
        ) {
            Ok(res) => {
                // Feed true Maxwell result back into the ML loopback & run test-time online adaptation!
                let mut aligned_spec = cfg.spec.clone();
                aligned_spec.grid_res = eng.model.header.grid_res;
                let cond = aligned_spec.encode_condition(&cfg.goal);
                let target = encode_fdtd_target(&cfg.goal, res.sparam.as_ref(), &res.metrics);
                let sample =
                    FdtdSample::new(&prop.copper_grid, cond, target, res.metrics.fitness as f32);
                let (s11_mae_db, unc_db) = eng.ingest_fdtd_and_adapt(sample, cfg);

                if res.metrics.fitness > best_fit {
                    best_fit = res.metrics.fitness;
                    best_s11 = res.metrics.worst_inband_s11_db;
                    best_gain = res.metrics.target_dbi;
                }

                let (copper_rects, board_bounds) = extract_copper_preview(res.pcb.as_ref());
                let rec = MlCandidateRecord {
                    id: next_id,
                    iteration: it,
                    metrics: res.metrics.clone(),
                    fdtd_verified: true,
                    fine_verified: res.fine_verified,
                    surrogate_pred_fitness: prop.predicted_fitness,
                    surrogate_s11_mae_db: s11_mae_db,
                    surrogate_uncertainty_db: unc_db,
                    pred_s11_freqs_ghz: prop.pred_s11_freqs_ghz,
                    pred_s11_db: prop.pred_s11_db,
                    copper_grid: prop.copper_grid,
                    prob_map: prop.prob_map,
                    luau_source: prop.luau_source,
                    copper_rects,
                    board_bounds,
                };
                next_id += 1;
                update_ml_hall_of_fame(&mut hof, rec.clone(), 8);

                let stats = MlIterationStats {
                    iteration: it,
                    best_fitness: best_fit,
                    current_fitness: res.metrics.fitness,
                    best_s11_db: best_s11,
                    best_gain_dbi: best_gain,
                    surrogate_s11_mae_db: s11_mae_db,
                    surrogate_uncertainty_db: unc_db,
                    ram_mb: eng.budget.total_mb(),
                };
                let _ = ev_tx.send(SynthEvent::MlCandidateEvaluated {
                    record: Box::new(rec),
                    sparam: res.sparam,
                    farfield: res.farfield,
                    stats,
                });
                ctx.request_repaint();
            }
            Err(e) if e == "cancelled" => {
                let _ = ev_tx.send(SynthEvent::Finished {
                    reason: "ML Loopback stopped by user.".into(),
                });
                ctx.request_repaint();
                return Some(eng.model);
            }
            Err(e) => {
                let _ = ev_tx.send(SynthEvent::Error(e));
            }
        }
    }

    // Auto fine-verify the #1 champion on the full FDTD mesh
    if use_coarse
        && !cancel.load(Ordering::Relaxed)
        && let Some(top) = hof.first().cloned()
        && !top.fine_verified
    {
        let _ = ev_tx.send(SynthEvent::MlProgress {
            iteration: max_iters,
            max_iterations: max_iters,
            status: format!("Fine-verifying ML champion #{} on full mesh...", top.id),
            ram_mb: eng.budget.total_mb(),
        });
        ctx.request_repaint();
        run_ml_fine_verify(top, cfg.backend, &cfg.goal, ev_tx, cancel, ctx);
    }

    let _ = ev_tx.send(SynthEvent::Finished {
        reason: format!(
            "ML Loopback finished {} FDTD evals ({} online updates | {:.1} MB RAM).",
            eng.iteration,
            eng.total_online_steps,
            eng.budget.total_mb(),
        ),
    });
    ctx.request_repaint();
    Some(eng.model)
}

fn run_ml_fine_verify(
    mut rec: MlCandidateRecord,
    backend: BackendChoice,
    goal: &FitnessGoal,
    ev_tx: &Sender<SynthEvent>,
    cancel: &AtomicBool,
    ctx: &egui::Context,
) {
    let eval = match eval_scene_named(&rec.luau_source, "ml_fine_verify.luau") {
        Ok(e) => e,
        Err(e) => {
            let _ = ev_tx.send(SynthEvent::Error(format!("fine verify Luau error: {e}")));
            ctx.request_repaint();
            return;
        }
    };
    let rough = rec.copper_grid.perimeter_roughness();
    match evaluate_scene(&eval.scene, backend, goal, rough, true, cancel) {
        Ok(res) => {
            let (copper_rects, board_bounds) = extract_copper_preview(res.pcb.as_ref());
            rec.metrics = res.metrics;
            rec.fdtd_verified = true;
            rec.fine_verified = true;
            rec.copper_rects = copper_rects;
            rec.board_bounds = board_bounds;
            let _ = ev_tx.send(SynthEvent::MlFineVerified {
                record: Box::new(rec),
                sparam: res.sparam,
                farfield: res.farfield,
            });
            ctx.request_repaint();
        }
        Err(e) if e == "cancelled" => {
            let _ = ev_tx.send(SynthEvent::Finished {
                reason: "Fine verification cancelled.".into(),
            });
            ctx.request_repaint();
        }
        Err(e) => {
            let _ = ev_tx.send(SynthEvent::Error(format!("fine verify failed: {e}")));
            ctx.request_repaint();
        }
    }
}

// ================================================================================================
// Parametric Luau Evolution Worker (kept for user-authored `ems.param(...)` scripts)
// ================================================================================================

fn build_initial_param_checkpoint(config: EvoConfig) -> EvoCheckpoint {
    let rng = DetRng::from_seed(config.seed);
    let parametric_opt =
        ParametricOptimizer::new(config.algo, config.bounds.clone(), config.pop_size);
    EvoCheckpoint {
        schema_version: 2,
        config,
        rng,
        generation: 0,
        next_id: 1,
        history: Vec::new(),
        hall_of_fame: Vec::new(),
        parametric_opt,
    }
}

fn extract_copper_preview(pcb: Option<&PcbExportData>) -> (Vec<[f64; 4]>, [f64; 4]) {
    if let Some(p) = pcb {
        let rects = p
            .top_copper
            .iter()
            .map(|r| [r.x0, r.y0, r.x1, r.y1])
            .collect();
        let bounds = [
            p.board_min[0],
            p.board_min[1],
            p.board_max[0],
            p.board_max[1],
        ];
        (rects, bounds)
    } else {
        (Vec::new(), [-10.0, -10.0, 10.0, 10.0])
    }
}

fn run_param_loop(
    mut ckpt: EvoCheckpoint,
    checkpoint_path: Option<PathBuf>,
    ev_tx: &Sender<SynthEvent>,
    cancel: &AtomicBool,
    paused: &AtomicBool,
    ctx: &egui::Context,
) {
    let max_gens = ckpt.config.max_generations.max(1);
    let pop_size = ckpt.config.pop_size.max(4);
    let use_coarse = ckpt.config.fidelity.use_coarse_search;

    if ckpt.config.bounds.is_empty() {
        let _ = ev_tx.send(SynthEvent::Error(
            "No ems.param(...) declarations found in active Luau script. Add ems.param() calls or switch to ML SYNTHESIS mode.".into(),
        ));
        ctx.request_repaint();
        return;
    }

    while ckpt.generation < max_gens {
        if wait_if_paused(paused, cancel) {
            let _ = ev_tx.send(SynthEvent::Finished {
                reason: "Stopped by user.".into(),
            });
            ctx.request_repaint();
            return;
        }

        let gen_idx = ckpt.generation;
        let mut gen_fits = Vec::with_capacity(pop_size);
        let mut best_gen_fit = f64::NEG_INFINITY;
        let mut best_gen_s11 = 0.0f64;
        let mut best_gen_gain = 0.0f64;

        let candidates = ckpt.parametric_opt.ask(&mut ckpt.rng);
        let n = candidates.len();
        for (ci, vec_vals) in candidates.into_iter().enumerate() {
            if wait_if_paused(paused, cancel) {
                let _ = ev_tx.send(SynthEvent::Finished {
                    reason: "Stopped by user.".into(),
                });
                ctx.request_repaint();
                return;
            }
            let _ = ev_tx.send(SynthEvent::ParamProgress {
                generation: gen_idx,
                candidate_idx: ci,
                pop_size: n,
                status: format!(
                    "Gen {}/{} | Cand {}/{} ({})",
                    gen_idx + 1,
                    max_gens,
                    ci + 1,
                    n,
                    if use_coarse { "coarse" } else { "fine" }
                ),
            });
            ctx.request_repaint();

            let mut map = HashMap::with_capacity(vec_vals.len());
            for (b, &v) in ckpt.config.bounds.iter().zip(vec_vals.iter()) {
                map.insert(b.name.clone(), v);
            }
            let eval =
                match eval_scene_with_params(&ckpt.config.luau_source, "param_cand.luau", &map) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = ev_tx.send(SynthEvent::Error(format!(
                            "Gen {} Cand {} Luau error: {e}",
                            gen_idx + 1,
                            ci + 1
                        )));
                        gen_fits.push(-1e6);
                        continue;
                    }
                };
            let sim_scene = if use_coarse {
                coarsen_scene(
                    &eval.scene,
                    ckpt.config.fidelity.coarse_mesh_scale,
                    ckpt.config.fidelity.coarse_max_steps,
                    ckpt.config.fidelity.coarse_end_db,
                )
            } else {
                eval.scene.clone()
            };
            match evaluate_scene(
                &sim_scene,
                ckpt.config.backend,
                &ckpt.config.goal,
                0.0,
                !use_coarse,
                cancel,
            ) {
                Ok(res) => {
                    let fit = res.metrics.fitness;
                    gen_fits.push(fit);
                    if fit > best_gen_fit {
                        best_gen_fit = fit;
                        best_gen_s11 = res.metrics.worst_inband_s11_db;
                        best_gen_gain = res.metrics.target_dbi;
                    }
                    let (copper_rects, board_bounds) = extract_copper_preview(res.pcb.as_ref());
                    let patched = patch_luau_param_defaults(&ckpt.config.luau_source, &map);
                    let rec = CandidateRecord {
                        id: ckpt.next_id,
                        generation: gen_idx,
                        candidate_idx: ci,
                        metrics: res.metrics,
                        fine_verified: res.fine_verified,
                        params: map,
                        luau_source: patched,
                        copper_rects,
                        board_bounds,
                    };
                    ckpt.next_id += 1;
                    update_hall_of_fame(&mut ckpt.hall_of_fame, rec.clone(), 8);
                    let _ = ev_tx.send(SynthEvent::ParamCandidateEvaluated {
                        record: Box::new(rec),
                        sparam: res.sparam,
                        farfield: res.farfield,
                    });
                    ctx.request_repaint();
                }
                Err(e) if e == "cancelled" => {
                    let _ = ev_tx.send(SynthEvent::Finished {
                        reason: "Stopped by user.".into(),
                    });
                    ctx.request_repaint();
                    return;
                }
                Err(e) => {
                    let _ = ev_tx.send(SynthEvent::Error(e));
                    gen_fits.push(-1e6);
                }
            }
        }
        ckpt.parametric_opt.tell(&gen_fits);

        let valid_fits: Vec<f64> = gen_fits.iter().copied().filter(|&v| v > -1e5).collect();
        let mean_fit = if valid_fits.is_empty() {
            0.0
        } else {
            valid_fits.iter().sum::<f64>() / valid_fits.len() as f64
        };
        let stats = GenerationStats {
            generation: gen_idx,
            best_fitness: if best_gen_fit.is_finite() {
                best_gen_fit
            } else {
                0.0
            },
            mean_fitness: mean_fit,
            best_s11_db: best_gen_s11,
            best_gain_dbi: best_gen_gain,
        };
        ckpt.history.push(stats.clone());
        ckpt.generation += 1;
        if let Some(p) = &checkpoint_path {
            let _ = ckpt.save_file(p);
        }
        let _ = ev_tx.send(SynthEvent::ParamGenerationComplete { stats });
        ctx.request_repaint();
    }

    if use_coarse
        && !cancel.load(Ordering::Relaxed)
        && let Some(top) = ckpt.hall_of_fame.first().cloned()
        && !top.fine_verified
    {
        let _ = ev_tx.send(SynthEvent::ParamProgress {
            generation: ckpt.generation,
            candidate_idx: 0,
            pop_size: 1,
            status: format!("Fine-verifying champion #{} on full mesh...", top.id),
        });
        ctx.request_repaint();
        run_param_fine_verify(
            top,
            ckpt.config.backend,
            &ckpt.config.goal,
            ev_tx,
            cancel,
            ctx,
        );
    }

    let _ = ev_tx.send(SynthEvent::Finished {
        reason: format!(
            "Completed {} generations ({} candidates).",
            ckpt.generation,
            ckpt.next_id.saturating_sub(1)
        ),
    });
    ctx.request_repaint();
}

fn run_param_fine_verify(
    mut rec: CandidateRecord,
    backend: BackendChoice,
    goal: &FitnessGoal,
    ev_tx: &Sender<SynthEvent>,
    cancel: &AtomicBool,
    ctx: &egui::Context,
) {
    let eval = match eval_scene_named(&rec.luau_source, "param_fine_verify.luau") {
        Ok(e) => e,
        Err(e) => {
            let _ = ev_tx.send(SynthEvent::Error(format!("fine verify Luau error: {e}")));
            ctx.request_repaint();
            return;
        }
    };
    match evaluate_scene(&eval.scene, backend, goal, 0.0, true, cancel) {
        Ok(res) => {
            let (copper_rects, board_bounds) = extract_copper_preview(res.pcb.as_ref());
            rec.metrics = res.metrics;
            rec.fine_verified = true;
            rec.copper_rects = copper_rects;
            rec.board_bounds = board_bounds;
            let _ = ev_tx.send(SynthEvent::ParamFineVerified {
                record: Box::new(rec),
                sparam: res.sparam,
                farfield: res.farfield,
            });
            ctx.request_repaint();
        }
        Err(e) if e == "cancelled" => {
            let _ = ev_tx.send(SynthEvent::Finished {
                reason: "Fine verification cancelled.".into(),
            });
            ctx.request_repaint();
        }
        Err(e) => {
            let _ = ev_tx.send(SynthEvent::Error(format!("fine verify failed: {e}")));
            ctx.request_repaint();
        }
    }
}
