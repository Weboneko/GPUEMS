//! Dedicated background thread running GPU/CPU evolutionary antenna optimization
//! without blocking the 60+ FPS `wgpu`/`egui` UI thread.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

use eframe::egui;
use gpuems_core::BackendChoice;
use gpuems_evo::{
    CandidateRecord, DetRng, EvoCheckpoint, EvoConfig, EvoMode, FitnessGoal, GenerationStats,
    ParametricOptimizer, PixelGenome, coarsen_scene, evaluate_scene, evolve_pixel_generation,
    update_hall_of_fame,
};
use gpuems_gpu::FarFieldPattern;
use gpuems_lua::{eval_scene_named, eval_scene_with_params, patch_luau_param_defaults};
use gpuems_openems::{PcbExportData, SParamMatrix};

pub enum EvoCmd {
    StartFresh {
        config: Box<EvoConfig>,
        checkpoint_path: Option<PathBuf>,
    },
    ResumeCheckpoint {
        checkpoint: Box<EvoCheckpoint>,
        checkpoint_path: Option<PathBuf>,
    },
    VerifyFine {
        record: Box<CandidateRecord>,
        backend: BackendChoice,
        goal: FitnessGoal,
    },
}

pub enum EvoEvent {
    Progress {
        generation: usize,
        candidate_idx: usize,
        pop_size: usize,
        status: String,
    },
    CandidateEvaluated {
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    },
    GenerationComplete {
        stats: GenerationStats,
    },
    FineVerified {
        record: Box<CandidateRecord>,
        sparam: Option<SParamMatrix>,
        farfield: Option<FarFieldPattern>,
    },
    Finished {
        reason: String,
    },
    Error(String),
}

pub struct EvoWorker {
    tx: Sender<EvoCmd>,
    rx: Receiver<EvoEvent>,
    cancel: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

impl EvoWorker {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<EvoCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<EvoEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let paused_bg = Arc::clone(&paused);

        thread::Builder::new()
            .name("gpuems-evo-worker".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    cancel_bg.store(false, Ordering::Relaxed);
                    match cmd {
                        EvoCmd::StartFresh {
                            config,
                            checkpoint_path,
                        } => {
                            let ckpt = build_initial_checkpoint(*config);
                            run_evolution_loop(
                                ckpt,
                                checkpoint_path,
                                &ev_tx,
                                &cancel_bg,
                                &paused_bg,
                                &ctx,
                            );
                        }
                        EvoCmd::ResumeCheckpoint {
                            checkpoint,
                            checkpoint_path,
                        } => {
                            run_evolution_loop(
                                *checkpoint,
                                checkpoint_path,
                                &ev_tx,
                                &cancel_bg,
                                &paused_bg,
                                &ctx,
                            );
                        }
                        EvoCmd::VerifyFine {
                            record,
                            backend,
                            goal,
                        } => {
                            run_fine_verify(*record, backend, &goal, &ev_tx, &cancel_bg, &ctx);
                        }
                    }
                }
            })
            .expect("failed to spawn gpuems-evo-worker");

        Self {
            tx: cmd_tx,
            rx: ev_rx,
            cancel,
            paused,
        }
    }

    pub fn send(&self, cmd: EvoCmd) {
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

    pub fn try_recv(&self) -> Option<EvoEvent> {
        self.rx.try_recv().ok()
    }
}

fn build_initial_checkpoint(config: EvoConfig) -> EvoCheckpoint {
    let mut rng = DetRng::from_seed(config.seed);
    let parametric_opt = if config.mode == EvoMode::ParametricLuau {
        Some(ParametricOptimizer::new(
            config.algo,
            config.bounds.clone(),
            config.pop_size,
        ))
    } else {
        None
    };
    let pixel_pop = if config.mode == EvoMode::PixelAutoBuild {
        PixelGenome::seed_population(&config.pixel_spec, config.pop_size, &mut rng)
    } else {
        Vec::new()
    };
    EvoCheckpoint {
        schema_version: 1,
        config,
        rng,
        generation: 0,
        next_id: 1,
        history: Vec::new(),
        hall_of_fame: Vec::new(),
        parametric_opt,
        pixel_pop,
        pixel_fit: Vec::new(),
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

fn run_evolution_loop(
    mut ckpt: EvoCheckpoint,
    checkpoint_path: Option<PathBuf>,
    ev_tx: &Sender<EvoEvent>,
    cancel: &AtomicBool,
    paused: &AtomicBool,
    ctx: &egui::Context,
) {
    let max_gens = ckpt.config.max_generations.max(1);
    let pop_size = ckpt.config.pop_size.max(4);
    let use_coarse = ckpt.config.fidelity.use_coarse_search;

    if ckpt.config.mode == EvoMode::ParametricLuau && ckpt.config.bounds.is_empty() {
        let _ = ev_tx.send(EvoEvent::Error(
            "No ems.param(...) declarations found in active Luau script. Add ems.param() calls or switch to PIXEL AUTO-BUILD mode.".into(),
        ));
        ctx.request_repaint();
        return;
    }

    while ckpt.generation < max_gens {
        if wait_if_paused(paused, cancel) {
            let _ = ev_tx.send(EvoEvent::Finished {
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

        match ckpt.config.mode {
            EvoMode::ParametricLuau => {
                let candidates = {
                    let opt = ckpt.parametric_opt.as_mut().expect("parametric_opt");
                    opt.ask(&mut ckpt.rng)
                };
                let n = candidates.len();
                for (ci, vec_vals) in candidates.into_iter().enumerate() {
                    if wait_if_paused(paused, cancel) {
                        let _ = ev_tx.send(EvoEvent::Finished {
                            reason: "Stopped by user.".into(),
                        });
                        ctx.request_repaint();
                        return;
                    }
                    let _ = ev_tx.send(EvoEvent::Progress {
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
                    let eval = match eval_scene_with_params(
                        &ckpt.config.luau_source,
                        "evo_candidate.luau",
                        &map,
                    ) {
                        Ok(e) => e,
                        Err(e) => {
                            let _ = ev_tx.send(EvoEvent::Error(format!(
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
                            let (copper_rects, board_bounds) =
                                extract_copper_preview(res.pcb.as_ref());
                            let patched = patch_luau_param_defaults(&ckpt.config.luau_source, &map);
                            let rec = CandidateRecord {
                                id: ckpt.next_id,
                                generation: gen_idx,
                                candidate_idx: ci,
                                metrics: res.metrics,
                                fine_verified: res.fine_verified,
                                params: map,
                                pixel_genome: None,
                                luau_source: patched,
                                copper_rects,
                                board_bounds,
                            };
                            ckpt.next_id += 1;
                            update_hall_of_fame(&mut ckpt.hall_of_fame, rec.clone(), 8);
                            let _ = ev_tx.send(EvoEvent::CandidateEvaluated {
                                record: Box::new(rec),
                                sparam: res.sparam,
                                farfield: res.farfield,
                            });
                            ctx.request_repaint();
                        }
                        Err(e) if e == "cancelled" => {
                            let _ = ev_tx.send(EvoEvent::Finished {
                                reason: "Stopped by user.".into(),
                            });
                            ctx.request_repaint();
                            return;
                        }
                        Err(e) => {
                            let _ = ev_tx.send(EvoEvent::Error(e));
                            gen_fits.push(-1e6);
                        }
                    }
                }
                if let Some(opt) = ckpt.parametric_opt.as_mut() {
                    opt.tell(&gen_fits);
                }
            }
            EvoMode::PixelAutoBuild => {
                if gen_idx > 0 && !ckpt.pixel_fit.is_empty() {
                    ckpt.pixel_pop = evolve_pixel_generation(
                        &ckpt.pixel_pop,
                        &ckpt.pixel_fit,
                        &ckpt.config.pixel_spec,
                        ckpt.config.pixel_mutation_rate,
                        &mut ckpt.rng,
                    );
                }
                let n = ckpt.pixel_pop.len();
                for ci in 0..n {
                    if wait_if_paused(paused, cancel) {
                        let _ = ev_tx.send(EvoEvent::Finished {
                            reason: "Stopped by user.".into(),
                        });
                        ctx.request_repaint();
                        return;
                    }
                    let _ = ev_tx.send(EvoEvent::Progress {
                        generation: gen_idx,
                        candidate_idx: ci,
                        pop_size: n,
                        status: format!(
                            "Gen {}/{} | Pixel {}/{} ({})",
                            gen_idx + 1,
                            max_gens,
                            ci + 1,
                            n,
                            if use_coarse { "coarse" } else { "fine" }
                        ),
                    });
                    ctx.request_repaint();

                    let genome = ckpt.pixel_pop[ci].clone();
                    let luau = genome.to_luau(&ckpt.config.pixel_spec);
                    let eval = match eval_scene_named(&luau, "pixel_candidate.luau") {
                        Ok(e) => e,
                        Err(e) => {
                            let _ = ev_tx.send(EvoEvent::Error(format!("pixel Luau error: {e}")));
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
                        genome.perimeter_roughness(),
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
                            let (copper_rects, board_bounds) =
                                extract_copper_preview(res.pcb.as_ref());
                            let rec = CandidateRecord {
                                id: ckpt.next_id,
                                generation: gen_idx,
                                candidate_idx: ci,
                                metrics: res.metrics,
                                fine_verified: res.fine_verified,
                                params: HashMap::new(),
                                pixel_genome: Some(genome),
                                luau_source: luau,
                                copper_rects,
                                board_bounds,
                            };
                            ckpt.next_id += 1;
                            update_hall_of_fame(&mut ckpt.hall_of_fame, rec.clone(), 8);
                            let _ = ev_tx.send(EvoEvent::CandidateEvaluated {
                                record: Box::new(rec),
                                sparam: res.sparam,
                                farfield: res.farfield,
                            });
                            ctx.request_repaint();
                        }
                        Err(e) if e == "cancelled" => {
                            let _ = ev_tx.send(EvoEvent::Finished {
                                reason: "Stopped by user.".into(),
                            });
                            ctx.request_repaint();
                            return;
                        }
                        Err(e) => {
                            let _ = ev_tx.send(EvoEvent::Error(e));
                            gen_fits.push(-1e6);
                        }
                    }
                }
                ckpt.pixel_fit = gen_fits.clone();
            }
        }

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
        let _ = ev_tx.send(EvoEvent::GenerationComplete { stats });
        ctx.request_repaint();
    }

    // Auto fine-verify the overall champion if search ran in coarse mode
    if use_coarse
        && !cancel.load(Ordering::Relaxed)
        && let Some(top) = ckpt.hall_of_fame.first().cloned()
        && !top.fine_verified
    {
        let _ = ev_tx.send(EvoEvent::Progress {
            generation: ckpt.generation,
            candidate_idx: 0,
            pop_size: 1,
            status: format!("Fine-verifying champion #{} on full mesh...", top.id),
        });
        ctx.request_repaint();
        run_fine_verify(
            top,
            ckpt.config.backend,
            &ckpt.config.goal,
            ev_tx,
            cancel,
            ctx,
        );
    }

    let _ = ev_tx.send(EvoEvent::Finished {
        reason: format!(
            "Completed {} generations ({} candidates).",
            ckpt.generation,
            ckpt.next_id.saturating_sub(1)
        ),
    });
    ctx.request_repaint();
}

fn run_fine_verify(
    mut rec: CandidateRecord,
    backend: BackendChoice,
    goal: &FitnessGoal,
    ev_tx: &Sender<EvoEvent>,
    cancel: &AtomicBool,
    ctx: &egui::Context,
) {
    let eval = match eval_scene_named(&rec.luau_source, "evo_fine_verify.luau") {
        Ok(e) => e,
        Err(e) => {
            let _ = ev_tx.send(EvoEvent::Error(format!("fine verify Luau error: {e}")));
            ctx.request_repaint();
            return;
        }
    };
    let rough = rec
        .pixel_genome
        .as_ref()
        .map_or(0.0, PixelGenome::perimeter_roughness);
    match evaluate_scene(&eval.scene, backend, goal, rough, true, cancel) {
        Ok(res) => {
            let (copper_rects, board_bounds) = extract_copper_preview(res.pcb.as_ref());
            rec.metrics = res.metrics;
            rec.fine_verified = true;
            rec.copper_rects = copper_rects;
            rec.board_bounds = board_bounds;
            let _ = ev_tx.send(EvoEvent::FineVerified {
                record: Box::new(rec),
                sparam: res.sparam,
                farfield: res.farfield,
            });
            ctx.request_repaint();
        }
        Err(e) if e == "cancelled" => {
            let _ = ev_tx.send(EvoEvent::Finished {
                reason: "Fine verification cancelled.".into(),
            });
            ctx.request_repaint();
        }
        Err(e) => {
            let _ = ev_tx.send(EvoEvent::Error(format!("fine verify failed: {e}")));
            ctx.request_repaint();
        }
    }
}
