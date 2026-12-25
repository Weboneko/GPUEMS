use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use eframe::egui;
use gpuems_core::{
    BackendChoice, CompiledScene, FieldQuantity, PrimitiveSpec, SceneSpec, SlicePlane,
};
use gpuems_gpu::{BackendInfo, FieldSlice2D, SolverBackend, StepStats, create_backend};

use crate::console::LogLevel;

/// Commands sent from the UI thread to the background solver worker.
pub enum WorkerCmd {
    LoadScene {
        scene: Box<SceneSpec>,
        backend: BackendChoice,
        auto_run: bool,
    },
    SetRunning(bool),
    StepOnce,
    Reset,
    SetSlice {
        plane: SlicePlane,
        index: usize,
        quantity: FieldQuantity,
    },
    ExportVtr(PathBuf),
    Shutdown,
}

/// Events streamed back from the solver worker to the UI thread.
pub enum WorkerEvent {
    Loaded {
        info: BackendInfo,
        scene: Box<SceneSpec>,
        primitives: Vec<(PrimitiveSpec, bool)>,
        dt: f64,
        auto_run: bool,
    },
    Frame {
        stats: StepStats,
        slice: FieldSlice2D,
    },
    SliceOnly(FieldSlice2D),
    Log(LogLevel, String),
    Finished,
}

pub struct SolverWorker {
    tx: Sender<WorkerCmd>,
    rx: Receiver<WorkerEvent>,
    handle: Option<JoinHandle<()>>,
}

impl SolverWorker {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<WorkerEvent>();

        let handle = thread::Builder::new()
            .name("gpuems-solver".into())
            .spawn(move || worker_loop(cmd_rx, ev_tx, ctx))
            .expect("failed to spawn solver worker thread");

        Self {
            tx: cmd_tx,
            rx: ev_rx,
            handle: Some(handle),
        }
    }

    pub fn send(&self, cmd: WorkerCmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn try_recv(&self) -> Option<WorkerEvent> {
        self.rx.try_recv().ok()
    }
}

impl Drop for SolverWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(WorkerCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn worker_loop(cmd_rx: Receiver<WorkerCmd>, ev_tx: Sender<WorkerEvent>, ctx: egui::Context) {
    let mut solver: Option<Box<dyn SolverBackend>> = None;
    let mut active_scene: Option<SceneSpec> = None;
    let mut running = false;
    let mut plane = SlicePlane::Xz;
    let mut slice_index = 0usize;
    let mut quantity = FieldQuantity::Ez;
    let mut batch_size = 16usize;

    let emit = |ev: WorkerEvent| {
        let _ = ev_tx.send(ev);
        ctx.request_repaint();
    };

    loop {
        // Drain pending commands (blocking briefly when idle to use 0% CPU).
        let first_cmd = if running && solver.is_some() {
            cmd_rx.try_recv().ok()
        } else {
            match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(c) => Some(c),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };

        let mut cmds = Vec::new();
        if let Some(c) = first_cmd {
            cmds.push(c);
            while let Ok(more) = cmd_rx.try_recv() {
                cmds.push(more);
            }
        }

        let mut step_once = false;
        let mut need_slice_refresh = false;

        for cmd in cmds {
            match cmd {
                WorkerCmd::Shutdown => return,
                WorkerCmd::SetRunning(r) => {
                    running = r;
                }
                WorkerCmd::StepOnce => {
                    running = false;
                    step_once = true;
                }
                WorkerCmd::Reset => {
                    running = false;
                    if let Some(s) = &mut solver {
                        if let Err(e) = s.reset() {
                            emit(WorkerEvent::Log(
                                LogLevel::Error,
                                format!("Reset failed: {e}"),
                            ));
                        } else {
                            emit(WorkerEvent::Log(
                                LogLevel::Info,
                                "Simulation fields reset to zero.".into(),
                            ));
                            need_slice_refresh = true;
                        }
                    }
                }
                WorkerCmd::SetSlice {
                    plane: p,
                    index: idx,
                    quantity: q,
                } => {
                    plane = p;
                    slice_index = idx;
                    quantity = q;
                    need_slice_refresh = true;
                }
                WorkerCmd::LoadScene {
                    scene,
                    backend,
                    auto_run,
                } => {
                    running = false;
                    match CompiledScene::compile(&scene) {
                        Ok(compiled) => {
                            let dt = compiled.dt;
                            let cells = compiled.grid.cell_count();
                            let nx = compiled.grid.nx();
                            let ny = compiled.grid.ny();
                            let nz = compiled.grid.nz();
                            let lut_e = compiled.lut.e_ca.len();

                            batch_size = match backend {
                                BackendChoice::Cuda | BackendChoice::Wgpu | BackendChoice::Rocm => {
                                    16
                                }
                                BackendChoice::Cpu => 4,
                            };

                            match create_backend(backend, compiled) {
                                Ok(new_solver) => {
                                    let info = new_solver.info();
                                    let prims = scene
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

                                    slice_index = match plane {
                                        SlicePlane::Xy => nz / 2,
                                        SlicePlane::Xz => ny / 2,
                                        SlicePlane::Yz => nx / 2,
                                    };

                                    emit(WorkerEvent::Log(
                                        LogLevel::Info,
                                        format!(
                                            "Loaded '{}' on {} | grid {nx}x{ny}x{nz} ({:.2}M cells) | dt={:.3} ps | LUT={lut_e}",
                                            scene.name,
                                            info.device_name,
                                            cells as f64 / 1e6,
                                            dt * 1e12,
                                        ),
                                    ));
                                    solver = Some(new_solver);
                                    active_scene = Some(*scene.clone());
                                    running = auto_run;
                                    emit(WorkerEvent::Loaded {
                                        info,
                                        scene,
                                        primitives: prims,
                                        dt,
                                        auto_run,
                                    });
                                    need_slice_refresh = true;
                                }
                                Err(e) => {
                                    emit(WorkerEvent::Log(
                                        LogLevel::Error,
                                        format!("Backend init failed: {e}"),
                                    ));
                                }
                            }
                        }
                        Err(e) => {
                            emit(WorkerEvent::Log(
                                LogLevel::Error,
                                format!("Scene compile failed: {e}"),
                            ));
                        }
                    }
                }
                WorkerCmd::ExportVtr(path) => {
                    if let (Some(s), Some(sc)) = (&solver, &active_scene) {
                        match s.read_full_e_field() {
                            Ok((ex, ey, ez)) => {
                                match gpuems_openems::export_e_field_vtr(
                                    &sc.grid, &ex, &ey, &ez, &path,
                                ) {
                                    Ok(()) => emit(WorkerEvent::Log(
                                        LogLevel::Info,
                                        format!(
                                            "Exported VTK .vtr field dump -> {}",
                                            path.display()
                                        ),
                                    )),
                                    Err(e) => emit(WorkerEvent::Log(
                                        LogLevel::Error,
                                        format!("VTR export failed: {e}"),
                                    )),
                                }
                            }
                            Err(e) => emit(WorkerEvent::Log(
                                LogLevel::Error,
                                format!("GPU field readback failed: {e}"),
                            )),
                        }
                    }
                }
            }
        }

        // Advance simulation if running or single-stepped
        if let Some(s) = &mut solver {
            let steps_to_run = if step_once {
                1
            } else if running {
                batch_size
            } else {
                0
            };

            if steps_to_run > 0 {
                match s.step_batch(steps_to_run) {
                    Ok(stats) => {
                        match s.read_slice(plane, slice_index, quantity) {
                            Ok(slice) => emit(WorkerEvent::Frame { stats, slice }),
                            Err(e) => emit(WorkerEvent::Log(
                                LogLevel::Error,
                                format!("Slice read failed: {e}"),
                            )),
                        }
                        if stats.converged {
                            running = false;
                            emit(WorkerEvent::Log(
                                LogLevel::Perf,
                                format!(
                                    "Simulation finished at step {} (t={:.3} ns, E={:.1} dB, {:.1} MC/s)",
                                    stats.step,
                                    stats.sim_time_s * 1e9,
                                    stats.energy_db,
                                    stats.mcells_per_sec,
                                ),
                            ));
                            emit(WorkerEvent::Finished);
                        }
                    }
                    Err(e) => {
                        running = false;
                        emit(WorkerEvent::Log(
                            LogLevel::Error,
                            format!("Solver step error: {e}"),
                        ));
                        emit(WorkerEvent::Finished);
                    }
                }
            } else if need_slice_refresh
                && let Ok(slice) = s.read_slice(plane, slice_index, quantity)
            {
                emit(WorkerEvent::SliceOnly(slice));
            }
        }
    }
}
