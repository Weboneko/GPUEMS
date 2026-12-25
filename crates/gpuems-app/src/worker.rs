use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use eframe::egui;
use gpuems_core::{
    BackendChoice, BoundaryType, CompiledScene, ExcitationSpec, FieldQuantity, Nf2ffSpec,
    PrimitiveSpec, SceneSpec, SlicePlane,
};
use gpuems_gpu::{
    BackendInfo, FarFieldPattern, FieldSlice2D, SolverBackend, StepStats, create_backend,
};
use gpuems_openems::{FrequencySweep, PortWaveform, SParamMatrix};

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
    ComputeSParams,
    ComputeFarField,
    SetLiveTelemetry {
        auto_farfield: bool,
        auto_sparams: bool,
    },
    SweepAllPorts {
        backend: BackendChoice,
    },
    ExportSnp(PathBuf),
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
    SParamsReady(SParamMatrix),
    FarFieldReady(FarFieldPattern),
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

fn infer_sweep(scene: &SceneSpec) -> FrequencySweep {
    let r0 = scene.ports.first().map_or(50.0, |p| p.resistance.max(1.0));
    match scene.excitation {
        ExcitationSpec::Gaussian { f0, fc } => {
            let f_lo = (f0 - fc).max(1e6);
            let f_hi = (f0 + fc).max(f_lo + 1e7);
            FrequencySweep {
                f_start_hz: f_lo,
                f_stop_hz: f_hi,
                num_points: 201,
                r0,
            }
        }
        ExcitationSpec::Sinusoid { f0 } => FrequencySweep {
            f_start_hz: (f0 * 0.5).max(1e6),
            f_stop_hz: (f0 * 1.5).max(1e7),
            num_points: 201,
            r0,
        },
        ExcitationSpec::Dirac => FrequencySweep {
            f_start_hz: 1e8,
            f_stop_hz: 10e9,
            num_points: 201,
            r0,
        },
    }
}

fn extract_sparam_matrix(solver: &dyn SolverBackend, scene: &SceneSpec) -> Option<SParamMatrix> {
    let histories = solver.port_histories();
    if histories.is_empty() {
        return None;
    }
    let excited_col = histories.iter().position(|p| p.excite).unwrap_or(0);
    let waveforms: Vec<PortWaveform<'_>> = histories
        .iter()
        .map(|h| PortWaveform {
            id: h.id,
            resistance: h.resistance,
            voltage: &h.voltage,
            current: &h.current,
        })
        .collect();
    let sweep = infer_sweep(scene);
    Some(SParamMatrix::from_single_excitation(
        &waveforms,
        excited_col,
        solver.dt(),
        sweep,
    ))
}

fn worker_loop(cmd_rx: Receiver<WorkerCmd>, ev_tx: Sender<WorkerEvent>, ctx: egui::Context) {
    let mut solver: Option<Box<dyn SolverBackend>> = None;
    let mut active_scene: Option<SceneSpec> = None;
    let mut cached_sparam: Option<SParamMatrix> = None;
    let mut running = false;
    let mut plane = SlicePlane::Xz;
    let mut slice_index = 0usize;
    let mut quantity = FieldQuantity::Ez;
    let mut batch_size = 16usize;
    let mut auto_farfield = false;
    let mut auto_sparams = false;
    let mut last_live_ff = Instant::now();
    let mut last_live_sp = Instant::now();
    // Cap presentation readbacks to ~35 FPS so fast grids never flood Linux X11/Wayland repaints.
    let mut last_frame_emit = Instant::now() - Duration::from_secs(1);
    const FRAME_PACE: Duration = Duration::from_millis(28);

    let emit = |ev: WorkerEvent| {
        let _ = ev_tx.send(ev);
        ctx.request_repaint();
    };

    loop {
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
                    last_live_ff = Instant::now();
                    last_live_sp = Instant::now();
                }
                WorkerCmd::SetLiveTelemetry {
                    auto_farfield: af,
                    auto_sparams: asp,
                } => {
                    auto_farfield = af;
                    auto_sparams = asp;
                }
                WorkerCmd::StepOnce => {
                    running = false;
                    step_once = true;
                }
                WorkerCmd::Reset => {
                    running = false;
                    cached_sparam = None;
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
                    mut scene,
                    backend,
                    auto_run,
                } => {
                    running = false;
                    cached_sparam = None;
                    // Auto-enable NF2FF at excitation f0 if all 6 faces are CPML and user didn't specify one.
                    let all_cpml = matches!(scene.boundaries.xmin, BoundaryType::Cpml { .. })
                        && matches!(scene.boundaries.xmax, BoundaryType::Cpml { .. })
                        && matches!(scene.boundaries.ymin, BoundaryType::Cpml { .. })
                        && matches!(scene.boundaries.ymax, BoundaryType::Cpml { .. })
                        && matches!(scene.boundaries.zmin, BoundaryType::Cpml { .. })
                        && matches!(scene.boundaries.zmax, BoundaryType::Cpml { .. });
                    if scene.nf2ff.is_none() && all_cpml {
                        let f0 = match scene.excitation {
                            ExcitationSpec::Gaussian { f0, fc: _ } if f0 > 0.0 => f0,
                            ExcitationSpec::Gaussian { fc, .. } => fc,
                            ExcitationSpec::Sinusoid { f0 } => f0,
                            ExcitationSpec::Dirac => 2.4e9,
                        };
                        scene.nf2ff = Some(Nf2ffSpec {
                            freqs_hz: vec![f0],
                            margin_cells: 2,
                        });
                    }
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
                WorkerCmd::ComputeSParams => {
                    if let (Some(s), Some(sc)) = (&solver, &active_scene) {
                        if let Some(mat) = extract_sparam_matrix(s.as_ref(), sc) {
                            cached_sparam = Some(mat.clone());
                            emit(WorkerEvent::SParamsReady(mat));
                        } else {
                            emit(WorkerEvent::Log(
                                LogLevel::Warn,
                                "No lumped ports in active scene to compute S-parameters.".into(),
                            ));
                        }
                    }
                }
                WorkerCmd::ComputeFarField => {
                    if let Some(s) = &solver {
                        match s.compute_farfield(0) {
                            Ok(Some(pat)) => {
                                emit(WorkerEvent::Log(
                                    LogLevel::Info,
                                    format!(
                                        "NF2FF @ {:.3} GHz: peak directivity = {:.2} dBi",
                                        pat.freq_hz * 1e-9,
                                        pat.peak_dbi
                                    ),
                                ));
                                emit(WorkerEvent::FarFieldReady(pat));
                            }
                            Ok(None) => emit(WorkerEvent::Log(
                                LogLevel::Warn,
                                "NF2FF unavailable (requires CPML boundaries / ems.nf2ff).".into(),
                            )),
                            Err(e) => emit(WorkerEvent::Log(
                                LogLevel::Error,
                                format!("NF2FF failed: {e}"),
                            )),
                        }
                    }
                }
                WorkerCmd::SweepAllPorts { backend } => {
                    running = false;
                    let Some(base_scene) = active_scene.clone() else {
                        continue;
                    };
                    let n_ports = base_scene.ports.len();
                    if n_ports == 0 {
                        emit(WorkerEvent::Log(
                            LogLevel::Warn,
                            "No lumped ports defined for multi-port sweep.".into(),
                        ));
                        continue;
                    }
                    let sweep = infer_sweep(&base_scene);
                    let df = (sweep.f_stop_hz - sweep.f_start_hz) / (sweep.num_points - 1) as f64;
                    let freqs: Vec<f64> = (0..sweep.num_points)
                        .map(|i| sweep.f_start_hz + df * i as f64)
                        .collect();
                    let mut full_mat = SParamMatrix::empty(n_ports, sweep.r0, freqs);

                    emit(WorkerEvent::Log(
                        LogLevel::Info,
                        format!(
                            "Starting full {n_ports}-port excitation sweep on {}...",
                            backend.label()
                        ),
                    ));

                    let mut aborted = false;
                    for col in 0..n_ports {
                        let mut sc_col = base_scene.clone();
                        for (idx, p) in sc_col.ports.iter_mut().enumerate() {
                            p.excite = idx == col;
                            if idx == col && p.amplitude == 0.0 {
                                p.amplitude = 1.0;
                            }
                        }
                        match CompiledScene::compile(&sc_col)
                            .map_err(|e| e.to_string())
                            .and_then(|c| create_backend(backend, c).map_err(|e| e.to_string()))
                        {
                            Ok(mut col_solver) => {
                                let step_chunk = if backend == BackendChoice::Cpu {
                                    16
                                } else {
                                    64
                                };
                                loop {
                                    match col_solver.step_batch(step_chunk) {
                                        Ok(st) => {
                                            if let Ok(sl) =
                                                col_solver.read_slice(plane, slice_index, quantity)
                                            {
                                                emit(WorkerEvent::Frame {
                                                    stats: st,
                                                    slice: sl,
                                                });
                                            }
                                            if st.converged {
                                                emit(WorkerEvent::Log(
                                                    LogLevel::Perf,
                                                    format!(
                                                        "Port {}/{n_ports} converged at step {} ({:.1} MC/s)",
                                                        col + 1,
                                                        st.step,
                                                        st.mcells_per_sec
                                                    ),
                                                ));
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            emit(WorkerEvent::Log(
                                                LogLevel::Error,
                                                format!("Port {} sweep failed: {e}", col + 1),
                                            ));
                                            aborted = true;
                                            break;
                                        }
                                    }
                                }
                                if aborted {
                                    break;
                                }
                                let histories = col_solver.port_histories();
                                let wfs: Vec<PortWaveform<'_>> = histories
                                    .iter()
                                    .map(|h| PortWaveform {
                                        id: h.id,
                                        resistance: h.resistance,
                                        voltage: &h.voltage,
                                        current: &h.current,
                                    })
                                    .collect();
                                full_mat.fill_column_from_waveforms(&wfs, col, col_solver.dt());
                                emit(WorkerEvent::SParamsReady(full_mat.clone()));
                            }
                            Err(e) => {
                                emit(WorkerEvent::Log(
                                    LogLevel::Error,
                                    format!("Sweep init failed for port {}: {e}", col + 1),
                                ));
                                aborted = true;
                                break;
                            }
                        }
                    }

                    if !aborted {
                        cached_sparam = Some(full_mat.clone());
                        emit(WorkerEvent::SParamsReady(full_mat));
                        emit(WorkerEvent::Log(
                            LogLevel::Info,
                            format!(
                                "Completed full {n_ports}x{n_ports} S-matrix sweep — ready to export .s{n_ports}p!"
                            ),
                        ));
                    }
                    emit(WorkerEvent::Finished);
                }
                WorkerCmd::ExportSnp(path) => {
                    let mat_opt = cached_sparam.clone().or_else(|| {
                        if let (Some(s), Some(sc)) = (&solver, &active_scene) {
                            extract_sparam_matrix(s.as_ref(), sc)
                        } else {
                            None
                        }
                    });
                    if let Some(mat) = mat_opt {
                        match mat.export_file(&path) {
                            Ok(()) => emit(WorkerEvent::Log(
                                LogLevel::Info,
                                format!(
                                    "Exported {}-port Touchstone -> {}",
                                    mat.num_ports,
                                    path.display()
                                ),
                            )),
                            Err(e) => emit(WorkerEvent::Log(
                                LogLevel::Error,
                                format!("Touchstone export failed: {e}"),
                            )),
                        }
                    } else {
                        emit(WorkerEvent::Log(
                            LogLevel::Warn,
                            "No port waveforms recorded yet — run simulation before exporting .sNp."
                                .into(),
                        ));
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
                        let should_present = step_once
                            || stats.converged
                            || need_slice_refresh
                            || stats.step <= steps_to_run
                            || last_frame_emit.elapsed() >= FRAME_PACE;
                        if should_present {
                            last_frame_emit = Instant::now();
                            match s.read_slice(plane, slice_index, quantity) {
                                Ok(slice) => emit(WorkerEvent::Frame { stats, slice }),
                                Err(e) => emit(WorkerEvent::Log(
                                    LogLevel::Error,
                                    format!("Slice read failed: {e}"),
                                )),
                            }
                        }
                        // Periodic live 3D far-field lobe & S-parameter auto-refresh while running
                        if running && !stats.converged {
                            if auto_farfield && last_live_ff.elapsed() >= Duration::from_millis(850)
                            {
                                last_live_ff = Instant::now();
                                if let Ok(Some(pat)) = s.compute_farfield(0) {
                                    emit(WorkerEvent::FarFieldReady(pat));
                                }
                            }
                            if auto_sparams && last_live_sp.elapsed() >= Duration::from_millis(750)
                            {
                                last_live_sp = Instant::now();
                                if let Some(sc) = &active_scene
                                    && let Some(mat) = extract_sparam_matrix(s.as_ref(), sc)
                                {
                                    cached_sparam = Some(mat.clone());
                                    emit(WorkerEvent::SParamsReady(mat));
                                }
                            }
                        }
                        if stats.converged {
                            running = false;
                            if let Some(sc) = &active_scene
                                && let Some(mat) = extract_sparam_matrix(s.as_ref(), sc)
                            {
                                cached_sparam = Some(mat.clone());
                                emit(WorkerEvent::SParamsReady(mat));
                            }
                            if let Ok(Some(pat)) = s.compute_farfield(0) {
                                emit(WorkerEvent::Log(
                                    LogLevel::Info,
                                    format!(
                                        "NF2FF @ {:.3} GHz: peak directivity = {:.2} dBi",
                                        pat.freq_hz * 1e-9,
                                        pat.peak_dbi
                                    ),
                                ));
                                emit(WorkerEvent::FarFieldReady(pat));
                            }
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
