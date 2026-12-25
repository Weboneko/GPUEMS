//! Portable high-throughput 3D Yee FDTD solver backends (CPU reference + CubeCL CUDA/WGPU/HIP).

pub mod backend;
pub mod cpu;
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
pub mod cubecl_backend;
pub mod error;
pub mod nf2ff;

use gpuems_core::{BackendChoice, CompiledScene};

pub use backend::{BackendInfo, FieldSlice2D, PortHistory, ProbeHistory, SolverBackend, StepStats};
pub use cpu::CpuBackend;
#[cfg(any(feature = "cuda", feature = "wgpu", feature = "hip"))]
pub use cubecl_backend::CubeClBackend;
pub use error::{SolverError, SolverResult};
pub use nf2ff::FarFieldPattern;

/// Construct a solver backend matching `choice`, returning a clear error if unavailable.
pub fn create_backend(
    choice: BackendChoice,
    scene: CompiledScene,
) -> SolverResult<Box<dyn SolverBackend>> {
    match choice {
        BackendChoice::Cpu => Ok(Box::new(CpuBackend::new(scene))),

        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => {
            use cubecl::cuda::{CudaDevice, CudaRuntime};
            let device = CudaDevice::default();
            let backend = CubeClBackend::<CudaRuntime>::new(
                BackendChoice::Cuda,
                device,
                "CubeCL CUDA (Device 0)",
                scene,
            )?;
            Ok(Box::new(backend))
        }
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda => Err(SolverError::BackendUnavailable(
            "CUDA".into(),
            "built without `cuda` feature".into(),
        )),

        #[cfg(feature = "wgpu")]
        BackendChoice::Wgpu => {
            use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
            let device = WgpuDevice::default();
            let backend = CubeClBackend::<WgpuRuntime>::new(
                BackendChoice::Wgpu,
                device,
                "CubeCL WGPU (Default Adapter)",
                scene,
            )?;
            Ok(Box::new(backend))
        }
        #[cfg(not(feature = "wgpu"))]
        BackendChoice::Wgpu => Err(SolverError::BackendUnavailable(
            "WGPU".into(),
            "built without `wgpu` feature".into(),
        )),

        #[cfg(feature = "hip")]
        BackendChoice::Rocm => {
            use cubecl::hip::{HipDevice, HipRuntime};
            let device = HipDevice::default();
            let backend = CubeClBackend::<HipRuntime>::new(
                BackendChoice::Rocm,
                device,
                "CubeCL ROCm/HIP (Device 0)",
                scene,
            )?;
            Ok(Box::new(backend))
        }
        #[cfg(not(feature = "hip"))]
        BackendChoice::Rocm => Err(SolverError::BackendUnavailable(
            "ROCm".into(),
            "built without `hip` feature (compile with --features hip on AMD ROCm)".into(),
        )),
    }
}

/// Relative L2 error between two field snapshots `(ex, ey, ez)`.
pub fn relative_l2_error(
    a: &(Vec<f32>, Vec<f32>, Vec<f32>),
    b: &(Vec<f32>, Vec<f32>, Vec<f32>),
) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (va, vb) in [(&a.0, &b.0), (&a.1, &b.1), (&a.2, &b.2)] {
        for (&x, &y) in va.iter().zip(vb.iter()) {
            let d = (x - y) as f64;
            num += d * d;
            let r = x as f64;
            den += r * r;
        }
    }
    if den < 1e-30 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_core::{
        Boundaries, C0, ExcitationSpec, FieldComponent, Grid3D, MaterialSpec, PrimitiveKind,
        PrimitiveSpec, ProbeSpec, SceneSpec, SimSettings, SourceSpec,
    };

    fn make_cpml_parity_scene() -> CompiledScene {
        let grid = Grid3D::uniform(40, 36, 32, 2e-3, 2e-3, 2e-3).unwrap();
        let scene = SceneSpec {
            name: "parity_cpml_dielectric".into(),
            grid,
            materials: vec![
                MaterialSpec {
                    name: "fr4".into(),
                    eps_r: 4.4,
                    mu_r: 1.0,
                    sigma_e: 0.01,
                    sigma_m: 0.0,
                    pec: false,
                    color: None,
                },
                MaterialSpec::pec("metal"),
            ],
            primitives: vec![
                PrimitiveSpec {
                    material: "fr4".into(),
                    priority: 1,
                    kind: PrimitiveKind::Box3D {
                        start: [-12e-3, -10e-3, -6e-3],
                        stop: [12e-3, 10e-3, 6e-3],
                    },
                },
                PrimitiveSpec {
                    material: "metal".into(),
                    priority: 5,
                    kind: PrimitiveKind::Box3D {
                        start: [4e-3, -4e-3, -2e-3],
                        stop: [10e-3, 4e-3, 2e-3],
                    },
                },
            ],
            boundaries: Boundaries::all_cpml(8),
            excitation: ExcitationSpec::Gaussian {
                f0: 2.5e9,
                fc: 2.0e9,
            },
            sources: vec![SourceSpec {
                field: FieldComponent::Ez,
                start: [-4e-3, 0.0, 0.0],
                stop: [-4e-3, 0.0, 0.0],
                amplitude: 1.0,
                hard: false,
            }],
            ports: vec![],
            probes: vec![ProbeSpec {
                name: "p0".into(),
                pos: [0.0, 4e-3, 0.0],
                field: FieldComponent::Ez,
            }],
            nf2ff: None,
            sim: SimSettings {
                max_steps: 500,
                end_energy_db: -100.0,
                cfl_safety: 0.98,
            },
        };
        CompiledScene::compile(&scene).unwrap()
    }

    /// Verify analytical TE110 resonant frequency of a 60x40x20 mm PEC cavity via DFT.
    #[test]
    fn pec_cavity_matches_analytical_te110_resonance() {
        let nx = 31;
        let ny = 21;
        let nz = 11;
        let dx = 2e-3;
        let grid = Grid3D::uniform(nx, ny, nz, dx, dx, dx).unwrap();
        let lx = (nx - 1) as f64 * dx; // 60 mm
        let ly = (ny - 1) as f64 * dx; // 40 mm
        let f_analytical = 0.5 * C0 * ((1.0 / lx).powi(2) + (1.0 / ly).powi(2)).sqrt();

        let scene = SceneSpec {
            name: "pec_cavity_test".into(),
            grid,
            materials: vec![],
            primitives: vec![],
            boundaries: Boundaries::all_pec(),
            excitation: ExcitationSpec::Gaussian {
                f0: f_analytical,
                fc: 2.0e9,
            },
            sources: vec![SourceSpec {
                field: FieldComponent::Ez,
                start: [-0.01, -0.006, 0.0],
                stop: [-0.01, -0.006, 0.0],
                amplitude: 1.0,
                hard: false,
            }],
            ports: vec![],
            probes: vec![ProbeSpec {
                name: "p".into(),
                pos: [0.01, 0.006, 0.0],
                field: FieldComponent::Ez,
            }],
            nf2ff: None,
            sim: SimSettings {
                max_steps: 2048,
                end_energy_db: -200.0,
                cfl_safety: 0.98,
            },
        };

        let compiled = CompiledScene::compile(&scene).unwrap();
        let dt = compiled.dt;
        let mut solver = CpuBackend::new(compiled);
        solver.step_batch(1800).unwrap();

        let samples = &solver.probe_histories()[0].samples;
        let mut best_f = 0.0;
        let mut best_mag = 0.0;
        for step in 0..400 {
            let f = 3.5e9 + (step as f64) * 5.0e6;
            let omega = 2.0 * std::f64::consts::PI * f;
            let mut re = 0.0;
            let mut im = 0.0;
            for (n, &s) in samples.iter().enumerate() {
                let angle = omega * (n as f64) * dt;
                re += (s as f64) * angle.cos();
                im -= (s as f64) * angle.sin();
            }
            let mag = (re * re + im * im).sqrt();
            if mag > best_mag {
                best_mag = mag;
                best_f = f;
            }
        }

        let rel_err = (best_f - f_analytical).abs() / f_analytical;
        assert!(
            rel_err < 0.02,
            "TE110 resonance mismatch: measured {:.4} GHz vs analytical {:.4} GHz (err {:.2}%)",
            best_f * 1e-9,
            f_analytical * 1e-9,
            rel_err * 100.0
        );
    }

    /// Verify CPML absorbs an outgoing spherical pulse cleanly without instability.
    #[test]
    fn cpml_absorbs_free_space_pulse_cleanly() {
        let grid = Grid3D::uniform(32, 32, 32, 2e-3, 2e-3, 2e-3).unwrap();
        let scene = SceneSpec {
            name: "cpml_test".into(),
            grid,
            materials: vec![],
            primitives: vec![],
            boundaries: Boundaries::all_cpml(8),
            excitation: ExcitationSpec::Gaussian {
                f0: 3.0e9,
                fc: 3.0e9,
            },
            sources: vec![SourceSpec {
                field: FieldComponent::Ez,
                start: [0.0, 0.0, 0.0],
                stop: [0.0, 0.0, 0.0],
                amplitude: 1.0,
                hard: false,
            }],
            ports: vec![],
            probes: vec![],
            nf2ff: None,
            sim: SimSettings {
                max_steps: 500,
                end_energy_db: -80.0,
                cfl_safety: 0.98,
            },
        };

        let compiled = CompiledScene::compile(&scene).unwrap();
        let mut solver = CpuBackend::new(compiled);

        let s1 = solver.step_batch(100).unwrap();
        assert!(s1.energy.is_finite() && s1.energy > 0.0);

        let s2 = solver.step_batch(250).unwrap();
        assert!(s2.energy.is_finite(), "CPML went NaN/Inf!");
        assert!(
            s2.energy_db < -35.0,
            "expected CPML to absorb wave below -35 dB, got {:.2} dB",
            s2.energy_db
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_matches_cpu_reference_with_cpml_and_dielectric() {
        let compiled = make_cpml_parity_scene();
        let mut cpu = CpuBackend::new(compiled.clone());
        let mut gpu = create_backend(BackendChoice::Wgpu, compiled).unwrap();

        let steps = 120;
        let cpu_stats = cpu.step_batch(steps).unwrap();
        let gpu_stats = gpu.step_batch(steps).unwrap();

        let f_cpu = cpu.read_full_e_field().unwrap();
        let f_gpu = gpu.read_full_e_field().unwrap();
        let err = relative_l2_error(&f_cpu, &f_gpu);
        eprintln!(
            "[WGPU parity] L2 err = {err:.3e}, cpu_E={:.4e}, gpu_E={:.4e}, WGPU={:.1} MC/s",
            cpu_stats.energy, gpu_stats.energy, gpu_stats.mcells_per_sec
        );
        assert!(err < 1e-4, "WGPU diverged from CPU reference: L2={err:.3e}");

        // Verify probe history parity
        let p_cpu = &cpu.probe_histories()[0].samples;
        let p_gpu = &gpu.probe_histories()[0].samples;
        assert_eq!(p_cpu.len(), p_gpu.len());
        let max_p_diff = p_cpu
            .iter()
            .zip(p_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_p_diff < 1e-4, "WGPU probe mismatch: {max_p_diff:.3e}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_cpu_reference_with_cpml_and_dielectric() {
        let compiled = make_cpml_parity_scene();
        let mut cpu = CpuBackend::new(compiled.clone());
        let mut gpu = create_backend(BackendChoice::Cuda, compiled).unwrap();

        let steps = 120;
        let cpu_stats = cpu.step_batch(steps).unwrap();
        let gpu_stats = gpu.step_batch(steps).unwrap();

        let f_cpu = cpu.read_full_e_field().unwrap();
        let f_gpu = gpu.read_full_e_field().unwrap();
        let err = relative_l2_error(&f_cpu, &f_gpu);
        eprintln!(
            "[CUDA parity] L2 err = {err:.3e}, cpu_E={:.4e}, gpu_E={:.4e}, CUDA={:.1} MC/s",
            cpu_stats.energy, gpu_stats.energy, gpu_stats.mcells_per_sec
        );
        assert!(err < 1e-4, "CUDA diverged from CPU reference: L2={err:.3e}");
    }

    /// Verify Huygens NF2FF directivity of a short Z-directed dipole matches analytical ~1.76 dBi.
    #[test]
    fn nf2ff_short_dipole_matches_analytical_directivity() {
        let grid = Grid3D::uniform(34, 34, 34, 2.5e-3, 2.5e-3, 2.5e-3).unwrap();
        let scene = SceneSpec {
            name: "nf2ff_dipole".into(),
            grid,
            materials: vec![],
            primitives: vec![],
            boundaries: Boundaries::all_cpml(8),
            excitation: ExcitationSpec::Gaussian {
                f0: 2.4e9,
                fc: 2.0e9,
            },
            sources: vec![SourceSpec {
                field: FieldComponent::Ez,
                start: [0.0, 0.0, 0.0],
                stop: [0.0, 0.0, 0.0],
                amplitude: 1.0,
                hard: false,
            }],
            ports: vec![],
            probes: vec![],
            nf2ff: Some(gpuems_core::Nf2ffSpec {
                freqs_hz: vec![2.4e9],
                margin_cells: 2,
            }),
            sim: SimSettings {
                max_steps: 400,
                end_energy_db: -60.0,
                cfl_safety: 0.98,
            },
        };

        let compiled = CompiledScene::compile(&scene).unwrap();
        let mut solver = CpuBackend::new(compiled);
        solver.step_batch(260).unwrap();

        let pat = solver
            .compute_farfield(0)
            .unwrap()
            .expect("NF2FF pattern should be computed");
        eprintln!(
            "[NF2FF Hertzian dipole] peak_dbi={:.2} dBi (analytical 1.76 dBi), P_rad={:.3e}",
            pat.peak_dbi, pat.total_radiated_power
        );
        assert!(
            (pat.peak_dbi - 1.76).abs() < 0.4,
            "expected ~1.76 dBi for short dipole, got {:.2} dBi",
            pat.peak_dbi
        );
        // Equatorial directivity (theta=90 deg) must strongly exceed polar null (theta=0 deg)
        let d_pole = pat.directivity_dbi[pat.idx(0, 0)];
        let d_eq = pat.directivity_dbi[pat.idx(pat.thetas.len() / 2, 0)];
        assert!(
            d_eq - d_pole > 15.0,
            "expected >15 dB polar null, got eq={d_eq:.1} dBi vs pole={d_pole:.1} dBi"
        );
    }
}
