//! Portable high-throughput 3D Yee FDTD solver backends (CPU reference + CubeCL GPU).

pub mod backend;
pub mod cpu;
pub mod error;

use gpuems_core::{BackendChoice, CompiledScene};

pub use backend::{BackendInfo, FieldSlice2D, PortHistory, ProbeHistory, SolverBackend, StepStats};
pub use cpu::CpuBackend;
pub use error::{SolverError, SolverResult};

/// Construct a solver backend matching `choice`, returning a clear error if unavailable.
pub fn create_backend(
    choice: BackendChoice,
    scene: CompiledScene,
) -> SolverResult<Box<dyn SolverBackend>> {
    match choice {
        BackendChoice::Cpu => Ok(Box::new(CpuBackend::new(scene))),
        other => Err(SolverError::BackendUnavailable(
            other.label().into(),
            "GPU runtime not enabled yet".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_core::{
        Boundaries, C0, ExcitationSpec, FieldComponent, Grid3D, ProbeSpec, SceneSpec, SimSettings,
        SourceSpec,
    };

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
        // Direct DFT around [3.5 GHz, 5.5 GHz] to locate fundamental TE110 peak.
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
}
