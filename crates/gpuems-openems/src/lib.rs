//! Clean Apache-2.0 process and file-format interoperability layer for OpenEMS / CSXCAD.
//!
//! Strictly communicates via CSX XML, VTK `.vtr`, Touchstone `.s1p`, and external CLI
//! processes (`openEMS`, `nf2ff`) — never links GPL-3.0 libraries into GPUEMS.

pub mod csx_xml;
pub mod error;
pub mod runner;
pub mod touchstone;
pub mod vtk;

pub use csx_xml::{export_csx_xml, scene_to_csx_xml};
pub use error::{OpenEmsError, OpenEmsResult};
pub use runner::{find_binary, run_openems_cli};
pub use touchstone::{FrequencySweep, compute_s1p_string, export_s1p};
pub use vtk::export_e_field_vtr;

#[cfg(test)]
mod tests {
    use super::*;
    use gpuems_core::{
        Boundaries, ExcitationSpec, FieldComponent, Grid3D, MaterialSpec, PrimitiveKind,
        PrimitiveSpec, SceneSpec, SimSettings, SourceSpec,
    };

    #[test]
    fn csx_xml_contains_expected_openems_structure() {
        let grid = Grid3D::uniform(12, 12, 12, 1e-3, 1e-3, 1e-3).unwrap();
        let scene = SceneSpec {
            name: "xml_test".into(),
            grid,
            materials: vec![MaterialSpec::pec("copper")],
            primitives: vec![PrimitiveSpec {
                material: "copper".into(),
                priority: 10,
                kind: PrimitiveKind::Box3D {
                    start: [-2e-3, -2e-3, -2e-3],
                    stop: [2e-3, 2e-3, 2e-3],
                },
            }],
            boundaries: Boundaries::all_cpml(4),
            excitation: ExcitationSpec::Gaussian {
                f0: 2.4e9,
                fc: 1.0e9,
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
            sim: SimSettings::default(),
        };

        let xml = scene_to_csx_xml(&scene);
        assert!(xml.contains("<openEMS>"));
        assert!(xml.contains("<FDTD NumberOfTimesteps=\"2000\""));
        assert!(xml.contains("xmin=\"PML_4\""));
        assert!(xml.contains("<Metal Name=\"copper\">"));
        assert!(xml.contains("<RectilinearGrid"));
        assert!(xml.contains("</openEMS>"));
    }

    #[test]
    fn touchstone_s1p_format_is_valid() {
        let excite = ExcitationSpec::Gaussian {
            f0: 2.4e9,
            fc: 1.0e9,
        };
        let dt = 1e-12;
        let v: Vec<f32> = (0..256)
            .map(|n| excite.evaluate(n as f64 * dt, n))
            .collect();
        let s1p = compute_s1p_string(
            &v,
            &excite,
            dt,
            FrequencySweep {
                f_start_hz: 1e9,
                f_stop_hz: 4e9,
                num_points: 11,
                r0: 50.0,
            },
        );
        assert!(s1p.contains("# GHZ S RI R 50.00"));
        let data_lines: Vec<_> = s1p
            .lines()
            .filter(|l| !l.starts_with('!') && !l.starts_with('#'))
            .collect();
        assert_eq!(data_lines.len(), 11);
    }
}
