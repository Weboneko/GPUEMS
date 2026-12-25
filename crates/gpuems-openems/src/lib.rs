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
pub use touchstone::{FrequencySweep, PortWaveform, SParamMatrix, compute_s1p_string, export_s1p};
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
            nf2ff: None,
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

    #[test]
    fn touchstone_s2p_and_s5p_formatting_valid() {
        let mut s2 = SParamMatrix::empty(2, 50.0, vec![1e9, 2e9]);
        s2.set(0, 0, 0, (-0.1, 0.05));
        s2.set(0, 1, 0, (0.9, -0.1));
        assert_eq!(s2.file_extension(), "s2p");
        let txt = s2.to_touchstone_string();
        assert!(txt.contains("# GHZ S RI R 50.00"));
        let rows: Vec<_> = txt
            .lines()
            .filter(|l| !l.starts_with('!') && !l.starts_with('#'))
            .collect();
        assert_eq!(rows.len(), 2);
        // 2-port line has 1 freq + 8 numbers = 9 tokens
        assert_eq!(rows[0].split_whitespace().count(), 9);

        let s5 = SParamMatrix::empty(5, 50.0, vec![5.8e9]);
        assert_eq!(s5.file_extension(), "s5p");
        let txt5 = s5.to_touchstone_string();
        // 5 ports => each of 5 rows wraps after 4 pairs => 10 data lines per frequency
        let rows5: Vec<_> = txt5
            .lines()
            .filter(|l| !l.starts_with('!') && !l.starts_with('#'))
            .collect();
        assert_eq!(rows5.len(), 10);
    }
}
