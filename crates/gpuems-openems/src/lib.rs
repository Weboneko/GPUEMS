//! Clean Apache-2.0 process and file-format interoperability layer for OpenEMS / CSXCAD.
//!
//! Strictly communicates via CSX XML, VTK `.vtr`, Touchstone `.s1p`, and external CLI
//! processes (`openEMS`, `nf2ff`) — never links GPL-3.0 libraries into GPUEMS.

pub mod csx_xml;
pub mod error;
pub mod pcb_export;
pub mod runner;
pub mod touchstone;
pub mod vtk;

pub use csx_xml::{export_csx_xml, scene_to_csx_xml};
pub use error::{OpenEmsError, OpenEmsResult};
pub use pcb_export::{
    PcbExportData, PcbPort, PcbRect, PcbVia, excellon_drill, export_gerber_package,
    export_kicad_pcb, gerber_bottom_copper, gerber_edge_cuts, gerber_soldermask, gerber_top_copper,
    pcb_to_kicad_string, resolve_copper_with_cutouts,
};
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

    #[test]
    fn pcb_export_gerber_excellon_and_kicad_valid() {
        let grid = Grid3D::uniform(20, 20, 12, 1e-3, 1e-3, 0.4e-3).unwrap();
        let scene = SceneSpec {
            name: "patch_pcb_test".into(),
            grid,
            materials: vec![
                MaterialSpec {
                    name: "teflon".into(),
                    eps_r: 3.0,
                    mu_r: 1.0,
                    sigma_e: 0.0,
                    sigma_m: 0.0,
                    pec: false,
                    color: None,
                },
                MaterialSpec::pec("copper"),
                MaterialSpec::vacuum(),
            ],
            primitives: vec![
                PrimitiveSpec {
                    material: "teflon".into(),
                    priority: 1,
                    kind: PrimitiveKind::Box3D {
                        start: [-15e-3, -15e-3, 0.0],
                        stop: [15e-3, 15e-3, 0.76e-3],
                    },
                },
                PrimitiveSpec {
                    material: "copper".into(),
                    priority: 5,
                    kind: PrimitiveKind::Box3D {
                        start: [-15e-3, -15e-3, 0.0],
                        stop: [15e-3, 15e-3, 0.0],
                    },
                },
                PrimitiveSpec {
                    material: "copper".into(),
                    priority: 10,
                    kind: PrimitiveKind::Box3D {
                        start: [-6e-3, -5e-3, 0.76e-3],
                        stop: [6e-3, 5e-3, 0.76e-3],
                    },
                },
                // Inset notch cutout slicing through top copper
                PrimitiveSpec {
                    material: "vacuum".into(),
                    priority: 20,
                    kind: PrimitiveKind::Box3D {
                        start: [-1e-3, 2e-3, 0.70e-3],
                        stop: [1e-3, 5e-3, 0.82e-3],
                    },
                },
                PrimitiveSpec {
                    material: "copper".into(),
                    priority: 15,
                    kind: PrimitiveKind::Cylinder {
                        start: [8e-3, 0.0, 0.0],
                        stop: [8e-3, 0.0, 0.76e-3],
                        radius: 0.25e-3,
                    },
                },
            ],
            boundaries: Boundaries::all_cpml(4),
            excitation: ExcitationSpec::Gaussian {
                f0: 5.8e9,
                fc: 1.0e9,
            },
            sources: vec![],
            ports: vec![gpuems_core::LumpedPortSpec {
                id: 1,
                resistance: 50.0,
                axis: gpuems_core::Axis::Z,
                start: [-0.95e-3, 5.0e-3, 0.0],
                stop: [0.95e-3, 6.0e-3, 0.76e-3],
                excite: true,
                amplitude: 1.0,
            }],
            probes: vec![],
            nf2ff: None,
            sim: SimSettings::default(),
        };

        let pcb = PcbExportData::from_scene(&scene).expect("from_scene must succeed");
        assert!(pcb.has_bottom_ground);
        assert_eq!(pcb.top_copper.len(), 1);
        assert_eq!(pcb.top_cutouts.len(), 1);
        assert_eq!(pcb.vias.len(), 1);
        assert_eq!(pcb.ports.len(), 1);
        assert!((pcb.thickness_mm - 0.76).abs() < 1e-6);

        // Exact cutout subtraction splits 12x10 patch minus 2x3 top notch into 3 non-overlapping rects
        let resolved = resolve_copper_with_cutouts(&pcb.top_copper, &pcb.top_cutouts);
        assert_eq!(resolved.len(), 3);
        let area: f64 = resolved.iter().map(PcbRect::area).sum();
        assert!((area - (12.0 * 10.0 - 2.0 * 3.0)).abs() < 1e-6);

        // Write Gerber package to a temp folder and verify all 6 CAM files
        let tmp = std::env::temp_dir().join("gpuems_pcb_export_unit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let written = export_gerber_package(&pcb, &tmp).expect("gerber export");
        assert_eq!(written.len(), 6);
        let fcu = std::fs::read_to_string(tmp.join("F_Cu.gtl")).unwrap();
        assert!(fcu.contains("%FSLAX46Y46*%"));
        assert!(fcu.contains("%MOMM*%"));
        assert!(fcu.contains("G36*"));
        assert!(fcu.contains("%LPC*%"));
        assert!(fcu.contains("M02*"));
        let drl = std::fs::read_to_string(tmp.join("drill.drl")).unwrap();
        assert!(drl.contains("M48"));
        assert!(drl.contains("METRIC,TZ"));
        assert!(drl.contains("T1C0.5000"));
        assert!(drl.contains("M30"));

        // Verify KiCad S-expression structure & balanced parentheses
        let kicad_path = tmp.join("test.kicad_pcb");
        export_kicad_pcb(&pcb, &kicad_path).expect("kicad export");
        let kicad = std::fs::read_to_string(&kicad_path).unwrap();
        assert!(kicad.starts_with("(kicad_pcb"));
        assert!(kicad.contains("(layer \"F.Cu\")"));
        assert!(kicad.contains("(layer \"B.Cu\")"));
        assert!(kicad.contains("(layer \"Edge.Cuts\")"));
        assert!(kicad.contains("(via "));
        assert!(kicad.contains("(footprint \"GPUEMS:RF_Port\""));
        let mut depth: i32 = 0;
        for ch in kicad.chars() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    assert!(depth >= 0, "unbalanced closing paren in kicad_pcb");
                }
                _ => {}
            }
        }
        assert_eq!(depth, 0, "unclosed parens in kicad_pcb");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
