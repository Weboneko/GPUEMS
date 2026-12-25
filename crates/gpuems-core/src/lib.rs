//! Core domain types, rectilinear Yee grid, voxelizer, and JSON project schema for GPUEMS.

pub mod constants;
pub mod error;
pub mod grid;
pub mod project;
pub mod scene;
pub mod voxelize;

pub use constants::{C0, C0_F32, EPS0, EPS0_F32, ETA0, MU0, MU0_F32};
pub use error::{CoreError, CoreResult};
pub use grid::{Grid3D, WARP_ALIGN, align_warp};
pub use project::{
    BackendChoice, OpenEmsConfig, PROJECT_SCHEMA_VERSION, ProjectFile, ProjectMode, ProjectVariant,
};
pub use scene::{
    Axis, Boundaries, BoundaryType, ExcitationSpec, FieldComponent, FieldQuantity, LumpedPortSpec,
    MaterialSpec, Nf2ffSpec, PrimitiveKind, PrimitiveSpec, ProbeSpec, SceneSpec, SimSettings,
    SlicePlane, SourceSpec,
};
pub use voxelize::{
    CompiledNf2ff, CompiledPort, CompiledProbe, CompiledScene, CompiledSourceCell, CpmlConfig,
    CpmlFace, HuygensPatch, MaterialLut, pack_mat_ids, unpack_ex_id, unpack_ey_id, unpack_ez_id,
    unpack_h_id,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_warp_alignment_and_cfl() {
        let g = Grid3D::uniform(50, 40, 30, 1e-3, 1e-3, 1e-3).unwrap();
        assert_eq!(g.nx(), 50);
        assert_eq!(g.nx_padded(), 64);
        assert_eq!(g.padded_len(), 64 * 40 * 30);

        let dt = g.cfl_dt(0.99);
        let expected = 0.99 * 1e-3 / (C0 * 3.0_f64.sqrt());
        assert!((dt - expected).abs() < 1e-18);
    }

    #[test]
    fn voxelizer_respects_priority_and_pec() {
        let grid = Grid3D::uniform(16, 16, 16, 1e-3, 1e-3, 1e-3).unwrap();
        let scene = SceneSpec {
            name: "vox_test".into(),
            grid,
            materials: vec![
                MaterialSpec {
                    name: "fr4".into(),
                    eps_r: 4.4,
                    mu_r: 1.0,
                    sigma_e: 0.0,
                    sigma_m: 0.0,
                    pec: false,
                    color: None,
                },
                MaterialSpec::pec("copper"),
            ],
            primitives: vec![
                PrimitiveSpec {
                    material: "fr4".into(),
                    priority: 1,
                    kind: PrimitiveKind::Box3D {
                        start: [-4e-3, -4e-3, -4e-3],
                        stop: [4e-3, 4e-3, 4e-3],
                    },
                },
                PrimitiveSpec {
                    material: "copper".into(),
                    priority: 10,
                    kind: PrimitiveKind::Box3D {
                        start: [-1.5e-3, -1.5e-3, -1.5e-3],
                        stop: [1.5e-3, 1.5e-3, 1.5e-3],
                    },
                },
            ],
            boundaries: Boundaries::all_pec(),
            excitation: ExcitationSpec::Gaussian {
                f0: 2.4e9,
                fc: 1.0e9,
            },
            sources: vec![],
            ports: vec![],
            probes: vec![],
            nf2ff: None,
            sim: SimSettings::default(),
        };

        let compiled = CompiledScene::compile(&scene).unwrap();
        assert!(compiled.lut.uniform_magnetic);
        // Center cell should be overridden by PEC (id == 1)
        let center_idx = compiled.grid.idx(8, 8, 8);
        assert_eq!(unpack_ez_id(compiled.mat_ids[center_idx]), 1);
        assert_eq!(compiled.lut.e_ca[1], 0.0);
        assert_eq!(compiled.lut.e_cb[1], 0.0);
        // Outer box cell (inside fr4, outside copper) should be id == 2
        let fr4_idx = compiled.grid.idx(5, 8, 8);
        assert_eq!(unpack_ez_id(compiled.mat_ids[fr4_idx]), 2);
    }

    #[test]
    fn project_json_roundtrip() {
        let mut proj = ProjectFile::new("Microstrip Patch", "scene.luau");
        proj.schematic_file = Some("schematic.json".into());
        proj.default_mode = ProjectMode::Schematic;
        proj.tags = vec!["5.8 GHz".into(), "patch".into()];
        proj.variants.push(ProjectVariant {
            label: "Fine 0.15mm".into(),
            script: "scene_fine.luau".into(),
            description: "Feature-aligned mesh".into(),
        });
        let json = serde_json::to_string_pretty(&proj).unwrap();
        let parsed: ProjectFile = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.schema_version, PROJECT_SCHEMA_VERSION);
        assert_eq!(parsed.name, "Microstrip Patch");
        assert_eq!(parsed.entry_script, "scene.luau");
        assert_eq!(parsed.schematic_file.as_deref(), Some("schematic.json"));
        assert_eq!(parsed.parts_dir, "parts");
        assert_eq!(parsed.default_mode, ProjectMode::Schematic);
        assert_eq!(parsed.variants.len(), 1);
        assert_eq!(parsed.backend, BackendChoice::Cuda);

        // Legacy minimal v1 JSON without new optional fields still parses cleanly.
        let legacy = r#"{"schema_version":1,"name":"Old","entry_script":"main.luau"}"#;
        let legacy_parsed: ProjectFile = serde_json::from_str(legacy).unwrap();
        assert_eq!(legacy_parsed.parts_dir, "parts");
        assert_eq!(legacy_parsed.default_mode, ProjectMode::Em3d);
        assert!(legacy_parsed.schematic_file.is_none());
        assert!(legacy_parsed.variants.is_empty());
    }
}
