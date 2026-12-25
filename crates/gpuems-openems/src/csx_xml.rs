use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use gpuems_core::{
    Axis, BoundaryType, ExcitationSpec, FieldComponent, PrimitiveKind, PrimitiveSpec, SceneSpec,
};

use crate::error::OpenEmsResult;

/// Export a `SceneSpec` to an OpenEMS / CSXCAD-compatible `.xml` file.
pub fn export_csx_xml(scene: &SceneSpec, path: &Path) -> OpenEmsResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let xml = scene_to_csx_xml(scene);
    fs::write(path, xml)?;
    Ok(())
}

/// Serialize a `SceneSpec` into OpenEMS + CSXCAD XML text.
pub fn scene_to_csx_xml(scene: &SceneSpec) -> String {
    let mut xml = String::with_capacity(8192);
    let _ = writeln!(
        xml,
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
    );
    let _ = writeln!(xml, "<openEMS>");

    let end_crit = 10.0_f64.powf(scene.sim.end_energy_db as f64 / 10.0);
    let _ = writeln!(
        xml,
        "  <FDTD NumberOfTimesteps=\"{}\" endCriteria=\"{:.6e}\" OverSampling=\"0\" TimeStepFactor=\"{:.4}\">",
        scene.sim.max_steps, end_crit, scene.sim.cfl_safety
    );

    match scene.excitation {
        ExcitationSpec::Gaussian { f0, fc } => {
            let _ = writeln!(
                xml,
                "    <Excitation Type=\"0\" f0=\"{f0:.6e}\" fc=\"{fc:.6e}\"/>"
            );
        }
        ExcitationSpec::Sinusoid { f0 } => {
            let _ = writeln!(xml, "    <Excitation Type=\"1\" f0=\"{f0:.6e}\"/>");
        }
        ExcitationSpec::Dirac => {
            let _ = writeln!(xml, "    <Excitation Type=\"2\"/>");
        }
    }

    let b = scene.boundaries;
    let _ = writeln!(
        xml,
        "    <BoundaryCond xmin=\"{}\" xmax=\"{}\" ymin=\"{}\" ymax=\"{}\" zmin=\"{}\" zmax=\"{}\"/>",
        bc_str(b.xmin),
        bc_str(b.xmax),
        bc_str(b.ymin),
        bc_str(b.ymax),
        bc_str(b.zmin),
        bc_str(b.zmax),
    );
    let _ = writeln!(xml, "  </FDTD>");

    let _ = writeln!(xml, "  <ContinuousStructure CoordSystem=\"0\">");
    let _ = writeln!(xml, "    <Properties>");

    // Group primitives by material name for clean CSXCAD property blocks.
    let mut prims_by_mat: BTreeMap<&str, Vec<&PrimitiveSpec>> = BTreeMap::new();
    for p in &scene.primitives {
        prims_by_mat.entry(p.material.as_str()).or_default().push(p);
    }

    for mat in &scene.materials {
        let prims = prims_by_mat.get(mat.name.as_str());
        if mat.pec {
            let _ = writeln!(xml, "      <Metal Name=\"{}\">", escape_xml(&mat.name));
        } else {
            let _ = writeln!(xml, "      <Material Name=\"{}\">", escape_xml(&mat.name));
            let _ = writeln!(
                xml,
                "        <Property Epsilon=\"{:.6}\" Mue=\"{:.6}\" Kappa=\"{:.6e}\" Sigma=\"{:.6e}\"/>",
                mat.eps_r, mat.mu_r, mat.sigma_e, mat.sigma_m
            );
        }
        let _ = writeln!(xml, "        <Primitives>");
        if let Some(list) = prims {
            for p in list {
                write_primitive(&mut xml, p);
            }
        }
        let _ = writeln!(xml, "        </Primitives>");
        if mat.pec {
            let _ = writeln!(xml, "      </Metal>");
        } else {
            let _ = writeln!(xml, "      </Material>");
        }
    }

    // Export explicit sources as CSXCAD <Excitation> properties.
    for (idx, src) in scene.sources.iter().enumerate() {
        let ex_vec = field_vec(src.field, src.amplitude);
        let ex_type = if src.hard { 1 } else { 0 };
        let _ = writeln!(
            xml,
            "      <Excitation Name=\"source_{idx}\" Type=\"{ex_type}\" Excite=\"{:.6e},{:.6e},{:.6e}\">",
            ex_vec[0], ex_vec[1], ex_vec[2]
        );
        let _ = writeln!(xml, "        <Primitives>");
        write_box(&mut xml, 100, src.start, src.stop);
        let _ = writeln!(xml, "        </Primitives>");
        let _ = writeln!(xml, "      </Excitation>");
    }

    // Export lumped ports as CSXCAD <LumpedElement> + optional <Excitation>.
    for port in &scene.ports {
        let dir = match port.axis {
            Axis::X => 0,
            Axis::Y => 1,
            Axis::Z => 2,
        };
        let _ = writeln!(
            xml,
            "      <LumpedElement Name=\"port_{}_R\" Direction=\"{dir}\" Caps=\"1\" R=\"{:.6}\">",
            port.id, port.resistance
        );
        let _ = writeln!(xml, "        <Primitives>");
        write_box(&mut xml, 110, port.start, port.stop);
        let _ = writeln!(xml, "        </Primitives>");
        let _ = writeln!(xml, "      </LumpedElement>");

        if port.excite {
            let mut ex = [0.0f32; 3];
            ex[dir] = port.amplitude;
            let _ = writeln!(
                xml,
                "      <Excitation Name=\"port_{}_excite\" Type=\"0\" Excite=\"{:.6e},{:.6e},{:.6e}\">",
                port.id, ex[0], ex[1], ex[2]
            );
            let _ = writeln!(xml, "        <Primitives>");
            write_box(&mut xml, 111, port.start, port.stop);
            let _ = writeln!(xml, "        </Primitives>");
            let _ = writeln!(xml, "      </Excitation>");
        }
    }

    // Export point probes as <ProbeBox>.
    for probe in &scene.probes {
        let ptype = if probe.field.is_electric() { 0 } else { 1 };
        let _ = writeln!(
            xml,
            "      <ProbeBox Name=\"{}\" Type=\"{ptype}\">",
            escape_xml(&probe.name)
        );
        let _ = writeln!(xml, "        <Primitives>");
        write_box(&mut xml, 120, probe.pos, probe.pos);
        let _ = writeln!(xml, "        </Primitives>");
        let _ = writeln!(xml, "      </ProbeBox>");
    }

    let _ = writeln!(xml, "    </Properties>");

    // Rectilinear mesh lines (already in SI meters, DeltaUnit = 1).
    let _ = writeln!(
        xml,
        "    <RectilinearGrid DeltaUnit=\"1\" CoordSystem=\"0\">"
    );
    let _ = writeln!(xml, "      <XLines>{}</XLines>", join_lines(&scene.grid.x));
    let _ = writeln!(xml, "      <YLines>{}</YLines>", join_lines(&scene.grid.y));
    let _ = writeln!(xml, "      <ZLines>{}</ZLines>", join_lines(&scene.grid.z));
    let _ = writeln!(xml, "    </RectilinearGrid>");
    let _ = writeln!(xml, "  </ContinuousStructure>");
    let _ = writeln!(xml, "</openEMS>");

    xml
}

fn bc_str(bc: BoundaryType) -> String {
    match bc {
        BoundaryType::Pec => "PEC".into(),
        BoundaryType::Pmc => "PMC".into(),
        BoundaryType::Cpml { cells } => format!("PML_{cells}"),
    }
}

fn write_primitive(xml: &mut String, p: &PrimitiveSpec) {
    match p.kind {
        PrimitiveKind::Box3D { start, stop } => write_box(xml, p.priority, start, stop),
        PrimitiveKind::Cylinder {
            start,
            stop,
            radius,
        } => {
            let _ = writeln!(
                xml,
                "          <Cylinder Priority=\"{}\" Radius=\"{radius:.8e}\">",
                p.priority
            );
            let _ = writeln!(
                xml,
                "            <P1 X=\"{:.8e}\" Y=\"{:.8e}\" Z=\"{:.8e}\"/>",
                start[0], start[1], start[2]
            );
            let _ = writeln!(
                xml,
                "            <P2 X=\"{:.8e}\" Y=\"{:.8e}\" Z=\"{:.8e}\"/>",
                stop[0], stop[1], stop[2]
            );
            let _ = writeln!(xml, "          </Cylinder>");
        }
        PrimitiveKind::Sphere { center, radius } => {
            let _ = writeln!(
                xml,
                "          <Sphere Priority=\"{}\" Radius=\"{radius:.8e}\">",
                p.priority
            );
            let _ = writeln!(
                xml,
                "            <Center X=\"{:.8e}\" Y=\"{:.8e}\" Z=\"{:.8e}\"/>",
                center[0], center[1], center[2]
            );
            let _ = writeln!(xml, "          </Sphere>");
        }
    }
}

fn write_box(xml: &mut String, priority: i32, start: [f64; 3], stop: [f64; 3]) {
    let _ = writeln!(xml, "          <Box Priority=\"{priority}\">");
    let _ = writeln!(
        xml,
        "            <P1 X=\"{:.8e}\" Y=\"{:.8e}\" Z=\"{:.8e}\"/>",
        start[0], start[1], start[2]
    );
    let _ = writeln!(
        xml,
        "            <P2 X=\"{:.8e}\" Y=\"{:.8e}\" Z=\"{:.8e}\"/>",
        stop[0], stop[1], stop[2]
    );
    let _ = writeln!(xml, "          </Box>");
}

fn field_vec(comp: FieldComponent, amp: f32) -> [f32; 3] {
    match comp {
        FieldComponent::Ex | FieldComponent::Hx => [amp, 0.0, 0.0],
        FieldComponent::Ey | FieldComponent::Hy => [0.0, amp, 0.0],
        FieldComponent::Ez | FieldComponent::Hz => [0.0, 0.0, amp],
    }
}

fn join_lines(lines: &[f64]) -> String {
    let mut s = String::with_capacity(lines.len() * 14);
    for (i, &v) in lines.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{v:.8e}");
    }
    s
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
