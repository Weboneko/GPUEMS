//! Clean-room Apache-2.0 PCB manufacturing exporter:
//! - **RS-274X Gerber** (`F_Cu.gtl`, `B_Cu.gbl`, `F_Mask.gts`, `B_Mask.gbs`, `Edge_Cuts.gm1`)
//! - **Excellon 2 Drill** (`drill.drl`)
//! - **KiCad 8/9 PCB S-expression** (`*.kicad_pcb`)
//!
//! Works directly from either a 3D EM `SceneSpec` (planar microstrip/patch geometry) or a
//! Schematic Mode physical layout converted into `PcbExportData`.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use gpuems_core::{MaterialSpec, PrimitiveKind, SceneSpec};

use crate::error::{OpenEmsError, OpenEmsResult};

/// Axis-aligned planar PCB copper or cutout rectangle in millimeters (Y-up).
#[derive(Debug, Clone, PartialEq)]
pub struct PcbRect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub label: String,
}

impl PcbRect {
    /// Create a normalized rectangle with `x0 <= x1` and `y0 <= y1`.
    pub fn normalized(x0: f64, y0: f64, x1: f64, y1: f64, label: impl Into<String>) -> Self {
        Self {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
            label: label.into(),
        }
    }

    pub fn width(&self) -> f64 {
        (self.x1 - self.x0).max(0.0)
    }

    pub fn height(&self) -> f64 {
        (self.y1 - self.y0).max(0.0)
    }

    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }

    fn overlaps(&self, other: &Self, eps: f64) -> bool {
        self.x0 < other.x1 - eps
            && self.x1 > other.x0 + eps
            && self.y0 < other.y1 - eps
            && self.y1 > other.y0 + eps
    }
}

/// Plated through-hole via in millimeters (Y-up).
#[derive(Debug, Clone, PartialEq)]
pub struct PcbVia {
    pub x: f64,
    pub y: f64,
    pub drill_mm: f64,
    pub pad_mm: f64,
}

/// Planar RF lumped port pad on top copper in millimeters (Y-up).
#[derive(Debug, Clone, PartialEq)]
pub struct PcbPort {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub width_mm: f64,
    pub height_mm: f64,
    pub z0: f64,
    pub excite: bool,
}

/// Neutral 2-layer planar PCB representation for RS-274X Gerber/Excellon and KiCad export.
#[derive(Debug, Clone)]
pub struct PcbExportData {
    pub name: String,
    pub board_min: [f64; 2],
    pub board_max: [f64; 2],
    pub thickness_mm: f64,
    pub has_bottom_ground: bool,
    pub top_copper: Vec<PcbRect>,
    pub top_cutouts: Vec<PcbRect>,
    pub bottom_copper: Vec<PcbRect>,
    pub vias: Vec<PcbVia>,
    pub ports: Vec<PcbPort>,
}

impl PcbExportData {
    /// Extract a 2-layer planar PCB stackup from a 3D FDTD `SceneSpec`.
    ///
    /// Automatically detects the primary dielectric substrate (board outline & thickness),
    /// bottom ground plane (`z ≈ z_bot`), top copper rectangles (`z ≈ z_top`), higher-priority
    /// top copper cutouts, vertical conductive cylinder vias, and lumped RF ports.
    pub fn from_scene(scene: &SceneSpec) -> OpenEmsResult<Self> {
        let mats: HashMap<&str, &MaterialSpec> = scene
            .materials
            .iter()
            .map(|m| (m.name.as_str(), m))
            .collect();
        let is_metal =
            |name: &str| -> bool { mats.get(name).is_some_and(|m| m.pec || m.sigma_e >= 1.0e5) };
        let is_dielectric = |name: &str| -> bool {
            mats.get(name)
                .is_some_and(|m| !m.pec && m.sigma_e < 1.0e5 && m.eps_r > 1.001)
        };

        // 1. Identify primary substrate box (largest XY dielectric footprint)
        let mut best_sub: Option<([f64; 3], [f64; 3], f64)> = None;
        for prim in &scene.primitives {
            if !is_dielectric(&prim.material) {
                continue;
            }
            if let PrimitiveKind::Box3D { start, stop } = prim.kind {
                let lo = [
                    start[0].min(stop[0]) * 1e3,
                    start[1].min(stop[1]) * 1e3,
                    start[2].min(stop[2]) * 1e3,
                ];
                let hi = [
                    start[0].max(stop[0]) * 1e3,
                    start[1].max(stop[1]) * 1e3,
                    start[2].max(stop[2]) * 1e3,
                ];
                let area = (hi[0] - lo[0]).max(0.0) * (hi[1] - lo[1]).max(0.0);
                let dz = (hi[2] - lo[2]).max(0.0);
                if area > 1.0 && dz > 1e-4 {
                    let take = best_sub.is_none_or(|(_, _, best_a)| area > best_a);
                    if take {
                        best_sub = Some((lo, hi, area));
                    }
                }
            }
        }

        // Collect all conductive Box3D primitives in mm
        let mut metal_boxes: Vec<(PcbRect, f64, f64, i32)> = Vec::new();
        let mut metal_min = [f64::INFINITY; 3];
        let mut metal_max = [f64::NEG_INFINITY; 3];
        for prim in &scene.primitives {
            if !is_metal(&prim.material) {
                continue;
            }
            if let PrimitiveKind::Box3D { start, stop } = prim.kind {
                let x0 = start[0].min(stop[0]) * 1e3;
                let y0 = start[1].min(stop[1]) * 1e3;
                let z0 = start[2].min(stop[2]) * 1e3;
                let x1 = start[0].max(stop[0]) * 1e3;
                let y1 = start[1].max(stop[1]) * 1e3;
                let z1 = start[2].max(stop[2]) * 1e3;
                let rect = PcbRect::normalized(x0, y0, x1, y1, prim.material.clone());
                if rect.width() < 1e-5 || rect.height() < 1e-5 {
                    continue;
                }
                metal_min[0] = metal_min[0].min(x0);
                metal_min[1] = metal_min[1].min(y0);
                metal_min[2] = metal_min[2].min(z0);
                metal_max[0] = metal_max[0].max(x1);
                metal_max[1] = metal_max[1].max(y1);
                metal_max[2] = metal_max[2].max(z1);
                metal_boxes.push((rect, z0, z1, prim.priority));
            }
        }

        let (board_min, board_max, z_bot, z_top, thickness_mm) = if let Some((lo, hi, _)) = best_sub
        {
            (
                [lo[0], lo[1]],
                [hi[0], hi[1]],
                lo[2],
                hi[2],
                (hi[2] - lo[2]).max(0.05),
            )
        } else if !metal_boxes.is_empty() {
            let dz = (metal_max[2] - metal_min[2]).max(0.0);
            (
                [metal_min[0] - 2.0, metal_min[1] - 2.0],
                [metal_max[0] + 2.0, metal_max[1] + 2.0],
                metal_min[2],
                metal_max[2],
                if dz > 0.05 { dz } else { 1.6 },
            )
        } else {
            return Err(OpenEmsError::InvalidExport(
                "Active scene contains no planar copper/PEC geometry to export.".into(),
            ));
        };

        let board_area = ((board_max[0] - board_min[0]) * (board_max[1] - board_min[1])).max(1e-6);
        let z_tol = (0.25 * thickness_mm).max(0.15);
        let has_distinct_layers = (z_top - z_bot) > 0.05;

        let mut has_bottom_ground = false;
        let mut top_copper: Vec<PcbRect> = Vec::new();
        let mut top_priorities: Vec<i32> = Vec::new();
        let mut bottom_copper: Vec<PcbRect> = Vec::new();

        for (rect, z0, z1, prio) in metal_boxes {
            let z_mid = 0.5 * (z0 + z1);
            let near_top = (z_mid - z_top).abs() <= z_tol;
            let near_bot = has_distinct_layers && (z_mid - z_bot).abs() <= z_tol;

            if near_bot && !near_top {
                if rect.area() >= 0.60 * board_area {
                    has_bottom_ground = true;
                } else {
                    bottom_copper.push(rect);
                }
            } else if near_top || !has_distinct_layers {
                top_copper.push(rect);
                top_priorities.push(prio);
            }
        }

        // 2. Detect higher-priority non-metal cutouts slicing through top copper
        let mut top_cutouts: Vec<PcbRect> = Vec::new();
        for prim in &scene.primitives {
            if is_metal(&prim.material) {
                continue;
            }
            if let PrimitiveKind::Box3D { start, stop } = prim.kind {
                let x0 = start[0].min(stop[0]) * 1e3;
                let y0 = start[1].min(stop[1]) * 1e3;
                let z0 = start[2].min(stop[2]) * 1e3;
                let x1 = start[0].max(stop[0]) * 1e3;
                let y1 = start[1].max(stop[1]) * 1e3;
                let z1 = start[2].max(stop[2]) * 1e3;
                if z0 - z_tol > z_top || z1 + z_tol < z_top {
                    continue;
                }
                let cut = PcbRect::normalized(x0, y0, x1, y1, prim.material.clone());
                if cut.area() <= 1e-6 || cut.area() >= 0.50 * board_area {
                    continue;
                }
                let cuts_copper = top_copper
                    .iter()
                    .zip(top_priorities.iter())
                    .any(|(cu, &cu_prio)| prim.priority > cu_prio && cut.overlaps(cu, 1e-5));
                if cuts_copper {
                    top_cutouts.push(cut);
                }
            }
        }

        // 3. Detect vertical plated through-hole vias
        let mut vias: Vec<PcbVia> = Vec::new();
        for prim in &scene.primitives {
            if !is_metal(&prim.material) {
                continue;
            }
            if let PrimitiveKind::Cylinder {
                start,
                stop,
                radius,
            } = prim.kind
            {
                let dx = (stop[0] - start[0]).abs();
                let dy = (stop[1] - start[1]).abs();
                let dz = (stop[2] - start[2]).abs();
                if dx < 1e-4 && dy < 1e-4 && dz > 1e-5 {
                    let drill_mm = (2.0 * radius * 1e3).max(0.20);
                    let pad_mm = drill_mm + 0.30;
                    vias.push(PcbVia {
                        x: start[0] * 1e3,
                        y: start[1] * 1e3,
                        drill_mm,
                        pad_mm,
                    });
                }
            }
        }

        // 4. Extract lumped RF ports
        let mut ports: Vec<PcbPort> = Vec::with_capacity(scene.ports.len());
        for p in &scene.ports {
            let x = 0.5 * (p.start[0] + p.stop[0]) * 1e3;
            let y = 0.5 * (p.start[1] + p.stop[1]) * 1e3;
            let width_mm = ((p.stop[0] - p.start[0]).abs() * 1e3).max(0.60);
            let height_mm = ((p.stop[1] - p.start[1]).abs() * 1e3).max(0.60);
            ports.push(PcbPort {
                id: p.id,
                x,
                y,
                width_mm,
                height_mm,
                z0: p.resistance,
                excite: p.excite,
            });
        }

        if top_copper.is_empty() && bottom_copper.is_empty() && !has_bottom_ground {
            return Err(OpenEmsError::InvalidExport(
                "No top or bottom copper layers detected in scene.".into(),
            ));
        }

        Ok(Self {
            name: scene.name.clone(),
            board_min,
            board_max,
            thickness_mm,
            has_bottom_ground,
            top_copper,
            top_cutouts,
            bottom_copper,
            vias,
            ports,
        })
    }
}

/// Subtract axis-aligned cutouts from copper rectangles into exact non-overlapping sub-rectangles.
pub fn resolve_copper_with_cutouts(rects: &[PcbRect], cutouts: &[PcbRect]) -> Vec<PcbRect> {
    const EPS: f64 = 1e-4;
    let mut current: Vec<PcbRect> = rects.to_vec();
    for cut in cutouts {
        let mut next: Vec<PcbRect> = Vec::with_capacity(current.len());
        for r in current {
            if !r.overlaps(cut, EPS) {
                next.push(r);
                continue;
            }
            let ix0 = r.x0.max(cut.x0);
            let ix1 = r.x1.min(cut.x1);
            let iy0 = r.y0.max(cut.y0);
            let iy1 = r.y1.min(cut.y1);

            if ix0 - r.x0 > EPS {
                next.push(PcbRect::normalized(r.x0, r.y0, ix0, r.y1, r.label.clone()));
            }
            if r.x1 - ix1 > EPS {
                next.push(PcbRect::normalized(ix1, r.y0, r.x1, r.y1, r.label.clone()));
            }
            if iy0 - r.y0 > EPS {
                next.push(PcbRect::normalized(ix0, r.y0, ix1, iy0, r.label.clone()));
            }
            if r.y1 - iy1 > EPS {
                next.push(PcbRect::normalized(ix0, iy1, ix1, r.y1, r.label.clone()));
            }
        }
        current = next;
    }
    current
}

fn gerber_coord(mm: f64) -> i64 {
    (mm * 1_000_000.0).round() as i64
}

fn write_gerber_header(out: &mut String, file_function: &str, name: &str) {
    let _ = writeln!(out, "G04 GPUEMS RS-274X Gerber Export - {name}*");
    let _ = writeln!(out, "%TF.GenerationSoftware,GPUEMS,GPUEMS,0.1*%");
    let _ = writeln!(out, "%TF.FileFunction,{file_function}*%");
    let _ = writeln!(out, "%TF.SameCoordinates,Original*%");
    let _ = writeln!(out, "%FSLAX46Y46*%");
    let _ = writeln!(out, "%MOMM*%");
}

fn write_gerber_rect_region(out: &mut String, r: &PcbRect) {
    let x0 = gerber_coord(r.x0);
    let y0 = gerber_coord(r.y0);
    let x1 = gerber_coord(r.x1);
    let y1 = gerber_coord(r.y1);
    let _ = writeln!(out, "G36*");
    let _ = writeln!(out, "X{x0}Y{y0}D02*");
    let _ = writeln!(out, "X{x1}Y{y0}D01*");
    let _ = writeln!(out, "X{x1}Y{y1}D01*");
    let _ = writeln!(out, "X{x0}Y{y1}D01*");
    let _ = writeln!(out, "X{x0}Y{y0}D01*");
    let _ = writeln!(out, "G37*");
}

/// Generate the RS-274X Gerber string for the top copper layer (`F_Cu.gtl`).
pub fn gerber_top_copper(data: &PcbExportData) -> String {
    let mut out = String::with_capacity(4096);
    write_gerber_header(&mut out, "Copper,L1,Top", &data.name);

    // Define circular apertures for via annular rings
    let via_apertures = collect_via_pad_apertures(&data.vias);
    for (dcode, pad_mm) in &via_apertures {
        let _ = writeln!(out, "%ADD{dcode}C,{pad_mm:.6}*%");
    }

    let _ = writeln!(out, "%LPD*%");
    for r in &data.top_copper {
        write_gerber_rect_region(&mut out, r);
    }

    if !data.top_cutouts.is_empty() {
        let _ = writeln!(out, "%LPC*%");
        for cut in &data.top_cutouts {
            write_gerber_rect_region(&mut out, cut);
        }
        let _ = writeln!(out, "%LPD*%");
    }

    write_via_pad_flashes(&mut out, &data.vias, &via_apertures);
    let _ = writeln!(out, "M02*");
    out
}

/// Generate the RS-274X Gerber string for the bottom copper layer (`B_Cu.gbl`).
pub fn gerber_bottom_copper(data: &PcbExportData) -> String {
    let mut out = String::with_capacity(1024);
    write_gerber_header(&mut out, "Copper,L2,Bot", &data.name);

    let via_apertures = collect_via_pad_apertures(&data.vias);
    for (dcode, pad_mm) in &via_apertures {
        let _ = writeln!(out, "%ADD{dcode}C,{pad_mm:.6}*%");
    }

    let _ = writeln!(out, "%LPD*%");
    if data.has_bottom_ground {
        let gnd = PcbRect::normalized(
            data.board_min[0],
            data.board_min[1],
            data.board_max[0],
            data.board_max[1],
            "GND",
        );
        write_gerber_rect_region(&mut out, &gnd);
    }
    for r in &data.bottom_copper {
        write_gerber_rect_region(&mut out, r);
    }

    write_via_pad_flashes(&mut out, &data.vias, &via_apertures);
    let _ = writeln!(out, "M02*");
    out
}

/// Generate the RS-274X Gerber string for top or bottom solder mask openings over RF port pads.
pub fn gerber_soldermask(data: &PcbExportData, top: bool) -> String {
    let mut out = String::with_capacity(1024);
    let func = if top {
        "Soldermask,Top"
    } else {
        "Soldermask,Bot"
    };
    write_gerber_header(&mut out, func, &data.name);
    let _ = writeln!(out, "%LPD*%");
    let expand = 0.05;
    for port in &data.ports {
        let hw = 0.5 * port.width_mm + expand;
        let hh = 0.5 * port.height_mm + expand;
        let pad = PcbRect::normalized(
            port.x - hw,
            port.y - hh,
            port.x + hw,
            port.y + hh,
            format!("P{}", port.id),
        );
        write_gerber_rect_region(&mut out, &pad);
    }
    let _ = writeln!(out, "M02*");
    out
}

/// Generate the RS-274X Gerber string for the rectangular board profile (`Edge_Cuts.gm1`).
pub fn gerber_edge_cuts(data: &PcbExportData) -> String {
    let mut out = String::with_capacity(512);
    write_gerber_header(&mut out, "Profile,NP", &data.name);
    let _ = writeln!(out, "%ADD10C,0.100000*%");
    let _ = writeln!(out, "%LPD*%");
    let _ = writeln!(out, "D10*");

    let x0 = gerber_coord(data.board_min[0]);
    let y0 = gerber_coord(data.board_min[1]);
    let x1 = gerber_coord(data.board_max[0]);
    let y1 = gerber_coord(data.board_max[1]);
    let _ = writeln!(out, "X{x0}Y{y0}D02*");
    let _ = writeln!(out, "X{x1}Y{y0}D01*");
    let _ = writeln!(out, "X{x1}Y{y1}D01*");
    let _ = writeln!(out, "X{x0}Y{y1}D01*");
    let _ = writeln!(out, "X{x0}Y{y0}D01*");
    let _ = writeln!(out, "M02*");
    out
}

/// Generate the Excellon 2 plated through-hole drill file (`drill.drl`).
pub fn excellon_drill(data: &PcbExportData) -> String {
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "M48");
    let _ = writeln!(out, "; GPUEMS Excellon Drill File - {}", data.name);
    let _ = writeln!(out, "FMAT,2");
    let _ = writeln!(out, "METRIC,TZ");

    // Group vias by drill diameter quantized to 0.01 mm
    let mut groups: BTreeMap<i64, Vec<&PcbVia>> = BTreeMap::new();
    for via in &data.vias {
        let key = (via.drill_mm * 100.0).round() as i64;
        groups.entry(key).or_default().push(via);
    }

    for (idx, (&key, _)) in groups.iter().enumerate() {
        let tool_num = idx + 1;
        let dia_mm = key as f64 / 100.0;
        let _ = writeln!(out, "T{tool_num}C{dia_mm:.4}");
    }
    let _ = writeln!(out, "%");
    let _ = writeln!(out, "G90");
    let _ = writeln!(out, "G05");

    for (idx, (_, vias)) in groups.iter().enumerate() {
        let tool_num = idx + 1;
        let _ = writeln!(out, "T{tool_num}");
        for v in vias {
            let _ = writeln!(out, "X{:.4}Y{:.4}", v.x, v.y);
        }
    }

    let _ = writeln!(out, "T0");
    let _ = writeln!(out, "M30");
    out
}

fn collect_via_pad_apertures(vias: &[PcbVia]) -> Vec<(usize, f64)> {
    let mut keys: BTreeMap<i64, f64> = BTreeMap::new();
    for v in vias {
        let k = (v.pad_mm * 1000.0).round() as i64;
        keys.entry(k).or_insert(v.pad_mm);
    }
    keys.into_values()
        .enumerate()
        .map(|(idx, d)| (10 + idx, d))
        .collect()
}

fn write_via_pad_flashes(out: &mut String, vias: &[PcbVia], apertures: &[(usize, f64)]) {
    for &(dcode, pad_mm) in apertures {
        let target_k = (pad_mm * 1000.0).round() as i64;
        let _ = writeln!(out, "D{dcode}*");
        for v in vias {
            if (v.pad_mm * 1000.0).round() as i64 == target_k {
                let x = gerber_coord(v.x);
                let y = gerber_coord(v.y);
                let _ = writeln!(out, "X{x}Y{y}D03*");
            }
        }
    }
}

/// Export a complete 2-layer RS-274X Gerber + Excellon manufacturing package into `out_dir`.
pub fn export_gerber_package(data: &PcbExportData, out_dir: &Path) -> OpenEmsResult<Vec<PathBuf>> {
    fs::create_dir_all(out_dir)?;

    let files = [
        ("F_Cu.gtl", gerber_top_copper(data)),
        ("B_Cu.gbl", gerber_bottom_copper(data)),
        ("F_Mask.gts", gerber_soldermask(data, true)),
        ("B_Mask.gbs", gerber_soldermask(data, false)),
        ("Edge_Cuts.gm1", gerber_edge_cuts(data)),
        ("drill.drl", excellon_drill(data)),
    ];

    let mut written = Vec::with_capacity(files.len());
    for (fname, content) in files {
        let path = out_dir.join(fname);
        fs::write(&path, content)?;
        written.push(path);
    }
    Ok(written)
}

/// Deterministic UUID generator for reproducible KiCad S-expression output.
struct DetUuid(u64);

impl DetUuid {
    fn new(seed: &str) -> Self {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in seed.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Self(h)
    }

    fn next(&mut self) -> String {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let a = splitmix64(self.0);
        let b = splitmix64(self.0 ^ 0x517cc1b727220a95);
        format!(
            "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
            (a >> 32) as u32,
            ((a >> 16) & 0xffff) as u16,
            (a & 0x0fff) as u16,
            ((b >> 48) & 0x0fff) as u16,
            b & 0xffff_ffff_ffff
        )
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn write_kicad_zone(out: &mut String, uuid: &str, net: (u32, &str), layer: &str, bounds: [f64; 4]) {
    let (net_idx, net_name) = net;
    let [kx0, ky0, kx1, ky1] = bounds;
    let _ = writeln!(out, "\t(zone");
    let _ = writeln!(out, "\t\t(net {net_idx})");
    let _ = writeln!(out, "\t\t(net_name \"{net_name}\")");
    let _ = writeln!(out, "\t\t(layer \"{layer}\")");
    let _ = writeln!(out, "\t\t(uuid \"{uuid}\")");
    let _ = writeln!(out, "\t\t(hatch edge 0.5)");
    let _ = writeln!(out, "\t\t(connect_pads yes (clearance 0.0))");
    let _ = writeln!(out, "\t\t(min_thickness 0.05)");
    let _ = writeln!(
        out,
        "\t\t(fill yes (thermal_gap 0.25) (thermal_bridge_width 0.25))"
    );
    let _ = writeln!(
        out,
        "\t\t(polygon (pts (xy {kx0:.6} {ky0:.6}) (xy {kx1:.6} {ky0:.6}) (xy {kx1:.6} {ky1:.6}) (xy {kx0:.6} {ky1:.6})))"
    );
    let _ = writeln!(
        out,
        "\t\t(filled_polygon (layer \"{layer}\") (pts (xy {kx0:.6} {ky0:.6}) (xy {kx1:.6} {ky0:.6}) (xy {kx1:.6} {ky1:.6}) (xy {kx0:.6} {ky1:.6})))"
    );
    let _ = writeln!(out, "\t)");
}

/// Serialize `PcbExportData` into a valid KiCad 8/9 `.kicad_pcb` S-expression string.
///
/// Maps Y-up EM coordinates into KiCad Y-down coordinates centered on the drawing sheet
/// so the front copper (`F.Cu`) layout appears upright and non-mirrored.
pub fn pcb_to_kicad_string(data: &PcbExportData) -> String {
    let mut out = String::with_capacity(8192);
    let mut ids = DetUuid::new(&data.name);

    let board_w = (data.board_max[0] - data.board_min[0]).max(1.0);
    let board_h = (data.board_max[1] - data.board_min[1]).max(1.0);
    let (paper, sheet_cx, sheet_cy) = if board_w > 260.0 || board_h > 180.0 {
        ("A3", 210.0, 148.5)
    } else {
        ("A4", 148.5, 105.0)
    };

    let cx = 0.5 * (data.board_min[0] + data.board_max[0]);
    let cy = 0.5 * (data.board_min[1] + data.board_max[1]);
    let map_x = |x: f64| -> f64 { sheet_cx + (x - cx) };
    let map_y = |y: f64| -> f64 { sheet_cy - (y - cy) };

    let _ = writeln!(out, "(kicad_pcb");
    let _ = writeln!(out, "\t(version 20240108)");
    let _ = writeln!(out, "\t(generator \"gpuems\")");
    let _ = writeln!(out, "\t(generator_version \"0.1\")");
    let _ = writeln!(out, "\t(general");
    let _ = writeln!(out, "\t\t(thickness {:.4})", data.thickness_mm);
    let _ = writeln!(out, "\t\t(legacy_teardrops no)");
    let _ = writeln!(out, "\t)");
    let _ = writeln!(out, "\t(paper \"{paper}\")");
    let _ = writeln!(out, "\t(layers");
    let _ = writeln!(out, "\t\t(0 \"F.Cu\" signal)");
    let _ = writeln!(out, "\t\t(31 \"B.Cu\" signal)");
    let _ = writeln!(out, "\t\t(36 \"B.SilkS\" user \"B.Silkscreen\")");
    let _ = writeln!(out, "\t\t(37 \"F.SilkS\" user \"F.Silkscreen\")");
    let _ = writeln!(out, "\t\t(38 \"B.Mask\" user)");
    let _ = writeln!(out, "\t\t(39 \"F.Mask\" user)");
    let _ = writeln!(out, "\t\t(44 \"Edge.Cuts\" user)");
    let _ = writeln!(out, "\t\t(48 \"B.Fab\" user)");
    let _ = writeln!(out, "\t\t(49 \"F.Fab\" user)");
    let _ = writeln!(out, "\t)");
    let _ = writeln!(out, "\t(setup");
    let _ = writeln!(out, "\t\t(pad_to_mask_clearance 0.05)");
    let _ = writeln!(out, "\t\t(allow_soldermask_bridges_in_footprints no)");
    let _ = writeln!(out, "\t)");
    let _ = writeln!(out, "\t(net 0 \"\")");
    let _ = writeln!(out, "\t(net 1 \"RF_FEED\")");
    let _ = writeln!(out, "\t(net 2 \"GND\")");

    // Board outline on Edge.Cuts
    let bx0 = map_x(data.board_min[0]);
    let bx1 = map_x(data.board_max[0]);
    let by0 = map_y(data.board_max[1]);
    let by1 = map_y(data.board_min[1]);
    let _ = writeln!(out, "\t(gr_rect");
    let _ = writeln!(out, "\t\t(start {bx0:.6} {by0:.6})");
    let _ = writeln!(out, "\t\t(end {bx1:.6} {by1:.6})");
    let _ = writeln!(out, "\t\t(stroke (width 0.1) (type default))");
    let _ = writeln!(out, "\t\t(fill none)");
    let _ = writeln!(out, "\t\t(layer \"Edge.Cuts\")");
    let _ = writeln!(out, "\t\t(uuid \"{}\")", ids.next());
    let _ = writeln!(out, "\t)");

    // Top copper zones (cutouts resolved cleanly into non-overlapping filled rectangles)
    let resolved_top = resolve_copper_with_cutouts(&data.top_copper, &data.top_cutouts);
    for r in &resolved_top {
        let kx0 = map_x(r.x0);
        let kx1 = map_x(r.x1);
        let ky0 = map_y(r.y1);
        let ky1 = map_y(r.y0);
        let uuid = ids.next();
        write_kicad_zone(
            &mut out,
            &uuid,
            (1, "RF_FEED"),
            "F.Cu",
            [kx0, ky0, kx1, ky1],
        );
    }

    // Bottom ground plane & copper
    if data.has_bottom_ground {
        let uuid = ids.next();
        write_kicad_zone(&mut out, &uuid, (2, "GND"), "B.Cu", [bx0, by0, bx1, by1]);
    }
    for r in &data.bottom_copper {
        let kx0 = map_x(r.x0);
        let kx1 = map_x(r.x1);
        let ky0 = map_y(r.y1);
        let ky1 = map_y(r.y0);
        let uuid = ids.next();
        write_kicad_zone(&mut out, &uuid, (2, "GND"), "B.Cu", [kx0, ky0, kx1, ky1]);
    }

    // Plated through-hole ground vias
    for v in &data.vias {
        let vx = map_x(v.x);
        let vy = map_y(v.y);
        let _ = writeln!(
            out,
            "\t(via (at {vx:.6} {vy:.6}) (size {:.4}) (drill {:.4}) (layers \"F.Cu\" \"B.Cu\") (net 2) (uuid \"{}\"))",
            v.pad_mm,
            v.drill_mm,
            ids.next()
        );
    }

    // RF Port SMD pads + silkscreen designators
    for p in &data.ports {
        let px = map_x(p.x);
        let py = map_y(p.y);
        let _ = writeln!(out, "\t(footprint \"GPUEMS:RF_Port\"");
        let _ = writeln!(out, "\t\t(layer \"F.Cu\")");
        let _ = writeln!(out, "\t\t(uuid \"{}\")", ids.next());
        let _ = writeln!(out, "\t\t(at {px:.6} {py:.6})");
        let _ = writeln!(
            out,
            "\t\t(property \"Reference\" \"P{}\" (at 0 -1.4 0) (layer \"F.SilkS\") (uuid \"{}\") (effects (font (size 1 1) (thickness 0.15))))",
            p.id,
            ids.next()
        );
        let _ = writeln!(
            out,
            "\t\t(property \"Value\" \"{:.0}R\" (at 0 1.4 0) (layer \"F.Fab\") (uuid \"{}\") (effects (font (size 1 1) (thickness 0.15))))",
            p.z0,
            ids.next()
        );
        let _ = writeln!(
            out,
            "\t\t(pad \"1\" smd rect (at 0 0) (size {:.4} {:.4}) (layers \"F.Cu\" \"F.Mask\") (net 1 \"RF_FEED\") (uuid \"{}\"))",
            p.width_mm,
            p.height_mm,
            ids.next()
        );
        let _ = writeln!(out, "\t)");
    }

    let _ = writeln!(out, ")");
    out
}

/// Write a KiCad 8/9 `.kicad_pcb` file to `path`.
pub fn export_kicad_pcb(data: &PcbExportData, path: &Path) -> OpenEmsResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let content = pcb_to_kicad_string(data);
    fs::write(path, content)?;
    Ok(())
}
