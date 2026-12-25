//! Physical 2D/3D microstrip layout generator and graded-mesh Luau script compiler.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;

use crate::microstrip::analyze_mlin;
use crate::part::{PartGeomSpec, PartLibrary, eval_expr};
use crate::schema::{ComponentKind, Schematic};

/// Physical copper rectangle on `z = substrate.h_mm` [mm].
#[derive(Debug, Clone)]
pub struct LayoutBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub label: String,
}

/// Physical cylindrical ground via from `z = 0` to `z = h` [mm].
#[derive(Debug, Clone)]
pub struct LayoutVia {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
}

/// Physical vertical lumped port from `z = 0` to `z = h` [mm].
#[derive(Debug, Clone)]
pub struct LayoutPort {
    pub id: u32,
    pub z0: f64,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub excite: bool,
}

/// Physical 3D box from a custom JSON part (`z` in mm, `material` in copper/substrate/air).
#[derive(Debug, Clone)]
pub struct LayoutBox3d {
    pub start: [f64; 3],
    pub stop: [f64; 3],
    pub material: String,
    pub priority: i32,
    pub label: String,
}

/// Physical 3D cylinder from a custom JSON part.
#[derive(Debug, Clone)]
pub struct LayoutCyl3d {
    pub start: [f64; 3],
    pub stop: [f64; 3],
    pub radius: f64,
    pub material: String,
    pub label: String,
}

/// Complete physical PCB footprint synthesized from a `Schematic`.
#[derive(Debug, Clone)]
pub struct PhysicalLayout {
    pub boxes: Vec<LayoutBox>,
    pub cutouts: Vec<LayoutBox>,
    pub vias: Vec<LayoutVia>,
    pub boxes_3d: Vec<LayoutBox3d>,
    pub cyls_3d: Vec<LayoutCyl3d>,
    pub ports: Vec<LayoutPort>,
    pub board_min: [f64; 2],
    pub board_max: [f64; 2],
}

impl PhysicalLayout {
    /// Convert this synthesized planar RF layout into a neutral `PcbExportData`
    /// ready for RS-274X Gerber/Excellon and KiCad `.kicad_pcb` export.
    pub fn to_pcb_export_data(
        &self,
        name: impl Into<String>,
        thickness_mm: f64,
    ) -> gpuems_openems::PcbExportData {
        let top_copper = self
            .boxes
            .iter()
            .map(|b| gpuems_openems::PcbRect::normalized(b.x0, b.y0, b.x1, b.y1, b.label.clone()))
            .collect();
        let top_cutouts = self
            .cutouts
            .iter()
            .map(|c| gpuems_openems::PcbRect::normalized(c.x0, c.y0, c.x1, c.y1, c.label.clone()))
            .collect();
        let vias = self
            .vias
            .iter()
            .map(|v| {
                let drill_mm = (2.0 * v.radius).max(0.20);
                gpuems_openems::PcbVia {
                    x: v.x,
                    y: v.y,
                    drill_mm,
                    pad_mm: drill_mm + 0.30,
                }
            })
            .collect();
        let ports = self
            .ports
            .iter()
            .map(|p| gpuems_openems::PcbPort {
                id: p.id,
                x: p.x,
                y: p.y,
                width_mm: p.width.max(0.60),
                height_mm: p.width.max(0.60),
                z0: p.z0,
                excite: p.excite,
            })
            .collect();

        gpuems_openems::PcbExportData {
            name: name.into(),
            board_min: self.board_min,
            board_max: self.board_max,
            thickness_mm: thickness_mm.max(0.05),
            has_bottom_ground: true,
            top_copper,
            top_cutouts,
            bottom_copper: Vec::new(),
            vias,
            ports,
        }
    }
}

/// Synthesize a physical 2D/3D microstrip copper layout from a connected RF schematic.
pub fn build_physical_layout(sch: &Schematic) -> PhysicalLayout {
    build_physical_layout_with_parts(sch, &PartLibrary::default())
}

/// Synthesize a physical 2D/3D layout resolving any custom `*.part.json` definitions.
pub fn build_physical_layout_with_parts(sch: &Schematic, lib: &PartLibrary) -> PhysicalLayout {
    // Build connectivity map between component pins (via wires & shared grid coords)
    let mut pt_map: HashMap<(i32, i32), usize> = HashMap::new();
    let mut get_pt = |p: (i32, i32)| -> usize {
        let next = pt_map.len();
        *pt_map.entry(p).or_insert(next)
    };
    let mut comp_pins: Vec<Vec<usize>> = Vec::with_capacity(sch.components.len());
    for c in &sch.components {
        comp_pins.push(
            c.pin_positions_with_lib(lib)
                .into_iter()
                .map(&mut get_pt)
                .collect(),
        );
    }
    let wire_ends: Vec<(usize, usize)> = sch
        .wires
        .iter()
        .map(|w| (get_pt((w.x1, w.y1)), get_pt((w.x2, w.y2))))
        .collect();

    let mut parent: Vec<usize> = (0..pt_map.len().max(1)).collect();
    fn find(p: &mut [usize], x: usize) -> usize {
        if p[x] != x {
            p[x] = find(p, p[x]);
        }
        p[x]
    }
    for &(a, b) in &wire_ends {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }
    // Also union intermediate points touching horizontal/vertical wires
    for w in &sch.wires {
        let a = pt_map[&(w.x1, w.y1)];
        let (xl, xh) = (w.x1.min(w.x2), w.x1.max(w.x2));
        let (yl, yh) = (w.y1.min(w.y2), w.y1.max(w.y2));
        for (&(px, py), &pid) in &pt_map {
            if (w.y1 == w.y2 && py == w.y1 && px >= xl && px <= xh)
                || (w.x1 == w.x2 && px == w.x1 && py >= yl && py <= yh)
            {
                let ra = find(&mut parent, a);
                let rb = find(&mut parent, pid);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
    }

    // Net -> list of (comp_idx, pin_idx)
    let mut net_members: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut comp_nets: Vec<Vec<usize>> = Vec::with_capacity(sch.components.len());
    for (ci, pins) in comp_pins.iter().enumerate() {
        let mut cnets = Vec::with_capacity(pins.len());
        for (pi, &pt) in pins.iter().enumerate() {
            let root = find(&mut parent, pt);
            cnets.push(root);
            net_members.entry(root).or_default().push((ci, pi));
        }
        comp_nets.push(cnets);
    }

    // Traverse connected nets via BFS placing physical pins in millimeters.
    let mut net_pos: HashMap<usize, (f64, f64)> = HashMap::new();
    let mut placed_comp = vec![false; sch.components.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();

    // Seed with Port 1 (or first component) at (0, 0) mm
    let seed_comp = sch
        .components
        .iter()
        .position(|c| matches!(c.kind, ComponentKind::Port { port_num: 1, .. }))
        .unwrap_or(0);

    if let Some(first_net) = comp_nets.get(seed_comp).and_then(|v| v.first().copied()) {
        net_pos.insert(first_net, (0.0, 0.0));
        queue.push_back(first_net);
    }

    let mut boxes = Vec::new();
    let mut cutouts = Vec::new();
    let mut vias = Vec::new();
    let mut boxes_3d = Vec::new();
    let mut cyls_3d = Vec::new();
    let mut ports = Vec::new();

    let dir_vec = |rot_deg: i32| -> (f64, f64) {
        match rot_deg.rem_euclid(360) {
            90 => (0.0, 1.0),
            180 => (-1.0, 0.0),
            270 => (0.0, -1.0),
            _ => (1.0, 0.0),
        }
    };

    while !queue.is_empty() || placed_comp.iter().any(|&b| !b) {
        if queue.is_empty() {
            // Seed any disconnected component using schematic coordinates scaled to mm
            if let Some(ci) = placed_comp.iter().position(|&b| !b) {
                let c = &sch.components[ci];
                if let Some(&net) = comp_nets[ci].first() {
                    net_pos
                        .entry(net)
                        .or_insert((c.x as f64 * 1.5, -c.y as f64 * 1.5));
                    queue.push_back(net);
                } else {
                    placed_comp[ci] = true;
                }
            }
        }

        let Some(net) = queue.pop_front() else {
            break;
        };
        let (nx, ny) = net_pos[&net];
        let members = net_members.get(&net).cloned().unwrap_or_default();

        for (ci, pin_idx) in members {
            if placed_comp[ci] {
                continue;
            }
            placed_comp[ci] = true;
            let comp = &sch.components[ci];
            let (dx, dy) = dir_vec(comp.rot_deg);
            let (px, py) = (-dy, dx); // perpendicular (+90 deg CCW)
            let cnets = &comp_nets[ci];

            match &comp.kind {
                ComponentKind::Mlin { w_mm, l_mm } => {
                    let sign = if pin_idx == 0 { 1.0 } else { -1.0 };
                    let ex = nx + sign * dx * *l_mm;
                    let ey = ny + sign * dy * *l_mm;
                    push_trace_box(&mut boxes, nx, ny, ex, ey, *w_mm, &comp.designator);
                    let other_net = cnets[1 - pin_idx];
                    if let std::collections::hash_map::Entry::Vacant(e) = net_pos.entry(other_net) {
                        e.insert((ex, ey));
                        queue.push_back(other_net);
                    }
                }
                ComponentKind::Mstep { w1_mm, w2_mm } => {
                    let w = w1_mm.max(*w2_mm);
                    let step_l = 0.2;
                    let sign = if pin_idx == 0 { 1.0 } else { -1.0 };
                    let ex = nx + sign * dx * step_l;
                    let ey = ny + sign * dy * step_l;
                    push_trace_box(&mut boxes, nx, ny, ex, ey, w, &comp.designator);
                    let other_net = cnets[1 - pin_idx];
                    if let std::collections::hash_map::Entry::Vacant(e) = net_pos.entry(other_net) {
                        e.insert((ex, ey));
                        queue.push_back(other_net);
                    }
                }
                ComponentKind::Mgap { w1_mm, w2_mm, s_mm } => {
                    let sign = if pin_idx == 0 { 1.0 } else { -1.0 };
                    let ex = nx + sign * dx * *s_mm;
                    let ey = ny + sign * dy * *s_mm;
                    let _ = (w1_mm, w2_mm);
                    let other_net = cnets[1 - pin_idx];
                    if let std::collections::hash_map::Entry::Vacant(e) = net_pos.entry(other_net) {
                        e.insert((ex, ey));
                        queue.push_back(other_net);
                    }
                }
                ComponentKind::Mbend { w_mm } | ComponentKind::Mmbend { w_mm, .. } => {
                    let w_mm = *w_mm;
                    // Place square corner pad centered at junction; pin 0 enters along +dir, pin 1 exits along -perp
                    let (cx, cy, ox, oy) = if pin_idx == 0 {
                        let cx = nx + dx * (0.5 * w_mm);
                        let cy = ny + dy * (0.5 * w_mm);
                        (cx, cy, cx - px * (0.5 * w_mm), cy - py * (0.5 * w_mm))
                    } else {
                        let cx = nx + px * (0.5 * w_mm);
                        let cy = ny + py * (0.5 * w_mm);
                        (cx, cy, cx - dx * (0.5 * w_mm), cy - dy * (0.5 * w_mm))
                    };
                    boxes.push(LayoutBox {
                        x0: cx - 0.5 * w_mm,
                        y0: cy - 0.5 * w_mm,
                        x1: cx + 0.5 * w_mm,
                        y1: cy + 0.5 * w_mm,
                        label: comp.designator.clone(),
                    });
                    let other_net = cnets[1 - pin_idx];
                    if let std::collections::hash_map::Entry::Vacant(e) = net_pos.entry(other_net) {
                        e.insert((ox, oy));
                        queue.push_back(other_net);
                    }
                }
                ComponentKind::Mtee {
                    w1_mm,
                    w2_mm,
                    w3_mm,
                } => {
                    let bw = w3_mm.max(0.4);
                    let bh = w1_mm.max(*w2_mm).max(0.4);
                    let (cx, cy) = match pin_idx {
                        0 => (nx + dx * (0.5 * bw), ny + dy * (0.5 * bw)),
                        1 => (nx - dx * (0.5 * bw), ny - dy * (0.5 * bw)),
                        _ => (nx + px * (0.5 * bh), ny + py * (0.5 * bh)),
                    };
                    boxes.push(LayoutBox {
                        x0: cx - 0.5 * bw.max(bh),
                        y0: cy - 0.5 * bh.max(bw),
                        x1: cx + 0.5 * bw.max(bh),
                        y1: cy + 0.5 * bh.max(bw),
                        label: comp.designator.clone(),
                    });
                    let pin_pts = [
                        (cx - dx * (0.5 * bw), cy - dy * (0.5 * bw)),
                        (cx + dx * (0.5 * bw), cy + dy * (0.5 * bw)),
                        (cx - px * (0.5 * bh), cy - py * (0.5 * bh)),
                    ];
                    for (k, &pt) in pin_pts.iter().enumerate() {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            net_pos.entry(cnets[k])
                        {
                            e.insert(pt);
                            queue.push_back(cnets[k]);
                        }
                    }
                }
                ComponentKind::Mcross {
                    w1_mm,
                    w2_mm,
                    w3_mm,
                    w4_mm,
                } => {
                    let bw = w2_mm.max(*w4_mm).max(0.4);
                    let bh = w1_mm.max(*w3_mm).max(0.4);
                    let (cx, cy) = match pin_idx {
                        0 => (nx + dx * (0.5 * bw), ny + dy * (0.5 * bw)),
                        1 => (nx - px * (0.5 * bh), ny - py * (0.5 * bh)),
                        2 => (nx - dx * (0.5 * bw), ny - dy * (0.5 * bw)),
                        _ => (nx + px * (0.5 * bh), ny + py * (0.5 * bh)),
                    };
                    boxes.push(LayoutBox {
                        x0: cx - 0.5 * bw,
                        y0: cy - 0.5 * bh,
                        x1: cx + 0.5 * bw,
                        y1: cy + 0.5 * bh,
                        label: comp.designator.clone(),
                    });
                    let pin_pts = [
                        (cx - dx * (0.5 * bw), cy - dy * (0.5 * bw)),
                        (cx + px * (0.5 * bh), cy + py * (0.5 * bh)),
                        (cx + dx * (0.5 * bw), cy + dy * (0.5 * bw)),
                        (cx - px * (0.5 * bh), cy - py * (0.5 * bh)),
                    ];
                    for (k, &pt) in pin_pts.iter().enumerate() {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            net_pos.entry(cnets[k])
                        {
                            e.insert(pt);
                            queue.push_back(cnets[k]);
                        }
                    }
                }
                ComponentKind::Mcoupled { w_mm, s_mm, l_mm } => {
                    let pitch = w_mm + s_mm;
                    let (x_a0, y_a0) = match pin_idx {
                        0 => (nx, ny),
                        1 => (nx - dx * l_mm, ny - dy * l_mm),
                        2 => (nx + px * pitch, ny + py * pitch),
                        _ => (nx - dx * l_mm + px * pitch, ny - dy * l_mm + py * pitch),
                    };
                    let (x_a1, y_a1) = (x_a0 + dx * l_mm, y_a0 + dy * l_mm);
                    let (x_b0, y_b0) = (x_a0 - px * pitch, y_a0 - py * pitch);
                    let (x_b1, y_b1) = (x_b0 + dx * l_mm, y_b0 + dy * l_mm);
                    push_trace_box(
                        &mut boxes,
                        x_a0,
                        y_a0,
                        x_a1,
                        y_a1,
                        *w_mm,
                        &format!("{}_A", comp.designator),
                    );
                    push_trace_box(
                        &mut boxes,
                        x_b0,
                        y_b0,
                        x_b1,
                        y_b1,
                        *w_mm,
                        &format!("{}_B", comp.designator),
                    );
                    let pts = [(x_a0, y_a0), (x_a1, y_a1), (x_b0, y_b0), (x_b1, y_b1)];
                    for (k, &pt) in pts.iter().enumerate() {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            net_pos.entry(cnets[k])
                        {
                            e.insert(pt);
                            queue.push_back(cnets[k]);
                        }
                    }
                }
                ComponentKind::Mvia { d_mm } => {
                    vias.push(LayoutVia {
                        x: nx,
                        y: ny,
                        radius: 0.5 * d_mm.max(0.2),
                    });
                }
                ComponentKind::Port {
                    port_num,
                    z0,
                    excite,
                } => {
                    ports.push(LayoutPort {
                        id: *port_num,
                        z0: *z0,
                        x: nx,
                        y: ny,
                        width: 0.6,
                        excite: *excite,
                    });
                }
                ComponentKind::Resistor { .. }
                | ComponentKind::Inductor { .. }
                | ComponentKind::Capacitor { .. } => {
                    let sign = if pin_idx == 0 { 1.0 } else { -1.0 };
                    let ex = nx + sign * dx * 1.0;
                    let ey = ny + sign * dy * 1.0;
                    let other_net = cnets[1 - pin_idx];
                    if let std::collections::hash_map::Entry::Vacant(e) = net_pos.entry(other_net) {
                        e.insert((ex, ey));
                        queue.push_back(other_net);
                    }
                }
                ComponentKind::Mpatch {
                    w_mm,
                    l_mm,
                    inset_mm,
                    gap_mm,
                    feed_w_mm,
                    feed_l_mm,
                } => {
                    let ox = nx + dx * *feed_l_mm;
                    let oy = ny + dy * *feed_l_mm;
                    let local_rects = [
                        (-*feed_l_mm, -0.5 * *feed_w_mm, *inset_mm, 0.5 * *feed_w_mm),
                        (0.0, -0.5 * *w_mm, *l_mm, -0.5 * *feed_w_mm - *gap_mm),
                        (0.0, 0.5 * *feed_w_mm + *gap_mm, *l_mm, 0.5 * *w_mm),
                        (*inset_mm, -0.5 * *w_mm, *l_mm, 0.5 * *w_mm),
                    ];
                    for (lx0, ly0, lx1, ly1) in local_rects {
                        if lx1 > lx0 && ly1 > ly0 {
                            push_rotated_rect(
                                &mut boxes,
                                ox,
                                oy,
                                dx,
                                dy,
                                lx0,
                                ly0,
                                lx1,
                                ly1,
                                &comp.designator,
                            );
                        }
                    }
                }
                ComponentKind::Mdipole {
                    arm_l_mm,
                    arm_w_mm,
                    gap_mm,
                } => {
                    let sign = if pin_idx == 0 { 1.0 } else { -1.0 };
                    let ex = nx + sign * dx * *gap_mm;
                    let ey = ny + sign * dy * *gap_mm;
                    let mx = 0.5 * (nx + ex);
                    let my = 0.5 * (ny + ey);
                    push_rotated_rect(
                        &mut boxes,
                        mx,
                        my,
                        dx,
                        dy,
                        -0.5 * *gap_mm - *arm_l_mm,
                        -0.5 * *arm_w_mm,
                        -0.5 * *gap_mm,
                        0.5 * *arm_w_mm,
                        &comp.designator,
                    );
                    push_rotated_rect(
                        &mut boxes,
                        mx,
                        my,
                        dx,
                        dy,
                        0.5 * *gap_mm,
                        -0.5 * *arm_w_mm,
                        0.5 * *gap_mm + *arm_l_mm,
                        0.5 * *arm_w_mm,
                        &comp.designator,
                    );
                    let other_net = cnets[1 - pin_idx];
                    if let std::collections::hash_map::Entry::Vacant(e) = net_pos.entry(other_net) {
                        e.insert((ex, ey));
                        queue.push_back(other_net);
                    }
                }
                ComponentKind::Mstub {
                    w_mm,
                    l_mm,
                    shorted,
                } => {
                    let ex = nx + dx * *l_mm;
                    let ey = ny + dy * *l_mm;
                    push_trace_box(&mut boxes, nx, ny, ex, ey, *w_mm, &comp.designator);
                    if *shorted {
                        vias.push(LayoutVia {
                            x: ex,
                            y: ey,
                            radius: (0.3 * *w_mm).clamp(0.15, 0.45),
                        });
                    }
                }
                ComponentKind::CustomPart { part_id, params } => {
                    if let Some(def) = lib.get(part_id) {
                        let vars = def.build_vars(params, &sch.substrate);
                        let pin_local = def
                            .pins
                            .get(pin_idx)
                            .map(|p| (eval_expr(&p.phys_x, &vars), eval_expr(&p.phys_y, &vars)))
                            .unwrap_or((0.0, 0.0));
                        // Origin such that pin_local maps to (nx, ny)
                        let (rx, ry) = rot_xy(pin_local.0, pin_local.1, dx, dy);
                        let ox = nx - rx;
                        let oy = ny - ry;

                        for g in &def.geometry {
                            match g {
                                PartGeomSpec::CopperRect { x0, y0, x1, y1 } => {
                                    push_rotated_rect(
                                        &mut boxes,
                                        ox,
                                        oy,
                                        dx,
                                        dy,
                                        eval_expr(x0, &vars),
                                        eval_expr(y0, &vars),
                                        eval_expr(x1, &vars),
                                        eval_expr(y1, &vars),
                                        &comp.designator,
                                    );
                                }
                                PartGeomSpec::CopperCutout { x0, y0, x1, y1 } => {
                                    push_rotated_rect(
                                        &mut cutouts,
                                        ox,
                                        oy,
                                        dx,
                                        dy,
                                        eval_expr(x0, &vars),
                                        eval_expr(y0, &vars),
                                        eval_expr(x1, &vars),
                                        eval_expr(y1, &vars),
                                        &comp.designator,
                                    );
                                }
                                PartGeomSpec::Via { x, y, radius } => {
                                    let (vx, vy) =
                                        rot_xy(eval_expr(x, &vars), eval_expr(y, &vars), dx, dy);
                                    vias.push(LayoutVia {
                                        x: ox + vx,
                                        y: oy + vy,
                                        radius: eval_expr(radius, &vars).max(0.05),
                                    });
                                }
                                PartGeomSpec::Box3d {
                                    x0,
                                    y0,
                                    z0,
                                    x1,
                                    y1,
                                    z1,
                                    material,
                                } => {
                                    let (ax, ay) =
                                        rot_xy(eval_expr(x0, &vars), eval_expr(y0, &vars), dx, dy);
                                    let (bx, by) =
                                        rot_xy(eval_expr(x1, &vars), eval_expr(y1, &vars), dx, dy);
                                    let az = eval_expr(z0, &vars);
                                    let bz = eval_expr(z1, &vars);
                                    boxes_3d.push(LayoutBox3d {
                                        start: [ox + ax.min(bx), oy + ay.min(by), az.min(bz)],
                                        stop: [ox + ax.max(bx), oy + ay.max(by), az.max(bz)],
                                        material: material.clone(),
                                        priority: 12,
                                        label: comp.designator.clone(),
                                    });
                                }
                                PartGeomSpec::Cylinder3d {
                                    x0,
                                    y0,
                                    z0,
                                    x1,
                                    y1,
                                    z1,
                                    radius,
                                    material,
                                } => {
                                    let (ax, ay) =
                                        rot_xy(eval_expr(x0, &vars), eval_expr(y0, &vars), dx, dy);
                                    let (bx, by) =
                                        rot_xy(eval_expr(x1, &vars), eval_expr(y1, &vars), dx, dy);
                                    cyls_3d.push(LayoutCyl3d {
                                        start: [ox + ax, oy + ay, eval_expr(z0, &vars)],
                                        stop: [ox + bx, oy + by, eval_expr(z1, &vars)],
                                        radius: eval_expr(radius, &vars).max(0.05),
                                        material: material.clone(),
                                        label: comp.designator.clone(),
                                    });
                                }
                            }
                        }

                        // Propagate physical coordinates to any additional pins on this custom part
                        for (other_pi, pspec) in def.pins.iter().enumerate() {
                            if other_pi == pin_idx || other_pi >= cnets.len() {
                                continue;
                            }
                            let (px_l, py_l) = (
                                eval_expr(&pspec.phys_x, &vars),
                                eval_expr(&pspec.phys_y, &vars),
                            );
                            let (prx, pry) = rot_xy(px_l, py_l, dx, dy);
                            let other_net = cnets[other_pi];
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                net_pos.entry(other_net)
                            {
                                e.insert((ox + prx, oy + pry));
                                queue.push_back(other_net);
                            }
                        }
                    }
                }
                ComponentKind::Mopen { .. } | ComponentKind::Gnd => {}
            }
        }
    }

    ports.sort_by_key(|p| p.id);

    // Compute board bounding box with margin
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for b in &boxes {
        min_x = min_x.min(b.x0.min(b.x1));
        max_x = max_x.max(b.x0.max(b.x1));
        min_y = min_y.min(b.y0.min(b.y1));
        max_y = max_y.max(b.y0.max(b.y1));
    }
    for b in &boxes_3d {
        min_x = min_x.min(b.start[0].min(b.stop[0]));
        max_x = max_x.max(b.start[0].max(b.stop[0]));
        min_y = min_y.min(b.start[1].min(b.stop[1]));
        max_y = max_y.max(b.start[1].max(b.stop[1]));
    }
    for p in &ports {
        min_x = min_x.min(p.x - 1.0);
        max_x = max_x.max(p.x + 1.0);
        min_y = min_y.min(p.y - 1.0);
        max_y = max_y.max(p.y + 1.0);
    }
    if !min_x.is_finite() {
        min_x = -10.0;
        max_x = 10.0;
        min_y = -10.0;
        max_y = 10.0;
    }
    let margin = (sch.substrate.h_mm * 5.0).max(4.0);
    PhysicalLayout {
        boxes,
        cutouts,
        vias,
        boxes_3d,
        cyls_3d,
        ports,
        board_min: [min_x - margin, min_y - margin],
        board_max: [max_x + margin, max_y + margin],
    }
}

#[inline]
fn rot_xy(x: f64, y: f64, dx: f64, dy: f64) -> (f64, f64) {
    (x * dx - y * dy, x * dy + y * dx)
}

#[allow(clippy::too_many_arguments)]
fn push_rotated_rect(
    out: &mut Vec<LayoutBox>,
    ox: f64,
    oy: f64,
    dx: f64,
    dy: f64,
    lx0: f64,
    ly0: f64,
    lx1: f64,
    ly1: f64,
    label: &str,
) {
    let (ax, ay) = rot_xy(lx0, ly0, dx, dy);
    let (bx, by) = rot_xy(lx1, ly1, dx, dy);
    out.push(LayoutBox {
        x0: ox + ax.min(bx),
        y0: oy + ay.min(by),
        x1: ox + ax.max(bx),
        y1: oy + ay.max(by),
        label: label.into(),
    });
}

fn push_trace_box(
    out: &mut Vec<LayoutBox>,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    width: f64,
    label: &str,
) {
    let hw = 0.5 * width.max(0.05);
    let (bx0, by0, bx1, by1) = if (x1 - x0).abs() >= (y1 - y0).abs() {
        (x0.min(x1), y0.min(y1) - hw, x0.max(x1), y0.max(y1) + hw)
    } else {
        (x0.min(x1) - hw, y0.min(y1), x0.max(x1) + hw, y0.max(y1))
    };
    out.push(LayoutBox {
        x0: bx0,
        y0: by0,
        x1: bx1,
        y1: by1,
        label: label.into(),
    });
}

/// Compile a `Schematic` into a clean, self-contained Luau script with graded auto-mesh!
pub fn compile_to_luau(sch: &Schematic) -> (String, PhysicalLayout) {
    compile_to_luau_with_parts(sch, &PartLibrary::default())
}

/// Compile a `Schematic` with custom JSON parts into a self-contained Luau script.
pub fn compile_to_luau_with_parts(sch: &Schematic, lib: &PartLibrary) -> (String, PhysicalLayout) {
    let layout = build_physical_layout_with_parts(sch, lib);
    let sub = &sch.substrate;
    let f_max_hz = sch.sweep.f_stop_ghz.max(1.0) * 1e9;
    let f0_hz = 0.5 * (sch.sweep.f_start_ghz + sch.sweep.f_stop_ghz) * 1e9;
    let fc_hz = (0.5 * (sch.sweep.f_stop_ghz - sch.sweep.f_start_ghz)).max(0.5) * 1e9;

    // Effective conductivity sigma = 2 * pi * f0 * eps0 * eps_r * tan_d
    let sigma_sub = 2.0 * std::f64::consts::PI * f0_hz * gpuems_core::EPS0 * sub.eps_r * sub.tan_d;

    let ml = analyze_mlin(sub, sub.h_mm * 2.0, f_max_hz);
    let max_cell_mm = (ml.lambda_g_mm / 18.0).clamp(0.25, 1.5);
    let air_pad_mm = (ml.lambda_g_mm * 0.35).clamp(6.0, 20.0);

    // Collect key feature coordinates for edge-snapped graded mesh
    let mut x_keys = vec![
        layout.board_min[0] - air_pad_mm,
        layout.board_min[0],
        layout.board_max[0],
        layout.board_max[0] + air_pad_mm,
    ];
    let mut y_keys = vec![
        layout.board_min[1] - air_pad_mm,
        layout.board_min[1],
        layout.board_max[1],
        layout.board_max[1] + air_pad_mm,
    ];
    for b in &layout.boxes {
        x_keys.push(b.x0);
        x_keys.push(b.x1);
        y_keys.push(b.y0);
        y_keys.push(b.y1);
    }
    for p in &layout.ports {
        x_keys.push(p.x);
        y_keys.push(p.y);
    }

    let x_lines = generate_graded_lines(&x_keys, max_cell_mm, 0.12);
    let y_lines = generate_graded_lines(&y_keys, max_cell_mm, 0.12);

    // Z mesh: air below, 4 cells inside substrate [0..h], air above
    let mut z_keys = vec![-air_pad_mm * 0.6, 0.0, sub.h_mm, sub.h_mm + air_pad_mm];
    for s in 1..4 {
        z_keys.push(sub.h_mm * (s as f64 / 4.0));
    }
    let z_lines = generate_graded_lines(&z_keys, max_cell_mm * 1.2, (sub.h_mm / 4.0).min(0.15));

    let mut s = String::with_capacity(4096);
    let _ = writeln!(s, "-- Auto-generated from GPUEMS Schematic '{}'", sch.name);
    let _ = writeln!(
        s,
        "-- Substrate: {} (eps_r={:.3}, h={:.3} mm, tan_d={:.4}) | Grid: {}x{}x{}",
        sub.name,
        sub.eps_r,
        sub.h_mm,
        sub.tan_d,
        x_lines.len(),
        y_lines.len(),
        z_lines.len()
    );
    let _ = writeln!(s);
    let _ = writeln!(s, "ems.name({:?})", sch.name);
    let _ = writeln!(s);
    let _ = writeln!(s, "ems.grid({{");
    let _ = writeln!(s, "    unit = 1e-3, -- millimeters");
    let _ = writeln!(s, "    x = {{ {} }},", format_coords(&x_lines));
    let _ = writeln!(s, "    y = {{ {} }},", format_coords(&y_lines));
    let _ = writeln!(s, "    z = {{ {} }},", format_coords(&z_lines));
    let _ = writeln!(s, "}})");
    let _ = writeln!(s);
    let _ = writeln!(s, "ems.boundaries({{");
    let _ = writeln!(s, "    xmin = \"cpml\", xmax = \"cpml\",");
    let _ = writeln!(s, "    ymin = \"cpml\", ymax = \"cpml\",");
    let _ = writeln!(s, "    zmin = \"cpml\", zmax = \"cpml\",");
    let _ = writeln!(s, "    pml_cells = 8,");
    let _ = writeln!(s, "}})");
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "ems.material(\"substrate\", {{ eps_r = {:.4}, sigma = {:.6e}, color = {{ 0.22, 0.58, 0.34, 0.55 }} }})",
        sub.eps_r, sigma_sub
    );
    let _ = writeln!(
        s,
        "ems.material(\"copper\", {{ pec = true, color = {{ 1.0, 0.67, 0.25, 0.95 }} }})"
    );
    let _ = writeln!(s);
    let _ = writeln!(s, "-- Substrate & Copper Ground Plane");
    let _ = writeln!(
        s,
        "ems.box(\"substrate\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, {:.4} }}, priority = 1 }})",
        layout.board_min[0],
        layout.board_min[1],
        layout.board_max[0],
        layout.board_max[1],
        sub.h_mm
    );
    let _ = writeln!(
        s,
        "ems.box(\"copper\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, 0.0 }}, priority = 10 }})",
        layout.board_min[0], layout.board_min[1], layout.board_max[0], layout.board_max[1]
    );
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "-- Top Copper Microstrip Traces ({} boxes)",
        layout.boxes.len()
    );
    let _ = writeln!(s, "local h = {:.4}", sub.h_mm);
    for b in &layout.boxes {
        let _ = writeln!(
            s,
            "ems.box(\"copper\", {{ start = {{ {:.4}, {:.4}, h }}, stop = {{ {:.4}, {:.4}, h }}, priority = 10 }}) -- {}",
            b.x0, b.y0, b.x1, b.y1, b.label
        );
    }

    if !layout.cutouts.is_empty() {
        let _ = writeln!(s);
        let _ = writeln!(s, "-- Copper Cutouts / Slots");
        for c in &layout.cutouts {
            let _ = writeln!(
                s,
                "ems.box(\"substrate\", {{ start = {{ {:.4}, {:.4}, h }}, stop = {{ {:.4}, {:.4}, h }}, priority = 15 }}) -- cutout {}",
                c.x0, c.y0, c.x1, c.y1, c.label
            );
        }
    }

    if !layout.boxes_3d.is_empty() || !layout.cyls_3d.is_empty() {
        let _ = writeln!(s);
        let _ = writeln!(s, "-- Custom 3D Part Primitives");
        for b in &layout.boxes_3d {
            let mat = if b.material == "substrate" {
                "substrate"
            } else {
                "copper"
            };
            let _ = writeln!(
                s,
                "ems.box({:?}, {{ start = {{ {:.4}, {:.4}, {:.4} }}, stop = {{ {:.4}, {:.4}, {:.4} }}, priority = {} }}) -- {}",
                mat,
                b.start[0],
                b.start[1],
                b.start[2],
                b.stop[0],
                b.stop[1],
                b.stop[2],
                b.priority,
                b.label
            );
        }
        for c in &layout.cyls_3d {
            let mat = if c.material == "substrate" {
                "substrate"
            } else {
                "copper"
            };
            let _ = writeln!(
                s,
                "ems.cylinder({:?}, {{ start = {{ {:.4}, {:.4}, {:.4} }}, stop = {{ {:.4}, {:.4}, {:.4} }}, radius = {:.4}, priority = 12 }}) -- {}",
                mat,
                c.start[0],
                c.start[1],
                c.start[2],
                c.stop[0],
                c.stop[1],
                c.stop[2],
                c.radius,
                c.label
            );
        }
    }

    if !layout.vias.is_empty() {
        let _ = writeln!(s);
        let _ = writeln!(s, "-- Ground Vias");
        for v in &layout.vias {
            let _ = writeln!(
                s,
                "ems.cylinder(\"copper\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, h }}, radius = {:.4}, priority = 12 }})",
                v.x, v.y, v.x, v.y, v.radius
            );
        }
    }

    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "ems.excite_gaussian({{ f0 = {:.6e}, fc = {:.6e} }})",
        f0_hz, fc_hz
    );
    let _ = writeln!(s);
    let _ = writeln!(s, "-- Lumped Ports");
    for p in &layout.ports {
        let _ = writeln!(
            s,
            "ems.lumped_port({{ id = {}, r = {:.2}, axis = \"z\", start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, h }}, excite = {}, amplitude = {} }})",
            p.id,
            p.z0,
            p.x,
            p.y,
            p.x,
            p.y,
            p.excite,
            if p.excite { "1.0" } else { "0.0" }
        );
    }

    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "ems.nf2ff({{ freqs = {{ {:.6e} }}, margin = 2 }})",
        f0_hz
    );
    let _ = writeln!(s, "ems.sim({{ max_steps = 8000, end_energy_db = -40.0 }})");
    let _ = writeln!(
        s,
        "print(\"Compiled schematic '{}' ({} traces, {} ports)\")",
        sch.name,
        layout.boxes.len(),
        layout.ports.len()
    );

    (s, layout)
}

fn generate_graded_lines(raw_keys: &[f64], max_step: f64, min_merge: f64) -> Vec<f64> {
    let mut keys = raw_keys.to_vec();
    keys.sort_by(|a, b| a.total_cmp(b));
    let mut dedup: Vec<f64> = Vec::with_capacity(keys.len());
    for k in keys {
        if dedup
            .last()
            .is_none_or(|&prev| (k - prev).abs() >= min_merge)
        {
            dedup.push(k);
        }
    }
    if dedup.len() < 2 {
        return vec![-10.0, -5.0, 0.0, 5.0, 10.0];
    }

    let mut out = vec![dedup[0]];
    for pair in dedup.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let span = b - a;
        let n = (span / max_step).ceil().max(1.0) as usize;
        for i in 1..=n {
            out.push(a + span * (i as f64 / n as f64));
        }
    }
    // Ensure at least 20 lines so CPML-8 fits safely
    while out.len() < 22 {
        let mut refined = Vec::with_capacity(out.len() * 2);
        for w in out.windows(2) {
            refined.push(w[0]);
            refined.push(0.5 * (w[0] + w[1]));
        }
        refined.push(*out.last().unwrap());
        out = refined;
    }
    out
}

fn format_coords(lines: &[f64]) -> String {
    let mut s = String::with_capacity(lines.len() * 9);
    for (i, &v) in lines.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{v:.3}");
    }
    s
}
