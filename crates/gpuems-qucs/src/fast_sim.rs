//! Ultra-fast (< 2 ms) analytical multi-port RF MNA / Y-matrix S-parameter solver.

use std::collections::HashMap;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use gpuems_openems::SParamMatrix;

use crate::microstrip::{
    analyze_mcoupled, analyze_mlin, mbend_parasitics, mgap_caps, mopen_fringing_cap,
    mvia_inductance_h,
};
use crate::schema::{ComponentKind, Schematic};

/// Lightweight complex number (`f64`) keeping `gpuems-qucs` zero-bloat and fast.
#[derive(Debug, Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn inv(self) -> Self {
        let d = self.norm_sq().max(1e-30);
        Self::new(self.re / d, -self.im / d)
    }

    #[inline]
    fn exp(self) -> Self {
        let r = self.re.exp();
        Self::new(r * self.im.cos(), r * self.im.sin())
    }

    #[inline]
    fn sinh(self) -> Self {
        let ep = self.exp();
        let em = (-self).exp();
        Self::new(0.5 * (ep.re - em.re), 0.5 * (ep.im - em.im))
    }

    #[inline]
    fn cosh(self) -> Self {
        let ep = self.exp();
        let em = (-self).exp();
        Self::new(0.5 * (ep.re + em.re), 0.5 * (ep.im + em.im))
    }
}

impl Add for C64 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}
impl AddAssign for C64 {
    fn add_assign(&mut self, o: Self) {
        self.re += o.re;
        self.im += o.im;
    }
}
impl Sub for C64 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}
impl SubAssign for C64 {
    fn sub_assign(&mut self, o: Self) {
        self.re -= o.re;
        self.im -= o.im;
    }
}
impl Neg for C64 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}
impl Mul for C64 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Div for C64 {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, o: Self) -> Self {
        self * o.inv()
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            self.parent[x] = self.find(self.parent[x]);
        }
        self.parent[x]
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Evaluate the full multi-port analytical S-parameter matrix of a `Schematic` in < 2 ms.
pub fn simulate_fast(sch: &Schematic) -> SParamMatrix {
    // 1. Collect all unique grid coordinates referenced by pins and wires.
    let mut pt_id: HashMap<(i32, i32), usize> = HashMap::new();
    let mut get_pt = |p: (i32, i32)| -> usize {
        let next = pt_id.len();
        *pt_id.entry(p).or_insert(next)
    };

    let mut comp_pin_ids: Vec<Vec<usize>> = Vec::with_capacity(sch.components.len());
    for comp in &sch.components {
        let pins = comp.pin_positions().into_iter().map(&mut get_pt).collect();
        comp_pin_ids.push(pins);
    }
    let wire_pairs: Vec<(usize, usize)> = sch
        .wires
        .iter()
        .map(|w| (get_pt((w.x1, w.y1)), get_pt((w.x2, w.y2))))
        .collect();

    // Also split wires that touch intermediate pins (T-junctions on schematic canvas)
    let mut uf = UnionFind::new(pt_id.len().max(1));
    for &(a, b) in &wire_pairs {
        uf.union(a, b);
    }
    for w in &sch.wires {
        let p_start = pt_id[&(w.x1, w.y1)];
        let (x_lo, x_hi) = (w.x1.min(w.x2), w.x1.max(w.x2));
        let (y_lo, y_hi) = (w.y1.min(w.y2), w.y1.max(w.y2));
        for (&(px, py), &pid) in &pt_id {
            let on_horiz = w.y1 == w.y2 && py == w.y1 && px >= x_lo && px <= x_hi;
            let on_vert = w.x1 == w.x2 && px == w.x1 && py >= y_lo && py <= y_hi;
            if on_horiz || on_vert {
                uf.union(p_start, pid);
            }
        }
    }

    // Identify ground roots
    let mut gnd_roots = Vec::new();
    for (ci, comp) in sch.components.iter().enumerate() {
        if matches!(comp.kind, ComponentKind::Gnd) {
            gnd_roots.push(uf.find(comp_pin_ids[ci][0]));
        }
    }

    // Assign compact node indices `1..=num_nodes` (0 = ground)
    let mut root_to_node: HashMap<usize, usize> = HashMap::new();
    let mut num_nodes = 0usize;
    for p in 0..pt_id.len() {
        let r = uf.find(p);
        if gnd_roots.contains(&r) {
            root_to_node.insert(r, 0);
        } else {
            root_to_node.entry(r).or_insert_with(|| {
                num_nodes += 1;
                num_nodes
            });
        }
    }

    let comp_nodes: Vec<Vec<usize>> = comp_pin_ids
        .iter()
        .map(|pins| pins.iter().map(|&p| root_to_node[&uf.find(p)]).collect())
        .collect();

    // Collect ordered RF ports
    let mut ports: Vec<(u32, usize, f64)> = Vec::new();
    for (ci, comp) in sch.components.iter().enumerate() {
        if let ComponentKind::Port { port_num, z0, .. } = comp.kind {
            ports.push((port_num, comp_nodes[ci][0], z0.max(1.0)));
        }
    }
    ports.sort_by_key(|&(num, _, _)| num);

    let n_pts = sch.sweep.num_points.max(2);
    let f0 = sch.sweep.f_start_ghz.max(0.01) * 1e9;
    let f1 = sch.sweep.f_stop_ghz.max(sch.sweep.f_start_ghz + 0.01) * 1e9;
    let df = (f1 - f0) / (n_pts - 1) as f64;
    let freqs: Vec<f64> = (0..n_pts).map(|i| f0 + df * i as f64).collect();

    let n_ports = ports.len();
    let r0 = ports.first().map_or(50.0, |p| p.2);
    let mut mat = SParamMatrix::empty(n_ports.max(1), r0, freqs.clone());
    if n_ports == 0 || num_nodes == 0 {
        return mat;
    }

    // 2. Sweep frequencies and solve Y * V = I via dense LU
    for (fi, &freq) in freqs.iter().enumerate() {
        let omega = 2.0 * std::f64::consts::PI * freq;
        let mut y = vec![C64::ZERO; num_nodes * num_nodes];

        // Tiny Gmin for numerical stability on floating nodes
        for k in 0..num_nodes {
            y[k * num_nodes + k] += C64::new(1e-12, 0.0);
        }

        // Stamp port reference conductances Gp = 1/Z0
        for &(_, node, z0) in &ports {
            stamp_shunt(&mut y, num_nodes, node, C64::new(1.0 / z0, 0.0));
        }

        // Stamp all schematic components
        for (ci, comp) in sch.components.iter().enumerate() {
            let ns = &comp_nodes[ci];
            match comp.kind {
                ComponentKind::Mlin { w_mm, l_mm } => {
                    let p = analyze_mlin(&sch.substrate, w_mm, freq);
                    stamp_tline(
                        &mut y,
                        num_nodes,
                        ns[0],
                        ns[1],
                        p.z0,
                        p.alpha_np_m,
                        p.beta_rad_m,
                        l_mm * 1e-3,
                    );
                }
                ComponentKind::Mtee {
                    w1_mm,
                    w2_mm,
                    w3_mm,
                } => {
                    let w_avg = (w1_mm + w2_mm + w3_mm) / 3.0;
                    let (l_b, c_b) = mbend_parasitics(&sch.substrate, w_avg, 0.35);
                    let y_arm = C64::new(0.0, omega * l_b.max(1e-13)).inv();
                    // Tie pins through tiny junction inductance + shunt capacitance
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], y_arm);
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[2], y_arm);
                    stamp_two_port_series(&mut y, num_nodes, ns[1], ns[2], y_arm);
                    stamp_shunt(&mut y, num_nodes, ns[0], C64::new(0.0, omega * c_b));
                }
                ComponentKind::Mcross {
                    w1_mm,
                    w2_mm,
                    w3_mm,
                    w4_mm,
                } => {
                    let w_avg = 0.25 * (w1_mm + w2_mm + w3_mm + w4_mm);
                    let (l_b, c_b) = mbend_parasitics(&sch.substrate, w_avg, 0.25);
                    let y_arm = C64::new(0.0, omega * l_b.max(1e-13)).inv();
                    for a in 0..4 {
                        for b in (a + 1)..4 {
                            stamp_two_port_series(&mut y, num_nodes, ns[a], ns[b], y_arm);
                        }
                    }
                    stamp_shunt(&mut y, num_nodes, ns[0], C64::new(0.0, omega * c_b * 1.4));
                }
                ComponentKind::Mbend { w_mm } => {
                    let (l_b, c_b) = mbend_parasitics(&sch.substrate, w_mm, 0.0);
                    let y_s = C64::new(0.0, omega * l_b.max(1e-13)).inv();
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], y_s);
                    stamp_shunt(&mut y, num_nodes, ns[0], C64::new(0.0, 0.5 * omega * c_b));
                    stamp_shunt(&mut y, num_nodes, ns[1], C64::new(0.0, 0.5 * omega * c_b));
                }
                ComponentKind::Mmbend { w_mm, miter } => {
                    let (l_b, c_b) = mbend_parasitics(&sch.substrate, w_mm, miter);
                    let y_s = C64::new(0.0, omega * l_b.max(1e-13)).inv();
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], y_s);
                    stamp_shunt(&mut y, num_nodes, ns[0], C64::new(0.0, 0.5 * omega * c_b));
                    stamp_shunt(&mut y, num_nodes, ns[1], C64::new(0.0, 0.5 * omega * c_b));
                }
                ComponentKind::Mstep { w1_mm, w2_mm } => {
                    let ratio = (w1_mm.max(w2_mm) / w1_mm.min(w2_mm).max(0.01) - 1.0).max(0.0);
                    let (l_b, c_b) = mbend_parasitics(&sch.substrate, 0.5 * (w1_mm + w2_mm), 0.5);
                    let y_s = C64::new(0.0, omega * (l_b * 0.25 * (1.0 + ratio)).max(1e-14)).inv();
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], y_s);
                    stamp_shunt(
                        &mut y,
                        num_nodes,
                        ns[0],
                        C64::new(0.0, omega * c_b * 0.4 * ratio),
                    );
                }
                ComponentKind::Mcoupled { w_mm, s_mm, l_mm } => {
                    let (ev, od) = analyze_mcoupled(&sch.substrate, w_mm, s_mm, freq);
                    stamp_coupled_tline(
                        &mut y,
                        num_nodes,
                        [ns[0], ns[1], ns[2], ns[3]],
                        ev,
                        od,
                        l_mm * 1e-3,
                    );
                }
                ComponentKind::Mgap { w1_mm, w2_mm, s_mm } => {
                    let (cg, cp) = mgap_caps(&sch.substrate, 0.5 * (w1_mm + w2_mm), s_mm);
                    stamp_two_port_series(
                        &mut y,
                        num_nodes,
                        ns[0],
                        ns[1],
                        C64::new(0.0, omega * cg),
                    );
                    stamp_shunt(&mut y, num_nodes, ns[0], C64::new(0.0, omega * cp));
                    stamp_shunt(&mut y, num_nodes, ns[1], C64::new(0.0, omega * cp));
                }
                ComponentKind::Mvia { d_mm } => {
                    let l_via = mvia_inductance_h(&sch.substrate, d_mm).max(1e-13);
                    stamp_shunt(
                        &mut y,
                        num_nodes,
                        ns[0],
                        C64::new(0.02, omega * l_via).inv(),
                    );
                }
                ComponentKind::Mopen { w_mm } => {
                    let c_open = mopen_fringing_cap(&sch.substrate, w_mm, freq);
                    stamp_shunt(&mut y, num_nodes, ns[0], C64::new(0.0, omega * c_open));
                }
                ComponentKind::Resistor { ohms } => {
                    let g = 1.0 / ohms.max(1e-6);
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], C64::new(g, 0.0));
                }
                ComponentKind::Inductor { nh } => {
                    let z = C64::new(1e-4, omega * (nh * 1e-9).max(1e-15));
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], z.inv());
                }
                ComponentKind::Capacitor { pf } => {
                    let yc = C64::new(0.0, omega * (pf * 1e-12).max(1e-18));
                    stamp_two_port_series(&mut y, num_nodes, ns[0], ns[1], yc);
                }
                ComponentKind::Port { .. } | ComponentKind::Gnd => {}
            }
        }

        // Factorize Y once, then solve for each port excitation j
        let Some((lu, piv)) = lu_factorize(&y, num_nodes) else {
            continue;
        };

        for (col, &(_, p_node, z0_j)) in ports.iter().enumerate() {
            let mut rhs = vec![C64::ZERO; num_nodes];
            if p_node > 0 {
                rhs[p_node - 1] = C64::new(2.0 / z0_j.sqrt(), 0.0);
            }
            let v = lu_solve(&lu, &piv, &rhs, num_nodes);

            for (row, &(_, r_node, z0_i)) in ports.iter().enumerate() {
                let vi = if r_node > 0 { v[r_node - 1] } else { C64::ZERO };
                let s_re = vi.re / z0_i.sqrt() - if row == col { 1.0 } else { 0.0 };
                let s_im = vi.im / z0_i.sqrt();
                mat.set(fi, row, col, (s_re, s_im));
            }
        }
    }

    mat
}

fn stamp_shunt(y: &mut [C64], n: usize, node: usize, val: C64) {
    if node > 0 {
        y[(node - 1) * n + (node - 1)] += val;
    }
}

fn stamp_two_port_series(y: &mut [C64], n: usize, a: usize, b: usize, val: C64) {
    if a > 0 {
        y[(a - 1) * n + (a - 1)] += val;
    }
    if b > 0 {
        y[(b - 1) * n + (b - 1)] += val;
    }
    if a > 0 && b > 0 {
        y[(a - 1) * n + (b - 1)] -= val;
        y[(b - 1) * n + (a - 1)] -= val;
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_tline(
    y: &mut [C64],
    n: usize,
    a: usize,
    b: usize,
    z0: f64,
    alpha: f64,
    beta: f64,
    len_m: f64,
) {
    let gl = C64::new(alpha * len_m, beta * len_m);
    let sh = gl.sinh();
    let ch = gl.cosh();
    if sh.norm_sq() < 1e-24 {
        stamp_two_port_series(y, n, a, b, C64::new(1e4, 0.0));
        return;
    }
    let y0 = C64::new(1.0 / z0.max(1e-4), 0.0);
    let y11 = y0 * (ch / sh);
    let y12 = -(y0 / sh);
    if a > 0 {
        y[(a - 1) * n + (a - 1)] += y11;
    }
    if b > 0 {
        y[(b - 1) * n + (b - 1)] += y11;
    }
    if a > 0 && b > 0 {
        y[(a - 1) * n + (b - 1)] += y12;
        y[(b - 1) * n + (a - 1)] += y12;
    }
}

fn stamp_coupled_tline(
    y: &mut [C64],
    n: usize,
    nodes: [usize; 4], // [in1, out1, in2, out2]
    ev: crate::microstrip::MicrostripParams,
    od: crate::microstrip::MicrostripParams,
    len_m: f64,
) {
    let tline_y = |p: crate::microstrip::MicrostripParams| -> (C64, C64) {
        let gl = C64::new(p.alpha_np_m * len_m, p.beta_rad_m * len_m);
        let sh = gl.sinh();
        let ch = gl.cosh();
        if sh.norm_sq() < 1e-24 {
            return (C64::new(1e3, 0.0), C64::new(-1e3, 0.0));
        }
        let y0 = C64::new(1.0 / p.z0.max(1e-4), 0.0);
        (y0 * (ch / sh), -(y0 / sh))
    };
    let (ye11, ye12) = tline_y(ev);
    let (yo11, yo12) = tline_y(od);

    let half = C64::new(0.5, 0.0);
    let ys = (ye11 + yo11) * half; // self (in1-in1, out1-out1, in2-in2, out2-out2)
    let yt = (ye12 + yo12) * half; // thru (in1-out1, in2-out2)
    let yc = (ye11 - yo11) * half; // near-end coupled (in1-in2, out1-out2)
    let yf = (ye12 - yo12) * half; // far-end coupled (in1-out2, out1-in2)

    let mat4 = [
        [ys, yt, yc, yf],
        [yt, ys, yf, yc],
        [yc, yf, ys, yt],
        [yf, yc, yt, ys],
    ];
    for r in 0..4 {
        for c in 0..4 {
            let nr = nodes[r];
            let nc = nodes[c];
            if nr > 0 && nc > 0 {
                y[(nr - 1) * n + (nc - 1)] += mat4[r][c];
            }
        }
    }
}

fn lu_factorize(a: &[C64], n: usize) -> Option<(Vec<C64>, Vec<usize>)> {
    let mut lu = a.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut best_row = k;
        let mut best_val = lu[k * n + k].norm_sq();
        for r in (k + 1)..n {
            let v = lu[r * n + k].norm_sq();
            if v > best_val {
                best_val = v;
                best_row = r;
            }
        }
        if best_val < 1e-30 {
            return None;
        }
        if best_row != k {
            piv.swap(k, best_row);
            for c in 0..n {
                lu.swap(k * n + c, best_row * n + c);
            }
        }
        let diag = lu[k * n + k];
        for r in (k + 1)..n {
            let factor = lu[r * n + k] / diag;
            lu[r * n + k] = factor;
            for c in (k + 1)..n {
                let sub = factor * lu[k * n + c];
                lu[r * n + c] -= sub;
            }
        }
    }
    Some((lu, piv))
}

fn lu_solve(lu: &[C64], piv: &[usize], rhs: &[C64], n: usize) -> Vec<C64> {
    let mut x = vec![C64::ZERO; n];
    for i in 0..n {
        x[i] = rhs[piv[i]];
    }
    // Forward substitution L y = P b
    for i in 0..n {
        for j in 0..i {
            let sub = lu[i * n + j] * x[j];
            x[i] -= sub;
        }
    }
    // Back substitution U x = y
    for i in (0..n).rev() {
        for j in (i + 1)..n {
            let sub = lu[i * n + j] * x[j];
            x[i] -= sub;
        }
        x[i] = x[i] / lu[i * n + i];
    }
    x
}
