//! Manufacturable 2D Pixel / Free-Form Planar Antenna Genome with automatic DRC repair,
//! 2D rectangular block crossover, merged-box Luau codegen, and Gerber/KiCad compatibility.

use std::collections::VecDeque;
use std::fmt::Write as _;

use gpuems_core::C0;
use serde::{Deserialize, Serialize};

use crate::rng::DetRng;

/// Spatial symmetry enforced on the evolved copper footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryMode {
    /// Mirror across the feed centerline `X = 0` (ideal for clean linear broadside beams).
    MirrorX,
    /// Four-way quadrant symmetry (`X` and `Y`).
    FourWay,
    /// Unrestricted asymmetric copper (for circular polarization or skewed beams).
    None,
}

impl SymmetryMode {
    pub const ALL: [Self; 3] = [Self::MirrorX, Self::FourWay, Self::None];

    pub fn label(self) -> &'static str {
        match self {
            Self::MirrorX => "Mirror-X",
            Self::FourWay => "4-Way",
            Self::None => "Asymmetric",
        }
    }
}

/// High-level PCB substrate, canvas, and feed specification for Auto-Build Pixel Evolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PixelAntennaSpec {
    pub name: String,
    pub f0_ghz: f64,
    pub f_bw_ghz: f64,
    pub eps_r: f64,
    pub h_mm: f64,
    pub tan_d: f64,
    pub z0_ohm: f64,
    /// Copper evolution canvas width along X [mm].
    pub canvas_w_mm: f64,
    /// Copper evolution canvas length along Y [mm].
    pub canvas_h_mm: f64,
    /// Number of pixel columns along X (recommended 10..=20).
    pub nx: usize,
    /// Number of pixel rows along Y (recommended 10..=20).
    pub ny: usize,
    /// Microstrip feed stub length below the canvas [mm].
    pub feed_len_mm: f64,
    /// Ground plane & substrate margin around the copper canvas [mm].
    pub board_margin_mm: f64,
    pub symmetry: SymmetryMode,
    /// When `false`, BFS prunes disconnected copper islands; when `true`, parasitic directors are kept.
    pub allow_parasitics: bool,
}

impl Default for PixelAntennaSpec {
    fn default() -> Self {
        Self::for_frequency(5.8, 3.0, 0.76)
    }
}

impl PixelAntennaSpec {
    /// Auto-size a sensible planar copper evolution canvas (`~0.75 lambda_eff`) for `f0_ghz`.
    pub fn for_frequency(f0_ghz: f64, eps_r: f64, h_mm: f64) -> Self {
        let f0 = f0_ghz.max(0.3) * 1e9;
        let er = eps_r.max(1.0);
        let lambda_g_mm = (C0 / (f0 * (0.5 * (er + 1.0)).sqrt())) * 1e3;
        let w = ((lambda_g_mm * 0.56) * 2.0).round() / 2.0;
        let l = ((lambda_g_mm * 0.50) * 2.0).round() / 2.0;
        Self {
            name: format!("Evolved {f0_ghz:.2} GHz Planar Antenna"),
            f0_ghz,
            f_bw_ghz: (f0_ghz * 0.25).max(0.4),
            eps_r: er,
            h_mm: h_mm.max(0.1),
            tan_d: 0.0018,
            z0_ohm: 50.0,
            canvas_w_mm: w.clamp(6.0, 140.0),
            canvas_h_mm: l.clamp(6.0, 140.0),
            nx: 14,
            ny: 14,
            feed_len_mm: (h_mm * 6.0).clamp(3.0, 10.0),
            board_margin_mm: (lambda_g_mm * 0.22).clamp(4.0, 20.0),
            symmetry: SymmetryMode::MirrorX,
            allow_parasitics: false,
        }
    }

    /// Hammerstad approximation for `z0_ohm` microstrip feed trace width [mm].
    pub fn feed_width_mm(&self) -> f64 {
        let er = self.eps_r.max(1.0);
        let z0 = self.z0_ohm.clamp(15.0, 150.0);
        let a =
            z0 / 60.0 * ((er + 1.0) / 2.0).sqrt() + (er - 1.0) / (er + 1.0) * (0.23 + 0.11 / er);
        let b = 377.0 * std::f64::consts::PI / (2.0 * z0 * er.sqrt());
        let w_over_h = if a > 1.52 {
            let e_a = a.exp();
            8.0 * e_a / (e_a * e_a - 2.0)
        } else {
            (2.0 / std::f64::consts::PI)
                * (b - 1.0 - (2.0 * b - 1.0).ln()
                    + (er - 1.0) / (2.0 * er) * ((b - 1.0).ln() + 0.39 - 0.61 / er))
        };
        (w_over_h * self.h_mm).clamp(0.25, self.canvas_w_mm * 0.35)
    }

    pub fn pixel_size_mm(&self) -> (f64, f64) {
        (
            self.canvas_w_mm / self.nx.max(2) as f64,
            self.canvas_h_mm / self.ny.max(2) as f64,
        )
    }
}

/// Binary `nx x ny` copper pixel grid representing a planar PCB antenna radiator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelGenome {
    pub nx: usize,
    pub ny: usize,
    /// Row-major `iy * nx + ix` (`iy = 0` is the feed edge `y = 0`).
    pub cells: Vec<bool>,
}

impl PixelGenome {
    pub fn empty(nx: usize, ny: usize) -> Self {
        Self {
            nx,
            ny,
            cells: vec![false; nx * ny],
        }
    }

    #[inline]
    pub fn get(&self, ix: usize, iy: usize) -> bool {
        if ix < self.nx && iy < self.ny {
            self.cells[iy * self.nx + ix]
        } else {
            false
        }
    }

    #[inline]
    pub fn set(&mut self, ix: usize, iy: usize, v: bool) {
        if ix < self.nx && iy < self.ny {
            self.cells[iy * self.nx + ix] = v;
        }
    }

    /// Generate a diverse, physics-seeded initial population (patches, inset patches, U-slots,
    /// meanders, bowties, and coherent random blocks) so Generation 0 already radiates well.
    pub fn seed_population(
        spec: &PixelAntennaSpec,
        pop_size: usize,
        rng: &mut DetRng,
    ) -> Vec<Self> {
        let mut pop = Vec::with_capacity(pop_size);
        let nx = spec.nx.max(4);
        let ny = spec.ny.max(4);

        // 0: Classic centered rectangular patch (~70% canvas)
        let mut g0 = Self::empty(nx, ny);
        g0.fill_rect(nx / 6, 0, nx - nx / 6, (ny * 3) / 4, true);
        g0.repair_drc(spec);
        pop.push(g0);

        // 1: Inset-notched patch (classic 50 Ohm inset cavity)
        if pop.len() < pop_size {
            let mut g = Self::empty(nx, ny);
            g.fill_rect(1, 0, nx - 1, (ny * 3) / 4, true);
            let mid = nx / 2;
            let notch_h = (ny / 3).max(2);
            if mid >= 2 && mid + 1 < nx {
                g.fill_rect(mid - 2, 0, mid - 1, notch_h, false);
                g.fill_rect(mid + 1, 0, mid + 2, notch_h, false);
            }
            g.repair_drc(spec);
            pop.push(g);
        }

        // 2: U-slot wideband patch
        if pop.len() < pop_size {
            let mut g = Self::empty(nx, ny);
            g.fill_rect(1, 0, nx - 1, (ny * 5) / 6, true);
            if nx >= 8 && ny >= 8 {
                g.fill_rect(2, 2, nx - 2, 3, false);
                g.fill_rect(2, 2, 3, ny / 2 + 1, false);
                g.fill_rect(nx - 3, 2, nx - 2, ny / 2 + 1, false);
            }
            g.repair_drc(spec);
            pop.push(g);
        }

        // 3: Stepped / bowtie radiator
        if pop.len() < pop_size {
            let mut g = Self::empty(nx, ny);
            for iy in 0..ny {
                let half = ((iy * (nx / 2)) / ny.max(1)).max(1);
                let cx = nx / 2;
                g.fill_rect(
                    cx.saturating_sub(half),
                    iy,
                    (cx + half).min(nx),
                    iy + 1,
                    true,
                );
            }
            g.repair_drc(spec);
            pop.push(g);
        }

        // Remaining: coherent random multi-rectangle assemblies
        while pop.len() < pop_size {
            let mut g = Self::empty(nx, ny);
            let n_blocks = rng.gen_range_usize(3, 8);
            for _ in 0..n_blocks {
                let x0 = rng.gen_range_usize(0, nx);
                let x1 = rng.gen_range_usize(x0 + 1, (x0 + nx / 2 + 2).min(nx + 1));
                let y0 = rng.gen_range_usize(0, ny);
                let y1 = rng.gen_range_usize(y0 + 1, (y0 + ny / 2 + 2).min(ny + 1));
                let val = rng.gen_bool(0.75);
                g.fill_rect(x0, y0, x1, y1, val);
            }
            g.repair_drc(spec);
            pop.push(g);
        }
        pop
    }

    pub fn fill_rect(&mut self, x0: usize, y0: usize, x1: usize, y1: usize, val: bool) {
        let x1 = x1.min(self.nx);
        let y1 = y1.min(self.ny);
        for iy in y0..y1 {
            for ix in x0..x1 {
                self.set(ix, iy, val);
            }
        }
    }

    /// Enforce symmetry, feed anchor attachment, checkerboard pinch-point removal, and
    /// BFS 4-connectivity (pruning floating unetchable islands unless `allow_parasitics`).
    pub fn repair_drc(&mut self, spec: &PixelAntennaSpec) {
        self.apply_symmetry(spec.symmetry);

        // Anchor bottom-center pixels to the microstrip feed
        let mid = self.nx / 2;
        if self.nx.is_multiple_of(2) && mid > 0 {
            self.set(mid - 1, 0, true);
            self.set(mid, 0, true);
        } else {
            self.set(mid, 0, true);
        }

        // Fix diagonal checkerboard point-touches (`1,0 / 0,1` or `0,1 / 1,0`) by bridging
        for _ in 0..2 {
            for iy in 0..self.ny.saturating_sub(1) {
                for ix in 0..self.nx.saturating_sub(1) {
                    let a = self.get(ix, iy);
                    let b = self.get(ix + 1, iy);
                    let c = self.get(ix, iy + 1);
                    let d = self.get(ix + 1, iy + 1);
                    if a && d && !b && !c {
                        self.set(ix + 1, iy, true);
                    } else if b && c && !a && !d {
                        self.set(ix, iy, true);
                    }
                }
            }
            self.apply_symmetry(spec.symmetry);
        }

        // BFS 4-connectivity filter from feed anchor
        if !spec.allow_parasitics {
            let mut visited = vec![false; self.nx * self.ny];
            let mut q = VecDeque::new();
            let anchors = if self.nx.is_multiple_of(2) && mid > 0 {
                vec![(mid - 1, 0), (mid, 0)]
            } else {
                vec![(mid, 0)]
            };
            for (ax, ay) in anchors {
                if self.get(ax, ay) {
                    let idx = ay * self.nx + ax;
                    if !visited[idx] {
                        visited[idx] = true;
                        q.push_back((ax, ay));
                    }
                }
            }
            while let Some((x, y)) = q.pop_front() {
                let neighbors = [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ];
                for (nx_i, ny_i) in neighbors {
                    if nx_i < self.nx && ny_i < self.ny && self.get(nx_i, ny_i) {
                        let idx = ny_i * self.nx + nx_i;
                        if !visited[idx] {
                            visited[idx] = true;
                            q.push_back((nx_i, ny_i));
                        }
                    }
                }
            }
            for (cell, &vis) in self.cells.iter_mut().zip(visited.iter()) {
                if *cell && !vis {
                    *cell = false;
                }
            }
            self.apply_symmetry(spec.symmetry);
        }
    }

    fn apply_symmetry(&mut self, sym: SymmetryMode) {
        match sym {
            SymmetryMode::None => {}
            SymmetryMode::MirrorX => {
                for iy in 0..self.ny {
                    for ix in 0..self.nx / 2 {
                        let v = self.get(ix, iy);
                        self.set(self.nx - 1 - ix, iy, v);
                    }
                }
            }
            SymmetryMode::FourWay => {
                for iy in 0..self.ny / 2 {
                    for ix in 0..self.nx / 2 {
                        let v = self.get(ix, iy);
                        self.set(self.nx - 1 - ix, iy, v);
                        self.set(ix, self.ny - 1 - iy, v);
                        self.set(self.nx - 1 - ix, self.ny - 1 - iy, v);
                    }
                }
            }
        }
    }

    /// 2D Rectangular Block Crossover producing coherent RF copper sub-structures.
    pub fn crossover(&self, other: &Self, spec: &PixelAntennaSpec, rng: &mut DetRng) -> Self {
        let mut child = self.clone();
        let x0 = rng.gen_range_usize(0, self.nx);
        let x1 = rng.gen_range_usize(x0 + 1, self.nx + 1);
        let y0 = rng.gen_range_usize(0, self.ny);
        let y1 = rng.gen_range_usize(y0 + 1, self.ny + 1);
        for iy in y0..y1 {
            for ix in x0..x1 {
                child.set(ix, iy, other.get(ix, iy));
            }
        }
        child.repair_drc(spec);
        child
    }

    /// Coherent morphological mutation (rectangular block toggle, boundary grow/erode, or pixel flip).
    pub fn mutate(&mut self, spec: &PixelAntennaSpec, rng: &mut DetRng, rate: f64) {
        let r = rng.next_f64();
        if r < 0.50 {
            // Small rectangular strip / slot mutation
            let w = rng.gen_range_usize(1, 4.min(self.nx + 1));
            let h = rng.gen_range_usize(1, 4.min(self.ny + 1));
            let x0 = rng.gen_range_usize(0, self.nx.saturating_sub(w) + 1);
            let y0 = rng.gen_range_usize(0, self.ny.saturating_sub(h) + 1);
            let val = rng.gen_bool(0.5);
            self.fill_rect(x0, y0, x0 + w, y0 + h, val);
        } else if r < 0.80 {
            // Morphological boundary perturbation (flip a few edge pixels)
            let orig = self.clone();
            let flips = rng.gen_range_usize(2, 6);
            for _ in 0..flips {
                let ix = rng.gen_range_usize(0, self.nx);
                let iy = rng.gen_range_usize(0, self.ny);
                let cur = orig.get(ix, iy);
                let has_diff_neighbor = (ix > 0 && orig.get(ix - 1, iy) != cur)
                    || (ix + 1 < self.nx && orig.get(ix + 1, iy) != cur)
                    || (iy > 0 && orig.get(ix, iy - 1) != cur)
                    || (iy + 1 < self.ny && orig.get(ix, iy + 1) != cur);
                if has_diff_neighbor {
                    self.set(ix, iy, !cur);
                }
            }
        } else {
            // Sparse per-pixel mutation
            for iy in 0..self.ny {
                for ix in 0..self.nx {
                    if rng.gen_bool(rate) {
                        let v = !self.get(ix, iy);
                        self.set(ix, iy, v);
                    }
                }
            }
        }
        self.repair_drc(spec);
    }

    /// Normalized copper boundary roughness (`0.0` for a clean solid rectangle).
    pub fn perimeter_roughness(&self) -> f64 {
        let mut area = 0usize;
        let mut perim = 0usize;
        for iy in 0..self.ny {
            for ix in 0..self.nx {
                if !self.get(ix, iy) {
                    continue;
                }
                area += 1;
                if ix == 0 || !self.get(ix - 1, iy) {
                    perim += 1;
                }
                if ix + 1 == self.nx || !self.get(ix + 1, iy) {
                    perim += 1;
                }
                if iy == 0 || !self.get(ix, iy - 1) {
                    perim += 1;
                }
                if iy + 1 == self.ny || !self.get(ix, iy + 1) {
                    perim += 1;
                }
            }
        }
        if area == 0 {
            return 1.0;
        }
        let ideal = 4.0 * (area as f64).sqrt();
        ((perim as f64 / ideal) - 1.0).max(0.0)
    }

    /// Merge contiguous copper pixels into minimal non-overlapping axis-aligned rectangles
    /// `[x0, y0, x1, y1]` in millimeters (`x` centered on `0.0`, `y` starting at `0.0`).
    pub fn merged_rects_mm(&self, spec: &PixelAntennaSpec) -> Vec<[f64; 4]> {
        let (dx, dy) = spec.pixel_size_mm();
        let x_off = -0.5 * spec.canvas_w_mm;

        // First collect horizontal runs per row `(x_start_idx, x_end_idx, y_start_idx, y_end_idx)`
        let mut active: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut finished: Vec<(usize, usize, usize, usize)> = Vec::new();

        for iy in 0..self.ny {
            let mut row_runs: Vec<(usize, usize)> = Vec::new();
            let mut ix = 0usize;
            while ix < self.nx {
                if self.get(ix, iy) {
                    let start = ix;
                    while ix < self.nx && self.get(ix, iy) {
                        ix += 1;
                    }
                    row_runs.push((start, ix));
                } else {
                    ix += 1;
                }
            }

            // Vertically extend active rects with identical X-span
            let mut next_active = Vec::new();
            let mut matched_run = vec![false; row_runs.len()];
            for (ax0, ax1, ay0, ay1) in active {
                if let Some(pos) = row_runs
                    .iter()
                    .enumerate()
                    .find(|(ri, (rx0, rx1))| !matched_run[*ri] && *rx0 == ax0 && *rx1 == ax1)
                    .map(|(ri, _)| ri)
                {
                    matched_run[pos] = true;
                    next_active.push((ax0, ax1, ay0, ay1 + 1));
                } else {
                    finished.push((ax0, ax1, ay0, ay1));
                }
            }
            for (ri, &(rx0, rx1)) in row_runs.iter().enumerate() {
                if !matched_run[ri] {
                    next_active.push((rx0, rx1, iy, iy + 1));
                }
            }
            active = next_active;
        }
        finished.extend(active);

        finished
            .into_iter()
            .map(|(x0, x1, y0, y1)| {
                [
                    x_off + x0 as f64 * dx,
                    y0 as f64 * dy,
                    x_off + x1 as f64 * dx,
                    y1 as f64 * dy,
                ]
            })
            .collect()
    }

    /// Generate a complete, self-contained, DRC-clean GPUEMS Luau script for this pixel antenna.
    pub fn to_luau(&self, spec: &PixelAntennaSpec) -> String {
        let feed_w = spec.feed_width_mm();
        let rects = self.merged_rects_mm(spec);
        let bx = 0.5 * spec.canvas_w_mm + spec.board_margin_mm;
        let by_min = -(spec.feed_len_mm + spec.board_margin_mm * 0.75);
        let by_max = spec.canvas_h_mm + spec.board_margin_mm;
        let lambda0_mm = (C0 / (spec.f0_ghz.max(0.3) * 1e9)) * 1e3;
        let air_xy = (0.28 * lambda0_mm).clamp(12.0, 32.0);
        let air_z_lo = (0.28 * lambda0_mm).clamp(13.0, 26.0);
        let air_z_hi = (0.38 * lambda0_mm).clamp(18.0, 36.0);
        let max_xy = (lambda0_mm / 42.0).clamp(0.45, 2.2);
        let max_z_lo = (air_z_lo / 14.0).clamp(0.6, 2.0);
        let max_z_hi = (air_z_hi / 18.0).clamp(0.7, 2.2);

        let mut out = String::with_capacity(4096);
        let _ = writeln!(
            out,
            "-- Auto-built by GPUEMS Evolutionary Antenna Synthesizer ({}x{} pixels, {} merged rects)",
            self.nx,
            self.ny,
            rects.len()
        );
        let _ = writeln!(out, "local F0: number = {:.6e}", spec.f0_ghz * 1e9);
        let _ = writeln!(out, "local FC: number = {:.6e}", spec.f_bw_ghz * 1e9);
        let _ = writeln!(out, "local EPS_R: number = {:.4}", spec.eps_r);
        let _ = writeln!(out, "local TAN_D: number = {:.6}", spec.tan_d);
        let _ = writeln!(out, "local H: number = {:.4}", spec.h_mm);
        let _ = writeln!(out, "local FEED_W: number = {:.4}", feed_w);
        let _ = writeln!(out, "local FEED_L: number = {:.4}", spec.feed_len_mm);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "local function graded(keys: {{ number }}, max_step: number, tol: number): {{ number }}"
        );
        let _ = writeln!(out, "    table.sort(keys)");
        let _ = writeln!(out, "    local uniq = {{}}");
        let _ = writeln!(out, "    for _, v in ipairs(keys) do");
        let _ = writeln!(
            out,
            "        if #uniq == 0 or (v - uniq[#uniq]) > tol then table.insert(uniq, v) end"
        );
        let _ = writeln!(out, "    end");
        let _ = writeln!(out, "    local out = {{ uniq[1] }}");
        let _ = writeln!(out, "    for i = 1, #uniq - 1 do");
        let _ = writeln!(out, "        local a, b = uniq[i], uniq[i + 1]");
        let _ = writeln!(
            out,
            "        local n = math.max(1, math.ceil((b - a) / max_step - 1e-9))"
        );
        let _ = writeln!(
            out,
            "        for k = 1, n do table.insert(out, a + (b - a) * k / n) end"
        );
        let _ = writeln!(out, "    end");
        let _ = writeln!(out, "    return out");
        let _ = writeln!(out, "end");
        let _ = writeln!(out);

        let _ = writeln!(out, "local copper_rects = {{");
        for r in &rects {
            let _ = writeln!(
                out,
                "    {{ {:.4}, {:.4}, {:.4}, {:.4} }},",
                r[0], r[1], r[2], r[3]
            );
        }
        let _ = writeln!(out, "}}");
        let _ = writeln!(out);

        let _ = writeln!(
            out,
            "local x_keys = {{ {:.4}, {:.4}, -0.5 * FEED_W, 0.0, 0.5 * FEED_W, {:.4}, {:.4} }}",
            -bx - air_xy,
            -bx,
            bx,
            bx + air_xy
        );
        let _ = writeln!(
            out,
            "local y_keys = {{ {:.4}, {:.4}, -FEED_L, 0.0, {:.4}, {:.4}, {:.4} }}",
            by_min - air_xy,
            by_min,
            spec.canvas_h_mm,
            by_max,
            by_max + air_xy
        );
        let _ = writeln!(out, "for _, r in ipairs(copper_rects) do");
        let _ = writeln!(
            out,
            "    table.insert(x_keys, r[1]); table.insert(x_keys, r[3])"
        );
        let _ = writeln!(
            out,
            "    table.insert(y_keys, r[2]); table.insert(y_keys, r[4])"
        );
        let _ = writeln!(out, "end");
        let _ = writeln!(out, "local x_lines = graded(x_keys, {max_xy:.4}, 0.14)");
        let _ = writeln!(out, "local y_lines = graded(y_keys, {max_xy:.4}, 0.14)");
        let _ = writeln!(
            out,
            "local z_lo = graded({{ -{air_z_lo:.4}, 0.0 }}, {max_z_lo:.4}, 0.10)"
        );
        let _ = writeln!(
            out,
            "local z_hi = graded({{ H, H + {air_z_hi:.4} }}, {max_z_hi:.4}, 0.10)"
        );
        let _ = writeln!(out, "local z_lines = {{}}");
        let _ = writeln!(
            out,
            "for i = 1, #z_lo - 1 do table.insert(z_lines, z_lo[i]) end"
        );
        let _ = writeln!(out, "for k = 0, 4 do table.insert(z_lines, H * k / 4) end");
        let _ = writeln!(
            out,
            "for i = 2, #z_hi do table.insert(z_lines, z_hi[i]) end"
        );
        let _ = writeln!(out);

        let _ = writeln!(out, "ems.name({:?})", spec.name);
        let _ = writeln!(
            out,
            "ems.grid({{ x = x_lines, y = y_lines, z = z_lines, unit = 1e-3 }})"
        );
        let _ = writeln!(
            out,
            "ems.boundaries({{ xmin = \"cpml\", xmax = \"cpml\", ymin = \"cpml\", ymax = \"cpml\", zmin = \"cpml\", zmax = \"cpml\", pml_cells = 8 }})"
        );
        let _ = writeln!(
            out,
            "local sigma_sub = TAN_D * 2.0 * math.pi * F0 * 8.8541878128e-12 * EPS_R"
        );
        let _ = writeln!(
            out,
            "ems.material(\"substrate\", {{ eps_r = EPS_R, sigma = sigma_sub, color = {{ 0.22, 0.56, 0.34, 0.50 }} }})"
        );
        let _ = writeln!(
            out,
            "ems.material(\"copper\", {{ pec = true, color = {{ 1.00, 0.67, 0.25, 1.00 }} }})"
        );
        let _ = writeln!(
            out,
            "ems.box(\"substrate\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, H }}, priority = 1 }})",
            -bx, by_min, bx, by_max
        );
        let _ = writeln!(
            out,
            "ems.box(\"copper\", {{ start = {{ {:.4}, {:.4}, 0.0 }}, stop = {{ {:.4}, {:.4}, 0.0 }}, priority = 10 }})",
            -bx, by_min, bx, by_max
        );
        let _ = writeln!(
            out,
            "ems.box(\"copper\", {{ start = {{ -0.5 * FEED_W, -FEED_L, H }}, stop = {{ 0.5 * FEED_W, 0.25, H }}, priority = 12 }})"
        );
        let _ = writeln!(out, "for _, r in ipairs(copper_rects) do");
        let _ = writeln!(
            out,
            "    ems.box(\"copper\", {{ start = {{ r[1], r[2], H }}, stop = {{ r[3], r[4], H }}, priority = 12 }})"
        );
        let _ = writeln!(out, "end");
        let _ = writeln!(out, "ems.excite_gaussian({{ f0 = F0, fc = FC }})");
        let _ = writeln!(
            out,
            "ems.lumped_port({{ id = 1, r = {:.2}, axis = \"z\", start = {{ -0.5 * FEED_W, -FEED_L, 0.0 }}, stop = {{ 0.5 * FEED_W, -FEED_L, H }}, excite = true, amplitude = 1.0 }})",
            spec.z0_ohm
        );
        let _ = writeln!(out, "ems.nf2ff({{ freqs = {{ F0 }}, margin = 2 }})");
        let _ = writeln!(
            out,
            "ems.sim({{ max_steps = 16000, end_energy_db = -35.0 }})"
        );
        out
    }
}
