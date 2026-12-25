use std::collections::HashMap;

use crate::constants::{EPS0, ETA0, MU0};
use crate::error::{CoreError, CoreResult};
use crate::grid::Grid3D;
use crate::scene::{
    Axis, Boundaries, BoundaryType, ExcitationSpec, FieldComponent, MaterialSpec, SceneSpec,
    SimSettings,
};

/// Deduplicated compact Yee update coefficient lookup table (<= 256 entries).
///
/// Storing packed `u32` material IDs (4 bytes/cell) + tiny L1-resident LUTs cuts
/// FDTD global memory traffic by ~2.5x-3x compared to 12 full 3D `f32` arrays.
#[derive(Debug, Clone)]
pub struct MaterialLut {
    /// Electric update multiplier `ca = (1 - sigma*dt/(2*eps)) / (1 + sigma*dt/(2*eps))`.
    pub e_ca: Vec<f32>,
    /// Electric curl multiplier `cb = (dt / eps) / (1 + sigma*dt/(2*eps))`.
    pub e_cb: Vec<f32>,
    /// Magnetic update multiplier `da`.
    pub h_da: Vec<f32>,
    /// Magnetic curl multiplier `db`.
    pub h_db: Vec<f32>,
    /// True when all cells share free-space magnetic constants (fast path for H kernel).
    pub uniform_magnetic: bool,
}

impl MaterialLut {
    fn new(dt: f64) -> Self {
        let cb0 = (dt / EPS0) as f32;
        let db0 = (dt / MU0) as f32;
        Self {
            // Index 0 = vacuum, Index 1 = PEC (ca = 0, cb = 0)
            e_ca: vec![1.0, 0.0],
            e_cb: vec![cb0, 0.0],
            // Index 0 = vacuum magnetic properties
            h_da: vec![1.0],
            h_db: vec![db0],
            uniform_magnetic: true,
        }
    }

    fn intern_electric(&mut self, ca: f32, cb: f32) -> CoreResult<u8> {
        for i in 0..self.e_ca.len() {
            if (self.e_ca[i] - ca).abs() <= 1e-7 * ca.abs().max(1.0)
                && (self.e_cb[i] - cb).abs() <= 1e-7 * cb.abs().max(1.0)
            {
                return Ok(i as u8);
            }
        }
        if self.e_ca.len() >= 256 {
            return Err(CoreError::MaterialLutOverflow);
        }
        let id = self.e_ca.len() as u8;
        self.e_ca.push(ca);
        self.e_cb.push(cb);
        Ok(id)
    }

    fn intern_magnetic(&mut self, da: f32, db: f32) -> CoreResult<u8> {
        for i in 0..self.h_da.len() {
            if (self.h_da[i] - da).abs() <= 1e-7 * da.abs().max(1.0)
                && (self.h_db[i] - db).abs() <= 1e-7 * db.abs().max(1.0)
            {
                return Ok(i as u8);
            }
        }
        if self.h_da.len() >= 256 {
            return Err(CoreError::MaterialLutOverflow);
        }
        let id = self.h_da.len() as u8;
        self.h_da.push(da);
        self.h_db.push(db);
        self.uniform_magnetic = false;
        Ok(id)
    }
}

/// Pack `(ex_id, ey_id, ez_id, h_id)` into one `u32` per cell.
#[inline]
pub const fn pack_mat_ids(ex: u8, ey: u8, ez: u8, h: u8) -> u32 {
    (ex as u32) | ((ey as u32) << 8) | ((ez as u32) << 16) | ((h as u32) << 24)
}

#[inline]
pub const fn unpack_ex_id(packed: u32) -> usize {
    (packed & 0xff) as usize
}

#[inline]
pub const fn unpack_ey_id(packed: u32) -> usize {
    ((packed >> 8) & 0xff) as usize
}

#[inline]
pub const fn unpack_ez_id(packed: u32) -> usize {
    ((packed >> 16) & 0xff) as usize
}

#[inline]
pub const fn unpack_h_id(packed: u32) -> usize {
    ((packed >> 24) & 0xff) as usize
}

/// 1D Roden-Gedney CPML coefficients for one absorbing face.
#[derive(Debug, Clone)]
pub struct CpmlFace {
    /// Number of absorbing cells on this face (0 if not CPML).
    pub cells: usize,
    /// `b_e[d]` for `d in 0..cells` (ordered from outer boundary inward).
    pub b_e: Vec<f32>,
    /// `c_e[d]` for `d in 0..cells`.
    pub c_e: Vec<f32>,
    /// `kappa_e[d]` for `d in 0..cells`.
    pub kappa_e: Vec<f32>,
    /// `b_h[d]` for `d in 0..cells`.
    pub b_h: Vec<f32>,
    /// `c_h[d]` for `d in 0..cells`.
    pub c_h: Vec<f32>,
    /// `kappa_h[d]` for `d in 0..cells`.
    pub kappa_h: Vec<f32>,
}

impl CpmlFace {
    pub fn disabled() -> Self {
        Self {
            cells: 0,
            b_e: Vec::new(),
            c_e: Vec::new(),
            kappa_e: Vec::new(),
            b_h: Vec::new(),
            c_h: Vec::new(),
            kappa_h: Vec::new(),
        }
    }

    /// Build Roden-Gedney polynomial CPML grading for a face of `cells` thickness.
    pub fn build(cells: usize, avg_delta: f64, dt: f64) -> Self {
        if cells == 0 {
            return Self::disabled();
        }
        let m: f64 = 3.0;
        let m_alpha: f64 = 1.0;
        let kappa_max: f64 = 5.0;
        let alpha_max: f64 = 0.05;
        let sigma_max: f64 = 0.8 * (m + 1.0) / (ETA0 * avg_delta);

        let mut b_e = Vec::with_capacity(cells);
        let mut c_e = Vec::with_capacity(cells);
        let mut kappa_e = Vec::with_capacity(cells);
        let mut b_h = Vec::with_capacity(cells);
        let mut c_h = Vec::with_capacity(cells);
        let mut kappa_h = Vec::with_capacity(cells);

        let n_f = cells as f64;
        for d in 0..cells {
            // Distance ratio from inner interface (0.0) to outer PEC wall (1.0).
            let rho_e = ((cells - d) as f64) / n_f;
            let rho_h = ((cells - d) as f64 - 0.5).max(0.0) / n_f;

            let (be, ce, ke) = cpml_point(rho_e, m, m_alpha, sigma_max, kappa_max, alpha_max, dt);
            let (bh, ch, kh) = cpml_point(rho_h, m, m_alpha, sigma_max, kappa_max, alpha_max, dt);

            b_e.push(be);
            c_e.push(ce);
            kappa_e.push(ke);
            b_h.push(bh);
            c_h.push(ch);
            kappa_h.push(kh);
        }

        Self {
            cells,
            b_e,
            c_e,
            kappa_e,
            b_h,
            c_h,
            kappa_h,
        }
    }
}

fn cpml_point(
    rho: f64,
    m: f64,
    m_alpha: f64,
    sigma_max: f64,
    kappa_max: f64,
    alpha_max: f64,
    dt: f64,
) -> (f32, f32, f32) {
    let sigma = sigma_max * rho.powf(m);
    let kappa = 1.0 + (kappa_max - 1.0) * rho.powf(m);
    let alpha = alpha_max * (1.0 - rho).powf(m_alpha);
    let b = (-(sigma / kappa + alpha) * dt / EPS0).exp();
    let denom = sigma * kappa + kappa * kappa * alpha;
    let c = if denom > 1e-30 {
        (sigma / denom) * (b - 1.0)
    } else {
        0.0
    };
    (b as f32, c as f32, kappa as f32)
}

/// All 6 CPML face descriptors.
#[derive(Debug, Clone)]
pub struct CpmlConfig {
    pub xmin: CpmlFace,
    pub xmax: CpmlFace,
    pub ymin: CpmlFace,
    pub ymax: CpmlFace,
    pub zmin: CpmlFace,
    pub zmax: CpmlFace,
}

impl CpmlConfig {
    pub fn any_enabled(&self) -> bool {
        self.xmin.cells > 0
            || self.xmax.cells > 0
            || self.ymin.cells > 0
            || self.ymax.cells > 0
            || self.zmin.cells > 0
            || self.zmax.cells > 0
    }
}

/// Sparse excited Yee cell entry.
#[derive(Debug, Clone, Copy)]
pub struct CompiledSourceCell {
    pub cell_idx: u32,
    pub component: FieldComponent,
    pub weight: f32,
    pub hard: bool,
}

/// Resolved point probe on the Yee grid.
#[derive(Debug, Clone)]
pub struct CompiledProbe {
    pub name: String,
    pub cell_idx: u32,
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub component: FieldComponent,
}

/// Compiled lumped port with electric line-voltage cells (`V = -sum E*dl`) and
/// Ampère magnetic-loop edges (`I = sum H*dl`) for true power-wave S-parameter extraction.
#[derive(Debug, Clone)]
pub struct CompiledPort {
    pub id: u32,
    pub resistance: f64,
    pub axis: Axis,
    pub excite: bool,
    pub voltage_cells: Vec<(u32, f32)>,
    pub current_edges: Vec<(u32, FieldComponent, f32)>,
}

/// One surface patch on the enclosing Huygens box for NF2FF radiation integration.
#[derive(Debug, Clone, Copy)]
pub struct HuygensPatch {
    pub cell_idx: u32,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub area: f32,
}

/// Compiled Huygens surface box for on-GPU running DFT accumulation.
#[derive(Debug, Clone)]
pub struct CompiledNf2ff {
    pub freqs_hz: Vec<f64>,
    pub patches: Vec<HuygensPatch>,
}

/// Ready-to-run compiled FDTD simulation grid & tables (shared by CPU and CubeCL backends).
#[derive(Debug, Clone)]
pub struct CompiledScene {
    pub name: String,
    pub grid: Grid3D,
    pub dt: f64,
    pub lut: MaterialLut,
    /// Packed `u32` material IDs per padded grid cell (`nx_padded * ny * nz`).
    pub mat_ids: Vec<u32>,
    /// Unscaled 1D inverse steps for CPML curl differences.
    pub inv_dx_e: Vec<f32>,
    pub inv_dy_e: Vec<f32>,
    pub inv_dz_e: Vec<f32>,
    pub inv_dx_h: Vec<f32>,
    pub inv_dy_h: Vec<f32>,
    pub inv_dz_h: Vec<f32>,
    /// Kappa-divided 1D inverse steps (`inv_d / kappa`) for branchless interior Yee kernels.
    pub inv_dx_e_k: Vec<f32>,
    pub inv_dy_e_k: Vec<f32>,
    pub inv_dz_e_k: Vec<f32>,
    pub inv_dx_h_k: Vec<f32>,
    pub inv_dy_h_k: Vec<f32>,
    pub inv_dz_h_k: Vec<f32>,
    pub boundaries: Boundaries,
    pub cpml: CpmlConfig,
    pub excitation: ExcitationSpec,
    pub sources: Vec<CompiledSourceCell>,
    pub ports: Vec<CompiledPort>,
    pub probes: Vec<CompiledProbe>,
    pub nf2ff: Option<CompiledNf2ff>,
    pub sim: SimSettings,
}

impl CompiledScene {
    /// Compile and voxelize a declarative `SceneSpec` into GPU-ready SoA tables.
    pub fn compile(scene: &SceneSpec) -> CoreResult<Self> {
        scene.validate()?;

        let grid = scene.grid.clone();
        let nx = grid.nx();
        let ny = grid.ny();
        let nz = grid.nz();
        let nx_pad = grid.nx_padded();
        let dt = grid.cfl_dt(scene.sim.cfl_safety);

        let mut lut = MaterialLut::new(dt);

        // Map material name -> (e_id, h_id)
        let mut mat_map: HashMap<&str, (u8, u8)> = HashMap::new();
        mat_map.insert("vacuum", (0, 0));
        for mat in &scene.materials {
            let (e_id, h_id) = intern_material(&mut lut, mat, dt)?;
            mat_map.insert(mat.name.as_str(), (e_id, h_id));
        }

        // Sort primitives by priority ascending (higher priority overwrites lower).
        let mut prims: Vec<(usize, i32, u8, u8)> = Vec::with_capacity(scene.primitives.len());
        for (idx, p) in scene.primitives.iter().enumerate() {
            let &(e_id, h_id) = mat_map
                .get(p.material.as_str())
                .ok_or_else(|| CoreError::UnknownMaterial(p.material.clone()))?;
            prims.push((idx, p.priority, e_id, h_id));
        }
        prims.sort_by_key(|&(_, prio, _, _)| prio);

        // Voxelize onto Yee edge/cell positions with AABB culling.
        let total = grid.padded_len();
        let mut ex_ids = vec![0u8; total];
        let mut ey_ids = vec![0u8; total];
        let mut ez_ids = vec![0u8; total];
        let mut h_ids = vec![0u8; total];

        for &(prim_idx, _prio, e_id, h_id) in &prims {
            let kind = &scene.primitives[prim_idx].kind;
            let (bmin, bmax) = kind.aabb();
            let (ix0, ix1) = grid.range_x(bmin[0], bmax[0]);
            let (iy0, iy1) = grid.range_y(bmin[1], bmax[1]);
            let (iz0, iz1) = grid.range_z(bmin[2], bmax[2]);

            let ix_lo = ix0.saturating_sub(1);
            let ix_hi = (ix1 + 1).min(nx - 1);
            let iy_lo = iy0.saturating_sub(1);
            let iy_hi = (iy1 + 1).min(ny - 1);
            let iz_lo = iz0.saturating_sub(1);
            let iz_hi = (iz1 + 1).min(nz - 1);

            for k in iz_lo..=iz_hi {
                let z = grid.z[k];
                let z_mid = if k + 1 < nz {
                    0.5 * (grid.z[k] + grid.z[k + 1])
                } else {
                    z
                };
                for j in iy_lo..=iy_hi {
                    let y = grid.y[j];
                    let y_mid = if j + 1 < ny {
                        0.5 * (grid.y[j] + grid.y[j + 1])
                    } else {
                        y
                    };
                    let row_base = nx_pad * (j + ny * k);
                    for i in ix_lo..=ix_hi {
                        let x = grid.x[i];
                        let x_mid = if i + 1 < nx {
                            0.5 * (grid.x[i] + grid.x[i + 1])
                        } else {
                            x
                        };
                        let idx = row_base + i;

                        if kind.contains([x_mid, y, z]) {
                            ex_ids[idx] = e_id;
                        }
                        if kind.contains([x, y_mid, z]) {
                            ey_ids[idx] = e_id;
                        }
                        if kind.contains([x, y, z_mid]) {
                            ez_ids[idx] = e_id;
                        }
                        if h_id != 0 && kind.contains([x_mid, y_mid, z_mid]) {
                            h_ids[idx] = h_id;
                        }
                    }
                }
            }
        }

        // Compile explicit sources + lumped ports (ports also inject resistive conductivity).
        let mut sources = Vec::new();
        for src in &scene.sources {
            let (ix0, ix1) = grid.range_x(src.start[0], src.stop[0]);
            let (iy0, iy1) = grid.range_y(src.start[1], src.stop[1]);
            let (iz0, iz1) = grid.range_z(src.start[2], src.stop[2]);
            #[allow(clippy::needless_range_loop)]
            for k in iz0..=iz1 {
                for j in iy0..=iy1 {
                    for i in ix0..=ix1 {
                        let cell_idx = grid.idx(i, j, k) as u32;
                        sources.push(CompiledSourceCell {
                            cell_idx,
                            component: src.field,
                            weight: src.amplitude,
                            hard: src.hard,
                        });
                    }
                }
            }
        }

        let dx_p = grid.dx_primal();
        let dy_p = grid.dy_primal();
        let dz_p = grid.dz_primal();
        let dx_d = grid.dx_dual();
        let dy_d = grid.dy_dual();
        let dz_d = grid.dz_dual();
        let mut ports = Vec::with_capacity(scene.ports.len());
        for port in &scene.ports {
            let (ix0, ix1) = grid.range_x(port.start[0], port.stop[0]);
            let (iy0, iy1) = grid.range_y(port.start[1], port.stop[1]);
            let (iz0, iz1) = grid.range_z(port.start[2], port.stop[2]);

            // Yee electric edges along the port axis span `lo..hi` (exclusive of top node when hi > lo)
            // so a vertical microstrip port stays strictly between ground and trace.
            let ix_end = if port.axis == Axis::X && ix1 > ix0 {
                ix1 - 1
            } else {
                ix1
            };
            let iy_end = if port.axis == Axis::Y && iy1 > iy0 {
                iy1 - 1
            } else {
                iy1
            };
            let iz_end = if port.axis == Axis::Z && iz1 > iz0 {
                iz1 - 1
            } else {
                iz1
            };

            let length = match port.axis {
                Axis::X => (ix0..=ix_end).map(|i| dx_p[i] as f64).sum::<f64>(),
                Axis::Y => (iy0..=iy_end).map(|j| dy_p[j] as f64).sum::<f64>(),
                Axis::Z => (iz0..=iz_end).map(|k| dz_p[k] as f64).sum::<f64>(),
            }
            .max(1e-9);
            let area = match port.axis {
                Axis::X => {
                    (iy0..=iy_end).map(|j| dy_d[j] as f64).sum::<f64>()
                        * (iz0..=iz_end).map(|k| dz_d[k] as f64).sum::<f64>()
                }
                Axis::Y => {
                    (ix0..=ix_end).map(|i| dx_d[i] as f64).sum::<f64>()
                        * (iz0..=iz_end).map(|k| dz_d[k] as f64).sum::<f64>()
                }
                Axis::Z => {
                    (ix0..=ix_end).map(|i| dx_d[i] as f64).sum::<f64>()
                        * (iy0..=iy_end).map(|j| dy_d[j] as f64).sum::<f64>()
                }
            }
            .max(1e-18);
            let n_par = match port.axis {
                Axis::X => (iy_end - iy0 + 1) * (iz_end - iz0 + 1),
                Axis::Y => (ix_end - ix0 + 1) * (iz_end - iz0 + 1),
                Axis::Z => (ix_end - ix0 + 1) * (iy_end - iy0 + 1),
            }
            .max(1) as f32;

            // Preserve underlying substrate eps_r inside lumped port cells
            let mid_idx = grid.idx((ix0 + ix_end) / 2, (iy0 + iy_end) / 2, (iz0 + iz_end) / 2);
            let bg_id = match port.axis {
                Axis::X => ex_ids[mid_idx],
                Axis::Y => ey_ids[mid_idx],
                Axis::Z => ez_ids[mid_idx],
            } as usize;
            let eps_r_bg = if bg_id >= 2 && lut.e_cb[bg_id] > 0.0 {
                let ca_bg = lut.e_ca[bg_id] as f64;
                let cb_bg = lut.e_cb[bg_id] as f64;
                ((dt * 0.5 * (1.0 + ca_bg)) / (EPS0 * cb_bg)).clamp(1.0, 50.0)
            } else {
                1.0
            };

            // Effective lumped resistor conductivity sigma_p = L / (R * A)
            let sigma_port = if port.resistance > 0.0 {
                length / (port.resistance * area)
            } else {
                0.0
            };
            let (ca_p, cb_p) = electric_coeffs(eps_r_bg, sigma_port, dt);
            let port_e_id = lut.intern_electric(ca_p, cb_p)?;

            let comp = match port.axis {
                Axis::X => FieldComponent::Ex,
                Axis::Y => FieldComponent::Ey,
                Axis::Z => FieldComponent::Ez,
            };

            let mut voltage_cells = Vec::new();
            let e_scale = (port.amplitude as f64 / length) as f32;

            #[allow(clippy::needless_range_loop)]
            for k in iz0..=iz_end {
                for j in iy0..=iy_end {
                    for i in ix0..=ix_end {
                        let idx = grid.idx(i, j, k);
                        match port.axis {
                            Axis::X => ex_ids[idx] = port_e_id,
                            Axis::Y => ey_ids[idx] = port_e_id,
                            Axis::Z => ez_ids[idx] = port_e_id,
                        }
                        let dl = match port.axis {
                            Axis::X => dx_p[i],
                            Axis::Y => dy_p[j],
                            Axis::Z => dz_p[k],
                        };
                        voltage_cells.push((idx as u32, dl / n_par));
                        if port.excite {
                            sources.push(CompiledSourceCell {
                                cell_idx: idx as u32,
                                component: comp,
                                weight: e_scale,
                                hard: false,
                            });
                        }
                    }
                }
            }

            // Build closed Ampère magnetic loop I = curl(H)*dA around the port midpoint.
            let mut current_edges = Vec::new();
            match port.axis {
                Axis::Z => {
                    let km = (iz0 + iz_end) / 2;
                    #[allow(clippy::needless_range_loop)]
                    for j in iy0..=iy_end {
                        for i in ix0..=ix_end {
                            if i < nx - 1 {
                                current_edges.push((
                                    grid.idx(i, j, km) as u32,
                                    FieldComponent::Hy,
                                    dy_d[j],
                                ));
                            }
                            if i >= 1 {
                                current_edges.push((
                                    grid.idx(i - 1, j, km) as u32,
                                    FieldComponent::Hy,
                                    -dy_d[j],
                                ));
                            }
                            if j < ny - 1 {
                                current_edges.push((
                                    grid.idx(i, j, km) as u32,
                                    FieldComponent::Hx,
                                    -dx_d[i],
                                ));
                            }
                            if j >= 1 {
                                current_edges.push((
                                    grid.idx(i, j - 1, km) as u32,
                                    FieldComponent::Hx,
                                    dx_d[i],
                                ));
                            }
                        }
                    }
                }
                Axis::X => {
                    let im = (ix0 + ix_end) / 2;
                    #[allow(clippy::needless_range_loop)]
                    for k in iz0..=iz_end {
                        for j in iy0..=iy_end {
                            if j < ny - 1 {
                                current_edges.push((
                                    grid.idx(im, j, k) as u32,
                                    FieldComponent::Hz,
                                    dz_d[k],
                                ));
                            }
                            if j >= 1 {
                                current_edges.push((
                                    grid.idx(im, j - 1, k) as u32,
                                    FieldComponent::Hz,
                                    -dz_d[k],
                                ));
                            }
                            if k < nz - 1 {
                                current_edges.push((
                                    grid.idx(im, j, k) as u32,
                                    FieldComponent::Hy,
                                    -dy_d[j],
                                ));
                            }
                            if k >= 1 {
                                current_edges.push((
                                    grid.idx(im, j, k - 1) as u32,
                                    FieldComponent::Hy,
                                    dy_d[j],
                                ));
                            }
                        }
                    }
                }
                Axis::Y => {
                    let jm = (iy0 + iy_end) / 2;
                    #[allow(clippy::needless_range_loop)]
                    for k in iz0..=iz_end {
                        for i in ix0..=ix_end {
                            if k < nz - 1 {
                                current_edges.push((
                                    grid.idx(i, jm, k) as u32,
                                    FieldComponent::Hx,
                                    dx_d[i],
                                ));
                            }
                            if k >= 1 {
                                current_edges.push((
                                    grid.idx(i, jm, k - 1) as u32,
                                    FieldComponent::Hx,
                                    -dx_d[i],
                                ));
                            }
                            if i < nx - 1 {
                                current_edges.push((
                                    grid.idx(i, jm, k) as u32,
                                    FieldComponent::Hz,
                                    -dz_d[k],
                                ));
                            }
                            if i >= 1 {
                                current_edges.push((
                                    grid.idx(i - 1, jm, k) as u32,
                                    FieldComponent::Hz,
                                    dz_d[k],
                                ));
                            }
                        }
                    }
                }
            }

            ports.push(CompiledPort {
                id: port.id,
                resistance: port.resistance,
                axis: port.axis,
                excite: port.excite,
                voltage_cells,
                current_edges,
            });
        }

        // Pack 4 material IDs into one u32 per cell.
        let mut mat_ids = vec![0u32; total];
        for idx in 0..total {
            mat_ids[idx] = pack_mat_ids(ex_ids[idx], ey_ids[idx], ez_ids[idx], h_ids[idx]);
        }

        // Build 1D CPML parameters and bake 1/kappa into inv_d_*_k arrays.
        let inv_dx_e = grid.inv_dx_e();
        let inv_dy_e = grid.inv_dy_e();
        let inv_dz_e = grid.inv_dz_e();
        let inv_dx_h = grid.inv_dx_h();
        let inv_dy_h = grid.inv_dy_h();
        let inv_dz_h = grid.inv_dz_h();

        let face_from = |bc: BoundaryType, delta: f64| match bc {
            BoundaryType::Cpml { cells } => CpmlFace::build(cells, delta, dt),
            _ => CpmlFace::disabled(),
        };

        let cpml = CpmlConfig {
            xmin: face_from(scene.boundaries.xmin, dx_p[0] as f64),
            xmax: face_from(scene.boundaries.xmax, *dx_p.last().unwrap() as f64),
            ymin: face_from(scene.boundaries.ymin, dy_p[0] as f64),
            ymax: face_from(scene.boundaries.ymax, *dy_p.last().unwrap() as f64),
            zmin: face_from(scene.boundaries.zmin, dz_p[0] as f64),
            zmax: face_from(scene.boundaries.zmax, *dz_p.last().unwrap() as f64),
        };

        let mut inv_dx_e_k = inv_dx_e.clone();
        let mut inv_dy_e_k = inv_dy_e.clone();
        let mut inv_dz_e_k = inv_dz_e.clone();
        let mut inv_dx_h_k = inv_dx_h.clone();
        let mut inv_dy_h_k = inv_dy_h.clone();
        let mut inv_dz_h_k = inv_dz_h.clone();

        apply_kappa_axis(&mut inv_dx_e_k, &mut inv_dx_h_k, &cpml.xmin, &cpml.xmax);
        apply_kappa_axis(&mut inv_dy_e_k, &mut inv_dy_h_k, &cpml.ymin, &cpml.ymax);
        apply_kappa_axis(&mut inv_dz_e_k, &mut inv_dz_h_k, &cpml.zmin, &cpml.zmax);

        // Compile point probes.
        let probes = scene
            .probes
            .iter()
            .map(|p| {
                let i = grid.nearest_x(p.pos[0]);
                let j = grid.nearest_y(p.pos[1]);
                let k = grid.nearest_z(p.pos[2]);
                CompiledProbe {
                    name: p.name.clone(),
                    cell_idx: grid.idx(i, j, k) as u32,
                    i,
                    j,
                    k,
                    component: p.field,
                }
            })
            .collect();

        // Compile NF2FF Huygens surface box if specified (or auto-derived when all faces are CPML).
        let nf2ff = scene
            .nf2ff
            .as_ref()
            .filter(|n| !n.freqs_hz.is_empty())
            .and_then(|spec| build_huygens_box(&grid, &cpml, &dx_p, &dy_p, &dz_p, spec));

        Ok(Self {
            name: scene.name.clone(),
            grid,
            dt,
            lut,
            mat_ids,
            inv_dx_e,
            inv_dy_e,
            inv_dz_e,
            inv_dx_h,
            inv_dy_h,
            inv_dz_h,
            inv_dx_e_k,
            inv_dy_e_k,
            inv_dz_e_k,
            inv_dx_h_k,
            inv_dy_h_k,
            inv_dz_h_k,
            boundaries: scene.boundaries,
            cpml,
            excitation: scene.excitation,
            sources,
            ports,
            probes,
            nf2ff,
            sim: scene.sim.clone(),
        })
    }
}

fn electric_coeffs(eps_r: f64, sigma_e: f64, dt: f64) -> (f32, f32) {
    let eps = EPS0 * eps_r.max(1e-6);
    let loss = sigma_e * dt / (2.0 * eps);
    let ca = (1.0 - loss) / (1.0 + loss);
    let cb = (dt / eps) / (1.0 + loss);
    (ca as f32, cb as f32)
}

fn magnetic_coeffs(mu_r: f64, sigma_m: f64, dt: f64) -> (f32, f32) {
    let mu = MU0 * mu_r.max(1e-6);
    let loss = sigma_m * dt / (2.0 * mu);
    let da = (1.0 - loss) / (1.0 + loss);
    let db = (dt / mu) / (1.0 + loss);
    (da as f32, db as f32)
}

fn intern_material(lut: &mut MaterialLut, mat: &MaterialSpec, dt: f64) -> CoreResult<(u8, u8)> {
    let e_id = if mat.pec {
        1
    } else {
        let (ca, cb) = electric_coeffs(mat.eps_r, mat.sigma_e, dt);
        lut.intern_electric(ca, cb)?
    };
    let (da, db) = magnetic_coeffs(mat.mu_r, mat.sigma_m, dt);
    let h_id = lut.intern_magnetic(da, db)?;
    Ok((e_id, h_id))
}

fn apply_kappa_axis(inv_e: &mut [f32], inv_h: &mut [f32], lo: &CpmlFace, hi: &CpmlFace) {
    let n = inv_e.len();
    for d in 0..lo.cells {
        if d + 1 < n {
            inv_e[d + 1] /= lo.kappa_e[d];
        }
        if d < n {
            inv_h[d] /= lo.kappa_h[d];
        }
    }
    for d in 0..hi.cells {
        let e_idx = n - 2 - d;
        let h_idx = n - 2 - d;
        inv_e[e_idx] /= hi.kappa_e[d];
        inv_h[h_idx] /= hi.kappa_h[d];
    }
}

fn build_huygens_box(
    grid: &Grid3D,
    cpml: &CpmlConfig,
    dx: &[f32],
    dy: &[f32],
    dz: &[f32],
    spec: &crate::scene::Nf2ffSpec,
) -> Option<CompiledNf2ff> {
    let nx = grid.nx();
    let ny = grid.ny();
    let nz = grid.nz();
    let m = spec.margin_cells.max(1);

    let i0 = (cpml.xmin.cells + m).min(nx.saturating_sub(3));
    let i1 = nx.saturating_sub(1 + cpml.xmax.cells + m).max(i0 + 1);
    let j0 = (cpml.ymin.cells + m).min(ny.saturating_sub(3));
    let j1 = ny.saturating_sub(1 + cpml.ymax.cells + m).max(j0 + 1);
    let k0 = (cpml.zmin.cells + m).min(nz.saturating_sub(3));
    let k1 = nz.saturating_sub(1 + cpml.zmax.cells + m).max(k0 + 1);

    if i1 <= i0 + 1 || j1 <= j0 + 1 || k1 <= k0 + 1 {
        return None;
    }

    // Center coordinates relative to box midpoint so phase shifts stay small & well-conditioned.
    let cx = 0.5 * (grid.x[i0] + grid.x[i1]);
    let cy = 0.5 * (grid.y[j0] + grid.y[j1]);
    let cz = 0.5 * (grid.z[k0] + grid.z[k1]);

    // Decimate very dense meshes (e.g., 457x406) so Huygens surface stays fast (~5k-25k patches).
    let sx = ((i1 - i0) / 48).max(1);
    let sy = ((j1 - j0) / 48).max(1);
    let sz = ((k1 - k0) / 48).max(1);

    let mut patches = Vec::new();

    // -X and +X faces
    for &(i, n_x) in &[(i0, -1.0f32), (i1, 1.0f32)] {
        let px = (grid.x[i] - cx) as f32;
        let mut k = k0;
        while k < k1 {
            let k_next = (k + sz).min(k1);
            let dz_span = (grid.z[k_next] - grid.z[k]) as f32;
            let pz = (grid.z[k] - cz) as f32;
            let mut j = j0;
            while j < j1 {
                let j_next = (j + sy).min(j1);
                let dy_span = (grid.y[j_next] - grid.y[j]) as f32;
                let py = (grid.y[j] - cy) as f32;
                patches.push(HuygensPatch {
                    cell_idx: grid.idx(i, j, k) as u32,
                    pos: [px, py, pz],
                    normal: [n_x, 0.0, 0.0],
                    area: (dy_span * dz_span).max(dy[j] * dz[k]),
                });
                j = j_next;
            }
            k = k_next;
        }
    }

    // -Y and +Y faces
    for &(j, n_y) in &[(j0, -1.0f32), (j1, 1.0f32)] {
        let py = (grid.y[j] - cy) as f32;
        let mut k = k0;
        while k < k1 {
            let k_next = (k + sz).min(k1);
            let dz_span = (grid.z[k_next] - grid.z[k]) as f32;
            let pz = (grid.z[k] - cz) as f32;
            let mut i = i0;
            while i < i1 {
                let i_next = (i + sx).min(i1);
                let dx_span = (grid.x[i_next] - grid.x[i]) as f32;
                let px = (grid.x[i] - cx) as f32;
                patches.push(HuygensPatch {
                    cell_idx: grid.idx(i, j, k) as u32,
                    pos: [px, py, pz],
                    normal: [0.0, n_y, 0.0],
                    area: (dx_span * dz_span).max(dx[i] * dz[k]),
                });
                i = i_next;
            }
            k = k_next;
        }
    }

    // -Z and +Z faces
    for &(k, n_z) in &[(k0, -1.0f32), (k1, 1.0f32)] {
        let pz = (grid.z[k] - cz) as f32;
        let mut j = j0;
        while j < j1 {
            let j_next = (j + sy).min(j1);
            let dy_span = (grid.y[j_next] - grid.y[j]) as f32;
            let py = (grid.y[j] - cy) as f32;
            let mut i = i0;
            while i < i1 {
                let i_next = (i + sx).min(i1);
                let dx_span = (grid.x[i_next] - grid.x[i]) as f32;
                let px = (grid.x[i] - cx) as f32;
                patches.push(HuygensPatch {
                    cell_idx: grid.idx(i, j, k) as u32,
                    pos: [px, py, pz],
                    normal: [0.0, 0.0, n_z],
                    area: (dx_span * dy_span).max(dx[i] * dy[j]),
                });
                i = i_next;
            }
            j = j_next;
        }
    }

    Some(CompiledNf2ff {
        freqs_hz: spec.freqs_hz.clone(),
        patches,
    })
}
