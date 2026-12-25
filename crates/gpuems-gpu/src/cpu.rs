use std::time::Instant;

use gpuems_core::{
    BackendChoice, CompiledScene, FieldComponent, FieldQuantity, SlicePlane, unpack_ex_id,
    unpack_ey_id, unpack_ez_id, unpack_h_id,
};
use rayon::prelude::*;

use crate::backend::{
    BackendInfo, FieldSlice2D, PortHistory, ProbeHistory, SolverBackend, StepStats,
};
use crate::error::{SolverError, SolverResult};

/// Compact slab-only CPML auxiliary buffers along one axis (min + max faces).
#[derive(Debug, Clone)]
struct CpmlAxisSlabs {
    lo_cells: usize,
    hi_cells: usize,
    /// Auxiliary E-update memory arrays (2 field components per face).
    psi_e_a_lo: Vec<f32>,
    psi_e_b_lo: Vec<f32>,
    psi_e_a_hi: Vec<f32>,
    psi_e_b_hi: Vec<f32>,
    /// Auxiliary H-update memory arrays (2 field components per face).
    psi_h_a_lo: Vec<f32>,
    psi_h_b_lo: Vec<f32>,
    psi_h_a_hi: Vec<f32>,
    psi_h_b_hi: Vec<f32>,
}

impl CpmlAxisSlabs {
    fn new(lo_cells: usize, hi_cells: usize, cross_area: usize) -> Self {
        let lo_len = lo_cells * cross_area;
        let hi_len = hi_cells * cross_area;
        Self {
            lo_cells,
            hi_cells,
            psi_e_a_lo: vec![0.0; lo_len],
            psi_e_b_lo: vec![0.0; lo_len],
            psi_e_a_hi: vec![0.0; hi_len],
            psi_e_b_hi: vec![0.0; hi_len],
            psi_h_a_lo: vec![0.0; lo_len],
            psi_h_b_lo: vec![0.0; lo_len],
            psi_h_a_hi: vec![0.0; hi_len],
            psi_h_b_hi: vec![0.0; hi_len],
        }
    }

    fn zero(&mut self) {
        self.psi_e_a_lo.fill(0.0);
        self.psi_e_b_lo.fill(0.0);
        self.psi_e_a_hi.fill(0.0);
        self.psi_e_b_hi.fill(0.0);
        self.psi_h_a_lo.fill(0.0);
        self.psi_h_b_lo.fill(0.0);
        self.psi_h_a_hi.fill(0.0);
        self.psi_h_b_hi.fill(0.0);
    }
}

/// Multi-threaded Rayon CPU reference 3D Yee FDTD solver with slab-only CPML.
pub struct CpuBackend {
    scene: CompiledScene,
    ex: Vec<f32>,
    ey: Vec<f32>,
    ez: Vec<f32>,
    hx: Vec<f32>,
    hy: Vec<f32>,
    hz: Vec<f32>,
    cpml_x: CpmlAxisSlabs,
    cpml_y: CpmlAxisSlabs,
    cpml_z: CpmlAxisSlabs,
    step: usize,
    peak_energy: f64,
    probes: Vec<ProbeHistory>,
    ports: Vec<PortHistory>,
    /// Accumulated complex Huygens surface DFT per frequency (`n_freqs * n_patches * 12`).
    nf2ff_dft: Vec<Vec<f32>>,
}

impl CpuBackend {
    pub fn new(scene: CompiledScene) -> Self {
        let len = scene.grid.padded_len();
        let nx = scene.grid.nx();
        let ny = scene.grid.ny();
        let nz = scene.grid.nz();

        let cpml_x = CpmlAxisSlabs::new(scene.cpml.xmin.cells, scene.cpml.xmax.cells, ny * nz);
        let cpml_y = CpmlAxisSlabs::new(scene.cpml.ymin.cells, scene.cpml.ymax.cells, nx * nz);
        let cpml_z = CpmlAxisSlabs::new(scene.cpml.zmin.cells, scene.cpml.zmax.cells, nx * ny);

        let probes = scene
            .probes
            .iter()
            .map(|p| ProbeHistory {
                name: p.name.clone(),
                samples: Vec::with_capacity(scene.sim.max_steps.min(4096)),
            })
            .collect();

        let ports = scene
            .ports
            .iter()
            .map(|p| PortHistory {
                id: p.id,
                resistance: p.resistance,
                excite: p.excite,
                voltage: Vec::with_capacity(scene.sim.max_steps.min(4096)),
                current: Vec::with_capacity(scene.sim.max_steps.min(4096)),
            })
            .collect();

        let nf2ff_dft = scene
            .nf2ff
            .as_ref()
            .map(|n| {
                n.freqs_hz
                    .iter()
                    .map(|_| vec![0.0f32; n.patches.len() * 12])
                    .collect()
            })
            .unwrap_or_default();

        Self {
            scene,
            ex: vec![0.0; len],
            ey: vec![0.0; len],
            ez: vec![0.0; len],
            hx: vec![0.0; len],
            hy: vec![0.0; len],
            hz: vec![0.0; len],
            cpml_x,
            cpml_y,
            cpml_z,
            step: 0,
            peak_energy: 0.0,
            probes,
            ports,
            nf2ff_dft,
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn update_h(&mut self) {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let nx_pad = self.scene.grid.nx_padded();
        let plane = nx_pad * ny;

        let ex = &self.ex;
        let ey = &self.ey;
        let ez = &self.ez;
        let mat_ids = &self.scene.mat_ids;
        let h_da = &self.scene.lut.h_da;
        let h_db = &self.scene.lut.h_db;
        let uniform_mag = self.scene.lut.uniform_magnetic;
        let da0 = h_da[0];
        let db0 = h_db[0];

        let inv_dx = &self.scene.inv_dx_h_k;
        let inv_dy = &self.scene.inv_dy_h_k;
        let inv_dz = &self.scene.inv_dz_h_k;

        self.hx
            .par_chunks_mut(plane)
            .zip(self.hy.par_chunks_mut(plane))
            .zip(self.hz.par_chunks_mut(plane))
            .enumerate()
            .for_each(|(k, ((hx_p, hy_p), hz_p))| {
                if k + 1 >= nz {
                    return;
                }
                let idz = inv_dz[k];
                let z0 = k * plane;
                let z1 = (k + 1) * plane;

                for j in 0..ny - 1 {
                    let idy = inv_dy[j];
                    let row = j * nx_pad;
                    let row_y1 = (j + 1) * nx_pad;
                    let g0 = z0 + row;
                    let g_y1 = z0 + row_y1;
                    let g_z1 = z1 + row;

                    for i in 0..nx - 1 {
                        let idx = row + i;
                        let g = g0 + i;
                        let (da, db) = if uniform_mag {
                            (da0, db0)
                        } else {
                            let hid = unpack_h_id(mat_ids[g]);
                            (h_da[hid], h_db[hid])
                        };

                        let ez_c = ez[g];
                        let ey_c = ey[g];
                        let ex_c = ex[g];

                        let dez_dy = (ez[g_y1 + i] - ez_c) * idy;
                        let dey_dz = (ey[g_z1 + i] - ey_c) * idz;
                        hx_p[idx] = da * hx_p[idx] - db * (dez_dy - dey_dz);

                        let dex_dz = (ex[g_z1 + i] - ex_c) * idz;
                        let dez_dx = (ez[g + 1] - ez_c) * inv_dx[i];
                        hy_p[idx] = da * hy_p[idx] - db * (dex_dz - dez_dx);

                        let dey_dx = (ey[g + 1] - ey_c) * inv_dx[i];
                        let dex_dy = (ex[g_y1 + i] - ex_c) * idy;
                        hz_p[idx] = da * hz_p[idx] - db * (dey_dx - dex_dy);
                    }
                }
            });
    }

    fn update_cpml_h(&mut self) {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let nx_pad = self.scene.grid.nx_padded();
        let plane = nx_pad * ny;
        let h_db = &self.scene.lut.h_db;
        let uniform_mag = self.scene.lut.uniform_magnetic;
        let db0 = h_db[0];

        // X-slabs: hy += db * psi_hy_x (since Hy has -(-dEz/dx) = +dEz/dx), hz -= db * psi_hz_x
        let cx_lo = self.cpml_x.lo_cells;
        if cx_lo > 0 {
            let face = &self.scene.cpml.xmin;
            for k in 0..nz - 1 {
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * ny + j) * cx_lo;
                    for d in 0..cx_lo {
                        let i = d;
                        let g = row + i;
                        let s = slab_row + d;
                        let db = if uniform_mag {
                            db0
                        } else {
                            h_db[unpack_h_id(self.scene.mat_ids[g])]
                        };
                        let inv_dx = self.scene.inv_dx_h[i];
                        let dez_dx = (self.ez[g + 1] - self.ez[g]) * inv_dx;
                        let dey_dx = (self.ey[g + 1] - self.ey[g]) * inv_dx;
                        let p_hy = face.b_h[d] * self.cpml_x.psi_h_a_lo[s] + face.c_h[d] * dez_dx;
                        let p_hz = face.b_h[d] * self.cpml_x.psi_h_b_lo[s] + face.c_h[d] * dey_dx;
                        self.cpml_x.psi_h_a_lo[s] = p_hy;
                        self.cpml_x.psi_h_b_lo[s] = p_hz;
                        self.hy[g] += db * p_hy;
                        self.hz[g] -= db * p_hz;
                    }
                }
            }
        }
        let cx_hi = self.cpml_x.hi_cells;
        if cx_hi > 0 {
            let face = &self.scene.cpml.xmax;
            for k in 0..nz - 1 {
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * ny + j) * cx_hi;
                    for d in 0..cx_hi {
                        let i = nx - 2 - d;
                        let g = row + i;
                        let s = slab_row + d;
                        let db = if uniform_mag {
                            db0
                        } else {
                            h_db[unpack_h_id(self.scene.mat_ids[g])]
                        };
                        let inv_dx = self.scene.inv_dx_h[i];
                        let dez_dx = (self.ez[g + 1] - self.ez[g]) * inv_dx;
                        let dey_dx = (self.ey[g + 1] - self.ey[g]) * inv_dx;
                        let p_hy = face.b_h[d] * self.cpml_x.psi_h_a_hi[s] + face.c_h[d] * dez_dx;
                        let p_hz = face.b_h[d] * self.cpml_x.psi_h_b_hi[s] + face.c_h[d] * dey_dx;
                        self.cpml_x.psi_h_a_hi[s] = p_hy;
                        self.cpml_x.psi_h_b_hi[s] = p_hz;
                        self.hy[g] += db * p_hy;
                        self.hz[g] -= db * p_hz;
                    }
                }
            }
        }

        // Y-slabs: hx -= db * psi_hx_y, hz += db * psi_hz_y
        let cy_lo = self.cpml_y.lo_cells;
        if cy_lo > 0 {
            let face = &self.scene.cpml.ymin;
            for k in 0..nz - 1 {
                for d in 0..cy_lo {
                    let j = d;
                    let inv_dy = self.scene.inv_dy_h[j];
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * cy_lo + d) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let db = if uniform_mag {
                            db0
                        } else {
                            h_db[unpack_h_id(self.scene.mat_ids[g])]
                        };
                        let dez_dy = (self.ez[g + nx_pad] - self.ez[g]) * inv_dy;
                        let dex_dy = (self.ex[g + nx_pad] - self.ex[g]) * inv_dy;
                        let p_hx = face.b_h[d] * self.cpml_y.psi_h_a_lo[s] + face.c_h[d] * dez_dy;
                        let p_hz = face.b_h[d] * self.cpml_y.psi_h_b_lo[s] + face.c_h[d] * dex_dy;
                        self.cpml_y.psi_h_a_lo[s] = p_hx;
                        self.cpml_y.psi_h_b_lo[s] = p_hz;
                        self.hx[g] -= db * p_hx;
                        self.hz[g] += db * p_hz;
                    }
                }
            }
        }
        let cy_hi = self.cpml_y.hi_cells;
        if cy_hi > 0 {
            let face = &self.scene.cpml.ymax;
            for k in 0..nz - 1 {
                for d in 0..cy_hi {
                    let j = ny - 2 - d;
                    let inv_dy = self.scene.inv_dy_h[j];
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * cy_hi + d) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let db = if uniform_mag {
                            db0
                        } else {
                            h_db[unpack_h_id(self.scene.mat_ids[g])]
                        };
                        let dez_dy = (self.ez[g + nx_pad] - self.ez[g]) * inv_dy;
                        let dex_dy = (self.ex[g + nx_pad] - self.ex[g]) * inv_dy;
                        let p_hx = face.b_h[d] * self.cpml_y.psi_h_a_hi[s] + face.c_h[d] * dez_dy;
                        let p_hz = face.b_h[d] * self.cpml_y.psi_h_b_hi[s] + face.c_h[d] * dex_dy;
                        self.cpml_y.psi_h_a_hi[s] = p_hx;
                        self.cpml_y.psi_h_b_hi[s] = p_hz;
                        self.hx[g] -= db * p_hx;
                        self.hz[g] += db * p_hz;
                    }
                }
            }
        }

        // Z-slabs: hx += db * psi_hx_z, hy -= db * psi_hy_z
        let cz_lo = self.cpml_z.lo_cells;
        if cz_lo > 0 {
            let face = &self.scene.cpml.zmin;
            for d in 0..cz_lo {
                let k = d;
                let inv_dz = self.scene.inv_dz_h[k];
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (d * ny + j) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let db = if uniform_mag {
                            db0
                        } else {
                            h_db[unpack_h_id(self.scene.mat_ids[g])]
                        };
                        let dey_dz = (self.ey[g + plane] - self.ey[g]) * inv_dz;
                        let dex_dz = (self.ex[g + plane] - self.ex[g]) * inv_dz;
                        let p_hx = face.b_h[d] * self.cpml_z.psi_h_a_lo[s] + face.c_h[d] * dey_dz;
                        let p_hy = face.b_h[d] * self.cpml_z.psi_h_b_lo[s] + face.c_h[d] * dex_dz;
                        self.cpml_z.psi_h_a_lo[s] = p_hx;
                        self.cpml_z.psi_h_b_lo[s] = p_hy;
                        self.hx[g] += db * p_hx;
                        self.hy[g] -= db * p_hy;
                    }
                }
            }
        }
        let cz_hi = self.cpml_z.hi_cells;
        if cz_hi > 0 {
            let face = &self.scene.cpml.zmax;
            for d in 0..cz_hi {
                let k = nz - 2 - d;
                let inv_dz = self.scene.inv_dz_h[k];
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (d * ny + j) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let db = if uniform_mag {
                            db0
                        } else {
                            h_db[unpack_h_id(self.scene.mat_ids[g])]
                        };
                        let dey_dz = (self.ey[g + plane] - self.ey[g]) * inv_dz;
                        let dex_dz = (self.ex[g + plane] - self.ex[g]) * inv_dz;
                        let p_hx = face.b_h[d] * self.cpml_z.psi_h_a_hi[s] + face.c_h[d] * dey_dz;
                        let p_hy = face.b_h[d] * self.cpml_z.psi_h_b_hi[s] + face.c_h[d] * dex_dz;
                        self.cpml_z.psi_h_a_hi[s] = p_hx;
                        self.cpml_z.psi_h_b_hi[s] = p_hy;
                        self.hx[g] += db * p_hx;
                        self.hy[g] -= db * p_hy;
                    }
                }
            }
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn update_e(&mut self) {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let nx_pad = self.scene.grid.nx_padded();
        let plane = nx_pad * ny;

        let hx = &self.hx;
        let hy = &self.hy;
        let hz = &self.hz;
        let mat_ids = &self.scene.mat_ids;
        let e_ca = &self.scene.lut.e_ca;
        let e_cb = &self.scene.lut.e_cb;

        let inv_dx = &self.scene.inv_dx_e_k;
        let inv_dy = &self.scene.inv_dy_e_k;
        let inv_dz = &self.scene.inv_dz_e_k;

        self.ex
            .par_chunks_mut(plane)
            .zip(self.ey.par_chunks_mut(plane))
            .zip(self.ez.par_chunks_mut(plane))
            .enumerate()
            .for_each(|(k, ((ex_p, ey_p), ez_p))| {
                let idz = inv_dz[k];
                let z0 = k * plane;
                let has_k_prev = k >= 1 && k + 1 < nz;

                for j in 0..ny - 1 {
                    let idy = inv_dy[j];
                    let row = j * nx_pad;
                    let g0 = z0 + row;
                    let has_j_prev = j >= 1;

                    for i in 0..nx - 1 {
                        let idx = row + i;
                        let g = g0 + i;
                        let packed = mat_ids[g];

                        if has_j_prev && has_k_prev {
                            let id = unpack_ex_id(packed);
                            let dhz_dy = (hz[g] - hz[g - nx_pad]) * idy;
                            let dhy_dz = (hy[g] - hy[g - plane]) * idz;
                            ex_p[idx] = e_ca[id] * ex_p[idx] + e_cb[id] * (dhz_dy - dhy_dz);
                        }

                        if i >= 1 && has_k_prev {
                            let id = unpack_ey_id(packed);
                            let dhx_dz = (hx[g] - hx[g - plane]) * idz;
                            let dhz_dx = (hz[g] - hz[g - 1]) * inv_dx[i];
                            ey_p[idx] = e_ca[id] * ey_p[idx] + e_cb[id] * (dhx_dz - dhz_dx);
                        }

                        if i >= 1 && has_j_prev && k < nz - 1 {
                            let id = unpack_ez_id(packed);
                            let dhy_dx = (hy[g] - hy[g - 1]) * inv_dx[i];
                            let dhx_dy = (hx[g] - hx[g - nx_pad]) * idy;
                            ez_p[idx] = e_ca[id] * ez_p[idx] + e_cb[id] * (dhy_dx - dhx_dy);
                        }
                    }
                }
            });
    }

    fn update_cpml_e(&mut self) {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let nx_pad = self.scene.grid.nx_padded();
        let plane = nx_pad * ny;
        let e_cb = &self.scene.lut.e_cb;

        // X-slabs: ey -= cb * psi_ey_x, ez += cb * psi_ez_x
        let cx_lo = self.cpml_x.lo_cells;
        if cx_lo > 0 {
            let face = &self.scene.cpml.xmin;
            for k in 0..nz - 1 {
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * ny + j) * cx_lo;
                    for d in 0..cx_lo {
                        let i = d + 1;
                        let g = row + i;
                        let s = slab_row + d;
                        let inv_dx = self.scene.inv_dx_e[i];
                        let packed = self.scene.mat_ids[g];

                        if k >= 1 {
                            let dhz_dx = (self.hz[g] - self.hz[g - 1]) * inv_dx;
                            let p_ey =
                                face.b_e[d] * self.cpml_x.psi_e_a_lo[s] + face.c_e[d] * dhz_dx;
                            self.cpml_x.psi_e_a_lo[s] = p_ey;
                            self.ey[g] -= e_cb[unpack_ey_id(packed)] * p_ey;
                        }
                        if j >= 1 {
                            let dhy_dx = (self.hy[g] - self.hy[g - 1]) * inv_dx;
                            let p_ez =
                                face.b_e[d] * self.cpml_x.psi_e_b_lo[s] + face.c_e[d] * dhy_dx;
                            self.cpml_x.psi_e_b_lo[s] = p_ez;
                            self.ez[g] += e_cb[unpack_ez_id(packed)] * p_ez;
                        }
                    }
                }
            }
        }
        let cx_hi = self.cpml_x.hi_cells;
        if cx_hi > 0 {
            let face = &self.scene.cpml.xmax;
            for k in 0..nz - 1 {
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * ny + j) * cx_hi;
                    for d in 0..cx_hi {
                        let i = nx - 2 - d;
                        let g = row + i;
                        let s = slab_row + d;
                        let inv_dx = self.scene.inv_dx_e[i];
                        let packed = self.scene.mat_ids[g];

                        if k >= 1 {
                            let dhz_dx = (self.hz[g] - self.hz[g - 1]) * inv_dx;
                            let p_ey =
                                face.b_e[d] * self.cpml_x.psi_e_a_hi[s] + face.c_e[d] * dhz_dx;
                            self.cpml_x.psi_e_a_hi[s] = p_ey;
                            self.ey[g] -= e_cb[unpack_ey_id(packed)] * p_ey;
                        }
                        if j >= 1 {
                            let dhy_dx = (self.hy[g] - self.hy[g - 1]) * inv_dx;
                            let p_ez =
                                face.b_e[d] * self.cpml_x.psi_e_b_hi[s] + face.c_e[d] * dhy_dx;
                            self.cpml_x.psi_e_b_hi[s] = p_ez;
                            self.ez[g] += e_cb[unpack_ez_id(packed)] * p_ez;
                        }
                    }
                }
            }
        }

        // Y-slabs: ex += cb * psi_ex_y, ez -= cb * psi_ez_y
        let cy_lo = self.cpml_y.lo_cells;
        if cy_lo > 0 {
            let face = &self.scene.cpml.ymin;
            for k in 0..nz - 1 {
                for d in 0..cy_lo {
                    let j = d + 1;
                    let inv_dy = self.scene.inv_dy_e[j];
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * cy_lo + d) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let packed = self.scene.mat_ids[g];

                        if k >= 1 {
                            let dhz_dy = (self.hz[g] - self.hz[g - nx_pad]) * inv_dy;
                            let p_ex =
                                face.b_e[d] * self.cpml_y.psi_e_a_lo[s] + face.c_e[d] * dhz_dy;
                            self.cpml_y.psi_e_a_lo[s] = p_ex;
                            self.ex[g] += e_cb[unpack_ex_id(packed)] * p_ex;
                        }
                        if i >= 1 {
                            let dhx_dy = (self.hx[g] - self.hx[g - nx_pad]) * inv_dy;
                            let p_ez =
                                face.b_e[d] * self.cpml_y.psi_e_b_lo[s] + face.c_e[d] * dhx_dy;
                            self.cpml_y.psi_e_b_lo[s] = p_ez;
                            self.ez[g] -= e_cb[unpack_ez_id(packed)] * p_ez;
                        }
                    }
                }
            }
        }
        let cy_hi = self.cpml_y.hi_cells;
        if cy_hi > 0 {
            let face = &self.scene.cpml.ymax;
            for k in 0..nz - 1 {
                for d in 0..cy_hi {
                    let j = ny - 2 - d;
                    let inv_dy = self.scene.inv_dy_e[j];
                    let row = k * plane + j * nx_pad;
                    let slab_row = (k * cy_hi + d) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let packed = self.scene.mat_ids[g];

                        if k >= 1 {
                            let dhz_dy = (self.hz[g] - self.hz[g - nx_pad]) * inv_dy;
                            let p_ex =
                                face.b_e[d] * self.cpml_y.psi_e_a_hi[s] + face.c_e[d] * dhz_dy;
                            self.cpml_y.psi_e_a_hi[s] = p_ex;
                            self.ex[g] += e_cb[unpack_ex_id(packed)] * p_ex;
                        }
                        if i >= 1 {
                            let dhx_dy = (self.hx[g] - self.hx[g - nx_pad]) * inv_dy;
                            let p_ez =
                                face.b_e[d] * self.cpml_y.psi_e_b_hi[s] + face.c_e[d] * dhx_dy;
                            self.cpml_y.psi_e_b_hi[s] = p_ez;
                            self.ez[g] -= e_cb[unpack_ez_id(packed)] * p_ez;
                        }
                    }
                }
            }
        }

        // Z-slabs: ex -= cb * psi_ex_z, ey += cb * psi_ey_z
        let cz_lo = self.cpml_z.lo_cells;
        if cz_lo > 0 {
            let face = &self.scene.cpml.zmin;
            for d in 0..cz_lo {
                let k = d + 1;
                let inv_dz = self.scene.inv_dz_e[k];
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (d * ny + j) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let packed = self.scene.mat_ids[g];

                        if j >= 1 {
                            let dhy_dz = (self.hy[g] - self.hy[g - plane]) * inv_dz;
                            let p_ex =
                                face.b_e[d] * self.cpml_z.psi_e_a_lo[s] + face.c_e[d] * dhy_dz;
                            self.cpml_z.psi_e_a_lo[s] = p_ex;
                            self.ex[g] -= e_cb[unpack_ex_id(packed)] * p_ex;
                        }
                        if i >= 1 {
                            let dhx_dz = (self.hx[g] - self.hx[g - plane]) * inv_dz;
                            let p_ey =
                                face.b_e[d] * self.cpml_z.psi_e_b_lo[s] + face.c_e[d] * dhx_dz;
                            self.cpml_z.psi_e_b_lo[s] = p_ey;
                            self.ey[g] += e_cb[unpack_ey_id(packed)] * p_ey;
                        }
                    }
                }
            }
        }
        let cz_hi = self.cpml_z.hi_cells;
        if cz_hi > 0 {
            let face = &self.scene.cpml.zmax;
            for d in 0..cz_hi {
                let k = nz - 2 - d;
                let inv_dz = self.scene.inv_dz_e[k];
                for j in 0..ny - 1 {
                    let row = k * plane + j * nx_pad;
                    let slab_row = (d * ny + j) * nx;
                    for i in 0..nx - 1 {
                        let g = row + i;
                        let s = slab_row + i;
                        let packed = self.scene.mat_ids[g];

                        if j >= 1 {
                            let dhy_dz = (self.hy[g] - self.hy[g - plane]) * inv_dz;
                            let p_ex =
                                face.b_e[d] * self.cpml_z.psi_e_a_hi[s] + face.c_e[d] * dhy_dz;
                            self.cpml_z.psi_e_a_hi[s] = p_ex;
                            self.ex[g] -= e_cb[unpack_ex_id(packed)] * p_ex;
                        }
                        if i >= 1 {
                            let dhx_dz = (self.hx[g] - self.hx[g - plane]) * inv_dz;
                            let p_ey =
                                face.b_e[d] * self.cpml_z.psi_e_b_hi[s] + face.c_e[d] * dhx_dz;
                            self.cpml_z.psi_e_b_hi[s] = p_ey;
                            self.ey[g] += e_cb[unpack_ey_id(packed)] * p_ey;
                        }
                    }
                }
            }
        }
    }

    fn apply_sources(&mut self, amp: f32) {
        if amp == 0.0 {
            return;
        }
        for src in &self.scene.sources {
            let idx = src.cell_idx as usize;
            let v = amp * src.weight;
            let target = match src.component {
                FieldComponent::Ex => &mut self.ex[idx],
                FieldComponent::Ey => &mut self.ey[idx],
                FieldComponent::Ez => &mut self.ez[idx],
                FieldComponent::Hx => &mut self.hx[idx],
                FieldComponent::Hy => &mut self.hy[idx],
                FieldComponent::Hz => &mut self.hz[idx],
            };
            if src.hard {
                *target = v;
            } else {
                *target += v;
            }
        }
    }

    fn record_probes_and_ports(&mut self) {
        for (p_spec, p_hist) in self.scene.probes.iter().zip(self.probes.iter_mut()) {
            let idx = p_spec.cell_idx as usize;
            let val = match p_spec.component {
                FieldComponent::Ex => self.ex[idx],
                FieldComponent::Ey => self.ey[idx],
                FieldComponent::Ez => self.ez[idx],
                FieldComponent::Hx => self.hx[idx],
                FieldComponent::Hy => self.hy[idx],
                FieldComponent::Hz => self.hz[idx],
            };
            p_hist.samples.push(val);
        }

        for (port_spec, port_hist) in self.scene.ports.iter().zip(self.ports.iter_mut()) {
            let mut v_sum = 0.0f32;
            for &(cell_idx, dl) in &port_spec.voltage_cells {
                let idx = cell_idx as usize;
                let e = match port_spec.axis {
                    gpuems_core::Axis::X => self.ex[idx],
                    gpuems_core::Axis::Y => self.ey[idx],
                    gpuems_core::Axis::Z => self.ez[idx],
                };
                v_sum -= e * dl;
            }
            let mut i_sum = 0.0f32;
            for &(cell_idx, comp, dl) in &port_spec.current_edges {
                let idx = cell_idx as usize;
                let h = match comp {
                    FieldComponent::Hx => self.hx[idx],
                    FieldComponent::Hy => self.hy[idx],
                    FieldComponent::Hz => self.hz[idx],
                    _ => 0.0,
                };
                i_sum += h * dl;
            }
            port_hist.voltage.push(v_sum);
            port_hist.current.push(i_sum);
        }

        // Accumulate running Huygens surface DFT for NF2FF (if enabled).
        if let Some(nf) = &self.scene.nf2ff {
            let dt = self.scene.dt;
            let t_e = self.step as f64 * dt;
            let t_h = (self.step as f64 - 0.5) * dt;
            for (fi, &freq) in nf.freqs_hz.iter().enumerate() {
                let w = 2.0 * std::f64::consts::PI * freq;
                let ce = (w * t_e).cos() as f32;
                let se = -(w * t_e).sin() as f32;
                let ch = (w * t_h).cos() as f32;
                let sh = -(w * t_h).sin() as f32;
                let buf = &mut self.nf2ff_dft[fi];
                for (p, patch) in nf.patches.iter().enumerate() {
                    let g = patch.cell_idx as usize;
                    let b = p * 12;
                    let (ex, ey, ez) = (self.ex[g], self.ey[g], self.ez[g]);
                    let (hx, hy, hz) = (self.hx[g], self.hy[g], self.hz[g]);
                    buf[b] += ex * ce;
                    buf[b + 1] += ex * se;
                    buf[b + 2] += ey * ce;
                    buf[b + 3] += ey * se;
                    buf[b + 4] += ez * ce;
                    buf[b + 5] += ez * se;
                    buf[b + 6] += hx * ch;
                    buf[b + 7] += hx * sh;
                    buf[b + 8] += hy * ch;
                    buf[b + 9] += hy * sh;
                    buf[b + 10] += hz * ch;
                    buf[b + 11] += hz * sh;
                }
            }
        }
    }

    fn compute_e_energy(&self) -> f64 {
        let sum_sq: f64 = self
            .ex
            .par_iter()
            .zip(self.ey.par_iter())
            .zip(self.ez.par_iter())
            .map(|((&a, &b), &c)| {
                let a = a as f64;
                let b = b as f64;
                let c = c as f64;
                a * a + b * b + c * c
            })
            .sum();
        0.5 * sum_sq
    }

    fn sample_quantity(&self, idx: usize, q: FieldQuantity) -> f32 {
        match q {
            FieldQuantity::Ex => self.ex[idx],
            FieldQuantity::Ey => self.ey[idx],
            FieldQuantity::Ez => self.ez[idx],
            FieldQuantity::EMag => {
                let (a, b, c) = (self.ex[idx], self.ey[idx], self.ez[idx]);
                (a * a + b * b + c * c).sqrt()
            }
            FieldQuantity::Hx => self.hx[idx],
            FieldQuantity::Hy => self.hy[idx],
            FieldQuantity::Hz => self.hz[idx],
            FieldQuantity::HMag => {
                let (a, b, c) = (self.hx[idx], self.hy[idx], self.hz[idx]);
                (a * a + b * b + c * c).sqrt()
            }
        }
    }
}

impl SolverBackend for CpuBackend {
    fn info(&self) -> BackendInfo {
        BackendInfo {
            kind: BackendChoice::Cpu,
            device_name: format!(
                "CPU Reference ({} Rayon threads)",
                rayon::current_num_threads()
            ),
        }
    }

    fn step_batch(&mut self, steps: usize) -> SolverResult<StepStats> {
        let t0 = Instant::now();
        let dt = self.scene.dt;
        for _ in 0..steps {
            let t = self.step as f64 * dt;
            let amp = self.scene.excitation.evaluate(t, self.step);
            self.update_h();
            if self.scene.cpml.any_enabled() {
                self.update_cpml_h();
            }
            self.update_e();
            if self.scene.cpml.any_enabled() {
                self.update_cpml_e();
            }
            self.apply_sources(amp);
            self.record_probes_and_ports();
            self.step += 1;
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        let mcells_per_sec =
            (self.scene.grid.cell_count() as f64 * steps as f64) / (elapsed * 1.0e6);

        let energy = self.compute_e_energy();
        if energy > self.peak_energy {
            self.peak_energy = energy;
        }
        let energy_db = if self.peak_energy > 1e-30 && energy > 1e-30 {
            (10.0 * (energy / self.peak_energy).log10()) as f32
        } else {
            -120.0
        };
        let converged = self.step >= self.scene.sim.max_steps
            || (self.step > 150
                && self.peak_energy > 0.0
                && energy_db <= self.scene.sim.end_energy_db);

        Ok(StepStats {
            step: self.step,
            sim_time_s: self.step as f64 * dt,
            energy,
            energy_db,
            mcells_per_sec,
            converged,
        })
    }

    fn read_slice(
        &self,
        plane: SlicePlane,
        index: usize,
        quantity: FieldQuantity,
    ) -> SolverResult<FieldSlice2D> {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let (width, height, max_idx) = match plane {
            SlicePlane::Xy => (nx, ny, nz - 1),
            SlicePlane::Xz => (nx, nz, ny - 1),
            SlicePlane::Yz => (ny, nz, nx - 1),
        };
        if index > max_idx {
            return Err(SolverError::InvalidSliceIndex {
                plane,
                index,
                max: max_idx,
            });
        }

        let mut values = Vec::with_capacity(width * height);
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;

        for v in 0..height {
            for u in 0..width {
                let (i, j, k) = match plane {
                    SlicePlane::Xy => (u, v, index),
                    SlicePlane::Xz => (u, index, v),
                    SlicePlane::Yz => (index, u, v),
                };
                let val = self.sample_quantity(self.scene.grid.idx(i, j, k), quantity);
                if val < min_val {
                    min_val = val;
                }
                if val > max_val {
                    max_val = val;
                }
                values.push(val);
            }
        }

        Ok(FieldSlice2D {
            plane,
            index,
            quantity,
            width,
            height,
            values,
            min_val,
            max_val,
        })
    }

    fn read_full_e_field(&self) -> SolverResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let nx = self.scene.grid.nx();
        let ny = self.scene.grid.ny();
        let nz = self.scene.grid.nz();
        let n = nx * ny * nz;
        let mut ex = Vec::with_capacity(n);
        let mut ey = Vec::with_capacity(n);
        let mut ez = Vec::with_capacity(n);
        for k in 0..nz {
            for j in 0..ny {
                let base = self.scene.grid.idx(0, j, k);
                ex.extend_from_slice(&self.ex[base..base + nx]);
                ey.extend_from_slice(&self.ey[base..base + nx]);
                ez.extend_from_slice(&self.ez[base..base + nx]);
            }
        }
        Ok((ex, ey, ez))
    }

    fn compute_farfield(
        &self,
        freq_idx: usize,
    ) -> SolverResult<Option<crate::nf2ff::FarFieldPattern>> {
        let Some(nf) = &self.scene.nf2ff else {
            return Ok(None);
        };
        let Some(buf) = self.nf2ff_dft.get(freq_idx) else {
            return Ok(None);
        };
        Ok(crate::nf2ff::compute_farfield(nf, freq_idx, buf, 37, 72))
    }

    fn probe_histories(&self) -> &[ProbeHistory] {
        &self.probes
    }

    fn port_histories(&self) -> &[PortHistory] {
        &self.ports
    }

    fn current_step(&self) -> usize {
        self.step
    }

    fn dt(&self) -> f64 {
        self.scene.dt
    }

    fn reset(&mut self) -> SolverResult<()> {
        self.ex.fill(0.0);
        self.ey.fill(0.0);
        self.ez.fill(0.0);
        self.hx.fill(0.0);
        self.hy.fill(0.0);
        self.hz.fill(0.0);
        self.cpml_x.zero();
        self.cpml_y.zero();
        self.cpml_z.zero();
        self.step = 0;
        self.peak_energy = 0.0;
        for p in &mut self.probes {
            p.samples.clear();
        }
        for p in &mut self.ports {
            p.voltage.clear();
            p.current.clear();
        }
        for buf in &mut self.nf2ff_dft {
            buf.fill(0.0);
        }
        Ok(())
    }
}
