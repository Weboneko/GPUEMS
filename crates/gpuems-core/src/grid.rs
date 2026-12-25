use serde::{Deserialize, Serialize};

use crate::constants::C0;
use crate::error::{CoreError, CoreResult};

/// Warp alignment width (32 floats = 128 bytes) for coalesced GPU memory access.
pub const WARP_ALIGN: usize = 32;

/// Round `n` up to the next multiple of `WARP_ALIGN`.
#[inline]
pub const fn align_warp(n: usize) -> usize {
    n.div_ceil(WARP_ALIGN) * WARP_ALIGN
}

/// Rectilinear 3D Yee grid (supports both uniform and graded/non-uniform lines).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grid3D {
    /// Grid line positions along X [m], strictly ascending.
    pub x: Vec<f64>,
    /// Grid line positions along Y [m], strictly ascending.
    pub y: Vec<f64>,
    /// Grid line positions along Z [m], strictly ascending.
    pub z: Vec<f64>,
}

impl Grid3D {
    /// Create a rectilinear grid from explicit ascending coordinate lines in meters.
    pub fn from_lines(x: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> CoreResult<Self> {
        validate_axis('x', &x)?;
        validate_axis('y', &y)?;
        validate_axis('z', &z)?;
        Ok(Self { x, y, z })
    }

    /// Create a uniform rectilinear grid centered around the origin.
    pub fn uniform(nx: usize, ny: usize, nz: usize, dx: f64, dy: f64, dz: f64) -> CoreResult<Self> {
        if dx <= 0.0 || !dx.is_finite() {
            return Err(CoreError::InvalidGrid {
                axis: 'x',
                reason: "dx must be positive and finite".into(),
            });
        }
        if dy <= 0.0 || !dy.is_finite() {
            return Err(CoreError::InvalidGrid {
                axis: 'y',
                reason: "dy must be positive and finite".into(),
            });
        }
        if dz <= 0.0 || !dz.is_finite() {
            return Err(CoreError::InvalidGrid {
                axis: 'z',
                reason: "dz must be positive and finite".into(),
            });
        }
        let x0 = -0.5 * (nx.saturating_sub(1) as f64) * dx;
        let y0 = -0.5 * (ny.saturating_sub(1) as f64) * dy;
        let z0 = -0.5 * (nz.saturating_sub(1) as f64) * dz;
        let x = (0..nx).map(|i| x0 + i as f64 * dx).collect();
        let y = (0..ny).map(|j| y0 + j as f64 * dy).collect();
        let z = (0..nz).map(|k| z0 + k as f64 * dz).collect();
        Self::from_lines(x, y, z)
    }

    #[inline]
    pub fn nx(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.y.len()
    }

    #[inline]
    pub fn nz(&self) -> usize {
        self.z.len()
    }

    /// X stride padded to a 32-float warp boundary for coalesced GPU loads/stores.
    #[inline]
    pub fn nx_padded(&self) -> usize {
        align_warp(self.nx())
    }

    /// Logical number of grid nodes.
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.nx() * self.ny() * self.nz()
    }

    /// Total number of `f32` slots per SoA field array (with warp-aligned X stride).
    #[inline]
    pub fn padded_len(&self) -> usize {
        self.nx_padded() * self.ny() * self.nz()
    }

    /// Flat SoA index with X as the contiguous unit-stride inner axis.
    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx_padded() * (j + self.ny() * k)
    }

    /// Minimum spacing along each axis `(dx_min, dy_min, dz_min)`.
    pub fn min_deltas(&self) -> (f64, f64, f64) {
        (min_diff(&self.x), min_diff(&self.y), min_diff(&self.z))
    }

    /// Courant-Friedrichs-Lewy (CFL) stable timestep [s] for free space.
    pub fn cfl_dt(&self, safety: f64) -> f64 {
        let (dx, dy, dz) = self.min_deltas();
        let inv_diag = (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz)).sqrt();
        safety / (C0 * inv_diag)
    }

    /// Primal cell sizes `dx[i] = x[i+1] - x[i]` (last element repeats previous).
    pub fn dx_primal(&self) -> Vec<f32> {
        primal_deltas(&self.x)
    }

    pub fn dy_primal(&self) -> Vec<f32> {
        primal_deltas(&self.y)
    }

    pub fn dz_primal(&self) -> Vec<f32> {
        primal_deltas(&self.z)
    }

    /// Dual cell sizes centered on primal nodes: `0.5 * (dx[i-1] + dx[i])`.
    pub fn dx_dual(&self) -> Vec<f32> {
        dual_deltas(&self.x)
    }

    pub fn dy_dual(&self) -> Vec<f32> {
        dual_deltas(&self.y)
    }

    pub fn dz_dual(&self) -> Vec<f32> {
        dual_deltas(&self.z)
    }

    /// Inverse primal cell sizes `1 / dx` for H-field curl updates (length = `nx`).
    pub fn inv_dx_h(&self) -> Vec<f32> {
        self.dx_primal().into_iter().map(|d| 1.0 / d).collect()
    }

    pub fn inv_dy_h(&self) -> Vec<f32> {
        self.dy_primal().into_iter().map(|d| 1.0 / d).collect()
    }

    pub fn inv_dz_h(&self) -> Vec<f32> {
        self.dz_primal().into_iter().map(|d| 1.0 / d).collect()
    }

    /// Inverse dual cell sizes `1 / dx_dual` for E-field curl updates (length = `nx`).
    pub fn inv_dx_e(&self) -> Vec<f32> {
        self.dx_dual().into_iter().map(|d| 1.0 / d).collect()
    }

    pub fn inv_dy_e(&self) -> Vec<f32> {
        self.dy_dual().into_iter().map(|d| 1.0 / d).collect()
    }

    pub fn inv_dz_e(&self) -> Vec<f32> {
        self.dz_dual().into_iter().map(|d| 1.0 / d).collect()
    }

    /// Find nearest grid line index along X.
    pub fn nearest_x(&self, coord: f64) -> usize {
        nearest_index(&self.x, coord)
    }

    /// Find nearest grid line index along Y.
    pub fn nearest_y(&self, coord: f64) -> usize {
        nearest_index(&self.y, coord)
    }

    /// Find nearest grid line index along Z.
    pub fn nearest_z(&self, coord: f64) -> usize {
        nearest_index(&self.z, coord)
    }

    /// Index range `[start, end]` inclusive of lines covering `[a, b]`.
    pub fn range_x(&self, a: f64, b: f64) -> (usize, usize) {
        let lo = a.min(b);
        let hi = a.max(b);
        (self.nearest_x(lo), self.nearest_x(hi))
    }

    pub fn range_y(&self, a: f64, b: f64) -> (usize, usize) {
        let lo = a.min(b);
        let hi = a.max(b);
        (self.nearest_y(lo), self.nearest_y(hi))
    }

    pub fn range_z(&self, a: f64, b: f64) -> (usize, usize) {
        let lo = a.min(b);
        let hi = a.max(b);
        (self.nearest_z(lo), self.nearest_z(hi))
    }

    /// Bounding box `([xmin, ymin, zmin], [xmax, ymax, zmax])` in meters.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (
            [self.x[0], self.y[0], self.z[0]],
            [
                *self.x.last().unwrap(),
                *self.y.last().unwrap(),
                *self.z.last().unwrap(),
            ],
        )
    }
}

fn validate_axis(axis: char, lines: &[f64]) -> CoreResult<()> {
    if lines.len() < 4 {
        return Err(CoreError::InvalidGrid {
            axis,
            reason: format!("need at least 4 grid lines, got {}", lines.len()),
        });
    }
    for (i, &v) in lines.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::InvalidGrid {
                axis,
                reason: format!("non-finite coordinate at index {i}"),
            });
        }
        if i > 0 && v <= lines[i - 1] {
            return Err(CoreError::InvalidGrid {
                axis,
                reason: format!(
                    "coordinates must be strictly ascending (index {i}: {} <= {})",
                    v,
                    lines[i - 1]
                ),
            });
        }
    }
    Ok(())
}

fn min_diff(lines: &[f64]) -> f64 {
    lines
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min)
}

fn primal_deltas(lines: &[f64]) -> Vec<f32> {
    let n = lines.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n - 1 {
        out.push((lines[i + 1] - lines[i]) as f32);
    }
    out.push(*out.last().unwrap());
    out
}

fn dual_deltas(lines: &[f64]) -> Vec<f32> {
    let n = lines.len();
    let mut out = Vec::with_capacity(n);
    out.push((lines[1] - lines[0]) as f32);
    for i in 1..n - 1 {
        out.push((0.5 * (lines[i + 1] - lines[i - 1])) as f32);
    }
    out.push((lines[n - 1] - lines[n - 2]) as f32);
    out
}

fn nearest_index(lines: &[f64], target: f64) -> usize {
    match lines.binary_search_by(|v| v.total_cmp(&target)) {
        Ok(idx) => idx,
        Err(0) => 0,
        Err(i) if i >= lines.len() => lines.len() - 1,
        Err(i) => {
            if (lines[i] - target).abs() < (target - lines[i - 1]).abs() {
                i
            } else {
                i - 1
            }
        }
    }
}
