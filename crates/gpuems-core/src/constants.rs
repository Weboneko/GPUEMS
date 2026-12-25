//! Physical constants for electromagnetic FDTD simulations (SI units).

/// Speed of light in vacuum [m/s].
pub const C0: f64 = 299_792_458.0;

/// Vacuum permeability [H/m].
pub const MU0: f64 = 4.0e-7 * std::f64::consts::PI;

/// Vacuum permittivity [F/m].
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);

/// Free-space wave impedance [Ohm].
pub const ETA0: f64 = MU0 * C0;

/// Single-precision speed of light [m/s].
pub const C0_F32: f32 = C0 as f32;

/// Single-precision vacuum permittivity [F/m].
pub const EPS0_F32: f32 = EPS0 as f32;

/// Single-precision vacuum permeability [H/m].
pub const MU0_F32: f32 = MU0 as f32;
