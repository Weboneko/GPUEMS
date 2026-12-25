/// Built-in Luau starter scene preset.
#[derive(Debug, Clone, Copy)]
pub struct ScenePreset {
    pub id: &'static str,
    pub label: &'static str,
    pub source: &'static str,
}

pub const PRESETS: &[ScenePreset] = &[
    ScenePreset {
        id: "dipole",
        label: "2.4 GHz Half-Wave Dipole (CPML)",
        source: DIPOLE_PRESET,
    },
    ScenePreset {
        id: "pec_cavity",
        label: "PEC Rectangular Cavity (TE110)",
        source: PEC_CAVITY_PRESET,
    },
    ScenePreset {
        id: "microstrip",
        label: "Microstrip Line on FR-4 (50 Ohm Port)",
        source: MICROSTRIP_PRESET,
    },
];

pub const DIPOLE_PRESET: &str = r#"-- 2.4 GHz Half-Wave Dipole in Free Space (CPML absorbing boundaries)
-- Coordinates in millimeters (unit = 1e-3).

ems.name("2.4 GHz Half-Wave Dipole")

local unit: number = 1e-3 -- mm
ems.grid({
    x = ems.linspace(-48, 48, 96),
    y = ems.linspace(-48, 48, 96),
    z = ems.linspace(-48, 48, 96),
    unit = unit,
})

ems.boundaries({
    xmin = "cpml", xmax = "cpml",
    ymin = "cpml", ymax = "cpml",
    zmin = "cpml", zmax = "cpml",
    pml_cells = 8,
})

ems.material("copper", { pec = true, color = { 1.0, 0.67, 0.25, 0.95 } })

-- Two dipole arms along Z with a 2 mm feed gap at the origin (total length ~60 mm)
ems.cylinder("copper", {
    start = { 0, 0, 1.5 },
    stop  = { 0, 0, 30.0 },
    radius = 1.2,
    priority = 10,
})
ems.cylinder("copper", {
    start = { 0, 0, -30.0 },
    stop  = { 0, 0, -1.5 },
    radius = 1.2,
    priority = 10,
})

ems.excite_gaussian({ f0 = 2.4e9, fc = 1.5e9 })

ems.lumped_port({
    id = 1,
    r = 50.0,
    axis = "z",
    start = { 0, 0, -1.5 },
    stop  = { 0, 0, 1.5 },
    excite = true,
    amplitude = 1.0,
})

ems.probe({ name = "near_ez", pos = { 16, 0, 0 }, field = "ez" })
ems.nf2ff({ freqs = { 2.4e9 }, margin = 2 })
ems.sim({ max_steps = 2000, end_energy_db = -50 })

print("Loaded 2.4 GHz dipole preset (96x96x96 grid)")
"#;

pub const PEC_CAVITY_PRESET: &str = r#"-- PEC Rectangular Resonator Cavity (60 x 40 x 20 mm)
-- Analytical TE110 resonance: f110 = (c0/2) * sqrt((1/0.06)^2 + (1/0.04)^2) ~= 4.504 GHz

ems.name("PEC Cavity TE110")

ems.grid({
    x = ems.linspace(0, 60, 61),
    y = ems.linspace(0, 40, 41),
    z = ems.linspace(0, 20, 21),
    unit = 1e-3,
})

ems.boundaries({
    xmin = "pec", xmax = "pec",
    ymin = "pec", ymax = "pec",
    zmin = "pec", zmax = "pec",
})

ems.excite_gaussian({ f0 = 4.5e9, fc = 2.5e9 })

ems.source({
    field = "ez",
    start = { 20, 15, 10 },
    stop  = { 20, 15, 10 },
    amplitude = 1.0,
    hard = false,
})

ems.probe({ name = "cavity_ez", pos = { 42, 26, 10 }, field = "ez" })
ems.sim({ max_steps = 4000, end_energy_db = -80 })

print("Loaded PEC rectangular cavity (analytical TE110 ~= 4.504 GHz)")
"#;

pub const MICROSTRIP_PRESET: &str = r#"-- 50 Ohm Microstrip Transmission Line on FR-4 (eps_r = 4.4)
ems.name("FR-4 Microstrip Line")

ems.grid({
    x = ems.linspace(-32, 32, 96),
    y = ems.linspace(-16, 16, 64),
    z = ems.linspace(-8, 16, 48),
    unit = 1e-3,
})

ems.boundaries({
    xmin = "cpml", xmax = "cpml",
    ymin = "cpml", ymax = "cpml",
    zmin = "cpml", zmax = "cpml",
    pml_cells = 8,
})

ems.material("fr4", { eps_r = 4.4, sigma = 0.002, color = { 0.22, 0.55, 0.32, 0.6 } })
ems.material("copper", { pec = true, color = { 1.0, 0.67, 0.25, 0.95 } })

-- FR-4 substrate (1.6 mm thick)
ems.box("fr4", {
    start = { -22, -10, 0.0 },
    stop  = {  22,  10, 1.6 },
    priority = 1,
})

-- Bottom copper ground plane
ems.box("copper", {
    start = { -22, -10, -0.4 },
    stop  = {  22,  10,  0.0 },
    priority = 5,
})

-- Top 3.0 mm wide microstrip trace
ems.box("copper", {
    start = { -20, -1.5, 1.6 },
    stop  = {  20,  1.5, 2.0 },
    priority = 10,
})

ems.excite_gaussian({ f0 = 3.0e9, fc = 2.5e9 })

-- Input 50 Ohm lumped port at x = -20 mm
ems.lumped_port({
    id = 1,
    r = 50.0,
    axis = "z",
    start = { -20, -1.5, 0.0 },
    stop  = { -20,  1.5, 1.6 },
    excite = true,
    amplitude = 1.0,
})

-- Matched 50 Ohm load port at x = +20 mm
ems.lumped_port({
    id = 2,
    r = 50.0,
    axis = "z",
    start = { 20, -1.5, 0.0 },
    stop  = { 20,  1.5, 1.6 },
    excite = false,
    amplitude = 0.0,
})

ems.probe({ name = "mid_ez", pos = { 0, 0, 0.8 }, field = "ez" })
ems.sim({ max_steps = 2500, end_energy_db = -50 })

print("Loaded FR-4 microstrip preset (96x64x48 grid)")
"#;
