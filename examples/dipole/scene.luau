-- 2.4 GHz Half-Wave Dipole in Free Space (CPML absorbing boundaries)
ems.name("2.4 GHz Half-Wave Dipole")

local unit: number = 1e-3 -- millimeters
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
ems.sim({ max_steps = 2000, end_energy_db = -50 })

print("Loaded 2.4 GHz dipole example")
