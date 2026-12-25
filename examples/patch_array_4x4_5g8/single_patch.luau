-- Single 5.8 GHz Inset-Fed Microstrip Patch Element on 0.76 mm Teflon (GPUEMS Optimized)
-- Tuned for 100 Ohm match at 5.80 GHz with increased coplanar clearance for 4x4 single-layer array.

local F0: number = 5.8e9
local EPS_R: number = 3.0
local TAN_D: number = 0.0018
local H: number = 0.76

local PATCH_W: number = ems.param("PATCH_W", 16.5, { min = 13.0, max = 20.0, unit = "mm" })
local PATCH_L: number = ems.param("PATCH_L", 13.62, { min = 11.5, max = 16.0, unit = "mm" })
local INSET: number   = ems.param("INSET", 4.55, { min = 1.5, max = 6.0, unit = "mm" })
local GAP: number     = ems.param("GAP", 0.5, { min = 0.25, max = 1.5, unit = "mm" })
local FEED_W: number = 0.51
local FEED_L: number = 6.00

local BOARD_X: number = 18.0
local BOARD_Y_MIN: number = -14.0
local BOARD_Y_MAX: number =  18.0
local AIR_XY: number = 16.0
local AIR_Z_LO: number = 15.0  -- >= 14 cells below ground (8 CPML + 2 NF2FF margin + 4 air buffer)
local AIR_Z_HI: number = 22.0  -- >= 20 cells above patch  (8 CPML + 2 NF2FF margin + 10 air buffer)

local function graded(keys: { number }, max_step: number, tol: number): { number }
    table.sort(keys)
    local uniq = {}
    for _, v in ipairs(keys) do
        if #uniq == 0 or (v - uniq[#uniq]) > tol then table.insert(uniq, v) end
    end
    local out = { uniq[1] }
    for i = 1, #uniq - 1 do
        local a, b = uniq[i], uniq[i + 1]
        local n = math.max(1, math.ceil((b - a) / max_step - 1e-9))
        for k = 1, n do table.insert(out, a + (b - a) * k / n) end
    end
    return out
end

local x_lines = graded({
    -BOARD_X - AIR_XY, -BOARD_X, -0.5 * PATCH_W,
    -0.5 * FEED_W - GAP, -0.5 * FEED_W, 0.0, 0.5 * FEED_W, 0.5 * FEED_W + GAP,
    0.5 * PATCH_W, BOARD_X, BOARD_X + AIR_XY,
}, 0.65, 0.12)

local y_lines = graded({
    BOARD_Y_MIN - AIR_XY, BOARD_Y_MIN, -FEED_L, 0.0, INSET, PATCH_L, BOARD_Y_MAX, BOARD_Y_MAX + AIR_XY,
}, 0.65, 0.12)

local z_lo = graded({ -AIR_Z_LO, 0.0 }, 1.0, 0.10)
local z_hi = graded({ H, H + AIR_Z_HI }, 1.0, 0.10)
local z_lines = {}
for i = 1, #z_lo - 1 do table.insert(z_lines, z_lo[i]) end
for k = 0, 4 do table.insert(z_lines, H * k / 4) end
for i = 2, #z_hi do table.insert(z_lines, z_hi[i]) end

ems.name("Single 5.8 GHz Teflon Inset Patch (Optimized)")
ems.grid({ x = x_lines, y = y_lines, z = z_lines, unit = 1e-3 })

ems.boundaries({
    xmin = "cpml", xmax = "cpml",
    ymin = "cpml", ymax = "cpml",
    zmin = "cpml", zmax = "cpml",
    pml_cells = 8,
})

local sigma_sub = TAN_D * 2.0 * math.pi * F0 * 8.8541878128e-12 * EPS_R
ems.material("teflon", { eps_r = EPS_R, sigma = sigma_sub, color = { 0.22, 0.56, 0.34, 0.50 } })
ems.material("copper", { pec = true, color = { 1.00, 0.67, 0.25, 1.00 } })

-- Substrate & solid ground plane
ems.box("teflon", { start = { -BOARD_X, BOARD_Y_MIN, 0.0 }, stop = { BOARD_X, BOARD_Y_MAX, H }, priority = 1 })
ems.box("copper", { start = { -BOARD_X, BOARD_Y_MIN, 0.0 }, stop = { BOARD_X, BOARD_Y_MAX, 0.0 }, priority = 10 })

-- Inset-fed patch copper at z = H (resonant along Y)
ems.box("copper", { start = { -0.5 * FEED_W, -FEED_L, H }, stop = { 0.5 * FEED_W, INSET + 0.05, H }, priority = 12 })
ems.box("copper", { start = { -0.5 * PATCH_W, 0.0, H }, stop = { -0.5 * FEED_W - GAP, PATCH_L, H }, priority = 12 })
ems.box("copper", { start = {  0.5 * FEED_W + GAP, 0.0, H }, stop = {  0.5 * PATCH_W, PATCH_L, H }, priority = 12 })
ems.box("copper", { start = { -0.5 * PATCH_W, INSET, H }, stop = {  0.5 * PATCH_W, PATCH_L, H }, priority = 12 })

ems.excite_gaussian({ f0 = F0, fc = 1.2e9 })
ems.lumped_port({
    id = 1,
    r = 100.0,
    axis = "z",
    start = { -0.5 * FEED_W, -FEED_L, 0.0 },
    stop  = {  0.5 * FEED_W, -FEED_L, H },
    excite = true,
    amplitude = 1.0,
})

ems.probe({ name = "broadside_ey", pos = { 0.0, 0.5 * PATCH_L, H + 8.0 }, field = "ey" })
ems.nf2ff({ freqs = { F0 }, margin = 2 })
ems.sim({ max_steps = 18000, end_energy_db = -40.0 })

print(string.format(
    "Loaded Single 5.8 GHz Inset Patch (%.2fx%.2f mm, inset %.2f mm) | grid %dx%dx%d (%.2fM cells)",
    PATCH_W, PATCH_L, INSET, #x_lines, #y_lines, #z_lines, (#x_lines * #y_lines * #z_lines) / 1e6
))
