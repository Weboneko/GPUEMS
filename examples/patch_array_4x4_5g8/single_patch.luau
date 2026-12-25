-- Single 5.8 GHz Inset-Fed Microstrip Patch Element on 0.76 mm Teflon (Mas Synthesis)
-- Dimensions from Mas/ToolKit/README.md:
--   Patch: 18.27 x 14.64 mm, inset 4.20 mm, 100 Ohm feed width 0.51 mm, er = 3.0, h = 0.76 mm

local F0: number = 5.8e9
local EPS_R: number = 3.0
local TAN_D: number = 0.0018
local H: number = 0.76

local PATCH_W: number = 18.27
local PATCH_L: number = 14.64
local INSET: number = 4.20
local GAP: number = 0.50
local FEED_W: number = 0.51
local FEED_L: number = 6.00

local BOARD_X: number = 18.0
local BOARD_Y_MIN: number = -14.0
local BOARD_Y_MAX: number =  18.0
local AIR: number = 14.0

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
    -BOARD_X - AIR, -BOARD_X, -0.5 * PATCH_W,
    -0.5 * FEED_W - GAP, -0.5 * FEED_W, 0.0, 0.5 * FEED_W, 0.5 * FEED_W + GAP,
    0.5 * PATCH_W, BOARD_X, BOARD_X + AIR,
}, 0.75, 0.12)

local y_lines = graded({
    BOARD_Y_MIN - AIR, BOARD_Y_MIN, -FEED_L, 0.0, INSET, PATCH_L, BOARD_Y_MAX, BOARD_Y_MAX + AIR,
}, 0.75, 0.12)

local z_lines = graded({
    -AIR * 0.6, 0.0, H * 0.25, H * 0.5, H * 0.75, H, H + AIR,
}, 1.0, 0.10)

ems.name("Single 5.8 GHz Teflon Inset Patch")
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
ems.box("copper", { start = { -0.5 * FEED_W, -FEED_L, H }, stop = { 0.5 * FEED_W, INSET, H }, priority = 12 })
ems.box("copper", { start = { -0.5 * PATCH_W, 0.0, H }, stop = { -0.5 * FEED_W - GAP, PATCH_L, H }, priority = 12 })
ems.box("copper", { start = {  0.5 * FEED_W + GAP, 0.0, H }, stop = {  0.5 * PATCH_W, PATCH_L, H }, priority = 12 })
ems.box("copper", { start = { -0.5 * PATCH_W, INSET, H }, stop = {  0.5 * PATCH_W, PATCH_L, H }, priority = 12 })

ems.excite_gaussian({ f0 = F0, fc = 1.2e9 })
ems.lumped_port({
    id = 1,
    r = 100.0,
    axis = "z",
    start = { 0.0, -FEED_L, 0.0 },
    stop  = { 0.0, -FEED_L, H },
    excite = true,
    amplitude = 1.0,
})

ems.probe({ name = "broadside_ey", pos = { 0.0, 0.5 * PATCH_L, H + 8.0 }, field = "ey" })
ems.nf2ff({ freqs = { F0 }, margin = 2 })
ems.sim({ max_steps = 8000, end_energy_db = -45.0 })

print(string.format(
    "Loaded Single 5.8 GHz Inset Patch (18.27x14.64 mm) | grid %dx%dx%d (%.2fM cells)",
    #x_lines, #y_lines, #z_lines, (#x_lines * #y_lines * #z_lines) / 1e6
))
