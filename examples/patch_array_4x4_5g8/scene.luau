-- 5.8 GHz 4x4 Single-Layer Coplanar Microstrip Patch Array (Mas Feed + 16 Inset Patches)
-- Single 0.76 mm Teflon substrate (er = 3.0, tan_d = 0.0018):
--   - Bottom layer (z = 0.00 mm): Solid copper ground plane (B.Cu)
--   - Top layer    (z = 0.76 mm): Mas 1-to-16 corporate feed + 16 co-polarized 18.27x14.64 mm
--     inset-fed patches merged on ONE metal layer (zero vias, zero middle metal layer, zero overlaps).
--
-- Modes: "phase-trim" (final 125-seg new5), "2d-taper", "row-taper", "uniform"
local MODE: string = "phase-trim"

-- Mesh resolution [mm]:
--   0.35 mm -> fast full-array GPU sweep (~4-5M cells)
--   0.20 mm -> fine production mesh (~12M cells)
local FEATURE_MM: number = 0.35

local F0: number = 5.8e9
local EPS_R: number = 3.0
local TAN_D: number = 0.0018
local H_MM: number = 0.76
local OVERLAP_MM: number = 0.05

-- 0.76 mm Teflon GPUEMS-optimized inset-fed patch (100 Ohm match @ 5.80 GHz, >1.5 mm riser clearance)
local PATCH_W: number     = ems.param("PATCH_W", 16.5, { min = 13.5, max = 18.0, unit = "mm" })
local PATCH_L: number     = ems.param("PATCH_L", 13.44, { min = 11.5, max = 15.5, unit = "mm" })
local PATCH_INSET: number = ems.param("PATCH_INSET", 4.25, { min = 1.5, max = 5.8, unit = "mm" })
local INSET_GAP: number   = 0.50      -- slot gap on each side of 100 Ohm feed neck [mm]
local DROP_STUB: number   = ems.param("DROP_STUB", 3.4, { min = 2.8, max = 4.2, unit = "mm" })

-- Board & 4x4 array lattice (25.844177 mm = 0.5 lambda0 spacing at 5.8 GHz)
local BOARD = {
    x_min = -54.0,
    x_max =  54.0,
    y_min = -48.0,
    y_max =  60.0,
}
local PAD_ROWS = { -23.966266120689653, 1.877911293103449, 27.722088706896553, 53.566266120689654 }
local PAD_COLS = { -38.76626612068965, -12.922088706896552, 12.922088706896552, 38.76626612068965 }

-- Manager-tree feed line widths and quarter-wave lengths (0.76 mm Teflon, er = 3.0)
local W50  = 1.9131233278621862
local W70  = 1.0628926418784679
local W100 = 0.5097134133751925
local Q50  = 8.298015451394285
local Q70  = 8.470433872116569
local W82  = 0.780187953116136
local W126 = 0.270753976566275
local W91  = 0.6366
local W112 = 0.3781
local Q91  = 8.596
local Q112 = 8.820

local SPINE_Y = 5.25
local SPINE_TRIM = ems.param("SPINE_TRIM", -2.0, { min = -3.0, max = 0.5, unit = "mm" })
local TRUNK_X = 25.844177413793103
local TRUNK_DELAY = ems.param("TRUNK_DELAY", 21.4, { min = 17.5, max = 24.5, unit = "mm" })
local RISER_OFFSET = 2.85
local TOP_Y = 0.5 * (PAD_ROWS[3] + PAD_ROWS[4])
local BOTTOM_Y = 0.5 * (PAD_ROWS[1] + PAD_ROWS[2])
local Y_UP = SPINE_Y - 0.5 * W70 + 0.5 * W100
local Y_LOW = 3.5
local X_SPINE_END = TRUNK_X - (Q70 + SPINE_TRIM)

local NEW5_HEIGHTS = {
    -0.40, -0.40, -0.40, -0.40,
    -2.23,  1.43,  1.43, -2.23,
     2.00,  2.00,  2.00,  2.00,
     1.52,  1.52,  1.52,  1.52,
}

local use_heights = (MODE == "phase-trim")
local row_taper = (MODE == "row-taper" or MODE == "2d-taper")
local col_taper = (MODE == "2d-taper")

local function round9(v: number): number
    return math.floor(v * 1e9 + 0.5) / 1e9
end

local segments = {}
local seen = {}

local function add_seg(x0: number, y0: number, x1: number, y1: number, w: number, role: string)
    local rx0, ry0 = round9(x0), round9(y0)
    local rx1, ry1 = round9(x1), round9(y1)
    local rw = round9(w)
    local key = string.format("%.9f,%.9f,%.9f,%.9f,%.9f,%s", rx0, ry0, rx1, ry1, rw, role)
    if not seen[key] then
        seen[key] = true
        table.insert(segments, { x0 = rx0, y0 = ry0, x1 = rx1, y1 = ry1, w = rw, role = role })
    end
end

local function add_riser(x_riser: number, y_branch: number, y_pad: number, row: number)
    if not row_taper then
        add_seg(x_riser, y_branch, x_riser, y_pad, W100, "riser")
        return
    end
    local outer = (row == 1 or row == 4)
    local w_branch = outer and W126 or W82
    local w_xf = outer and W112 or W91
    local q_xf = outer and Q112 or Q91
    local dir = (y_pad > y_branch) and 1.0 or -1.0
    local y1 = y_branch + dir * 0.5
    local y2 = y1 + dir * q_xf
    add_seg(x_riser, y_branch, x_riser, y1, w_branch, "riser_taper_stub")
    add_seg(x_riser, y1, x_riser, y2, w_xf, "riser_transformer")
    add_seg(x_riser, y2, x_riser, y_pad, W100, "riser")
end

local function add_pad_run(x_riser: number, x_pad: number, y: number, h: number)
    if math.abs(h) < 1e-9 then
        add_seg(x_riser, y, x_pad, y, W100, "pad_run")
        return
    end
    local dir = (x_pad > x_riser) and 1.0 or -1.0
    local x_a = x_riser + dir * 1.6
    local x_b = x_pad - dir * 1.6
    local y_arm = y + h
    add_seg(x_riser, y, x_a, y, W100, "pad_run")
    add_seg(x_a, y, x_a, y_arm, W100, "pad_run_delay")
    add_seg(x_a, y_arm, x_b, y_arm, W100, "pad_run_delay")
    add_seg(x_b, y_arm, x_b, y, W100, "pad_run_delay")
    add_seg(x_b, y, x_pad, y, W100, "pad_run")
end

-- Build Mas 1-to-16 corporate feed network
for row = 1, 4 do
    for col = 1, 4 do
        local sign = (col <= 2) and -1.0 or 1.0
        local side_x = sign * TRUNK_X
        add_seg(0.0, 0.0, 0.0, SPINE_Y, W50, "input")
        add_seg(0.0, SPINE_Y, sign * X_SPINE_END, SPINE_Y, W100, "spine")
        add_seg(sign * X_SPINE_END, SPINE_Y, side_x, SPINE_Y, W70, "spine_transformer")

        local w_tt = col_taper and W70 or W50
        local q_tt = col_taper and Q70 or Q50
        local y_branch: number
        if row <= 2 then
            add_seg(side_x, SPINE_Y, side_x, Y_UP, W100, "trunk")
            local x_out = sign * (TRUNK_X + 0.5 * TRUNK_DELAY)
            add_seg(side_x, Y_UP, x_out, Y_UP, W100, "trunk_delay")
            add_seg(x_out, Y_UP, x_out, Y_LOW, W100, "trunk_delay")
            add_seg(x_out, Y_LOW, side_x, Y_LOW, W100, "trunk_delay")
            add_seg(side_x, Y_LOW, side_x, BOTTOM_Y + q_tt, W100, "trunk")
            add_seg(side_x, BOTTOM_Y + q_tt, side_x, BOTTOM_Y, w_tt, "trunk_transformer")
            y_branch = BOTTOM_Y
        else
            add_seg(side_x, SPINE_Y, side_x, TOP_Y - q_tt, W100, "trunk")
            add_seg(side_x, TOP_Y - q_tt, side_x, TOP_Y, w_tt, "trunk_transformer")
            y_branch = TOP_Y
        end

        local outer_col = (col == 1 or col == 4)
        local x_riser = sign * (TRUNK_X + (outer_col and RISER_OFFSET or -RISER_OFFSET))
        local w_branch = col_taper and (outer_col and W126 or W82) or W50
        add_seg(side_x, y_branch, x_riser, y_branch, w_branch, "branch")

        local y_pad = PAD_ROWS[row]
        local x_pad = PAD_COLS[col]
        add_riser(x_riser, y_branch, y_pad, row)
        local h_trim = use_heights and NEW5_HEIGHTS[(row - 1) * 4 + col] or 0.0
        add_pad_run(x_riser, x_pad, y_pad, h_trim)
    end
end

-- Graded mesh generator
local function merge_sorted(vals: { number }, tol: number): { number }
    table.sort(vals)
    local out = {}
    for _, v in ipairs(vals) do
        if #out == 0 or (v - out[#out]) > tol then
            table.insert(out, v)
        end
    end
    return out
end

local function refine_axis(critical: { number }, feature_step: number, max_step: number): { number }
    local values = merge_sorted(critical, math.max(0.14, feature_step * 0.45))
    local out = { values[1] }
    for idx = 1, #values - 1 do
        local a, b = values[idx], values[idx + 1]
        local span = b - a
        if span > 1e-6 then
            local step_use = (span <= 3.0) and feature_step or max_step
            local n = math.max(1, math.ceil(span / step_use - 1e-9))
            for k = 1, n do
                table.insert(out, a + span * k / n)
            end
        end
    end
    return out
end

local air_mm = 18.0 -- ~0.35 lambda0 XY margin around board (8 CPML + 2 NF2FF + free air)
local max_xy = math.max(1.1, FEATURE_MM * 3.0)

local x_crit = { BOARD.x_min - air_mm, BOARD.x_min, 0.0, BOARD.x_max, BOARD.x_max + air_mm }
local y_crit = { BOARD.y_min - air_mm, BOARD.y_min, 0.0, BOARD.y_max, BOARD.y_max + air_mm }

for _, s in ipairs(segments) do
    if math.abs(s.x0 - s.x1) < 1e-9 then
        table.insert(x_crit, s.x0 - 0.5 * s.w)
        table.insert(x_crit, s.x0 + 0.5 * s.w)
    else
        table.insert(y_crit, s.y0 - 0.5 * s.w)
        table.insert(y_crit, s.y0 + 0.5 * s.w)
    end
end
for _, px in ipairs(PAD_COLS) do
    table.insert(x_crit, px - 0.5 * PATCH_W)
    table.insert(x_crit, px - 0.5 * W100 - INSET_GAP)
    table.insert(x_crit, px - 0.5 * W100)
    table.insert(x_crit, px + 0.5 * W100)
    table.insert(x_crit, px + 0.5 * W100 + INSET_GAP)
    table.insert(x_crit, px + 0.5 * PATCH_W)
end
for _, py in ipairs(PAD_ROWS) do
    local y_top = py - DROP_STUB
    table.insert(y_crit, py)
    table.insert(y_crit, y_top)
    table.insert(y_crit, y_top - PATCH_INSET)
    table.insert(y_crit, y_top - PATCH_L)
end

local x_lines = refine_axis(x_crit, FEATURE_MM, max_xy)
local y_lines = refine_axis(y_crit, FEATURE_MM, max_xy)

-- Single-substrate Z mesh: >=14 air cells below ground (clears 8-cell CPML + NF2FF box),
-- 4 cells inside 0.76 mm Teflon [0..h], >=19 air cells above patches for clean radiation & NF2FF.
local z_lo = refine_axis({ -15.0, 0.0 }, FEATURE_MM, 1.1)
local z_hi = refine_axis({ H_MM, H_MM + 22.0 }, FEATURE_MM, 1.2)
local n_sub = 4
local z_lines = {}
for i = 1, #z_lo - 1 do table.insert(z_lines, z_lo[i]) end
for k = 0, n_sub do table.insert(z_lines, H_MM * k / n_sub) end
for i = 2, #z_hi do table.insert(z_lines, z_hi[i]) end

ems.name(string.format("5.8 GHz 4x4 Single-Layer Patch Array (%s)", MODE))
ems.grid({ x = x_lines, y = y_lines, z = z_lines, unit = 1e-3 })

ems.boundaries({
    xmin = "cpml", xmax = "cpml",
    ymin = "cpml", ymax = "cpml",
    zmin = "cpml", zmax = "cpml",
    pml_cells = 8,
})

local sigma_sub = TAN_D * 2.0 * math.pi * F0 * 8.8541878128e-12 * EPS_R
ems.material("teflon", { eps_r = EPS_R, sigma = sigma_sub, color = { 0.22, 0.56, 0.34, 0.45 } })
ems.material("ground", { pec = true, color = { 0.42, 0.38, 0.85, 0.85 } })
ems.material("copper", { pec = true, color = { 1.00, 0.67, 0.25, 1.00 } })

-- Single 0.76 mm Teflon substrate & solid bottom ground plane (B.Cu at z = 0)
ems.box("teflon", {
    start = { BOARD.x_min, BOARD.y_min, 0.0 },
    stop  = { BOARD.x_max, BOARD.y_max, H_MM },
    priority = 1,
})
ems.box("ground", {
    start = { BOARD.x_min, BOARD.y_min, 0.0 },
    stop  = { BOARD.x_max, BOARD.y_max, 0.0 },
    priority = 10,
})

-- Single Top Copper Layer (F.Cu at z = h): Mas 1-to-16 corporate feed
for _, s in ipairs(segments) do
    if math.abs(s.x0 - s.x1) < 1e-9 then
        ems.box("copper", {
            start = { s.x0 - 0.5 * s.w, math.min(s.y0, s.y1) - OVERLAP_MM, H_MM },
            stop  = { s.x0 + 0.5 * s.w, math.max(s.y0, s.y1) + OVERLAP_MM, H_MM },
            priority = 12,
        })
    else
        ems.box("copper", {
            start = { math.min(s.x0, s.x1) - OVERLAP_MM, s.y0 - 0.5 * s.w, H_MM },
            stop  = { math.max(s.x0, s.x1) + OVERLAP_MM, s.y0 + 0.5 * s.w, H_MM },
            priority = 12,
        })
    end
end

-- Same Top Copper Layer (F.Cu at z = h): 16 co-polarized inset-fed patches
for _, py in ipairs(PAD_ROWS) do
    for _, px in ipairs(PAD_COLS) do
        local y_top = py - DROP_STUB
        local y_ins = y_top - PATCH_INSET
        local y_bot = y_top - PATCH_L
        -- 100 Ohm drop stub + inset feed neck from pad (px, py) down into patch
        ems.box("copper", {
            start = { px - 0.5 * W100, y_ins - OVERLAP_MM, H_MM },
            stop  = { px + 0.5 * W100, py + 0.5 * W100, H_MM },
            priority = 12,
        })
        -- Left & right upper inset wings
        ems.box("copper", {
            start = { px - 0.5 * PATCH_W, y_ins, H_MM },
            stop  = { px - 0.5 * W100 - INSET_GAP, y_top, H_MM },
            priority = 12,
        })
        ems.box("copper", {
            start = { px + 0.5 * W100 + INSET_GAP, y_ins, H_MM },
            stop  = { px + 0.5 * PATCH_W, y_top, H_MM },
            priority = 12,
        })
        -- Main lower radiating body behind inset
        ems.box("copper", {
            start = { px - 0.5 * PATCH_W, y_bot, H_MM },
            stop  = { px + 0.5 * PATCH_W, y_ins + OVERLAP_MM, H_MM },
            priority = 12,
        })
    end
end

-- Full-width 50 Ohm microstrip input port at y = 0.0 between ground (z = 0) and top copper (z = h)
ems.excite_gaussian({ f0 = F0, fc = 0.8e9 })
ems.lumped_port({
    id = 1,
    r = 50.0,
    axis = "z",
    start = { -0.5 * W50, 0.0, 0.0 },
    stop  = {  0.5 * W50, 0.0, H_MM },
    excite = true,
    amplitude = 1.0,
})

ems.probe({ name = "broadside_ey", pos = { 0.0, 11.8, H_MM + 10.0 }, field = "ey" })
ems.nf2ff({ freqs = { F0 }, margin = 2 })
ems.sim({ max_steps = 45000, end_energy_db = -35.0 })

print(string.format(
    "Loaded 5.8 GHz 4x4 Single-Layer Patch Array [%s] | %d feed segs + 16 inset patches on F.Cu | grid %dx%dx%d (%.2fM cells)",
    MODE, #segments, #x_lines, #y_lines, #z_lines,
    (#x_lines * #y_lines * #z_lines) / 1e6
))
