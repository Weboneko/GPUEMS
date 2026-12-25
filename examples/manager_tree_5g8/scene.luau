-- 5.8 GHz 4x4 Manager-Tree Corporate Feed Network (Mas / 0.76 mm Teflon)
-- Parametric Luau port of Mas/ToolKit/recreate_manager_tree.py + em_eval.py.
--
-- Modes:
--   "phase-trim" : Final verified new5 board (125 segments, OpenEMS S11 -16.26 dB, 5.70 deg spread)
--   "2d-taper"   : Approximate 2-D amplitude taper (93 segments, straight pad runs)
--   "row-taper"  : Row amplitude taper (no phase trims)
--   "uniform"    : Uniform amplitude, straight pad runs
local MODE: string = "phase-trim"

-- Feature mesh resolution in mm:
--   0.25 mm -> fast GPU iteration (~5M cells)
--   0.15 mm -> matches em_076_2d_taper_approx OpenEMS benchmark (~13M cells)
--   0.10 mm -> matches final high-res OpenEMS verification (~26M cells)
local FEATURE_MM: number = 0.25

local F0: number = 5.8e9
local EPS_R: number = 3.0
local TAN_D: number = 0.0018
local H_MM: number = 0.76
local OVERLAP_MM: number = 0.05

-- Board & 4x4 pad grid (mm)
local BOARD = {
    x_min = -53.89126612068965,
    x_max =  53.89126612068965,
    y_min = -59.566266120689654,
    y_max =  59.566266120689654,
}
local PAD_ROWS = { -23.966266120689653, 1.877911293103449, 27.722088706896553, 53.566266120689654 }
local PAD_COLS = { -38.76626612068965, -12.922088706896552, 12.922088706896552, 38.76626612068965 }

-- 0.76 mm Teflon (er=3.0) line widths and quarter-wave lengths (mm)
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
local SPINE_TRIM = -2.0
local TRUNK_X = 25.844177413793103
local TRUNK_DELAY = 19.1
local RISER_OFFSET = 2.85
local TOP_Y = 0.5 * (PAD_ROWS[3] + PAD_ROWS[4])
local BOTTOM_Y = 0.5 * (PAD_ROWS[1] + PAD_ROWS[2])
local Y_UP = SPINE_Y - 0.5 * W70 + 0.5 * W100
local Y_LOW = 3.5
local X_SPINE_END = TRUNK_X - (Q70 + SPINE_TRIM)

-- Final verified new5 raised-U phase trim heights (row-major, 1-indexed)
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

-- Build all 16 deduplicated corporate feed branches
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

-- Recover the 17 lumped-port coordinates (1x 50 Ohm input + 16x 100 Ohm pad outputs)
local port_pos = { { x = 0.0, y = 0.5, r = 50.0, excite = true } }
for row = 1, 4 do
    for col = 1, 4 do
        local px, py = PAD_COLS[col], PAD_ROWS[row]
        local sign = (col == 1 or col == 3) and 1.0 or -1.0
        table.insert(port_pos, { x = px + 0.5 * sign, y = py, r = 100.0, excite = false })
    end
end

-- Graded feature-aligned rectilinear mesh (port of em_eval.py::refine_grid_axis)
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

local function refine_axis(critical: { number }, feature_step: number, feature_limit: number, max_step: number, ratio: number): { number }
    local values = merge_sorted(critical, 0.08)
    local function side(dist: number): { number }
        local offs = {}
        local total = 0.0
        local step = feature_step
        while total < dist - 1e-9 do
            local rem = dist - total
            if #offs > 0 and rem < 0.5 * step then
                total = total + rem
                offs[#offs] = total
                break
            end
            local take = math.min(step, rem)
            if take <= 1e-9 then break end
            total = total + take
            table.insert(offs, total)
            step = math.min(step * ratio, max_step)
        end
        return offs
    end

    local out = { values[1] }
    for idx = 1, #values - 1 do
        local a, b = values[idx], values[idx + 1]
        local span = b - a
        if span > 1e-9 then
            if span <= feature_limit then
                local n = math.max(1, math.ceil(span / feature_step - 1e-9))
                for k = 1, n - 1 do
                    table.insert(out, a + span * k / n)
                end
            else
                local half = 0.5 * span
                local left_o = side(half)
                local right_o = side(half)
                local left = {}
                for _, v in ipairs(left_o) do
                    if v < half - 1e-9 then table.insert(left, a + v) end
                end
                local right = {}
                for _, v in ipairs(right_o) do
                    if v < half - 1e-9 then table.insert(right, b - v) end
                end
                for _, v in ipairs(left) do table.insert(out, v) end
                if #right > 0 then
                    local anchor = (#left > 0) and left[#left] or a
                    local gap = right[#right] - anchor
                    if gap > max_step + 1e-9 then
                        local n = math.ceil(gap / max_step - 1e-9)
                        for k = 1, n - 1 do
                            table.insert(out, anchor + gap * k / n)
                        end
                    end
                    for k = #right, 1, -1 do table.insert(out, right[k]) end
                elseif #left == 0 then
                    table.insert(out, 0.5 * (a + b))
                end
            end
            table.insert(out, b)
        end
    end
    return out
end

local air_mm = 0.30 * (299792458.0 / F0) * 1e3
local max_cell_mm = math.max(0.60, FEATURE_MM * 3.0)
local feat_lim_mm = 3.0

local x_crit = { BOARD.x_min - air_mm, BOARD.x_min, BOARD.x_max, BOARD.x_max + air_mm }
local y_crit = { BOARD.y_min - air_mm, BOARD.y_min, BOARD.y_max, BOARD.y_max + air_mm }

for _, s in ipairs(segments) do
    if math.abs(s.x0 - s.x1) < 1e-9 then
        table.insert(x_crit, s.x0 - 0.5 * s.w)
        table.insert(x_crit, s.x0 + 0.5 * s.w)
        table.insert(y_crit, math.min(s.y0, s.y1) - OVERLAP_MM)
        table.insert(y_crit, math.max(s.y0, s.y1) + OVERLAP_MM)
    else
        table.insert(x_crit, math.min(s.x0, s.x1) - OVERLAP_MM)
        table.insert(x_crit, math.max(s.x0, s.x1) + OVERLAP_MM)
        table.insert(y_crit, s.y0 - 0.5 * s.w)
        table.insert(y_crit, s.y0 + 0.5 * s.w)
    end
end
for _, pt in ipairs(port_pos) do
    table.insert(x_crit, pt.x)
    table.insert(y_crit, pt.y)
end

local x_lines = refine_axis(x_crit, FEATURE_MM, feat_lim_mm, max_cell_mm, 1.3)
local y_lines = refine_axis(y_crit, FEATURE_MM, feat_lim_mm, max_cell_mm, 1.3)
local z_lo = refine_axis({ -air_mm, 0.0 }, FEATURE_MM, feat_lim_mm, max_cell_mm, 1.3)
local z_hi = refine_axis({ H_MM, H_MM + air_mm }, FEATURE_MM, feat_lim_mm, max_cell_mm, 1.3)
local n_sub = math.max(4, math.ceil(H_MM / FEATURE_MM))
local z_lines = {}
for i = 1, #z_lo - 1 do table.insert(z_lines, z_lo[i]) end
for k = 0, n_sub do table.insert(z_lines, H_MM * k / n_sub) end
for i = 2, #z_hi do table.insert(z_lines, z_hi[i]) end

-- Assemble GPUEMS scene (coordinates in mm)
ems.name(string.format("5.8 GHz Manager-Tree (%s)", MODE))

ems.grid({ x = x_lines, y = y_lines, z = z_lines, unit = 1e-3 })

ems.boundaries({
    xmin = "cpml", xmax = "cpml",
    ymin = "cpml", ymax = "cpml",
    zmin = "cpml", zmax = "cpml",
    pml_cells = 8,
})

local sigma_sub = TAN_D * 2.0 * math.pi * F0 * 8.8541878128e-12 * EPS_R
ems.material("teflon", { eps_r = EPS_R, sigma = sigma_sub, color = { 0.25, 0.55, 0.34, 0.45 } })
ems.material("ground", { pec = true, color = { 0.42, 0.36, 0.88, 0.90 } })
ems.material("copper", { pec = true, color = { 1.00, 0.67, 0.25, 1.00 } })

ems.box("teflon", {
    start = { BOARD.x_min, BOARD.y_min, 0.0 },
    stop  = { BOARD.x_max, BOARD.y_max, H_MM },
    priority = 0,
})
ems.box("ground", {
    start = { BOARD.x_min, BOARD.y_min, 0.0 },
    stop  = { BOARD.x_max, BOARD.y_max, 0.0 },
    priority = 10,
})

for _, s in ipairs(segments) do
    if math.abs(s.x0 - s.x1) < 1e-9 then
        ems.box("copper", {
            start = { s.x0 - 0.5 * s.w, math.min(s.y0, s.y1) - OVERLAP_MM, H_MM },
            stop  = { s.x0 + 0.5 * s.w, math.max(s.y0, s.y1) + OVERLAP_MM, H_MM },
            priority = 10,
        })
    else
        ems.box("copper", {
            start = { math.min(s.x0, s.x1) - OVERLAP_MM, s.y0 - 0.5 * s.w, H_MM },
            stop  = { math.max(s.x0, s.x1) + OVERLAP_MM, s.y0 + 0.5 * s.w, H_MM },
            priority = 10,
        })
    end
end

ems.excite_gaussian({ f0 = F0, fc = 0.5e9 })

for idx, pt in ipairs(port_pos) do
    ems.lumped_port({
        id = idx,
        r = pt.r,
        axis = "z",
        start = { pt.x, pt.y, 0.0 },
        stop  = { pt.x, pt.y, H_MM },
        excite = pt.excite,
        amplitude = pt.excite and 1.0 or 0.0,
    })
end

ems.probe({ name = "p1_in", pos = { 0.0, 0.5, 0.5 * H_MM }, field = "ez" })
ems.nf2ff({ freqs = { F0 }, margin = 2 })
ems.sim({ max_steps = 60000, end_energy_db = -30 })

print(string.format(
    "Loaded 5.8 GHz Manager-Tree [%s] | %d copper segs | %d ports | grid %dx%dx%d (%.2fM cells)",
    MODE, #segments, #port_pos, #x_lines, #y_lines, #z_lines,
    (#x_lines * #y_lines * #z_lines) / 1e6
))
