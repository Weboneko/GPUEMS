# GPUEMS

A portable GPU-accelerated 3D Yee FDTD electromagnetic simulator and desktop front-end built in Rust, featuring **Luau** scripting, a Qucs-style RF schematic & fast analytical S-parameter workbench, JSON projects, and clean process/file-format interoperability with **OpenEMS / CSXCAD**.

Licensed under **Apache-2.0** (strictly isolated from GPL-3.0 OpenEMS/CSXCAD via CSX XML, VTK `.vtr`, Touchstone `.sNp`, and external CLI execution).

---

## Quickstart

### Launch the Desktop App (`wgpu` + `egui`)
```bash
cargo run --release -p gpuems-app
```
Use the slim desktop menu bar (`File | Edit | View | Solver | Settings`, `Ctrl+,`) and workspace tabs **`[ PROJECTS | SCHEMATIC | 3D EM ]`** (`Ctrl+1/2/3`) with a dedicated bottom status bar:
- **`PROJECTS` Hub**: Searchable, clickable project cards (`*.gpuems.json`), `+ NEW PROJECT`, project duplication, multi-variant script switching, and workspace folder management in `Settings -> Editor & Workspace` (includes `examples/dipole/`, `examples/manager_tree_5g8/`, and `examples/patch_array_4x4_5g8/`).
- **`3D EM` Mode**:
  - **Left pane**: Collapsible sandboxed Luau script editor (`Ctrl+B`, pinned line numbers, `F5` run/pause, `Ctrl+Enter` rebuild & run, `Ctrl+S` save, `Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y` undo/redo, variant switcher when defined).
  - **Right top**: Unified viewport tab strip with docked **`RUN`/`PAUSE`/`RE-RUN`**, **`STEP`**, **`RESET`** transport controls:
    - **`3D VIEW`**: Depth-buffered `wgpu` 3D orbit viewport with solid/wireframe geometry meshes, live movable `XY`/`XZ`/`YZ` field cut planes, 3D far-field directivity lobe, corner XYZ axis triad, and a compact `DISPLAY` popover (`0`/`7`/`1`/`F` camera hotkeys).
    - **`2D SLICE`**: Hardware-accelerated `wgpu` live field slice with physical graded-mesh coordinate lookup, cursor-centered zoom, drag pan, colorbar legend, hover coordinate/value readout, and `DISPLAY` popover.
    - **`S-PARAMS`**: Live broadband $S_{ij}$ dB magnitude plot (`-10 dB` reference line + automatic dip marker) & Smith chart computed from true port $V(t)$ and Ampère-loop $I(t)$ waves, `Solver -> Sweep All Ports`, and **Touchstone `.sNp` export** (`File -> Export`).
    - **`FAR-FIELD`**: On-GPU Huygens surface DFT + exact NF2FF far-field solver with interactive 2D E-plane / H-plane polar radiation patterns, peak directivity (dBi), and total radiated power.
  - **Right bottom**: Collapsible simulation console (`Ctrl+J`, Luau `print()`, diagnostics, GPU throughput, OpenEMS logs).
- **`SCHEMATIC` Mode (Qucs-Style RF Workbench)**:
  - Drag-to-place categorized visual vector preview palette (`ANT`, `MS`, `LUMP`, `JSON`) with live grid-snapped ghost previews (`R` rotates) + tabbed `INSPECT` / `MSUB` / `LINECALC` dock (with 1-click `+ DROP MLIN` / `APPLY TO MLIN`).
  - **Live `<2 ms` Fast Preview**: Instant Hammerstad–Jensen / Kirschning–Jansen analytical MNA S-parameter & vertically stacked Smith chart sweep + zoomable `2D COPPER` footprint preview.
  - **1-Click `COMPILE -> 3D EM` & PCB CAM Export**: Generates clean parametric Luau geometry + graded FDTD mesh + lumped ports for full-wave GPU verification, and exports manufacturing-ready **RS-274X Gerber + Excellon drill** packages or **KiCad `.kicad_pcb`** files via `File -> Export`.

### Run the Release GPU Throughput Benchmark
```bash
cargo run --release -p gpuems-gpu --example bench_fdtd
```

Measured on **NVIDIA GeForce RTX 5070 Laptop GPU** (CUDA 13.1, single-precision Yee FDTD):

| Workload | Grid | CUDA | WGPU | CPU (Rayon) |
| :--- | :--- | ---: | ---: | ---: |
| PEC Interior | `64³` (0.3M cells) | **6.59 GC/s** (501 GB/s eff.) | 5.65 GC/s | 0.37 GC/s |
| PEC Interior | `128³` (2.1M cells) | **4.50 GC/s** (342 GB/s eff.) | 4.65 GC/s | 0.60 GC/s |
| PEC Interior | `256³` (16.8M cells) | **4.49 GC/s** (341 GB/s eff.) | 4.49 GC/s | — |
| Full 6-Face CPML-8 | `128³` (2.1M cells) | **3.34 GC/s** (254 GB/s eff.) | 3.23 GC/s | 0.10 GC/s |
| Full 6-Face CPML-8 | `256³` (16.8M cells) | **3.35 GC/s** (254 GB/s eff.) | **3.55 GC/s** (270 GB/s eff.) | — |

Numerical parity vs. CPU reference after 120 3D dielectric + PEC + 6-face CPML timesteps:
- **CUDA**: `2.45e-7` relative L2 error
- **WGPU**: `2.67e-7` relative L2 error

---

## Architecture

```text
GPUEMS/
├── assets/fonts/           # Bundled IBM Plex Mono (SIL OFL 1.1)
├── examples/dipole/        # Sample *.gpuems.json + scene.luau project
└── crates/
    ├── gpuems-core/        # Grid3D (32-aligned SoA), packed u32 material LUT voxelizer, CPML, JSON project schema
    ├── gpuems-lua/         # mlua (Luau) sandboxed runtime, ems.* scene API, starter presets
    ├── gpuems-gpu/         # SolverBackend trait, Rayon CPU ref, CubeCL kernels (CUDA/WGPU/HIP), V/I ports, GPU Huygens NF2FF
    ├── gpuems-openems/     # CSX XML, VTK .vtr, Touchstone .sNp, RS-274X Gerber/Excellon & KiCad .kicad_pcb export, openEMS CLI runner
    ├── gpuems-qucs/        # Clean-room RF schematic model, <2 ms analytical MNA S-param solver, LineCalc, Luau codegen
    └── gpuems-app/         # wgpu + egui desktop app (2D/3D viewport, S-params, Far-Field, Schematic; #212121/#ffab40/0px)
```

### Why It's Fast
- **Packed Material-ID LUT**: Stores 1 packed `u32` (`4 B/cell`) instead of 12 full 3D `f32` arrays (`48 B/cell`), slashing DRAM traffic ~2.5×–3×; non-magnetic media skips material reads in the H-update completely.
- **Warp-Aligned SoA Layout**: X-stride padded to 32 floats with `32×4×2` 3D CubeCL workgroups for 100% coalesced DRAM transactions.
- **Branchless Interior + Slab-Only CPML**: `1/kappa` is baked into 1D inverse grid arrays; CPML `psi` buffers exist only on thin boundary slabs.
- **Portable Single-Source Kernels**: Every CubeCL kernel binds ≤ 8 storage buffers, running identically on **CUDA**, **WGPU** (Vulkan / DX12 / Apple Metal / Intel), and **ROCm/HIP** (`--features hip`).

---

## Luau Scripting API Cheat Sheet

```lua
ems.name("My Antenna")
ems.grid({ x = ems.linspace(-40, 40, 80), y = ems.linspace(-40, 40, 80), z = ems.linspace(-40, 40, 80), unit = 1e-3 })
ems.boundaries({ xmin = "cpml", xmax = "cpml", ymin = "cpml", ymax = "cpml", zmin = "cpml", zmax = "cpml", pml_cells = 8 })

ems.material("fr4", { eps_r = 4.4, sigma = 0.002 })
ems.material("copper", { pec = true })

ems.box("fr4", { start = {-20, -10, 0}, stop = {20, 10, 1.6}, priority = 1 })
ems.cylinder("copper", { start = {0, 0, 1.5}, stop = {0, 0, 30}, radius = 1.2, priority = 10 })
ems.sphere("fr4", { center = {0, 0, 0}, radius = 5, priority = 2 })

ems.excite_gaussian({ f0 = 2.4e9, fc = 1.5e9 }) -- or ems.excite_sinusoid({ f0 = 2.4e9 }) / ems.excite_dirac()
ems.lumped_port({ id = 1, r = 50, axis = "z", start = {0, 0, -1.5}, stop = {0, 0, 1.5}, excite = true })
ems.probe({ name = "p1", pos = {16, 0, 0}, field = "ez" })
ems.sim({ max_steps = 2000, end_energy_db = -50, cfl_safety = 0.98 })
```

---

## Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
