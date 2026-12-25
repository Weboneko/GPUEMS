# AGENTS.md — GPUEMS

Guidelines for AI coding agents and contributors working on **GPUEMS**: a Rust desktop wrapper around OpenEMS with a portable GPU-accelerated FDTD simulation engine.

---

## 1. Project Overview & Goals

- **What it is**: An ergonomic desktop front-end and GPU FDTD rewrite paired with OpenEMS/CSXCAD interoperability.
- **Scripting**: Replace verbose XML/Octave/MATLAB setup with fast-iteration **Luau** scripting (`mlua` with the `luau` feature) inside a JSON-based project format.
- **Compute**: Primary target is **CUDA**, built on a portable Rust trait + **CubeCL** kernel layer so the same FDTD kernels can target **ROCm/HIP** (AMD) and **WGPU** (Apple Metal, Vulkan, Intel, DX12) later.
- **License**: **Apache-2.0** (see `LICENSE`).

---

## 2. Repository & Workspace Structure

Keep the codebase modular, flat, and easy to read. Prefer clear, direct Rust over clever macros or deep abstraction hierarchies.

```text
GPUEMS/
├── AGENTS.md
├── LICENSE                    # Apache-2.0
├── Cargo.toml                 # Cargo workspace manifest
├── assets/
│   └── fonts/                 # IBM Plex Mono font files
└── crates/
    ├── gpuems-core/           # Domain types, JSON project schema, grid/mesh, materials, units, errors
    ├── gpuems-lua/            # mlua (Luau) sandboxed runtime, scene-builder API, script loader
    ├── gpuems-gpu/            # SolverBackend trait + CubeCL FDTD kernels (CUDA primary, ROCm/WGPU portable) + CPU ref
    ├── gpuems-openems/        # OpenEMS/CSXCAD process wrapper, CSX XML, HDF5/VTK/NF2FF interop & oracle checks
    └── gpuems-app/            # Desktop GUI binary (wgpu + egui): left Luau editor, right preview + console
```

### Code Readability Rules
- Keep files small and focused (one clear responsibility per module).
- Avoid hidden global state; pass explicit structs and context handles.
- Prefer explicit types and readable variable names (use standard EM symbols like `ex`, `ey`, `ez`, `hx`, `hy`, `hz`, `dx`, `dy`, `dz`, `dt`, `eps_r`, `mu_r`, `sigma` consistently).
- Avoid speculative abstractions — introduce traits only at real architectural boundaries (such as `SolverBackend`, `FieldExporter`, or `ProjectStore`).
- Every crate in the workspace must declare `license = "Apache-2.0"` (or inherit via `license.workspace = true`).

---

## 3. OpenEMS Integration & License Boundary (Critical)

OpenEMS and CSXCAD are licensed under **GPL-3.0**, while GPUEMS is **Apache-2.0**.

- **Strict process & file-format boundary**: Never statically or dynamically link OpenEMS or CSXCAD C++ libraries into GPUEMS binaries, and never copy GPL-licensed code into this repository.
- Reuse OpenEMS components strictly via external CLI invocation and neutral file formats:
  - **CSX XML** (`.xml`) for geometry/mesh/material definitions and interoperability.
  - **HDF5** (`.h5`) and **VTK** (`.vtr` / `.vtp`) for field dumps and visualization data.
  - External **`openEMS`** and **`nf2ff`** executables for reference CPU solves, near-to-far-field transforms, and legacy workflows.
- Always treat OpenEMS CPU output as a **numerical verification oracle** when adding or optimizing GPU FDTD kernels (check field convergence / relative L2 error on canonical test cases like free-space dipole, PEC cavity, PML absorption, microstrip).

---

## 4. Portable GPU Compute Architecture (`crates/gpuems-gpu`)

- **Backend abstraction**: Expose a clean Rust `SolverBackend` trait that owns device buffers, executes FDTD time-stepping (`step_e`, `step_h`, sources, boundaries, probes), and pulls snapshots for viewport preview or dumps.
- **CubeCL kernels**: Write FDTD update kernels once in Rust using **CubeCL**:
  - **CUDA** is the primary, first-class runtime target.
  - Keep kernels portable across **ROCm/HIP** (AMD) and **WGPU** (Apple Metal, Vulkan, Intel, DX12):
    - Do not leak CUDA-only PTX/intrinsics into shared kernel logic.
    - Prefer `f32` for field storage and primary Yee updates (matching OpenEMS's default single-precision FDTD path and maintaining WGPU compatibility); isolate any optional `f64` math to host-side setup or explicitly gated backends.
    - Keep memory layouts SoA (Structure of Arrays) and contiguous for coalesced GPU access.
- Maintain a lightweight **CPU reference backend** (or CubeCL CPU runtime) so unit tests and CI can validate physics even without a GPU present.

---

## 5. Luau Scripting & JSON Project Format

### Scripting (`crates/gpuems-lua`)
- Use `mlua` with the **`luau`** feature (fast execution, built-in sandboxing, optional Luau type annotations).
- Support both `.luau` and `.lua` script files.
- Keep the Luau sandbox restricted by default (no arbitrary shell execution or unrestricted filesystem writes from user scripts).
- Expose a clean, idiomatic scene-building API (grid, materials, primitives, excitations, boundary conditions, probes/dumps, simulation controls) with clear line-numbered errors surfaced in the console.

### Project Format (`crates/gpuems-core`)
- Projects are stored as human-readable **JSON** (e.g., `project.gpuems.json` or `*.gpuems.json`) serialized with `serde` / `serde_json`.
- Include a `"schema_version"` field from day one for forward-compatible migrations.
- Project JSON stores:
  - Project metadata (`name`, `schema_version`, `description`)
  - Relative path(s) to the entry `.luau` / `.lua` script(s) (never hardcode absolute machine paths)
  - Solver & backend configuration (`backend`: `"cuda"` | `"rocm"` | `"wgpu"` | `"cpu"`, precision, timestep/stop criteria)
  - OpenEMS tool paths / interop settings (optional overrides)
  - Output/artifact directory (relative to project root)

---

## 6. GUI & Design System (`crates/gpuems-app`)

Built in Rust with **`wgpu` + `egui`** (`egui-wgpu`).

### Visual Theme (Strictly Enforced)
- **Background**: `#212121` (surface/panel variations should stay dark neutral charcoal near `#212121`, e.g., `#181818` / `#2a2a2a` for subtle contrast and hairline borders).
- **Primary Accent**: `#ffab40` (active selections, highlights, run indicators, focused borders, key actions).
- **Zero Rounded Corners Anywhere**: Every widget, window, frame, button, text input, tab, popup, tooltip, combo box, and scrollbar must have `CornerRadius::ZERO` (0 px radius — sharp 90° edges everywhere).
- **Typography**: **IBM Plex Mono** for all UI and code editor text (bundle the `.ttf` font files under `assets/fonts/` and register them on `egui::FontDefinitions` at startup; do not fall back to default proportional fonts).

### Workspace Layout
- **Left Pane**: Luau script editor (syntax highlighting, line numbers, quick run/reload workflow, error markers).
- **Right Pane**:
  - **Top / Main area**: Interactive simulation preview rendered via `wgpu` (geometry, mesh/grid slices, live E/H field colormaps).
  - **Bottom area**: Simulation console (stdout/stderr, Luau diagnostics, FDTD progress/throughput in MC/s, OpenEMS tool logs).

---

## 7. Git & Commit Rules (Mandatory)

- **NEVER LEAVE UNCOMMITTED CODE.**
  - Every feature, bug fix, refactor, or small self-contained milestone must be cleanly committed before ending a task.
  - Always check `git status` and `git diff` before finishing; the working tree must be clean (no untracked scratch files, no leftover edits).
- **Commit often, keep commits atomic**: Commit after each small, working increment rather than batching unrelated changes into one giant commit.
- **Conventional Commits**: Use standard prefixes with optional crate/module scope:
  - `feat(gpu): add 3D Yee E-field update kernel`
  - `fix(lua): report line numbers on Luau syntax errors`
  - `refactor(app): split console panel from preview pane`
  - `docs: document JSON project schema`
  - `chore: initialize Cargo workspace`
  - `test(gpu): verify PEC cavity resonant frequency against OpenEMS`
- Never commit build outputs (`target/`), simulation dumps (`*.h5`, `*.vtr`, `*.vtp`), OS junk, or machine-local paths/secrets.

---

## 8. Verification Before Committing

Before every commit (once the Cargo workspace is initialized):
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets`
3. `cargo test --workspace`
4. Verify `git status` is clean after committing.

When touching GPU kernels or FDTD physics:
- Run numerical sanity tests (energy conservation / CFL stability / analytical or OpenEMS CPU reference comparison) before committing.

When touching UI:
- Verify the `#212121` / `#ffab40` palette, `0px` corner radius on all newly introduced widgets, and IBM Plex Mono font rendering.
