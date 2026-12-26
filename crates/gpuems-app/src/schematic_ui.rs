use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use gpuems_openems::SParamMatrix;
use gpuems_qucs::{
    ComponentInst, ComponentKind, PartDefinition, PartLibrary, PhysicalLayout, Schematic, Wire,
    build_physical_layout_with_parts, compile_to_luau_with_parts, electrical_length_mm,
    simulate_fast_with_parts, synthesize_mlin_width,
};

use crate::part_preview::{draw_builtin_symbol, draw_custom_part_preview, palette_tile};
use crate::plots::SParamPlotView;
use crate::theme::{
    ACCENT, ACCENT_DARK, BG, BG_DARK, BORDER, ERR, OK, TEXT, TEXT_MUTED, accent_button,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorTool {
    Select,
    Wire,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DraggedPart {
    Builtin(&'static str),
    Custom(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CanvasDrag {
    None,
    MoveComponent(u32),
    WireFromPin { start: (i32, i32), flip_elbow: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PaletteCategory {
    Microstrip,
    Antenna,
    Lumped,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CanvasView {
    Schematic,
    CopperLayout,
}

const MAX_SCHEMATIC_UNDO: usize = 128;

#[derive(Clone)]
struct SchematicSnapshot {
    schematic: Schematic,
    selected_id: Option<u32>,
}

/// Interactive Qucs-style RF schematic editor with instant (<2 ms) analytical S-parameter preview,
/// visual vector part thumbnails, and extensible project `*.part.json` custom parts.
pub struct SchematicWorkspace {
    pub schematic: Schematic,
    pub modified: bool,
    pub part_lib: PartLibrary,
    parts_dir: Option<PathBuf>,
    part_status_msg: Option<String>,

    tool: EditorTool,
    palette_cat: PaletteCategory,
    canvas_view: CanvasView,
    selected_id: Option<u32>,
    selected_wire: Option<usize>,
    place_rot: i32,
    wire_start: Option<(i32, i32)>,
    canvas_drag: CanvasDrag,
    dragging_part: Option<DraggedPart>,
    preview_part: Option<DraggedPart>,
    last_canvas_rect: Option<Rect>,

    // Undo / Redo history (coalesces continuous pointer drags into single steps)
    undo_stack: Vec<SchematicSnapshot>,
    redo_stack: Vec<SchematicSnapshot>,
    pending_drag_undo: Option<SchematicSnapshot>,

    // Canvas camera
    grid_px: f32,
    pan: Vec2,

    // LineCalc scratch state
    calc_z0: f64,
    calc_deg: f64,

    // Cached fast analytical preview + physical layout
    fast_sparam: SParamMatrix,
    fast_ms: f64,
    layout_preview: PhysicalLayout,
    pub plot_view: SParamPlotView,
    dirty: bool,
}

impl Default for SchematicWorkspace {
    fn default() -> Self {
        let sch = Schematic::default();
        let part_lib = PartLibrary::default();
        let t0 = Instant::now();
        let fast_sparam = simulate_fast_with_parts(&sch, &part_lib);
        let fast_ms = t0.elapsed().as_secs_f64() * 1e3;
        let layout_preview = build_physical_layout_with_parts(&sch, &part_lib);
        Self {
            schematic: sch,
            modified: false,
            part_lib,
            parts_dir: None,
            part_status_msg: None,
            tool: EditorTool::Select,
            palette_cat: PaletteCategory::Antenna,
            canvas_view: CanvasView::Schematic,
            selected_id: None,
            selected_wire: None,
            place_rot: 0,
            wire_start: None,
            canvas_drag: CanvasDrag::None,
            dragging_part: None,
            preview_part: None,
            last_canvas_rect: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            pending_drag_undo: None,
            grid_px: 22.0,
            pan: Vec2::ZERO,
            calc_z0: 50.0,
            calc_deg: 90.0,
            fast_sparam,
            fast_ms,
            layout_preview,
            plot_view: SParamPlotView::default(),
            dirty: false,
        }
    }
}

/// Action returned from `SchematicWorkspace::ui` when the user triggers 3D EM compilation or export.
pub enum SchematicAction {
    None,
    CompileTo3dEm { luau_source: String, name: String },
    ExportFastSnp(SParamMatrix),
}

impl SchematicWorkspace {
    /// Load custom `*.part.json` definitions belonging to the active project.
    pub fn set_project_parts_dir(&mut self, dir: Option<PathBuf>) {
        self.parts_dir = dir;
        self.reload_project_parts();
    }

    pub fn reload_project_parts(&mut self) {
        self.part_lib = PartLibrary::default();
        if let Some(dir) = &self.parts_dir {
            self.part_lib.load_from_dir(dir);
        }
        self.dirty = true;
    }

    fn import_part_json_dialog(&mut self) {
        let Some(src) = rfd::FileDialog::new()
            .add_filter("GPUEMS Custom Part JSON", &["json"])
            .pick_file()
        else {
            return;
        };
        let target = if let Some(dir) = &self.parts_dir {
            let _ = fs::create_dir_all(dir);
            let fname = src
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("custom.part.json");
            let dst_name = if fname.ends_with(".part.json") {
                fname.to_owned()
            } else {
                format!("{}.part.json", fname.trim_end_matches(".json"))
            };
            let dst = dir.join(dst_name);
            if src != dst {
                let _ = fs::copy(&src, &dst);
            }
            dst
        } else {
            src
        };

        match self.part_lib.load_file(&target) {
            Ok(id) => {
                self.part_status_msg = Some(format!("Loaded custom part '{id}'"));
                self.palette_cat = PaletteCategory::Custom;
                self.preview_part = Some(DraggedPart::Custom(id));
                self.dirty = true;
            }
            Err(e) => self.part_status_msg = Some(e),
        }
    }

    fn create_starter_part_json(&mut self) {
        let idx = self.part_lib.parts.len() + 1;
        let id = format!("custom_patch_{idx}");
        let name = format!("Custom Patch {idx}");
        let def = PartDefinition::starter_template(&id, &name);

        if let Some(dir) = &self.parts_dir {
            let _ = fs::create_dir_all(dir);
            let path = dir.join(format!("{id}.part.json"));
            if let Ok(json) = serde_json::to_string_pretty(&def) {
                let _ = fs::write(&path, json);
                self.part_status_msg = Some(format!("Created {}", path.display()));
            }
        } else {
            self.part_status_msg = Some(format!("Created in-memory part '{id}'"));
        }
        self.part_lib.insert(def);
        self.palette_cat = PaletteCategory::Custom;
        self.preview_part = Some(DraggedPart::Custom(id));
        self.dirty = true;
    }

    fn snapshot(&self) -> SchematicSnapshot {
        SchematicSnapshot {
            schematic: self.schematic.clone(),
            selected_id: self.selected_id,
        }
    }

    fn push_undo_snapshot(&mut self, snap: SchematicSnapshot) {
        if self.undo_stack.len() >= MAX_SCHEMATIC_UNDO {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snap);
        self.redo_stack.clear();
        self.modified = true;
    }

    fn push_undo(&mut self) {
        self.commit_pending_drag_undo();
        let snap = self.snapshot();
        self.push_undo_snapshot(snap);
    }

    fn record_continuous_edit(&mut self, before: SchematicSnapshot) {
        if self.pending_drag_undo.is_none() {
            self.pending_drag_undo = Some(before);
        }
        self.modified = true;
    }

    fn commit_pending_drag_undo(&mut self) {
        if let Some(snap) = self.pending_drag_undo.take() {
            self.push_undo_snapshot(snap);
        }
    }

    pub fn can_undo(&self) -> bool {
        self.pending_drag_undo.is_some() || !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        let target = if let Some(snap) = self.pending_drag_undo.take() {
            snap
        } else if let Some(snap) = self.undo_stack.pop() {
            snap
        } else {
            return false;
        };
        self.redo_stack.push(self.snapshot());
        self.schematic = target.schematic;
        self.selected_id = target.selected_id;
        self.wire_start = None;
        self.dirty = true;
        self.modified = true;
        true
    }

    pub fn redo(&mut self) -> bool {
        self.commit_pending_drag_undo();
        let Some(target) = self.redo_stack.pop() else {
            return false;
        };
        let cur = self.snapshot();
        if self.undo_stack.len() >= MAX_SCHEMATIC_UNDO {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(cur);
        self.schematic = target.schematic;
        self.selected_id = target.selected_id;
        self.wire_start = None;
        self.dirty = true;
        self.modified = true;
        true
    }

    pub fn rotate_selected(&mut self) {
        if let Some(sel) = self.selected_id {
            if self.schematic.components.iter().any(|c| c.id == sel) {
                self.push_undo();
                if let Some(c) = self.schematic.components.iter_mut().find(|c| c.id == sel) {
                    c.rot_deg = (c.rot_deg + 90) % 360;
                    self.dirty = true;
                }
            }
        } else {
            self.place_rot = (self.place_rot + 90) % 360;
        }
    }

    pub fn delete_selected(&mut self) {
        if let Some(sel) = self.selected_id
            && self.schematic.components.iter().any(|c| c.id == sel)
        {
            self.push_undo();
            self.schematic.components.retain(|c| c.id != sel);
            self.selected_id = None;
            self.dirty = true;
        } else if let Some(w_idx) = self.selected_wire
            && w_idx < self.schematic.wires.len()
        {
            self.push_undo();
            self.schematic.wires.remove(w_idx);
            self.selected_wire = None;
            self.dirty = true;
        }
    }

    pub fn clear_schematic(&mut self) {
        self.push_undo();
        self.schematic = Schematic {
            name: self.schematic.name.clone(),
            substrate: self.schematic.substrate.clone(),
            sweep: self.schematic.sweep.clone(),
            components: Vec::new(),
            wires: Vec::new(),
        };
        self.selected_id = None;
        self.selected_wire = None;
        self.wire_start = None;
        self.canvas_drag = CanvasDrag::None;
        self.dragging_part = None;
        self.dirty = true;
    }

    pub fn load_schematic(&mut self, sch: Schematic) {
        self.schematic = sch;
        self.selected_id = None;
        self.selected_wire = None;
        self.wire_start = None;
        self.canvas_drag = CanvasDrag::None;
        self.dragging_part = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.pending_drag_undo = None;
        self.modified = false;
        self.recompute_fast();
    }

    pub fn is_copper_view(&self) -> bool {
        self.canvas_view == CanvasView::CopperLayout
    }

    pub fn set_copper_view(&mut self, copper: bool) {
        self.canvas_view = if copper {
            CanvasView::CopperLayout
        } else {
            CanvasView::Schematic
        };
    }

    pub fn fast_sparam(&self) -> &SParamMatrix {
        &self.fast_sparam
    }

    pub fn layout_preview(&self) -> &PhysicalLayout {
        &self.layout_preview
    }

    pub fn status_summary(&self) -> String {
        format!(
            "FAST RF: {:.2} ms | {} comps | {} wires | {} traces | {} custom parts",
            self.fast_ms,
            self.schematic.components.len(),
            self.schematic.wires.len(),
            self.layout_preview.boxes.len(),
            self.part_lib.parts.len(),
        )
    }

    pub fn compile_action(&mut self) -> SchematicAction {
        let (luau, layout) = compile_to_luau_with_parts(&self.schematic, &self.part_lib);
        self.layout_preview = layout;
        SchematicAction::CompileTo3dEm {
            luau_source: luau,
            name: self.schematic.name.clone(),
        }
    }

    fn recompute_fast(&mut self) {
        let t0 = Instant::now();
        self.fast_sparam = simulate_fast_with_parts(&self.schematic, &self.part_lib);
        self.fast_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.layout_preview = build_physical_layout_with_parts(&self.schematic, &self.part_lib);
        self.dirty = false;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) -> SchematicAction {
        let mut action = SchematicAction::None;

        // Keyboard shortcuts on schematic canvas (check Ctrl+Shift+Z / Ctrl+Y before Ctrl+Z)
        let wants_kb = ui.ctx().egui_wants_keyboard_input();
        let (key_redo, key_undo, key_r, key_del, key_esc, key_space) = ui.input_mut(|i| {
            let redo = !wants_kb
                && (i.consume_key(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::Z,
                ) || i.consume_key(egui::Modifiers::COMMAND, egui::Key::Y));
            let undo = !wants_kb && !redo && i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z);
            (
                redo,
                undo,
                i.key_pressed(egui::Key::R) && !i.modifiers.command,
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::Space),
            )
        });
        if key_esc {
            self.tool = EditorTool::Select;
            self.wire_start = None;
            self.canvas_drag = CanvasDrag::None;
            self.dragging_part = None;
        }
        if key_space
            && !wants_kb
            && let CanvasDrag::WireFromPin { flip_elbow, .. } = &mut self.canvas_drag
        {
            *flip_elbow = !*flip_elbow;
        }
        if key_redo {
            self.redo();
        } else if key_undo {
            self.undo();
        }
        if key_r && !wants_kb {
            if self.dragging_part.is_some() {
                self.place_rot = (self.place_rot + 90) % 360;
            } else {
                self.rotate_selected();
            }
        }
        if key_del && !wants_kb {
            self.delete_selected();
        }

        // Left Panel: Visual Component Palette + Custom JSON Parts + MSUB + LineCalc + Inspector
        egui::Panel::left("qucs_left_dock")
            .resizable(true)
            .default_size(310.0)
            .min_size(275.0)
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("qucs_left_scroll")
                    .show(ui, |ui| {
                        self.left_palette_and_inspector(ui);
                    });
            });

        // Right Panel: Live <2ms QUCS Fast S-Parameter + Smith Chart Preview
        egui::Panel::right("qucs_right_preview")
            .resizable(true)
            .default_size(480.0)
            .min_size(320.0)
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                Frame::new()
                    .fill(BG)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("FAST RF PREVIEW").color(ACCENT));
                            ui.label(
                                RichText::new(format!("{:.2} ms", self.fast_ms))
                                    .color(OK)
                                    .small(),
                            );
                            ui.separator();
                            if accent_button(ui, "EXPORT .sNp", false).clicked() {
                                action = SchematicAction::ExportFastSnp(self.fast_sparam.clone());
                            }
                            if accent_button(ui, "COMPILE -> 3D", true).clicked() {
                                action = self.compile_action();
                            }
                        });
                    });

                self.plot_view
                    .ui(ui, Some(&self.fast_sparam), "ANALYTICAL S-PARAMS");
            });

        // Center Panel: Interactive Schematic Canvas or 2D Copper Footprint Preview
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(4)))
            .show(ui, |ui| {
                self.center_canvas(ui);
            });

        // Floating drag ghost when dragging a palette part before entering the canvas
        if let Some(dragged) = self.dragging_part.clone() {
            let primary_down = ui.input(|i| i.pointer.primary_down());
            let ptr_pos = ui.input(|i| i.pointer.latest_pos());
            let in_canvas = self.canvas_view == CanvasView::Schematic
                && matches!((ptr_pos, self.last_canvas_rect), (Some(p), Some(r)) if r.contains(p));
            if !primary_down {
                self.dragging_part = None;
            } else if !in_canvas && let Some(pos) = ptr_pos {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                self.paint_floating_drag_ghost(ui.ctx(), &dragged, pos);
            }
        }

        if !ui.input(|i| i.pointer.any_down()) {
            self.commit_pending_drag_undo();
        }

        if self.dirty {
            self.recompute_fast();
        }

        action
    }

    fn left_palette_and_inspector(&mut self, ui: &mut egui::Ui) {
        // Active project schematic header (no hardcoded presets)
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(RichText::new("PROJECT SCHEMATIC").color(ACCENT).small());
                ui.horizontal(|ui| {
                    let before = self.snapshot();
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.schematic.name).desired_width(195.0),
                    );
                    if resp.changed() {
                        self.record_continuous_edit(before);
                    }
                    if accent_button(ui, "CLEAR", false)
                        .on_hover_text("Clear all components and wires (undoable)")
                        .clicked()
                    {
                        self.clear_schematic();
                    }
                });
            });

        ui.add_space(4.0);

        // Categorized Visual Component & Antenna Palette
        let mut hovered_builtin: Option<(&'static str, &'static str)> = None;
        let mut hovered_custom: Option<String> = None;

        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("PARTS PALETTE").color(ACCENT).small());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, &format!("ROT {}°", self.place_rot), false).clicked() {
                            self.place_rot = (self.place_rot + 90) % 360;
                        }
                        if accent_button(ui, "WIRE", self.tool == EditorTool::Wire).clicked() {
                            self.tool = EditorTool::Wire;
                            self.wire_start = None;
                        }
                        if accent_button(ui, "SEL", self.tool == EditorTool::Select).clicked() {
                            self.tool = EditorTool::Select;
                            self.wire_start = None;
                        }
                    });
                });

                ui.add_space(4.0);

                // Category tabs
                ui.horizontal_wrapped(|ui| {
                    if accent_button(ui, "ANTENNA", self.palette_cat == PaletteCategory::Antenna)
                        .clicked()
                    {
                        self.palette_cat = PaletteCategory::Antenna;
                    }
                    if accent_button(
                        ui,
                        "MICROSTRIP",
                        self.palette_cat == PaletteCategory::Microstrip,
                    )
                    .clicked()
                    {
                        self.palette_cat = PaletteCategory::Microstrip;
                    }
                    if accent_button(ui, "LUMPED", self.palette_cat == PaletteCategory::Lumped)
                        .clicked()
                    {
                        self.palette_cat = PaletteCategory::Lumped;
                    }
                    let custom_lbl = format!("JSON ({})", self.part_lib.parts.len());
                    if accent_button(ui, &custom_lbl, self.palette_cat == PaletteCategory::Custom)
                        .clicked()
                    {
                        self.palette_cat = PaletteCategory::Custom;
                    }
                });

                ui.add_space(4.0);

                let place_rot = self.place_rot;
                let mut drop_at_center: Option<DraggedPart> = None;
                match self.palette_cat {
                    PaletteCategory::Antenna => {
                        const ITEMS: &[(&str, &str)] = &[
                            ("MPATCH", "Inset-fed rectangular microstrip patch antenna (cavity model + 3D EM)."),
                            ("MDIPOLE", "Printed half-wave dipole radiating element."),
                            ("MSTUB", "Open or via-shorted microstrip matching stub."),
                        ];
                        egui::Grid::new("palette_ant_grid")
                            .num_columns(3)
                            .spacing([4.0, 4.0])
                            .show(ui, |ui| {
                                for (idx, &(code, desc)) in ITEMS.iter().enumerate() {
                                    let active = self.dragging_part
                                        == Some(DraggedPart::Builtin(code))
                                        || self.preview_part == Some(DraggedPart::Builtin(code));
                                    let r = palette_tile(ui, code, active, |p, rect| {
                                        draw_builtin_symbol(p, rect, code, place_rot);
                                    });
                                    if r.hovered() {
                                        hovered_builtin = Some((code, desc));
                                    }
                                    if r.drag_started_by(egui::PointerButton::Primary) {
                                        self.dragging_part = Some(DraggedPart::Builtin(code));
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                        self.tool = EditorTool::Select;
                                        self.wire_start = None;
                                        self.canvas_view = CanvasView::Schematic;
                                    } else if r.double_clicked() {
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                        drop_at_center = Some(DraggedPart::Builtin(code));
                                    } else if r.clicked() {
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                    }
                                    if (idx + 1) % 3 == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    }
                    PaletteCategory::Microstrip => {
                        const ITEMS: &[(&str, &str)] = &[
                            ("MLIN", "Dispersive microstrip transmission line."),
                            ("MTEE", "3-port microstrip T-junction."),
                            ("MCROSS", "4-port microstrip cross junction."),
                            ("MBEND", "90-degree square microstrip bend."),
                            ("MMBEND", "45-degree mitered microstrip bend."),
                            ("MSTEP", "Microstrip impedance width step."),
                            ("MCOUPLED", "Edge-coupled parallel microstrip pair."),
                            ("MGAP", "Capacitive series microstrip gap."),
                            ("MVIA", "Vertical plated ground via."),
                            ("MOPEN", "Open-circuited microstrip fringing end."),
                        ];
                        egui::Grid::new("palette_ms_grid")
                            .num_columns(3)
                            .spacing([4.0, 4.0])
                            .show(ui, |ui| {
                                for (idx, &(code, desc)) in ITEMS.iter().enumerate() {
                                    let active = self.dragging_part
                                        == Some(DraggedPart::Builtin(code))
                                        || self.preview_part == Some(DraggedPart::Builtin(code));
                                    let r = palette_tile(ui, code, active, |p, rect| {
                                        draw_builtin_symbol(p, rect, code, place_rot);
                                    });
                                    if r.hovered() {
                                        hovered_builtin = Some((code, desc));
                                    }
                                    if r.drag_started_by(egui::PointerButton::Primary) {
                                        self.dragging_part = Some(DraggedPart::Builtin(code));
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                        self.tool = EditorTool::Select;
                                        self.wire_start = None;
                                        self.canvas_view = CanvasView::Schematic;
                                    } else if r.double_clicked() {
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                        drop_at_center = Some(DraggedPart::Builtin(code));
                                    } else if r.clicked() {
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                    }
                                    if (idx + 1) % 3 == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    }
                    PaletteCategory::Lumped => {
                        const ITEMS: &[(&str, &str)] = &[
                            ("Pac", "RF lumped port with Z0 excitation."),
                            ("GND", "Reference ground node."),
                            ("R", "Lumped series resistor."),
                            ("L", "Lumped series inductor."),
                            ("C", "Lumped series capacitor."),
                        ];
                        egui::Grid::new("palette_lump_grid")
                            .num_columns(3)
                            .spacing([4.0, 4.0])
                            .show(ui, |ui| {
                                for (idx, &(code, desc)) in ITEMS.iter().enumerate() {
                                    let active = self.dragging_part
                                        == Some(DraggedPart::Builtin(code))
                                        || self.preview_part == Some(DraggedPart::Builtin(code));
                                    let r = palette_tile(ui, code, active, |p, rect| {
                                        draw_builtin_symbol(p, rect, code, place_rot);
                                    });
                                    if r.hovered() {
                                        hovered_builtin = Some((code, desc));
                                    }
                                    if r.drag_started_by(egui::PointerButton::Primary) {
                                        self.dragging_part = Some(DraggedPart::Builtin(code));
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                        self.tool = EditorTool::Select;
                                        self.wire_start = None;
                                        self.canvas_view = CanvasView::Schematic;
                                    } else if r.double_clicked() {
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                        drop_at_center = Some(DraggedPart::Builtin(code));
                                    } else if r.clicked() {
                                        self.preview_part = Some(DraggedPart::Builtin(code));
                                    }
                                    if (idx + 1) % 3 == 0 {
                                        ui.end_row();
                                    }
                                }
                            });
                    }
                    PaletteCategory::Custom => {
                        ui.horizontal(|ui| {
                            if accent_button(ui, "+ IMPORT .part.json", false).clicked() {
                                self.import_part_json_dialog();
                            }
                            if accent_button(ui, "+ NEW", false)
                                .on_hover_text("Create a new starter *.part.json in project parts/")
                                .clicked()
                            {
                                self.create_starter_part_json();
                            }
                            if accent_button(ui, "RELOAD", false).clicked() {
                                self.reload_project_parts();
                            }
                        });
                        if let Some(msg) = &self.part_status_msg {
                            ui.label(RichText::new(msg).color(OK).small());
                        }
                        for err in &self.part_lib.load_errors {
                            ui.label(RichText::new(err).color(ERR).small());
                        }
                        ui.add_space(4.0);

                        if self.part_lib.parts.is_empty() {
                            ui.label(
                                RichText::new("No custom *.part.json files in this project's parts/ folder. Click + IMPORT or + NEW to add custom antenna/RF parts.")
                                    .color(TEXT_MUTED)
                                    .small(),
                            );
                        } else {
                            let part_ids: Vec<String> =
                                self.part_lib.parts.keys().cloned().collect();
                            let sub = self.schematic.substrate.clone();
                            egui::Grid::new("palette_custom_grid")
                                .num_columns(3)
                                .spacing([4.0, 4.0])
                                .show(ui, |ui| {
                                    for (idx, pid) in part_ids.iter().enumerate() {
                                        let Some(def) = self.part_lib.get(pid) else {
                                            continue;
                                        };
                                        let active = self.dragging_part
                                            == Some(DraggedPart::Custom(pid.clone()))
                                            || self.preview_part
                                                == Some(DraggedPart::Custom(pid.clone()));
                                        let defaults = def.default_param_values();
                                        let r = palette_tile(ui, &def.name, active, |p, rect| {
                                            draw_custom_part_preview(
                                                p, rect, def, &defaults, &sub, place_rot,
                                            );
                                        });
                                        if r.hovered() {
                                            hovered_custom = Some(pid.clone());
                                        }
                                        if r.drag_started_by(egui::PointerButton::Primary) {
                                            self.dragging_part =
                                                Some(DraggedPart::Custom(pid.clone()));
                                            self.preview_part =
                                                Some(DraggedPart::Custom(pid.clone()));
                                            self.tool = EditorTool::Select;
                                            self.wire_start = None;
                                            self.canvas_view = CanvasView::Schematic;
                                        } else if r.double_clicked() {
                                            self.preview_part =
                                                Some(DraggedPart::Custom(pid.clone()));
                                            drop_at_center =
                                                Some(DraggedPart::Custom(pid.clone()));
                                        } else if r.clicked() {
                                            self.preview_part =
                                                Some(DraggedPart::Custom(pid.clone()));
                                        }
                                        if (idx + 1) % 3 == 0 {
                                            ui.end_row();
                                        }
                                    }
                                });
                        }
                    }
                }
                if let Some(part) = drop_at_center {
                    let gx = (-self.pan.x / self.grid_px).round() as i32;
                    let gy = (-self.pan.y / self.grid_px).round() as i32;
                    self.place_dragged_part(&part, gx, gy);
                    self.canvas_view = CanvasView::Schematic;
                }

                // Enlarged Visual Part Preview Card (tracks hover, active drag, or clicked part)
                let active_part = self.dragging_part.as_ref().or(self.preview_part.as_ref());
                let preview_builtin = hovered_builtin.or(match active_part {
                    Some(DraggedPart::Builtin(code)) => {
                        Some((*code, "Drag onto canvas to place (double-click to drop)."))
                    }
                    _ => None,
                });
                let preview_custom = hovered_custom.or(match active_part {
                    Some(DraggedPart::Custom(id)) => Some(id.clone()),
                    _ => None,
                });

                if preview_builtin.is_some() || preview_custom.is_some() {
                    ui.add_space(5.0);
                    Frame::new()
                        .fill(BG)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(5))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (box_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(72.0, 56.0),
                                    egui::Sense::hover(),
                                );
                                let p = ui.painter().with_clip_rect(box_rect);
                                p.rect_filled(box_rect, CornerRadius::ZERO, BG_DARK);
                                p.rect_stroke(
                                    box_rect,
                                    CornerRadius::ZERO,
                                    Stroke::new(1.0, BORDER),
                                    egui::StrokeKind::Inside,
                                );

                                if let Some(cid) = preview_custom
                                    && let Some(def) = self.part_lib.get(&cid)
                                {
                                    let defaults = def.default_param_values();
                                    draw_custom_part_preview(
                                        &p,
                                        box_rect.shrink(3.0),
                                        def,
                                        &defaults,
                                        &self.schematic.substrate,
                                        place_rot,
                                    );
                                    ui.vertical(|ui| {
                                        ui.label(RichText::new(&def.name).color(ACCENT).small());
                                        ui.label(
                                            RichText::new(format!(
                                                "{} pins | {} params | {}",
                                                def.pins.len(),
                                                def.params.len(),
                                                def.category
                                            ))
                                            .color(OK)
                                            .small(),
                                        );
                                        if !def.description.is_empty() {
                                            ui.label(
                                                RichText::new(&def.description)
                                                    .color(TEXT_MUTED)
                                                    .small(),
                                            );
                                        }
                                    });
                                } else if let Some((code, desc)) = preview_builtin {
                                    draw_builtin_symbol(&p, box_rect.shrink(4.0), code, place_rot);
                                    ui.vertical(|ui| {
                                        ui.label(RichText::new(code).color(ACCENT).small());
                                        ui.label(RichText::new(desc).color(TEXT_MUTED).small());
                                    });
                                }
                            });
                        });
                }
            });

        ui.add_space(4.0);

        // Selected Component Inspector
        if let Some(sel_id) = self.selected_id
            && let Some(idx) = self
                .schematic
                .components
                .iter()
                .position(|c| c.id == sel_id)
        {
            let before_inspector = self.snapshot();
            let mut delete_me = false;
            let mut rotate_me = false;
            let mut changed = false;
            Frame::new()
                .fill(BG_DARK)
                .stroke(Stroke::new(1.0, ACCENT))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    let comp = &mut self.schematic.components[idx];
                    ui.horizontal(|ui| {
                        let hdr = format!("{} ({})", comp.designator, comp.kind.short_type());
                        let lbl_w = (ui.available_width() - 88.0).max(60.0);
                        ui.add_sized(
                            [lbl_w, 18.0],
                            egui::Label::new(RichText::new(&hdr).color(ACCENT))
                                .truncate()
                                .halign(egui::Align::LEFT),
                        )
                        .on_hover_text(&hdr);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if accent_button(ui, "DEL", false).clicked() {
                                delete_me = true;
                            }
                            if accent_button(ui, "ROT", false).clicked() {
                                rotate_me = true;
                            }
                        });
                    });

                    match &mut comp.kind {
                        ComponentKind::Mlin { w_mm, l_mm } => {
                            changed |= drag_f64(ui, "W [mm]", w_mm, 0.02, 0.05..=25.0);
                            changed |= drag_f64(ui, "L [mm]", l_mm, 0.05, 0.1..=120.0);
                        }
                        ComponentKind::Mtee {
                            w1_mm,
                            w2_mm,
                            w3_mm,
                        } => {
                            changed |= drag_f64(ui, "W1 [mm]", w1_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W2 [mm]", w2_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W3 [mm]", w3_mm, 0.02, 0.05..=20.0);
                        }
                        ComponentKind::Mcross {
                            w1_mm,
                            w2_mm,
                            w3_mm,
                            w4_mm,
                        } => {
                            changed |= drag_f64(ui, "W1 [mm]", w1_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W2 [mm]", w2_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W3 [mm]", w3_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W4 [mm]", w4_mm, 0.02, 0.05..=20.0);
                        }
                        ComponentKind::Mbend { w_mm } => {
                            changed |= drag_f64(ui, "W [mm]", w_mm, 0.02, 0.05..=20.0);
                        }
                        ComponentKind::Mmbend { w_mm, miter } => {
                            changed |= drag_f64(ui, "W [mm]", w_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "Miter", miter, 0.01, 0.0..=0.85);
                        }
                        ComponentKind::Mstep { w1_mm, w2_mm } => {
                            changed |= drag_f64(ui, "W1 [mm]", w1_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W2 [mm]", w2_mm, 0.02, 0.05..=20.0);
                        }
                        ComponentKind::Mcoupled { w_mm, s_mm, l_mm } => {
                            changed |= drag_f64(ui, "W [mm]", w_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "S [mm]", s_mm, 0.02, 0.05..=10.0);
                            changed |= drag_f64(ui, "L [mm]", l_mm, 0.05, 0.1..=120.0);
                        }
                        ComponentKind::Mgap { w1_mm, w2_mm, s_mm } => {
                            changed |= drag_f64(ui, "W1 [mm]", w1_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "W2 [mm]", w2_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "S [mm]", s_mm, 0.01, 0.02..=5.0);
                        }
                        ComponentKind::Mvia { d_mm } => {
                            changed |= drag_f64(ui, "Dia [mm]", d_mm, 0.02, 0.1..=5.0);
                        }
                        ComponentKind::Mopen { w_mm } => {
                            changed |= drag_f64(ui, "W [mm]", w_mm, 0.02, 0.05..=20.0);
                        }
                        ComponentKind::Mpatch {
                            w_mm,
                            l_mm,
                            inset_mm,
                            gap_mm,
                            feed_w_mm,
                            feed_l_mm,
                        } => {
                            changed |= drag_f64(ui, "Patch W [mm]", w_mm, 0.05, 2.0..=100.0);
                            changed |= drag_f64(ui, "Patch L [mm]", l_mm, 0.05, 2.0..=100.0);
                            changed |= drag_f64(ui, "Inset [mm]", inset_mm, 0.05, 0.0..=20.0);
                            changed |= drag_f64(ui, "Gap [mm]", gap_mm, 0.02, 0.1..=5.0);
                            changed |= drag_f64(ui, "Feed W [mm]", feed_w_mm, 0.02, 0.1..=10.0);
                            changed |= drag_f64(ui, "Feed L [mm]", feed_l_mm, 0.05, 0.2..=25.0);
                        }
                        ComponentKind::Mdipole {
                            arm_l_mm,
                            arm_w_mm,
                            gap_mm,
                        } => {
                            changed |= drag_f64(ui, "Arm L [mm]", arm_l_mm, 0.05, 1.0..=100.0);
                            changed |= drag_f64(ui, "Arm W [mm]", arm_w_mm, 0.02, 0.1..=15.0);
                            changed |= drag_f64(ui, "Gap [mm]", gap_mm, 0.02, 0.1..=8.0);
                        }
                        ComponentKind::Mstub {
                            w_mm,
                            l_mm,
                            shorted,
                        } => {
                            changed |= drag_f64(ui, "W [mm]", w_mm, 0.02, 0.05..=20.0);
                            changed |= drag_f64(ui, "L [mm]", l_mm, 0.05, 0.2..=80.0);
                            changed |= ui.checkbox(shorted, "Shorted to GND via").changed();
                        }
                        ComponentKind::CustomPart { part_id, params } => {
                            if let Some(def) = self.part_lib.get(part_id).cloned() {
                                ui.label(RichText::new(&def.name).color(OK).small());
                                for (k, spec) in &def.params {
                                    let entry = params.entry(k.clone()).or_insert(spec.default);
                                    let lbl = if spec.unit.is_empty() {
                                        k.clone()
                                    } else {
                                        format!("{k} [{}]", spec.unit)
                                    };
                                    changed |= drag_f64(
                                        ui,
                                        &lbl,
                                        entry,
                                        spec.step.max(1e-4),
                                        spec.min..=spec.max,
                                    );
                                }
                            } else {
                                ui.label(
                                    RichText::new(format!("Missing part JSON '{part_id}'"))
                                        .color(ERR)
                                        .small(),
                                );
                            }
                        }
                        ComponentKind::Resistor { ohms } => {
                            changed |= drag_f64(ui, "R [Ohm]", ohms, 0.5, 0.1..=100_000.0);
                        }
                        ComponentKind::Inductor { nh } => {
                            changed |= drag_f64(ui, "L [nH]", nh, 0.05, 0.01..=10_000.0);
                        }
                        ComponentKind::Capacitor { pf } => {
                            changed |= drag_f64(ui, "C [pF]", pf, 0.05, 0.01..=10_000.0);
                        }
                        ComponentKind::Port {
                            port_num,
                            z0,
                            excite,
                        } => {
                            ui.horizontal(|ui| {
                                ui.label("Port #");
                                changed |= ui
                                    .add(egui::DragValue::new(port_num).range(1..=32))
                                    .changed();
                            });
                            changed |= drag_f64(ui, "Z0 [Ohm]", z0, 0.5, 1.0..=1000.0);
                            changed |= ui.checkbox(excite, "Excite in 3D EM").changed();
                        }
                        ComponentKind::Gnd => {
                            ui.label(RichText::new("Reference Ground Node").color(TEXT_MUTED));
                        }
                    }
                    if changed {
                        self.dirty = true;
                    }
                });
            if changed {
                self.record_continuous_edit(before_inspector);
            }
            if rotate_me {
                self.rotate_selected();
            }
            if delete_me {
                self.delete_selected();
            }
            ui.add_space(4.0);
        }

        // MSUB Substrate & Sweep
        let before_msub = self.snapshot();
        let mut msub_changed = false;
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("MSUB SUBSTRATE & SWEEP")
                        .color(ACCENT)
                        .small(),
                );
                msub_changed |= drag_f64(
                    ui,
                    "eps_r",
                    &mut self.schematic.substrate.eps_r,
                    0.02,
                    1.0..=30.0,
                );
                msub_changed |= drag_f64(
                    ui,
                    "h [mm]",
                    &mut self.schematic.substrate.h_mm,
                    0.01,
                    0.05..=10.0,
                );
                msub_changed |= drag_f64(
                    ui,
                    "tan_d",
                    &mut self.schematic.substrate.tan_d,
                    0.0002,
                    0.0..=0.2,
                );
                msub_changed |= drag_f64(
                    ui,
                    "f_start [GHz]",
                    &mut self.schematic.sweep.f_start_ghz,
                    0.1,
                    0.05..=60.0,
                );
                msub_changed |= drag_f64(
                    ui,
                    "f_stop  [GHz]",
                    &mut self.schematic.sweep.f_stop_ghz,
                    0.1,
                    0.1..=100.0,
                );
            });
        if msub_changed {
            self.record_continuous_edit(before_msub);
            self.dirty = true;
        }

        ui.add_space(4.0);

        // Built-in Microstrip LineCalc
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(RichText::new("LINECALC SYNTHESIS").color(ACCENT).small());
                drag_f64(ui, "Target Z0 [Ω]", &mut self.calc_z0, 0.5, 5.0..=250.0);
                drag_f64(ui, "Elec Len [°]", &mut self.calc_deg, 1.0, 1.0..=360.0);
                let f0 = self.schematic.sweep.f0_ghz.max(0.1) * 1e9;
                let w = synthesize_mlin_width(&self.schematic.substrate, self.calc_z0, f0);
                let l = electrical_length_mm(&self.schematic.substrate, w, self.calc_deg, f0);
                ui.label(
                    RichText::new(format!(
                        "@ {:.2} GHz -> W = {w:.3} mm | L = {l:.3} mm",
                        self.schematic.sweep.f0_ghz
                    ))
                    .color(OK)
                    .small(),
                );
            });
    }

    fn center_canvas(&mut self, ui: &mut egui::Ui) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if accent_button(
                        ui,
                        "SCHEMATIC CANVAS",
                        self.canvas_view == CanvasView::Schematic,
                    )
                    .clicked()
                    {
                        self.canvas_view = CanvasView::Schematic;
                    }
                    if accent_button(
                        ui,
                        "2D COPPER LAYOUT",
                        self.canvas_view == CanvasView::CopperLayout,
                    )
                    .clicked()
                    {
                        self.canvas_view = CanvasView::CopperLayout;
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            self.can_undo(),
                            egui::Button::new(RichText::new("UNDO").small())
                                .corner_radius(CornerRadius::ZERO),
                        )
                        .on_hover_text("Undo (Ctrl+Z)")
                        .clicked()
                    {
                        self.undo();
                    }
                    if ui
                        .add_enabled(
                            self.can_redo(),
                            egui::Button::new(RichText::new("REDO").small())
                                .corner_radius(CornerRadius::ZERO),
                        )
                        .on_hover_text("Redo (Ctrl+Shift+Z / Ctrl+Y)")
                        .clicked()
                    {
                        self.redo();
                    }
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "{} comps | {} wires | {} traces",
                            self.schematic.components.len(),
                            self.schematic.wires.len(),
                            self.layout_preview.boxes.len(),
                        ))
                        .color(TEXT_MUTED)
                        .small(),
                    );
                });
            });

        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| match self.canvas_view {
                CanvasView::Schematic => self.paint_schematic_canvas(ui),
                CanvasView::CopperLayout => self.paint_copper_layout(ui),
            });
    }

    fn paint_schematic_canvas(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size().max(Vec2::splat(100.0));
        let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
        self.last_canvas_rect = Some(rect);
        let p = ui.painter().with_clip_rect(rect);

        // Pan & zoom
        if resp.dragged_by(egui::PointerButton::Secondary)
            || resp.dragged_by(egui::PointerButton::Middle)
        {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.grid_px = (self.grid_px * (1.0 + scroll * 0.002)).clamp(10.0, 48.0);
            }
        }

        let origin = rect.center() + self.pan;
        let grid_px = self.grid_px;
        let g2s = |gx: i32, gy: i32| -> Pos2 {
            Pos2::new(
                origin.x + gx as f32 * grid_px,
                origin.y + gy as f32 * grid_px,
            )
        };
        let s2g = |pos: Pos2| -> (i32, i32) {
            (
                ((pos.x - origin.x) / grid_px).round() as i32,
                ((pos.y - origin.y) / grid_px).round() as i32,
            )
        };

        // Fast adaptive background dot grid (2-tri sharp squares instead of 8-tri circles)
        let stride = if grid_px < 14.0 { 2 } else { 1 };
        let min_gx =
            (((rect.left() - origin.x) / grid_px).floor() as i32).div_euclid(stride) * stride;
        let max_gx = ((rect.right() - origin.x) / grid_px).ceil() as i32;
        let min_gy =
            (((rect.top() - origin.y) / grid_px).floor() as i32).div_euclid(stride) * stride;
        let max_gy = ((rect.bottom() - origin.y) / grid_px).ceil() as i32;
        let dot_c = Color32::from_rgb(0x36, 0x36, 0x36);
        let dot_sz = Vec2::splat(1.8);
        let mut gy = min_gy;
        while gy <= max_gy {
            let mut gx = min_gx;
            while gx <= max_gx {
                p.rect_filled(
                    Rect::from_center_size(g2s(gx, gy), dot_sz),
                    CornerRadius::ZERO,
                    dot_c,
                );
                gx += stride;
            }
            gy += stride;
        }

        let pin_hit_r = (grid_px * 0.48).clamp(8.0, 15.0);
        let ptr_pos = ui.input(|i| i.pointer.latest_pos());
        let primary_down = ui.input(|i| i.pointer.primary_down());
        let hovered_pin = ptr_pos
            .filter(|pos| rect.contains(*pos))
            .and_then(|pos| self.nearest_pin_screen(pos, g2s, pin_hit_r));
        if hovered_pin.is_some() && self.dragging_part.is_none() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }

        // Start Blender-style drag-to-wire from any pin socket, or drag component body directly
        if self.dragging_part.is_none()
            && resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            if let Some(pin) = self.nearest_pin_screen(pos, g2s, pin_hit_r) {
                self.canvas_drag = CanvasDrag::WireFromPin {
                    start: pin,
                    flip_elbow: false,
                };
                self.wire_start = None;
                self.selected_wire = None;
            } else if self.tool == EditorTool::Wire {
                self.canvas_drag = CanvasDrag::WireFromPin {
                    start: s2g(pos),
                    flip_elbow: false,
                };
                self.wire_start = None;
                self.selected_wire = None;
            } else {
                let (gx, gy) = s2g(pos);
                let hit_comp = self
                    .schematic
                    .components
                    .iter()
                    .find(|c| (c.x - gx).abs() <= 2 && (c.y - gy).abs() <= 2)
                    .map(|c| c.id);
                if let Some(cid) = hit_comp {
                    self.selected_id = Some(cid);
                    self.selected_wire = None;
                    self.canvas_drag = CanvasDrag::MoveComponent(cid);
                }
            }
        }

        // Active canvas drag update (move component OR drag-wire pin-to-pin)
        if self.dragging_part.is_none() {
            match self.canvas_drag {
                CanvasDrag::MoveComponent(sel_id) => {
                    if !primary_down {
                        self.canvas_drag = CanvasDrag::None;
                    } else if let Some(pos) = ptr_pos {
                        let (gx, gy) = s2g(pos);
                        let will_move = self
                            .schematic
                            .components
                            .iter()
                            .find(|c| c.id == sel_id)
                            .is_some_and(|c| c.x != gx || c.y != gy);
                        if will_move {
                            let before_drag = self.snapshot();
                            if let Some(c) = self
                                .schematic
                                .components
                                .iter_mut()
                                .find(|c| c.id == sel_id)
                            {
                                c.x = gx;
                                c.y = gy;
                                self.dirty = true;
                            }
                            self.record_continuous_edit(before_drag);
                        }
                    }
                }
                CanvasDrag::WireFromPin { start, flip_elbow } => {
                    if !primary_down {
                        if let Some(pos) = ptr_pos
                            && rect.contains(pos)
                        {
                            let end = self
                                .nearest_pin_screen(pos, g2s, pin_hit_r * 1.35)
                                .filter(|&p_end| p_end != start)
                                .unwrap_or_else(|| s2g(pos));
                            self.add_orthogonal_wire(start, end, flip_elbow);
                        }
                        self.canvas_drag = CanvasDrag::None;
                    }
                }
                CanvasDrag::None => {}
            }
        }

        // Click interaction: select component/wire, or click-to-wire fallback in Wire mode
        if self.dragging_part.is_none()
            && self.canvas_drag == CanvasDrag::None
            && resp.clicked_by(egui::PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let (gx, gy) = s2g(pos);
            match self.tool {
                EditorTool::Select => {
                    let hit_comp = self
                        .schematic
                        .components
                        .iter()
                        .find(|c| (c.x - gx).abs() <= 2 && (c.y - gy).abs() <= 2)
                        .map(|c| c.id);
                    if let Some(cid) = hit_comp {
                        self.selected_id = Some(cid);
                        self.selected_wire = None;
                    } else if let Some(w_idx) = self.hit_wire_segment(pos, g2s, 7.0) {
                        self.selected_id = None;
                        self.selected_wire = Some(w_idx);
                    } else {
                        self.selected_id = None;
                        self.selected_wire = None;
                    }
                }
                EditorTool::Wire => {
                    let target = self
                        .nearest_pin_screen(pos, g2s, pin_hit_r * 1.2)
                        .unwrap_or((gx, gy));
                    if let Some(start) = self.wire_start.take() {
                        self.add_orthogonal_wire(start, target, false);
                    } else {
                        self.wire_start = Some(target);
                    }
                }
            }
        }

        // Right-click a wire segment to delete it quickly (undoable)
        if self.dragging_part.is_none()
            && resp.clicked_by(egui::PointerButton::Secondary)
            && let Some(pos) = resp.interact_pointer_pos()
            && let Some(w_idx) = self.hit_wire_segment(pos, g2s, 8.0)
        {
            self.push_undo();
            self.schematic.wires.remove(w_idx);
            self.selected_wire = None;
            self.dirty = true;
        }

        // Draw wires
        for (wi, w) in self.schematic.wires.iter().enumerate() {
            let is_sel = self.selected_wire == Some(wi);
            let col = if is_sel { ACCENT } else { OK };
            let width = if is_sel { 2.8 } else { 2.0 };
            p.line_segment([g2s(w.x1, w.y1), g2s(w.x2, w.y2)], Stroke::new(width, col));
        }

        // Live wire preview (either click-mode or Blender-style drag-from-pin)
        let active_wire_preview = match self.canvas_drag {
            CanvasDrag::WireFromPin { start, flip_elbow } => Some((start, flip_elbow)),
            _ => match (&self.tool, self.wire_start) {
                (EditorTool::Wire, Some(start)) => Some((start, false)),
                _ => None,
            },
        };
        let mut snap_target_pin: Option<(i32, i32)> = None;
        if let (Some((start, flip_elbow)), Some(hp)) = (active_wire_preview, ptr_pos)
            && rect.contains(hp)
        {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            let snapped = self
                .nearest_pin_screen(hp, g2s, pin_hit_r * 1.35)
                .filter(|&p_end| p_end != start);
            snap_target_pin = snapped;
            let end = snapped.unwrap_or_else(|| s2g(hp));
            let wire_col = if snapped.is_some() { OK } else { ACCENT };
            let s = Stroke::new(2.2, wire_col);
            let elbow = if flip_elbow {
                (start.0, end.1)
            } else {
                (end.0, start.1)
            };
            p.line_segment([g2s(start.0, start.1), g2s(elbow.0, elbow.1)], s);
            p.line_segment([g2s(elbow.0, elbow.1), g2s(end.0, end.1)], s);
            // Highlight start socket
            p.rect_stroke(
                Rect::from_center_size(g2s(start.0, start.1), Vec2::splat(10.0)),
                CornerRadius::ZERO,
                Stroke::new(1.5, ACCENT),
                egui::StrokeKind::Outside,
            );
            // Magnetic lock-on ring on target socket
            if let Some(tp) = snapped {
                p.rect_stroke(
                    Rect::from_center_size(g2s(tp.0, tp.1), Vec2::splat(13.0)),
                    CornerRadius::ZERO,
                    Stroke::new(1.8, OK),
                    egui::StrokeKind::Outside,
                );
            }
        }

        // Draw schematic components with crisp vector symbols and interactive pin sockets
        for comp in &self.schematic.components {
            let selected = self.selected_id == Some(comp.id);
            let center = g2s(comp.x, comp.y);
            let stroke_c = if selected { ACCENT } else { BORDER };
            let fill_c = if selected {
                ACCENT_DARK
            } else {
                Color32::from_rgb(0x22, 0x22, 0x22)
            };

            let pins = comp.pin_positions_with_lib(&self.part_lib);
            for &(px, py) in &pins {
                let p_scr = g2s(px, py);
                p.line_segment([center, p_scr], Stroke::new(1.5, TEXT_MUTED));
                let is_snap = snap_target_pin == Some((px, py));
                let is_hov = hovered_pin == Some((px, py));
                let sock_sz = if is_snap || is_hov { 9.0 } else { 6.5 };
                let sock_col = if is_snap {
                    OK
                } else if is_hov {
                    Color32::from_rgb(0xff, 0xd8, 0x99)
                } else {
                    ACCENT
                };
                p.rect_filled(
                    Rect::from_center_size(p_scr, Vec2::splat(sock_sz)),
                    CornerRadius::ZERO,
                    sock_col,
                );
                if is_hov || is_snap {
                    p.rect_stroke(
                        Rect::from_center_size(p_scr, Vec2::splat(sock_sz + 3.0)),
                        CornerRadius::ZERO,
                        Stroke::new(1.2, sock_col),
                        egui::StrokeKind::Outside,
                    );
                }
            }

            let half = Vec2::new(self.grid_px * 1.45, self.grid_px * 1.05);
            let box_rect = Rect::from_center_size(center, half * 2.0);
            p.rect_filled(box_rect, CornerRadius::ZERO, fill_c);
            p.rect_stroke(
                box_rect,
                CornerRadius::ZERO,
                Stroke::new(if selected { 1.8 } else { 1.0 }, stroke_c),
                egui::StrokeKind::Inside,
            );

            match &comp.kind {
                ComponentKind::CustomPart { part_id, params } => {
                    if let Some(def) = self.part_lib.get(part_id) {
                        draw_custom_part_preview(
                            &p,
                            box_rect.shrink(3.0),
                            def,
                            params,
                            &self.schematic.substrate,
                            comp.rot_deg,
                        );
                    } else {
                        p.text(
                            center,
                            egui::Align2::CENTER_CENTER,
                            "MISSING",
                            egui::FontId::monospace(9.5),
                            ERR,
                        );
                    }
                }
                _ => {
                    draw_builtin_symbol(
                        &p,
                        box_rect.shrink(3.0),
                        comp.kind.short_type(),
                        comp.rot_deg,
                    );
                }
            }

            p.text(
                Pos2::new(center.x, box_rect.top() - 3.0),
                egui::Align2::CENTER_BOTTOM,
                &comp.designator,
                egui::FontId::monospace(10.0),
                ACCENT,
            );
            p.text(
                Pos2::new(center.x, box_rect.bottom() + 3.0),
                egui::Align2::CENTER_TOP,
                comp.kind.summary(),
                egui::FontId::monospace(9.5),
                TEXT_MUTED,
            );
        }

        // Drag-to-place live grid-snapped ghost preview and drop commit
        if let Some(dragged) = self.dragging_part.clone()
            && let Some(pos) = ui.input(|i| i.pointer.latest_pos())
            && rect.contains(pos)
        {
            let (gx, gy) = s2g(pos);
            let primary_down = ui.input(|i| i.pointer.primary_down());
            if !primary_down {
                self.place_dragged_part(&dragged, gx, gy);
                self.dragging_part = None;
            } else {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                let center = g2s(gx, gy);
                let ghost = self.build_part_preview_inst(&dragged, gx, gy);
                let ghost_fill = Color32::from_rgba_unmultiplied(0xff, 0xab, 0x40, 42);
                let ghost_line = Color32::from_rgba_unmultiplied(0xff, 0xab, 0x40, 120);

                // Subtle snap crosshair
                p.line_segment(
                    [
                        Pos2::new(rect.left(), center.y),
                        Pos2::new(rect.right(), center.y),
                    ],
                    Stroke::new(0.75, ghost_line),
                );
                p.line_segment(
                    [
                        Pos2::new(center.x, rect.top()),
                        Pos2::new(center.x, rect.bottom()),
                    ],
                    Stroke::new(0.75, ghost_line),
                );

                if let Some(comp) = ghost {
                    let pins = comp.pin_positions_with_lib(&self.part_lib);
                    for &(px, py) in &pins {
                        let p_scr = g2s(px, py);
                        p.line_segment([center, p_scr], Stroke::new(1.5, ACCENT));
                        p.circle_filled(p_scr, 3.2, ACCENT);
                    }
                    let half = Vec2::new(grid_px * 1.45, grid_px * 1.05);
                    let box_rect = Rect::from_center_size(center, half * 2.0);
                    p.rect_filled(box_rect, CornerRadius::ZERO, ghost_fill);
                    p.rect_stroke(
                        box_rect,
                        CornerRadius::ZERO,
                        Stroke::new(1.5, ACCENT),
                        egui::StrokeKind::Inside,
                    );
                    match &comp.kind {
                        ComponentKind::CustomPart { part_id, params } => {
                            if let Some(def) = self.part_lib.get(part_id) {
                                draw_custom_part_preview(
                                    &p,
                                    box_rect.shrink(3.0),
                                    def,
                                    params,
                                    &self.schematic.substrate,
                                    comp.rot_deg,
                                );
                            }
                        }
                        _ => {
                            draw_builtin_symbol(
                                &p,
                                box_rect.shrink(3.0),
                                comp.kind.short_type(),
                                comp.rot_deg,
                            );
                        }
                    }
                    p.text(
                        Pos2::new(center.x, box_rect.top() - 4.0),
                        egui::Align2::CENTER_BOTTOM,
                        format!(
                            "{} ({gx},{gy}) {}° [R: ROTATE]",
                            comp.kind.short_type(),
                            comp.rot_deg
                        ),
                        egui::FontId::monospace(10.0),
                        ACCENT,
                    );
                }
            }
        }

        p.text(
            rect.left_bottom() + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            "DRAG PIN -> PIN: WIRE (SPACE: FLIP) | DRAG PART FROM PALETTE | RMB WIRE: DEL | R: ROTATE | RMB DRAG: PAN",
            egui::FontId::monospace(10.0),
            TEXT_MUTED,
        );
    }

    fn nearest_pin_screen(
        &self,
        pos: Pos2,
        g2s: impl Fn(i32, i32) -> Pos2,
        hit_r: f32,
    ) -> Option<(i32, i32)> {
        let mut best: Option<((i32, i32), f32)> = None;
        for comp in &self.schematic.components {
            for pin in comp.pin_positions_with_lib(&self.part_lib) {
                let d = g2s(pin.0, pin.1).distance(pos);
                if d <= hit_r && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((pin, d));
                }
            }
        }
        best.map(|(p, _)| p)
    }

    fn hit_wire_segment(
        &self,
        pos: Pos2,
        g2s: impl Fn(i32, i32) -> Pos2,
        tol_px: f32,
    ) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (idx, w) in self.schematic.wires.iter().enumerate() {
            let a = g2s(w.x1, w.y1);
            let b = g2s(w.x2, w.y2);
            let d = point_to_segment_dist(pos, a, b);
            if d <= tol_px && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((idx, d));
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn add_orthogonal_wire(&mut self, start: (i32, i32), end: (i32, i32), flip_elbow: bool) {
        if start == end {
            return;
        }
        let candidates: Vec<Wire> = if start.0 != end.0 && start.1 != end.1 {
            let elbow = if flip_elbow {
                (start.0, end.1)
            } else {
                (end.0, start.1)
            };
            vec![
                Wire {
                    x1: start.0,
                    y1: start.1,
                    x2: elbow.0,
                    y2: elbow.1,
                },
                Wire {
                    x1: elbow.0,
                    y1: elbow.1,
                    x2: end.0,
                    y2: end.1,
                },
            ]
        } else {
            vec![Wire {
                x1: start.0,
                y1: start.1,
                x2: end.0,
                y2: end.1,
            }]
        };
        let new_segs: Vec<Wire> = candidates
            .into_iter()
            .filter(|nw| {
                !self.schematic.wires.iter().any(|ew| {
                    (ew.x1 == nw.x1 && ew.y1 == nw.y1 && ew.x2 == nw.x2 && ew.y2 == nw.y2)
                        || (ew.x1 == nw.x2 && ew.y1 == nw.y2 && ew.x2 == nw.x1 && ew.y2 == nw.y1)
                })
            })
            .collect();
        if new_segs.is_empty() {
            return;
        }
        self.push_undo();
        self.schematic.wires.extend(new_segs);
        self.dirty = true;
    }

    fn build_part_preview_inst(
        &self,
        part: &DraggedPart,
        gx: i32,
        gy: i32,
    ) -> Option<ComponentInst> {
        match part {
            DraggedPart::Builtin(code) => Some(self.make_builtin_component(code, gx, gy)),
            DraggedPart::Custom(pid) => self.make_custom_component(pid, gx, gy),
        }
    }

    fn place_dragged_part(&mut self, part: &DraggedPart, gx: i32, gy: i32) {
        if let Some(inst) = self.build_part_preview_inst(part, gx, gy) {
            self.push_undo();
            let id = inst.id;
            self.schematic.components.push(inst);
            self.selected_id = Some(id);
            self.dirty = true;
        }
    }

    fn paint_floating_drag_ghost(&self, ctx: &egui::Context, part: &DraggedPart, pos: Pos2) {
        let p = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Tooltip,
            egui::Id::unique("part_drag_ghost"),
        ));
        let card = Rect::from_center_size(pos + Vec2::new(48.0, -28.0), Vec2::new(96.0, 62.0));
        p.rect_filled(
            card,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(0x21, 0x21, 0x21, 235),
        );
        p.rect_stroke(
            card,
            CornerRadius::ZERO,
            Stroke::new(1.5, ACCENT),
            egui::StrokeKind::Inside,
        );
        let icon_rect = Rect::from_min_max(
            card.min + Vec2::new(6.0, 5.0),
            Pos2::new(card.right() - 6.0, card.bottom() - 18.0),
        );
        let label = match part {
            DraggedPart::Builtin(code) => {
                draw_builtin_symbol(&p, icon_rect, code, self.place_rot);
                (*code).to_owned()
            }
            DraggedPart::Custom(pid) => {
                if let Some(def) = self.part_lib.get(pid) {
                    let defaults = def.default_param_values();
                    draw_custom_part_preview(
                        &p,
                        icon_rect,
                        def,
                        &defaults,
                        &self.schematic.substrate,
                        self.place_rot,
                    );
                    def.name.clone()
                } else {
                    pid.clone()
                }
            }
        };
        p.text(
            Pos2::new(card.center().x, card.bottom() - 9.0),
            egui::Align2::CENTER_CENTER,
            format!("{label} {}°", self.place_rot),
            egui::FontId::monospace(9.5),
            ACCENT,
        );
    }

    fn paint_copper_layout(&self, ui: &mut egui::Ui) {
        let avail = ui.available_size().max(Vec2::splat(100.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);

        let lay = &self.layout_preview;
        let dx = (lay.board_max[0] - lay.board_min[0]).max(1.0);
        let dy = (lay.board_max[1] - lay.board_min[1]).max(1.0);
        let pad = 28.0;
        let scale = (((rect.width() - pad * 2.0) / dx as f32)
            .min((rect.height() - pad * 2.0) / dy as f32))
        .max(1.0);

        let cx = 0.5 * (lay.board_min[0] + lay.board_max[0]);
        let cy = 0.5 * (lay.board_min[1] + lay.board_max[1]);
        let map = |x: f64, y: f64| -> Pos2 {
            Pos2::new(
                rect.center().x + ((x - cx) as f32) * scale,
                rect.center().y - ((y - cy) as f32) * scale,
            )
        };

        // Substrate rectangle
        let sb = Rect::from_two_pos(
            map(lay.board_min[0], lay.board_max[1]),
            map(lay.board_max[0], lay.board_min[1]),
        );
        let sub_fill = Color32::from_rgb(0x1b, 0x33, 0x22);
        p.rect_filled(sb, CornerRadius::ZERO, sub_fill);
        p.rect_stroke(
            sb,
            CornerRadius::ZERO,
            Stroke::new(1.2, OK),
            egui::StrokeKind::Outside,
        );

        // Copper traces / patches
        for b in &lay.boxes {
            let r = Rect::from_two_pos(map(b.x0, b.y1), map(b.x1, b.y0));
            p.rect_filled(r, CornerRadius::ZERO, ACCENT);
            p.rect_stroke(
                r,
                CornerRadius::ZERO,
                Stroke::new(1.0, Color32::from_rgb(0xff, 0xd8, 0x99)),
                egui::StrokeKind::Inside,
            );
        }

        // Cutouts / slots
        for c in &lay.cutouts {
            let r = Rect::from_two_pos(map(c.x0, c.y1), map(c.x1, c.y0));
            p.rect_filled(r, CornerRadius::ZERO, sub_fill);
            p.rect_stroke(
                r,
                CornerRadius::ZERO,
                Stroke::new(0.8, OK),
                egui::StrokeKind::Inside,
            );
        }

        // Ground vias
        for v in &lay.vias {
            let c = map(v.x, v.y);
            p.circle_filled(c, (v.radius as f32 * scale).max(3.0), Color32::WHITE);
        }

        // Ports
        for port in &lay.ports {
            let c = map(port.x, port.y);
            let col = if port.excite {
                Color32::from_rgb(0xff, 0x52, 0x52)
            } else {
                Color32::from_rgb(0x4f, 0xc3, 0xf7)
            };
            p.circle_filled(c, 5.0, col);
            p.text(
                c + Vec2::new(7.0, -7.0),
                egui::Align2::LEFT_BOTTOM,
                format!("P{} ({:.0}Ω)", port.id, port.z0),
                egui::FontId::monospace(10.5),
                TEXT,
            );
        }

        p.text(
            rect.left_bottom() + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            format!(
                "BOARD {:.1} x {:.1} mm | {} COPPER BOXES | {} PORTS",
                dx,
                dy,
                lay.boxes.len(),
                lay.ports.len()
            ),
            egui::FontId::monospace(10.5),
            TEXT_MUTED,
        );
    }

    fn make_builtin_component(&self, kind_name: &str, x: i32, y: i32) -> ComponentInst {
        let id = self.schematic.next_id();
        let f0 = self.schematic.sweep.f0_ghz.max(0.5) * 1e9;
        let w50 = synthesize_mlin_width(&self.schematic.substrate, 50.0, f0);
        let q50 = electrical_length_mm(&self.schematic.substrate, w50, 90.0, f0);
        let kind = match kind_name {
            "MLIN" => ComponentKind::Mlin {
                w_mm: w50,
                l_mm: q50,
            },
            "MTEE" => ComponentKind::Mtee {
                w1_mm: w50,
                w2_mm: w50,
                w3_mm: w50,
            },
            "MCROSS" => ComponentKind::Mcross {
                w1_mm: w50,
                w2_mm: w50,
                w3_mm: w50,
                w4_mm: w50,
            },
            "MBEND" => ComponentKind::Mbend { w_mm: w50 },
            "MMBEND" => ComponentKind::Mmbend {
                w_mm: w50,
                miter: 0.52,
            },
            "MSTEP" => ComponentKind::Mstep {
                w1_mm: w50,
                w2_mm: w50 * 0.5,
            },
            "MCOUPLED" => ComponentKind::Mcoupled {
                w_mm: w50 * 0.7,
                s_mm: 0.3,
                l_mm: q50,
            },
            "MGAP" => ComponentKind::Mgap {
                w1_mm: w50,
                w2_mm: w50,
                s_mm: 0.25,
            },
            "MVIA" => ComponentKind::Mvia { d_mm: 0.5 },
            "MOPEN" => ComponentKind::Mopen { w_mm: w50 },
            "MPATCH" => {
                // Auto-size half-wave patch for active substrate & center frequency
                let er = self.schematic.substrate.eps_r.max(1.0);
                let w_p = (gpuems_core::C0 / (2.0 * f0) * (2.0 / (er + 1.0)).sqrt()) * 1e3;
                let eps_eff = 0.5 * (er + 1.0)
                    + 0.5
                        * (er - 1.0)
                        * (1.0 + 12.0 * self.schematic.substrate.h_mm / w_p).powf(-0.5);
                let l_p = (gpuems_core::C0 / (2.0 * f0 * eps_eff.sqrt())) * 1e3
                    - 0.8 * self.schematic.substrate.h_mm;
                ComponentKind::Mpatch {
                    w_mm: (w_p * 100.0).round() / 100.0,
                    l_mm: (l_p.max(2.0) * 100.0).round() / 100.0,
                    inset_mm: (l_p * 0.28 * 100.0).round() / 100.0,
                    gap_mm: 0.5,
                    feed_w_mm: (w50 * 100.0).round() / 100.0,
                    feed_l_mm: 3.0,
                }
            }
            "MDIPOLE" => {
                let er = self.schematic.substrate.eps_r.max(1.0);
                let arm_l = (0.24 * gpuems_core::C0 / (f0 * (0.5 * (er + 1.0)).sqrt())) * 1e3;
                ComponentKind::Mdipole {
                    arm_l_mm: (arm_l.max(1.0) * 100.0).round() / 100.0,
                    arm_w_mm: (w50 * 0.8 * 100.0).round() / 100.0,
                    gap_mm: 0.8,
                }
            }
            "MSTUB" => ComponentKind::Mstub {
                w_mm: w50,
                l_mm: q50,
                shorted: false,
            },
            "R" => ComponentKind::Resistor { ohms: 50.0 },
            "L" => ComponentKind::Inductor { nh: 1.0 },
            "C" => ComponentKind::Capacitor { pf: 1.0 },
            "Pac" => {
                let pnum = self.schematic.next_port_num();
                ComponentKind::Port {
                    port_num: pnum,
                    z0: 50.0,
                    excite: pnum == 1,
                }
            }
            _ => ComponentKind::Gnd,
        };
        ComponentInst {
            id,
            designator: format!("{kind_name}{id}"),
            x,
            y,
            rot_deg: self.place_rot,
            kind,
        }
    }

    fn make_custom_component(&self, part_id: &str, x: i32, y: i32) -> Option<ComponentInst> {
        let def = self.part_lib.get(part_id)?;
        let id = self.schematic.next_id();
        Some(ComponentInst {
            id,
            designator: format!("{}{id}", def.designator_prefix),
            x,
            y,
            rot_deg: self.place_rot,
            kind: ComponentKind::CustomPart {
                part_id: part_id.to_owned(),
                params: def.default_param_values(),
            },
        })
    }
}

fn drag_f64(
    ui: &mut egui::Ui,
    label: &str,
    val: &mut f64,
    speed: f64,
    range: std::ops::RangeInclusive<f64>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{label:<14}"))
                .small()
                .color(TEXT_MUTED),
        );
        changed = ui
            .add(egui::DragValue::new(val).speed(speed).range(range))
            .changed();
    });
    changed
}

fn point_to_segment_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_sq();
    if len2 <= 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schematic_undo_redo_and_drag_coalescing() {
        let mut ws = SchematicWorkspace::default();
        let c1 = ws.make_builtin_component("MPATCH", 0, 0);
        let id = c1.id;
        ws.push_undo();
        ws.schematic.components.push(c1);
        ws.selected_id = Some(id);
        assert_eq!(ws.schematic.components.len(), 1);
        assert!(ws.can_undo());

        // Discrete delete -> undo -> redo
        ws.delete_selected();
        assert_eq!(ws.schematic.components.len(), 0);
        assert!(ws.undo());
        assert_eq!(ws.schematic.components.len(), 1);
        assert!(ws.redo());
        assert_eq!(ws.schematic.components.len(), 0);

        // Continuous drag coalesces multiple intermediate updates into one undo step
        ws.undo();
        let orig_x = ws.schematic.components[0].x;
        let snap1 = ws.snapshot();
        ws.schematic.components[0].x = orig_x + 1;
        ws.record_continuous_edit(snap1);
        let snap2 = ws.snapshot();
        ws.schematic.components[0].x = orig_x + 5;
        ws.record_continuous_edit(snap2);
        ws.commit_pending_drag_undo();
        assert_eq!(ws.schematic.components[0].x, orig_x + 5);
        assert!(ws.undo());
        assert_eq!(ws.schematic.components[0].x, orig_x);

        // Drag-to-place helper places builtin and custom parts with rotation and undo support
        ws.place_rot = 90;
        ws.place_dragged_part(&DraggedPart::Builtin("MLIN"), 4, -2);
        let placed = ws.schematic.components.last().unwrap();
        assert_eq!((placed.x, placed.y, placed.rot_deg), (4, -2, 90));
        assert_eq!(ws.selected_id, Some(placed.id));
        assert!(ws.undo());
        assert_eq!(ws.schematic.components.len(), 1);

        // Blender-style pin-to-pin orthogonal wiring, duplicate suppression, and wire delete/undo
        ws.add_orthogonal_wire((0, 0), (4, 2), false);
        assert_eq!(ws.schematic.wires.len(), 2);
        assert_eq!((ws.schematic.wires[0].x2, ws.schematic.wires[0].y2), (4, 0));
        // Re-adding exact same wire is a no-op
        ws.add_orthogonal_wire((0, 0), (4, 2), false);
        assert_eq!(ws.schematic.wires.len(), 2);
        // Select and delete one wire segment, then undo
        ws.selected_id = None;
        ws.selected_wire = Some(0);
        ws.delete_selected();
        assert_eq!(ws.schematic.wires.len(), 1);
        assert!(ws.undo());
        assert_eq!(ws.schematic.wires.len(), 2);
    }
}
