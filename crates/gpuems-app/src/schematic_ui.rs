use std::time::Instant;

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use gpuems_openems::SParamMatrix;
use gpuems_qucs::{
    ComponentInst, ComponentKind, PhysicalLayout, Schematic, Wire, build_physical_layout,
    compile_to_luau, electrical_length_mm, simulate_fast, synthesize_mlin_width,
};

use crate::plots::SParamPlotView;
use crate::theme::{ACCENT, ACCENT_DARK, BG, BG_DARK, BORDER, OK, TEXT, TEXT_MUTED, accent_button};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditorTool {
    Select,
    Wire,
    Place(&'static str),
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

/// Interactive Qucs-style RF schematic editor with instant (<2 ms) analytical S-parameter preview.
pub struct SchematicWorkspace {
    pub schematic: Schematic,
    pub modified: bool,
    tool: EditorTool,
    canvas_view: CanvasView,
    selected_id: Option<u32>,
    place_rot: i32,
    wire_start: Option<(i32, i32)>,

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
    plot_view: SParamPlotView,
    dirty: bool,
}

impl Default for SchematicWorkspace {
    fn default() -> Self {
        let sch = Schematic::default();
        let t0 = Instant::now();
        let fast_sparam = simulate_fast(&sch);
        let fast_ms = t0.elapsed().as_secs_f64() * 1e3;
        let layout_preview = build_physical_layout(&sch);
        Self {
            schematic: sch,
            modified: false,
            tool: EditorTool::Select,
            canvas_view: CanvasView::Schematic,
            selected_id: None,
            place_rot: 0,
            wire_start: None,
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
        self.wire_start = None;
        self.dirty = true;
    }

    pub fn load_schematic(&mut self, sch: Schematic) {
        self.schematic = sch;
        self.selected_id = None;
        self.wire_start = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.pending_drag_undo = None;
        self.modified = false;
        self.recompute_fast();
    }

    pub fn fast_sparam(&self) -> &SParamMatrix {
        &self.fast_sparam
    }

    pub fn status_summary(&self) -> String {
        format!(
            "FAST RF: {:.2} ms | {} comps | {} wires | {} traces",
            self.fast_ms,
            self.schematic.components.len(),
            self.schematic.wires.len(),
            self.layout_preview.boxes.len()
        )
    }

    pub fn compile_action(&mut self) -> SchematicAction {
        let (luau, layout) = compile_to_luau(&self.schematic);
        self.layout_preview = layout;
        SchematicAction::CompileTo3dEm {
            luau_source: luau,
            name: self.schematic.name.clone(),
        }
    }

    fn recompute_fast(&mut self) {
        let t0 = Instant::now();
        self.fast_sparam = simulate_fast(&self.schematic);
        self.fast_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.layout_preview = build_physical_layout(&self.schematic);
        self.dirty = false;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) -> SchematicAction {
        let mut action = SchematicAction::None;

        // Keyboard shortcuts on schematic canvas (check Ctrl+Shift+Z / Ctrl+Y before Ctrl+Z)
        let wants_kb = ui.ctx().egui_wants_keyboard_input();
        let (key_redo, key_undo, key_r, key_del, key_esc) = ui.input_mut(|i| {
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
            )
        });
        if key_esc {
            self.tool = EditorTool::Select;
            self.wire_start = None;
        }
        if key_redo {
            self.redo();
        } else if key_undo {
            self.undo();
        }
        if key_r && !wants_kb {
            self.rotate_selected();
        }
        if key_del && !wants_kb {
            self.delete_selected();
        }

        // Left Panel: Palette + MSUB + LineCalc + Inspector
        egui::Panel::left("qucs_left_dock")
            .resizable(true)
            .default_size(300.0)
            .min_size(240.0)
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
            .default_size(500.0)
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
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if accent_button(ui, "COMPILE TO 3D EM ->", true).clicked() {
                                        action = self.compile_action();
                                    }
                                    if accent_button(ui, "EXPORT .sNp", false).clicked() {
                                        action = SchematicAction::ExportFastSnp(
                                            self.fast_sparam.clone(),
                                        );
                                    }
                                },
                            );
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
                        egui::TextEdit::singleline(&mut self.schematic.name).desired_width(185.0),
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

        // Component Palette
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.label(RichText::new("COMPONENT PALETTE").color(ACCENT).small());
                ui.horizontal(|ui| {
                    if accent_button(ui, "SELECT", self.tool == EditorTool::Select).clicked() {
                        self.tool = EditorTool::Select;
                        self.wire_start = None;
                    }
                    if accent_button(ui, "WIRE", self.tool == EditorTool::Wire).clicked() {
                        self.tool = EditorTool::Wire;
                        self.wire_start = None;
                    }
                    if accent_button(ui, &format!("ROT {}°", self.place_rot), false).clicked() {
                        self.place_rot = (self.place_rot + 90) % 360;
                    }
                });
                ui.add_space(3.0);
                const PALETTE: &[&str] = &[
                    "MLIN", "MTEE", "MCROSS", "MBEND", "MMBEND", "MSTEP", "MCOUPLED", "MGAP",
                    "MVIA", "MOPEN", "R", "L", "C", "Pac", "GND",
                ];
                egui::Grid::new("qucs_palette_grid")
                    .num_columns(3)
                    .spacing([4.0, 4.0])
                    .show(ui, |ui| {
                        for (idx, &name) in PALETTE.iter().enumerate() {
                            let active = self.tool == EditorTool::Place(name);
                            if accent_button(ui, name, active).clicked() {
                                self.tool = EditorTool::Place(name);
                                self.wire_start = None;
                            }
                            if (idx + 1) % 3 == 0 {
                                ui.end_row();
                            }
                        }
                    });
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
                        ui.label(
                            RichText::new(format!(
                                "{} ({})",
                                comp.designator,
                                comp.kind.short_type()
                            ))
                            .color(ACCENT),
                        );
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
                ui.horizontal(|ui| {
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

        // Background dot grid
        let min_gx = ((rect.left() - origin.x) / self.grid_px).floor() as i32;
        let max_gx = ((rect.right() - origin.x) / self.grid_px).ceil() as i32;
        let min_gy = ((rect.top() - origin.y) / self.grid_px).floor() as i32;
        let max_gy = ((rect.bottom() - origin.y) / self.grid_px).ceil() as i32;
        let dot_c = Color32::from_rgb(0x36, 0x36, 0x36);
        for gy in min_gy..=max_gy {
            for gx in min_gx..=max_gx {
                p.circle_filled(g2s(gx, gy), 1.0, dot_c);
            }
        }

        // Interaction: click to select / wire / place
        if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let (gx, gy) = s2g(pos);
            match self.tool {
                EditorTool::Select => {
                    let hit = self
                        .schematic
                        .components
                        .iter()
                        .find(|c| (c.x - gx).abs() <= 2 && (c.y - gy).abs() <= 2)
                        .map(|c| c.id);
                    self.selected_id = hit;
                }
                EditorTool::Wire => {
                    if let Some((x1, y1)) = self.wire_start.take() {
                        if x1 != gx || y1 != gy {
                            self.push_undo();
                            // Orthogonal L-wire routing
                            if x1 != gx && y1 != gy {
                                self.schematic.wires.push(Wire {
                                    x1,
                                    y1,
                                    x2: gx,
                                    y2: y1,
                                });
                                self.schematic.wires.push(Wire {
                                    x1: gx,
                                    y1,
                                    x2: gx,
                                    y2: gy,
                                });
                            } else {
                                self.schematic.wires.push(Wire {
                                    x1,
                                    y1,
                                    x2: gx,
                                    y2: gy,
                                });
                            }
                            self.dirty = true;
                        }
                    } else {
                        self.wire_start = Some((gx, gy));
                    }
                }
                EditorTool::Place(kind_name) => {
                    self.push_undo();
                    let inst = self.make_component(kind_name, gx, gy);
                    let id = inst.id;
                    self.schematic.components.push(inst);
                    self.selected_id = Some(id);
                    self.dirty = true;
                }
            }
        }

        // Drag selected component in Select mode
        if self.tool == EditorTool::Select
            && resp.dragged_by(egui::PointerButton::Primary)
            && let (Some(sel_id), Some(pos)) = (self.selected_id, resp.interact_pointer_pos())
        {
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

        // Draw wires
        let wire_stroke = Stroke::new(2.0, OK);
        for w in &self.schematic.wires {
            p.line_segment([g2s(w.x1, w.y1), g2s(w.x2, w.y2)], wire_stroke);
        }

        // Live wire preview
        if let (EditorTool::Wire, Some((x1, y1)), Some(hp)) =
            (self.tool, self.wire_start, resp.hover_pos())
        {
            let (gx, gy) = s2g(hp);
            let s = Stroke::new(1.5, ACCENT);
            p.line_segment([g2s(x1, y1), g2s(gx, y1)], s);
            p.line_segment([g2s(gx, y1), g2s(gx, gy)], s);
        }

        // Draw schematic components
        for comp in &self.schematic.components {
            let selected = self.selected_id == Some(comp.id);
            let center = g2s(comp.x, comp.y);
            let stroke_c = if selected { ACCENT } else { TEXT };
            let fill_c = if selected {
                ACCENT_DARK
            } else {
                Color32::from_rgb(0x28, 0x28, 0x28)
            };

            let pins = comp.pin_positions();
            for &(px, py) in &pins {
                let p_scr = g2s(px, py);
                p.line_segment([center, p_scr], Stroke::new(1.6, stroke_c));
                p.circle_filled(p_scr, 3.2, ACCENT);
            }

            let half = Vec2::new(self.grid_px * 1.15, self.grid_px * 0.65);
            let box_rect = Rect::from_center_size(center, half * 2.0);
            p.rect_filled(box_rect, CornerRadius::ZERO, fill_c);
            p.rect_stroke(
                box_rect,
                CornerRadius::ZERO,
                Stroke::new(if selected { 2.0 } else { 1.2 }, stroke_c),
                egui::StrokeKind::Inside,
            );
            p.text(
                center,
                egui::Align2::CENTER_CENTER,
                comp.kind.short_type(),
                egui::FontId::monospace(10.5),
                if selected { ACCENT } else { TEXT },
            );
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

        p.text(
            rect.left_bottom() + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            "LMB: SELECT/PLACE/WIRE | R: ROTATE | DEL: DELETE | CTRL+Z: UNDO | CTRL+SHIFT+Z: REDO | RMB: PAN",
            egui::FontId::monospace(10.0),
            TEXT_MUTED,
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
        p.rect_filled(sb, CornerRadius::ZERO, Color32::from_rgb(0x1b, 0x33, 0x22));
        p.rect_stroke(
            sb,
            CornerRadius::ZERO,
            Stroke::new(1.2, OK),
            egui::StrokeKind::Outside,
        );

        // Copper traces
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

    fn make_component(&self, kind_name: &str, x: i32, y: i32) -> ComponentInst {
        let id = self.schematic.next_id();
        let f0 = self.schematic.sweep.f0_ghz.max(0.5) * 1e9;
        let w50 = synthesize_mlin_width(&self.schematic.substrate, 50.0, f0);
        let kind = match kind_name {
            "MLIN" => ComponentKind::Mlin {
                w_mm: w50,
                l_mm: 8.0,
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
                l_mm: 8.0,
            },
            "MGAP" => ComponentKind::Mgap {
                w1_mm: w50,
                w2_mm: w50,
                s_mm: 0.25,
            },
            "MVIA" => ComponentKind::Mvia { d_mm: 0.5 },
            "MOPEN" => ComponentKind::Mopen { w_mm: w50 },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schematic_undo_redo_and_drag_coalescing() {
        let mut ws = SchematicWorkspace::default();
        let c1 = ws.make_component("MLIN", 0, 0);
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
    }
}
