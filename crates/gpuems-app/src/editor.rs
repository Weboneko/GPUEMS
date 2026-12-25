use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Frame, Margin, RichText, Stroke, TextFormat,
    text::LayoutJob,
};

use crate::theme::{ACCENT, BG, BG_DARK, BORDER, ERR, TEXT, TEXT_MUTED, accent_button};

const LUAU_KEYWORDS: &[&str] = &[
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "if", "in", "local",
    "nil", "not", "or", "repeat", "return", "then", "true", "until", "while", "type", "export",
    "continue",
];

const COLOR_KEYWORD: Color32 = ACCENT;
const COLOR_API: Color32 = Color32::from_rgb(0xff, 0xd1, 0x80);
const COLOR_STRING: Color32 = Color32::from_rgb(0xa5, 0xd6, 0xa7);
const COLOR_NUMBER: Color32 = Color32::from_rgb(0x80, 0xcb, 0xc4);
const COLOR_COMMENT: Color32 = Color32::from_rgb(0x75, 0x75, 0x75);

const MAX_EDITOR_UNDO: usize = 128;
const TYPING_COALESCE_SECS: f64 = 0.45;

pub struct LuauEditor {
    pub source: String,
    pub dirty: bool,
    pub revision: u64,
    pub immediate_preview: bool,
    pub error_line: Option<usize>,
    pub error_message: Option<String>,
    pub file_label: String,
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    last_committed: String,
    pending_edit: bool,
    last_edit_time: f64,
    cached_gutter: Option<(usize, Option<usize>, LayoutJob)>,
    cached_galley: Option<(String, Option<usize>, Arc<egui::Galley>)>,
}

impl LuauEditor {
    pub fn new(initial_source: String, file_label: impl Into<String>) -> Self {
        Self {
            last_committed: initial_source.clone(),
            source: initial_source,
            dirty: false,
            revision: 0,
            immediate_preview: false,
            error_line: None,
            error_message: None,
            file_label: file_label.into(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            pending_edit: false,
            last_edit_time: 0.0,
            cached_gutter: None,
            cached_galley: None,
        }
    }

    pub fn set_source(&mut self, source: String, label: impl Into<String>) {
        self.last_committed = source.clone();
        self.source = source;
        self.file_label = label.into();
        self.dirty = false;
        self.revision = self.revision.wrapping_add(1);
        self.immediate_preview = false;
        self.error_line = None;
        self.error_message = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.pending_edit = false;
        self.last_edit_time = 0.0;
    }

    pub fn can_undo(&self) -> bool {
        (self.pending_edit && self.source != self.last_committed) || !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    fn push_undo_entry(&mut self, text: String) {
        if self.undo_stack.last().is_some_and(|last| last == &text) {
            return;
        }
        if self.undo_stack.len() >= MAX_EDITOR_UNDO {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(text);
    }

    fn commit_pending(&mut self) {
        if self.pending_edit && self.source != self.last_committed {
            let committed = std::mem::replace(&mut self.last_committed, self.source.clone());
            self.push_undo_entry(committed);
        }
        self.pending_edit = false;
    }

    pub fn record_edit(&mut self, before: String, now: f64) {
        if self.source == before {
            return;
        }
        self.redo_stack.clear();
        let delta_bytes = (self.source.len() as isize - before.len() as isize).unsigned_abs();
        let line_changed = self.source.lines().count() != before.lines().count();
        let timed_out = self.pending_edit && (now - self.last_edit_time) >= TYPING_COALESCE_SECS;

        if !self.pending_edit {
            self.last_committed = before;
            self.pending_edit = true;
        } else if timed_out || delta_bytes > 1 || line_changed {
            let committed = std::mem::replace(&mut self.last_committed, before);
            self.push_undo_entry(committed);
        }

        if delta_bytes > 1 || line_changed {
            self.commit_pending();
        }
        self.last_edit_time = now;
        self.dirty = true;
        self.revision = self.revision.wrapping_add(1);
        self.immediate_preview = false;
    }

    pub fn undo(&mut self) -> bool {
        if self.pending_edit && self.source != self.last_committed {
            self.redo_stack.push(self.source.clone());
            self.source = self.last_committed.clone();
            self.pending_edit = false;
            self.dirty = true;
            self.revision = self.revision.wrapping_add(1);
            self.immediate_preview = true;
            return true;
        }
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.source.clone());
            self.source = prev.clone();
            self.last_committed = prev;
            self.pending_edit = false;
            self.dirty = true;
            self.revision = self.revision.wrapping_add(1);
            self.immediate_preview = true;
            return true;
        }
        false
    }

    pub fn redo(&mut self) -> bool {
        self.commit_pending();
        if let Some(next) = self.redo_stack.pop() {
            let cur = self.source.clone();
            self.push_undo_entry(cur);
            self.source = next.clone();
            self.last_committed = next;
            self.pending_edit = false;
            self.dirty = true;
            self.revision = self.revision.wrapping_add(1);
            self.immediate_preview = true;
            return true;
        }
        false
    }

    pub fn set_error(&mut self, line: Option<usize>, message: String) {
        self.error_line = line;
        self.error_message = Some(message);
    }

    pub fn clear_error(&mut self) {
        self.error_line = None;
        self.error_message = None;
    }

    /// Render the left Luau script editor pane.
    /// Returns `(trigger_compile, optional_new_variant_index)`.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        variants: &[gpuems_core::ProjectVariant],
        active_variant: usize,
    ) -> (bool, Option<usize>) {
        let mut trigger_reload = false;
        let mut picked_variant = None;

        // Intercept Ctrl+Shift+Z / Ctrl+Y (Redo) before Ctrl+Z (Undo) so TextEdit never double-handles
        // and so undo/redo keeps working even after clicking outside the text box.
        let (do_redo, do_undo, now) = ui.input_mut(|i| {
            let redo = i.consume_key(
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                egui::Key::Z,
            ) || i.consume_key(egui::Modifiers::COMMAND, egui::Key::Y);
            let undo = !redo && i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z);
            (redo, undo, i.time)
        });
        if do_redo {
            self.redo();
        } else if do_undo {
            self.undo();
        } else if self.pending_edit && (now - self.last_edit_time) >= TYPING_COALESCE_SECS {
            self.commit_pending();
        }

        // Pane header (two-row layout when variants exist so controls never overlap)
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("LUAU").color(ACCENT));
                        let name = if self.dirty {
                            format!("{}*", self.file_label)
                        } else {
                            self.file_label.clone()
                        };
                        let right_reserve = 175.0;
                        let name_w = (ui.available_width() - right_reserve).max(40.0);
                        ui.add_sized(
                            [name_w, 18.0],
                            egui::Label::new(RichText::new(&name).color(TEXT_MUTED))
                                .truncate()
                                .halign(egui::Align::LEFT),
                        )
                        .on_hover_text(&name);

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if accent_button(ui, "COMPILE", true)
                                .on_hover_text("Compile & Run (Ctrl+Enter)")
                                .clicked()
                            {
                                trigger_reload = true;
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
                        });
                    });

                    if variants.len() > 1 {
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("VARIANT").color(TEXT_MUTED).small());
                            let cur_lbl = variants
                                .get(active_variant)
                                .map(|v| v.label.as_str())
                                .unwrap_or("Variant");
                            let combo_w = (ui.available_width() - 4.0).max(120.0);
                            egui::ComboBox::from_id_salt("project_variant_combo")
                                .selected_text(cur_lbl)
                                .width(combo_w)
                                .truncate()
                                .show_ui(ui, |ui| {
                                    for (idx, v) in variants.iter().enumerate() {
                                        let resp =
                                            ui.selectable_label(active_variant == idx, &v.label);
                                        if !v.description.is_empty() {
                                            resp.clone().on_hover_text(&v.description);
                                        }
                                        if resp.clicked() && idx != active_variant {
                                            picked_variant = Some(idx);
                                        }
                                    }
                                });
                        });
                    }
                });
            });

        // Inline error bar when Luau reports a diagnostic
        if let Some(msg) = &self.error_message {
            Frame::new()
                .fill(Color32::from_rgb(0x3a, 0x16, 0x16))
                .stroke(Stroke::new(1.0, ERR))
                .corner_radius(CornerRadius::ZERO)
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.label(RichText::new(msg).color(ERR).small());
                });
        }

        // Code area with synchronized line-number gutter
        let err_line = self.error_line;
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(4))
            .show(ui, |ui| {
                egui::ScrollArea::both()
                    .id_salt("luau_editor_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            // Cached line number gutter (zero per-frame rebuild when unchanged)
                            let line_count =
                                self.source.bytes().filter(|&b| b == b'\n').count() + 1;
                            let gutter_needs_rebuild = !matches!(
                                &self.cached_gutter,
                                Some((n, e, _)) if *n == line_count && *e == err_line
                            );
                            if gutter_needs_rebuild {
                                let mut gutter_job = LayoutJob::default();
                                let font = FontId::monospace(12.5);
                                for ln in 1..=line_count {
                                    let is_err = err_line == Some(ln);
                                    let fg = if is_err { ERR } else { TEXT_MUTED };
                                    let bg = if is_err {
                                        Color32::from_rgb(0x4a, 0x18, 0x18)
                                    } else {
                                        Color32::TRANSPARENT
                                    };
                                    gutter_job.append(
                                        &format!("{ln:>4} \n"),
                                        0.0,
                                        TextFormat {
                                            font_id: font.clone(),
                                            color: fg,
                                            background: bg,
                                            ..Default::default()
                                        },
                                    );
                                }
                                self.cached_gutter = Some((line_count, err_line, gutter_job));
                            }
                            if let Some((_, _, job)) = &self.cached_gutter {
                                ui.add(egui::Label::new(job.clone()).selectable(false));
                            }

                            // Cached syntax-highlighted Luau TextEdit (avoids re-lexing/shaping every frame)
                            let cached_galley = &mut self.cached_galley;
                            let mut layouter =
                                move |ui: &egui::Ui, buf: &dyn egui::TextBuffer, _wrap_w: f32| {
                                    let s = buf.as_str();
                                    if let Some((prev_s, prev_err, galley)) = cached_galley.as_ref()
                                        && *prev_err == err_line
                                        && prev_s == s
                                    {
                                        return Arc::clone(galley);
                                    }
                                    let job = highlight_luau(s, err_line);
                                    let galley = ui.fonts_mut(|f| f.layout_job(job));
                                    *cached_galley =
                                        Some((s.to_owned(), err_line, Arc::clone(&galley)));
                                    galley
                                };

                            let before_edit = self.source.clone();
                            let resp = ui.add(
                                egui::TextEdit::multiline(&mut self.source)
                                    .id_salt("luau_text_edit")
                                    .font(egui::TextStyle::Monospace)
                                    .code_editor()
                                    .frame(Frame::NONE)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(line_count.max(30))
                                    .layouter(&mut layouter),
                            );
                            if resp.changed() {
                                self.record_edit(before_edit, now);
                            }
                        });
                    });
            });

        (trigger_reload, picked_variant)
    }
}

/// Lightweight, zero-allocation-per-char Luau syntax highlighter for `egui::TextEdit`.
fn highlight_luau(code: &str, err_line: Option<usize>) -> LayoutJob {
    let mut job = LayoutJob::default();
    let font = FontId::monospace(12.5);

    let fmt = |color: Color32, bg: Color32| TextFormat {
        font_id: font.clone(),
        color,
        background: bg,
        ..Default::default()
    };

    let total_lines = code.bytes().filter(|&b| b == b'\n').count() + 1;
    for (line_idx, line) in code.split('\n').enumerate() {
        let is_err = err_line == Some(line_idx + 1);
        let bg = if is_err {
            Color32::from_rgb(0x3a, 0x16, 0x16)
        } else {
            Color32::TRANSPARENT
        };

        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0;

        while i < n {
            // Line comment `-- ...`
            if i + 1 < n && bytes[i] == b'-' && bytes[i + 1] == b'-' {
                job.append(&line[i..], 0.0, fmt(COLOR_COMMENT, bg));
                i = n;
                continue;
            }

            // String literal `"..."` or `'...'`
            if bytes[i] == b'"' || bytes[i] == b'\'' {
                let quote = bytes[i];
                let start = i;
                i += 1;
                while i < n {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == quote {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                job.append(&line[start..i], 0.0, fmt(COLOR_STRING, bg));
                continue;
            }

            // Number literal (including scientific notation like 2.4e9 or 1e-3)
            if bytes[i].is_ascii_digit() {
                let start = i;
                while i < n
                    && (bytes[i].is_ascii_alphanumeric()
                        || bytes[i] == b'.'
                        || ((bytes[i] == b'-' || bytes[i] == b'+')
                            && i > start
                            && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E')))
                {
                    i += 1;
                }
                job.append(&line[start..i], 0.0, fmt(COLOR_NUMBER, bg));
                continue;
            }

            // Identifier / keyword / `ems` namespace
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                let color = if LUAU_KEYWORDS.contains(&word) {
                    COLOR_KEYWORD
                } else if word == "ems" || word == "print" || word == "number" || word == "string" {
                    COLOR_API
                } else {
                    TEXT
                };
                job.append(word, 0.0, fmt(color, bg));
                continue;
            }

            // Punctuation / whitespace (preserve UTF-8 char boundaries)
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            job.append(&line[i..i + ch_len], 0.0, fmt(TEXT, bg));
            i += ch_len;
        }

        if line_idx + 1 < total_lines {
            job.append("\n", 0.0, fmt(TEXT, bg));
        }
    }

    job
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luau_editor_undo_redo_and_coalescing() {
        let mut ed = LuauEditor::new("local x = 1".into(), "scene.luau");
        assert!(!ed.can_undo());
        assert!(!ed.can_redo());

        // Fast single-char typing coalesces into one undo step
        let b0 = ed.source.clone();
        ed.source.push('0');
        ed.record_edit(b0, 1.0);
        let b1 = ed.source.clone();
        ed.source.push('0');
        ed.record_edit(b1, 1.1);
        assert_eq!(ed.source, "local x = 100");
        assert!(ed.undo());
        assert_eq!(ed.source, "local x = 1");
        assert!(ed.can_redo());
        assert!(ed.redo());
        assert_eq!(ed.source, "local x = 100");

        // Multi-char paste creates its own undo checkpoint and clears redo on branch
        let b2 = ed.source.clone();
        ed.source.push_str("\nlocal y = 2");
        ed.record_edit(b2, 2.0);
        assert!(ed.undo());
        assert_eq!(ed.source, "local x = 100");
        let b3 = ed.source.clone();
        ed.source.push_str(" -- branch");
        ed.record_edit(b3, 3.0);
        assert!(!ed.can_redo());
    }
}
