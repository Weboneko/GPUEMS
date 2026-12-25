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

pub struct LuauEditor {
    pub source: String,
    pub dirty: bool,
    pub error_line: Option<usize>,
    pub error_message: Option<String>,
    pub file_label: String,
}

impl LuauEditor {
    pub fn new(initial_source: String, file_label: impl Into<String>) -> Self {
        Self {
            source: initial_source,
            dirty: false,
            error_line: None,
            error_message: None,
            file_label: file_label.into(),
        }
    }

    pub fn set_source(&mut self, source: String, label: impl Into<String>) {
        self.source = source;
        self.file_label = label.into();
        self.dirty = false;
        self.error_line = None;
        self.error_message = None;
    }

    pub fn set_error(&mut self, line: Option<usize>, message: String) {
        self.error_line = line;
        self.error_message = Some(message);
    }

    pub fn clear_error(&mut self) {
        self.error_line = None;
        self.error_message = None;
    }

    /// Render the left Luau script editor pane. Returns `true` if the user triggered Compile/Run.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> bool {
        let mut trigger_reload = false;

        // Pane header
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("LUAU SCRIPT").color(ACCENT));
                    let name = if self.dirty {
                        format!("{}*", self.file_label)
                    } else {
                        self.file_label.clone()
                    };
                    ui.label(RichText::new(name).color(TEXT_MUTED));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, "COMPILE + LOAD [Ctrl+Enter]", true).clicked() {
                            trigger_reload = true;
                        }
                    });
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
                            // Line number gutter
                            let line_count = self.source.lines().count().max(1);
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
                            ui.add(egui::Label::new(gutter_job).selectable(false));

                            // Syntax-highlighted Luau TextEdit
                            let mut layouter =
                                move |ui: &egui::Ui, buf: &dyn egui::TextBuffer, _wrap_w: f32| {
                                    let job = highlight_luau(buf.as_str(), err_line);
                                    ui.fonts_mut(|f| f.layout_job(job))
                                };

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
                                self.dirty = true;
                            }
                        });
                    });
            });

        trigger_reload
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

        if line_idx + 1 < code.split('\n').count() {
            job.append("\n", 0.0, fmt(TEXT, bg));
        }
    }

    job
}
