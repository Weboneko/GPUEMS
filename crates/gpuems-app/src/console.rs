use std::collections::VecDeque;

use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, RichText, Stroke};

use crate::theme::{
    ACCENT, BG, BG_DARK, BORDER, ERR, OK, TEXT, TEXT_MUTED, full_width_bar, subtle_button,
    tab_button,
};

const MAX_LOG_ENTRIES: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Lua,
    Perf,
    Warn,
    Error,
}

impl LogLevel {
    fn tag(self) -> (&'static str, Color32) {
        match self {
            Self::Info => ("INFO", TEXT_MUTED),
            Self::Lua => ("LUAU", ACCENT),
            Self::Perf => ("PERF", OK),
            Self::Warn => ("WARN", ACCENT),
            Self::Error => ("ERR ", ERR),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConsoleEntry {
    pub level: LogLevel,
    pub message: String,
}

pub struct ConsolePanel {
    entries: VecDeque<ConsoleEntry>,
    errors_only: bool,
    pub auto_scroll: bool,
    pub collapsed: bool,
}

impl Default for ConsolePanel {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(256),
            errors_only: false,
            auto_scroll: true,
            collapsed: false,
        }
    }
}

impl ConsolePanel {
    pub fn push(&mut self, level: LogLevel, message: impl Into<String>) {
        if self.entries.len() >= MAX_LOG_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(ConsoleEntry {
            level,
            message: message.into(),
        });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn error_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.level == LogLevel::Error)
            .count()
    }

    /// Render the header bar (and body when expanded).
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let err_count = self.error_count();

        // Full-width clickable collapse header + subtle filter tabs (no auto-scroll checkbox clutter)
        full_width_bar(ui, BG, Margin::symmetric(8, 3), |ui| {
            ui.horizontal(|ui| {
                let arrow = if self.collapsed { ">" } else { "v" };
                let toggle_resp = ui.add(
                    egui::Button::new(
                        RichText::new(format!("{arrow} CONSOLE"))
                            .color(ACCENT)
                            .family(egui::FontFamily::Name("bold".into()))
                            .small(),
                    )
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::ZERO),
                );
                if toggle_resp
                    .on_hover_text("Collapse / Expand Console (Ctrl+J)")
                    .clicked()
                {
                    self.collapsed = !self.collapsed;
                }

                if self.collapsed {
                    if err_count > 0 {
                        ui.label(RichText::new(format!("{err_count} ERR")).color(ERR).small());
                    } else if let Some(last) = self.entries.back() {
                        ui.separator();
                        ui.add(
                            egui::Label::new(
                                RichText::new(&last.message).color(TEXT_MUTED).small(),
                            )
                            .truncate(),
                        );
                    }
                    return;
                }

                ui.separator();
                if tab_button(ui, "ALL", !self.errors_only).clicked() {
                    self.errors_only = false;
                }
                let err_lbl = if err_count > 0 {
                    format!("ERRORS ({err_count})")
                } else {
                    "ERRORS".into()
                };
                if tab_button(ui, &err_lbl, self.errors_only).clicked() {
                    self.errors_only = true;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if subtle_button(ui, "CLEAR").clicked() {
                        self.clear();
                    }
                    ui.label(
                        RichText::new(format!("{} lines", self.entries.len()))
                            .color(TEXT_MUTED)
                            .small(),
                    );
                });
            });
        });

        if self.collapsed {
            return;
        }

        // Scrollable log body
        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("console_scroll")
                    .auto_shrink([false, false])
                    .stick_to_bottom(self.auto_scroll)
                    .show(ui, |ui| {
                        for entry in &self.entries {
                            if self.errors_only && entry.level != LogLevel::Error {
                                continue;
                            }
                            let (tag, color) = entry.level.tag();
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!("[{tag}]")).color(color).monospace(),
                                );
                                let msg_color = if entry.level == LogLevel::Error {
                                    ERR
                                } else {
                                    TEXT
                                };
                                ui.label(
                                    RichText::new(&entry.message).color(msg_color).monospace(),
                                );
                            });
                        }
                    });
            });
    }
}
