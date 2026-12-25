use std::collections::VecDeque;

use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, RichText, Stroke};

use crate::theme::{ACCENT, BG, BG_DARK, BORDER, ERR, OK, TEXT, TEXT_MUTED, accent_button};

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
    auto_scroll: bool,
}

impl Default for ConsolePanel {
    fn default() -> Self {
        Self {
            entries: VecDeque::with_capacity(256),
            errors_only: false,
            auto_scroll: true,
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

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        // Header strip
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("CONSOLE").color(ACCENT));
                    ui.separator();
                    if accent_button(ui, "ALL", !self.errors_only).clicked() {
                        self.errors_only = false;
                    }
                    if accent_button(ui, "ERRORS", self.errors_only).clicked() {
                        self.errors_only = true;
                    }
                    ui.separator();
                    ui.checkbox(&mut self.auto_scroll, "AUTO-SCROLL");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if accent_button(ui, "CLEAR", false).clicked() {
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
