//! Centralized Settings modal (`Ctrl+,`) for Solver, Display/Plots, Editor, and Workspace Folders.

use eframe::egui::{self, CornerRadius, Frame, Margin, RichText, Stroke};
use gpuems_core::{BackendChoice, OpenEmsConfig};

use crate::theme::{
    ACCENT, BG, BG_DARK, BORDER, TEXT, TEXT_MUTED, left_truncated_label, primary_button,
    subtle_button, tab_button, tail_truncated_path, toggle_button,
};
use crate::viewport::Colormap;
use crate::workspace::WorkspaceManager;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    Solver,
    Display,
    Workspace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefaultEmTab {
    View3D,
    Slice2D,
}

/// User actions produced by the Settings modal that require app-level side effects.
#[derive(Default)]
pub struct SettingsOutcome {
    pub backend_changed: Option<BackendChoice>,
    pub openems_changed: bool,
}

/// Mutable references to app preferences edited inside the centralized Settings modal.
pub struct SettingsContext<'a> {
    pub backend: &'a mut BackendChoice,
    pub openems: &'a mut OpenEmsConfig,
    pub default_em_tab: &'a mut DefaultEmTab,
    pub colormap: &'a mut Colormap,
    pub log_scale: &'a mut bool,
    pub db_floor: &'a mut f32,
    pub cut_opacity: &'a mut f32,
    pub show_smith: &'a mut bool,
    pub show_minus10_db: &'a mut bool,
    pub auto_preview: &'a mut bool,
    pub console_auto_scroll: &'a mut bool,
    pub workspace: &'a mut WorkspaceManager,
}

pub struct SettingsModal {
    pub open: bool,
    pub active_tab: SettingsTab,
}

impl Default for SettingsModal {
    fn default() -> Self {
        Self {
            open: false,
            active_tab: SettingsTab::Solver,
        }
    }
}

impl SettingsModal {
    pub fn open_on(&mut self, tab: SettingsTab) {
        self.open = true;
        self.active_tab = tab;
    }

    pub fn ui(&mut self, ctx: &egui::Context, sc: &mut SettingsContext<'_>) -> SettingsOutcome {
        let mut out = SettingsOutcome::default();
        if !self.open {
            return out;
        }

        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.open = false;
            return out;
        }

        // Subtle dimmed backdrop so modal feels focused
        let screen = ctx.content_rect();
        egui::Area::new(egui::Id::unique("settings_backdrop"))
            .fixed_pos(screen.min)
            .order(egui::Order::Middle)
            .interactable(true)
            .show(ctx, |ui| {
                let (rect, resp) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
                ui.painter().rect_filled(
                    rect,
                    CornerRadius::ZERO,
                    egui::Color32::from_rgba_unmultiplied(0, 0, 0, 140),
                );
                if resp.clicked() {
                    self.open = false;
                }
            });

        let mut keep_open = self.open;
        egui::Window::new("SETTINGS")
            .id(egui::Id::unique("gpuems_settings_modal"))
            .order(egui::Order::Foreground)
            .collapsible(false)
            .resizable(false)
            .title_bar(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .fixed_size(egui::vec2(580.0, 420.0))
            .frame(
                Frame::new()
                    .fill(BG)
                    .stroke(Stroke::new(1.0, ACCENT))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::ZERO),
            )
            .show(ctx, |ui| {
                // Header strip
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("SETTINGS")
                                    .color(ACCENT)
                                    .family(egui::FontFamily::Name("bold".into()))
                                    .size(13.5),
                            );
                            ui.separator();
                            if tab_button(ui, "SOLVER", self.active_tab == SettingsTab::Solver)
                                .clicked()
                            {
                                self.active_tab = SettingsTab::Solver;
                            }
                            if tab_button(
                                ui,
                                "DISPLAY & PLOTS",
                                self.active_tab == SettingsTab::Display,
                            )
                            .clicked()
                            {
                                self.active_tab = SettingsTab::Display;
                            }
                            if tab_button(
                                ui,
                                "EDITOR & WORKSPACE",
                                self.active_tab == SettingsTab::Workspace,
                            )
                            .clicked()
                            {
                                self.active_tab = SettingsTab::Workspace;
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if subtle_button(ui, "CLOSE").clicked() {
                                        keep_open = false;
                                    }
                                },
                            );
                        });
                    });

                // Body
                Frame::new()
                    .fill(BG)
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("settings_modal_body")
                            .auto_shrink([false, false])
                            .show(ui, |ui| match self.active_tab {
                                SettingsTab::Solver => {
                                    section_header(ui, "COMPUTE BACKEND");
                                    ui.horizontal(|ui| {
                                        for b in BackendChoice::ALL {
                                            if toggle_button(ui, b.label(), *sc.backend == b)
                                                .clicked()
                                                && *sc.backend != b
                                            {
                                                *sc.backend = b;
                                                out.backend_changed = Some(b);
                                            }
                                        }
                                    });
                                    ui.label(
                                        RichText::new("CUDA is primary; WGPU and CPU provide portable fallbacks.")
                                            .color(TEXT_MUTED)
                                            .small(),
                                    );

                                    ui.add_space(12.0);
                                    section_header(ui, "OPENEMS EXTERNAL CLI INTEROP (OPTIONAL)");
                                    let mut openems_bin =
                                        sc.openems.openems_bin.clone().unwrap_or_default();
                                    let mut nf2ff_bin =
                                        sc.openems.nf2ff_bin.clone().unwrap_or_default();
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("openEMS bin:").color(TEXT_MUTED).small(),
                                        );
                                        if ui
                                            .add(
                                                egui::TextEdit::singleline(&mut openems_bin)
                                                    .hint_text("auto-detect from PATH")
                                                    .desired_width(f32::INFINITY),
                                            )
                                            .changed()
                                        {
                                            let trimmed = openems_bin.trim().to_owned();
                                            sc.openems.openems_bin = if trimmed.is_empty() {
                                                None
                                            } else {
                                                Some(trimmed)
                                            };
                                            out.openems_changed = true;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("nf2ff   bin:").color(TEXT_MUTED).small(),
                                        );
                                        if ui
                                            .add(
                                                egui::TextEdit::singleline(&mut nf2ff_bin)
                                                    .hint_text("auto-detect from PATH")
                                                    .desired_width(f32::INFINITY),
                                            )
                                            .changed()
                                        {
                                            let trimmed = nf2ff_bin.trim().to_owned();
                                            sc.openems.nf2ff_bin = if trimmed.is_empty() {
                                                None
                                            } else {
                                                Some(trimmed)
                                            };
                                            out.openems_changed = true;
                                        }
                                    });
                                }
                                SettingsTab::Display => {
                                    section_header(ui, "3D EM DEFAULT VIEW");
                                    ui.horizontal(|ui| {
                                        if toggle_button(
                                            ui,
                                            "3D VIEW",
                                            *sc.default_em_tab == DefaultEmTab::View3D,
                                        )
                                        .clicked()
                                        {
                                            *sc.default_em_tab = DefaultEmTab::View3D;
                                        }
                                        if toggle_button(
                                            ui,
                                            "2D SLICE",
                                            *sc.default_em_tab == DefaultEmTab::Slice2D,
                                        )
                                        .clicked()
                                        {
                                            *sc.default_em_tab = DefaultEmTab::Slice2D;
                                        }
                                    });

                                    ui.add_space(10.0);
                                    section_header(ui, "FIELD VISUALIZATION");
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("Colormap:").color(TEXT_MUTED));
                                        for cm in Colormap::ALL {
                                            if toggle_button(ui, cm.label(), *sc.colormap == cm)
                                                .clicked()
                                            {
                                                *sc.colormap = cm;
                                            }
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        ui.checkbox(sc.log_scale, "Logarithmic (dB) scale");
                                        ui.separator();
                                        ui.add(
                                            egui::Slider::new(sc.db_floor, -80.0..=-10.0)
                                                .prefix("dB floor: ")
                                                .suffix(" dB"),
                                        );
                                    });
                                    ui.add(
                                        egui::Slider::new(sc.cut_opacity, 0.15..=1.0)
                                            .prefix("3D Cut Plane Opacity: "),
                                    );

                                    ui.add_space(10.0);
                                    section_header(ui, "RF PLOTS");
                                    ui.checkbox(sc.show_smith, "Show Smith Chart alongside S-Parameters");
                                    ui.checkbox(
                                        sc.show_minus10_db,
                                        "Show -10 dB return-loss reference line",
                                    );
                                }
                                SettingsTab::Workspace => {
                                    section_header(ui, "EDITOR & CONSOLE");
                                    ui.checkbox(
                                        sc.auto_preview,
                                        "Live 3D geometry preview while editing Luau",
                                    );
                                    ui.checkbox(
                                        sc.console_auto_scroll,
                                        "Auto-scroll console on new simulation logs",
                                    );

                                    ui.add_space(12.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("WORKSPACE FOLDERS")
                                                .color(ACCENT)
                                                .small(),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if subtle_button(ui, "RESCAN").clicked() {
                                                    sc.workspace.rescan();
                                                }
                                                if primary_button(ui, "+ ADD FOLDER").clicked()
                                                    && let Some(folder) =
                                                        rfd::FileDialog::new().pick_folder()
                                                {
                                                    sc.workspace.add_workspace_dir(folder);
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(4.0);

                                    if sc.workspace.workspace_dirs.is_empty() {
                                        ui.label(
                                            RichText::new(
                                                "No workspace folders configured. Add a folder containing *.gpuems.json projects.",
                                            )
                                            .color(TEXT_MUTED)
                                            .small(),
                                        );
                                    } else {
                                        let mut remove_idx = None;
                                        for (idx, dir) in
                                            sc.workspace.workspace_dirs.iter().enumerate()
                                        {
                                            Frame::new()
                                                .fill(BG_DARK)
                                                .stroke(Stroke::new(1.0, BORDER))
                                                .corner_radius(CornerRadius::ZERO)
                                                .inner_margin(Margin::symmetric(8, 4))
                                                .show(ui, |ui| {
                                                    ui.set_min_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        let path_w =
                                                            (ui.available_width() - 36.0).max(80.0);
                                                        let tail = tail_truncated_path(dir, 54);
                                                        left_truncated_label(
                                                            ui,
                                                            path_w,
                                                            RichText::new(tail)
                                                                .color(TEXT)
                                                                .small(),
                                                        )
                                                        .on_hover_text(dir.display().to_string());
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                if subtle_button(ui, "X")
                                                                    .on_hover_text(
                                                                        "Remove workspace folder",
                                                                    )
                                                                    .clicked()
                                                                {
                                                                    remove_idx = Some(idx);
                                                                }
                                                            },
                                                        );
                                                    });
                                                });
                                        }
                                        if let Some(idx) = remove_idx {
                                            sc.workspace.remove_workspace_dir(idx);
                                        }
                                    }
                                }
                            });
                    });
            });

        self.open = keep_open;
        out
    }
}

fn section_header(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).color(ACCENT).small());
    ui.add_space(4.0);
}
