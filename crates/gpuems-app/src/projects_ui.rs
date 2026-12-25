use std::path::{Path, PathBuf};

use eframe::egui::{self, CornerRadius, Frame, Margin, RichText, Stroke};
use gpuems_core::{BackendChoice, ProjectMode};

use crate::theme::{
    ACCENT, ACCENT_DARK, BG, BG_DARK, BG_ELEVATED, BORDER, OK, TEXT, TEXT_MUTED, accent_button,
};
use crate::workspace::WorkspaceManager;

/// User action triggered from the full-screen `[ PROJECTS ]` Hub.
pub enum ProjectHubAction {
    None,
    OpenProject(PathBuf),
    OpenProjectDialog,
    CreateBlankProject {
        parent_dir: PathBuf,
        name: String,
        default_mode: ProjectMode,
        backend: BackendChoice,
    },
    DuplicateProject(PathBuf),
}

pub struct ProjectsHub {
    search: String,
    show_new_form: bool,
    new_name: String,
    new_mode: ProjectMode,
    new_parent_dir: Option<PathBuf>,
}

impl Default for ProjectsHub {
    fn default() -> Self {
        Self {
            search: String::new(),
            show_new_form: false,
            new_name: "New RF Project".into(),
            new_mode: ProjectMode::Em3d,
            new_parent_dir: None,
        }
    }
}

impl ProjectsHub {
    pub fn open_new_project_form(&mut self, default_dir: Option<PathBuf>) {
        self.show_new_form = true;
        if self.new_parent_dir.is_none() {
            self.new_parent_dir = default_dir;
        }
    }

    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        workspace: &mut WorkspaceManager,
        active_project_path: Option<&Path>,
        default_backend: BackendChoice,
    ) -> ProjectHubAction {
        let mut action = ProjectHubAction::None;

        // Left sidebar: Search, Workspace Folders, Project Actions
        egui::Panel::left("projects_hub_sidebar")
            .resizable(true)
            .default_size(290.0)
            .min_size(230.0)
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(6)))
            .show(ui, |ui| {
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.label(RichText::new("PROJECTS WORKSPACE").color(ACCENT));
                        ui.add_space(4.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut self.search)
                                .hint_text("Filter name / tag / path...")
                                .desired_width(f32::INFINITY),
                        );
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if accent_button(ui, "+ NEW PROJECT", self.show_new_form).clicked() {
                                self.show_new_form = !self.show_new_form;
                                if self.new_parent_dir.is_none() {
                                    self.new_parent_dir = workspace.workspace_dirs.first().cloned();
                                }
                            }
                            if accent_button(ui, "OPEN FILE...", false).clicked() {
                                action = ProjectHubAction::OpenProjectDialog;
                            }
                        });
                    });

                ui.add_space(6.0);

                // Workspace folders panel
                Frame::new()
                    .fill(BG_DARK)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::ZERO)
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("WORKSPACE FOLDERS").color(ACCENT).small());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if accent_button(ui, "RESCAN", false).clicked() {
                                        workspace.rescan();
                                    }
                                    if accent_button(ui, "+ ADD", false).clicked()
                                        && let Some(folder) = rfd::FileDialog::new().pick_folder()
                                    {
                                        workspace.add_workspace_dir(folder);
                                    }
                                },
                            );
                        });
                        ui.add_space(4.0);

                        if workspace.workspace_dirs.is_empty() {
                            ui.label(
                                RichText::new("No workspace folders configured. Click + ADD to scan a directory for *.gpuems.json projects.")
                                    .color(TEXT_MUTED)
                                    .small(),
                            );
                        } else {
                            let mut remove_idx = None;
                            for (idx, dir) in workspace.workspace_dirs.iter().enumerate() {
                                ui.horizontal(|ui| {
                                    let short = short_display_path(dir);
                                    let path_w = (ui.available_width() - 28.0).max(60.0);
                                    ui.add_sized(
                                        [path_w, 16.0],
                                        egui::Label::new(RichText::new(short).color(TEXT).small())
                                            .truncate()
                                            .halign(egui::Align::LEFT),
                                    )
                                    .on_hover_text(dir.display().to_string());
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("X")
                                                            .color(TEXT_MUTED)
                                                            .small(),
                                                    )
                                                    .corner_radius(CornerRadius::ZERO),
                                                )
                                                .on_hover_text("Remove folder from workspace")
                                                .clicked()
                                            {
                                                remove_idx = Some(idx);
                                            }
                                        },
                                    );
                                });
                            }
                            if let Some(idx) = remove_idx {
                                workspace.remove_workspace_dir(idx);
                            }
                        }
                    });
            });

        // Main Pane: Optional New Project Form + Discovered Project Cards
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(6)))
            .show(ui, |ui| {
                if self.show_new_form {
                    Frame::new()
                        .fill(BG_DARK)
                        .stroke(Stroke::new(1.0, ACCENT))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.label(RichText::new("CREATE BLANK PROJECT").color(ACCENT));
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Name:").color(TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.new_name)
                                        .desired_width(240.0),
                                );
                                ui.label(RichText::new("Initial Mode:").color(TEXT_MUTED));
                                if accent_button(
                                    ui,
                                    "3D EM",
                                    self.new_mode == ProjectMode::Em3d,
                                )
                                .clicked()
                                {
                                    self.new_mode = ProjectMode::Em3d;
                                }
                                if accent_button(
                                    ui,
                                    "SCHEMATIC",
                                    self.new_mode == ProjectMode::Schematic,
                                )
                                .clicked()
                                {
                                    self.new_mode = ProjectMode::Schematic;
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Folder:").color(TEXT_MUTED));
                                let dir_lbl = self
                                    .new_parent_dir
                                    .as_ref()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "<pick parent directory>".into());
                                ui.label(RichText::new(dir_lbl).color(TEXT).small());
                                if accent_button(ui, "BROWSE...", false).clicked()
                                    && let Some(folder) = rfd::FileDialog::new().pick_folder()
                                {
                                    self.new_parent_dir = Some(folder);
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if accent_button(ui, "CANCEL", false).clicked() {
                                            self.show_new_form = false;
                                        }
                                        let can_create = self.new_parent_dir.is_some()
                                            && !self.new_name.trim().is_empty();
                                        if ui
                                            .add_enabled(
                                                can_create,
                                                egui::Button::new(
                                                    RichText::new("CREATE & OPEN").color(BG_DARK),
                                                )
                                                .fill(ACCENT)
                                                .stroke(Stroke::new(1.0, ACCENT))
                                                .corner_radius(CornerRadius::ZERO),
                                            )
                                            .clicked()
                                            && let Some(dir) = self.new_parent_dir.clone()
                                        {
                                            action = ProjectHubAction::CreateBlankProject {
                                                parent_dir: dir,
                                                name: self.new_name.clone(),
                                                default_mode: self.new_mode,
                                                backend: default_backend,
                                            };
                                            self.show_new_form = false;
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(6.0);
                }

                // Header
                let query = self.search.trim().to_ascii_lowercase();
                let filtered: Vec<_> = workspace
                    .cards
                    .iter()
                    .filter(|c| {
                        if query.is_empty() {
                            return true;
                        }
                        c.project.name.to_ascii_lowercase().contains(&query)
                            || c.project.description.to_ascii_lowercase().contains(&query)
                            || c.project
                                .tags
                                .iter()
                                .any(|t| t.to_ascii_lowercase().contains(&query))
                            || c.path.to_string_lossy().to_ascii_lowercase().contains(&query)
                    })
                    .cloned()
                    .collect();

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("WORKSPACE PROJECTS ({})", filtered.len()))
                            .color(ACCENT),
                    );
                    ui.label(
                        RichText::new(
                            "Select a *.gpuems.json project to load its Luau script, schematic, variants, and custom parts.",
                        )
                        .color(TEXT_MUTED)
                        .small(),
                    );
                });
                ui.add_space(6.0);

                if filtered.is_empty() {
                    Frame::new()
                        .fill(BG_DARK)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(16))
                        .show(ui, |ui| {
                            ui.label(RichText::new("No matching *.gpuems.json projects found.").color(TEXT));
                            ui.label(
                                RichText::new("Click + NEW PROJECT to create a blank project, OPEN FILE... to open an existing *.gpuems.json, or + ADD to scan another workspace folder.")
                                    .color(TEXT_MUTED)
                                    .small(),
                            );
                        });
                    return;
                }

                let active_canon = active_project_path.map(|p| {
                    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
                });

                egui::ScrollArea::vertical()
                    .id_salt("projects_hub_grid_scroll")
                    .show(ui, |ui| {
                        let avail_w = ui.available_width();
                        let cols = if avail_w >= 820.0 { 2 } else { 1 };
                        let col_w = ((avail_w - (cols as f32 - 1.0) * 8.0) / cols as f32).max(260.0);

                        for chunk in filtered.chunks(cols) {
                            ui.horizontal_top(|ui| {
                                for card in chunk {
                                    let is_active = active_canon
                                        .as_ref()
                                        .is_some_and(|a| *a == card.path);
                                    let stroke = if is_active {
                                        Stroke::new(1.5, ACCENT)
                                    } else {
                                        Stroke::new(1.0, BORDER)
                                    };
                                    let fill = if is_active { ACCENT_DARK } else { BG_DARK };

                                    Frame::new()
                                        .fill(fill)
                                        .stroke(stroke)
                                        .corner_radius(CornerRadius::ZERO)
                                        .inner_margin(Margin::same(10))
                                        .show(ui, |ui| {
                                            ui.set_width(col_w - 22.0);
                                            ui.horizontal(|ui| {
                                                let title_w = (ui.available_width() - 120.0).max(80.0);
                                                ui.add_sized(
                                                    [title_w, 18.0],
                                                    egui::Label::new(
                                                        RichText::new(&card.project.name)
                                                            .color(if is_active {
                                                                ACCENT
                                                            } else {
                                                                TEXT
                                                            })
                                                            .strong(),
                                                    )
                                                    .truncate()
                                                    .halign(egui::Align::LEFT),
                                                )
                                                .on_hover_text(&card.project.name);
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        if accent_button(
                                                            ui,
                                                            if is_active { "RELOAD" } else { "OPEN" },
                                                            is_active,
                                                        )
                                                        .clicked()
                                                        {
                                                            action = ProjectHubAction::OpenProject(
                                                                card.path.clone(),
                                                            );
                                                        }
                                                        if accent_button(ui, "DUP", false)
                                                            .on_hover_text("Duplicate project folder")
                                                            .clicked()
                                                        {
                                                            action =
                                                                ProjectHubAction::DuplicateProject(
                                                                    card.path.clone(),
                                                                );
                                                        }
                                                    },
                                                );
                                            });

                                            if !card.project.description.is_empty() {
                                                ui.add_space(2.0);
                                                ui.label(
                                                    RichText::new(&card.project.description)
                                                        .color(TEXT_MUTED)
                                                        .small(),
                                                );
                                            }

                                            ui.add_space(5.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if card.is_recent {
                                                    badge(ui, "RECENT", ACCENT);
                                                }
                                                badge(ui, card.project.backend.label(), ACCENT);
                                                if card.has_schematic {
                                                    badge(ui, "SCHEMATIC", OK);
                                                }
                                                if !card.project.variants.is_empty() {
                                                    badge(
                                                        ui,
                                                        &format!(
                                                            "{} VARIANTS",
                                                            card.project.variants.len()
                                                        ),
                                                        TEXT,
                                                    );
                                                }
                                                if card.custom_parts_count > 0 {
                                                    badge(
                                                        ui,
                                                        &format!(
                                                            "{} PARTS",
                                                            card.custom_parts_count
                                                        ),
                                                        OK,
                                                    );
                                                }
                                                for tag in &card.project.tags {
                                                    badge(ui, tag, TEXT_MUTED);
                                                }
                                            });

                                            ui.add_space(4.0);
                                            ui.label(
                                                RichText::new(short_display_path(&card.path))
                                                    .color(TEXT_MUTED)
                                                    .small(),
                                            )
                                            .on_hover_text(card.path.display().to_string());
                                        });
                                }
                            });
                            ui.add_space(6.0);
                        }
                    });
            });

        action
    }
}

fn badge(ui: &mut egui::Ui, text: &str, color: egui::Color32) {
    Frame::new()
        .fill(BG_ELEVATED)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(color).small());
        });
}

fn short_display_path(path: &Path) -> String {
    let s = path.display().to_string();
    let trimmed = s.strip_prefix(r"\\?\").unwrap_or(&s);
    if trimmed.len() <= 52 {
        trimmed.to_owned()
    } else {
        format!("...{}", &trimmed[trimmed.len().saturating_sub(49)..])
    }
}
