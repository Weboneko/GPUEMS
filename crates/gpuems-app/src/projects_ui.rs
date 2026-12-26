use std::path::{Path, PathBuf};

use eframe::egui::{self, CornerRadius, Frame, Margin, RichText, Stroke};
use gpuems_core::{BackendChoice, ProjectMode};

use crate::theme::{
    ACCENT, ACCENT_DARK, BG, BG_DARK, BG_ELEVATED, BG_HOVER, BORDER, OK, TEXT, TEXT_MUTED,
    full_width_bar, left_truncated_label, primary_button, subtle_button, tail_truncated_path,
    toggle_button,
};
use crate::workspace::WorkspaceManager;

/// User action triggered from the full-screen `PROJECTS` Hub.
pub enum ProjectHubAction {
    None,
    OpenProject(PathBuf),
    OpenProjectDialog,
    OpenWorkspaceSettings,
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

        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::same(10)))
            .show(ui, |ui| {
                // Filter cards up front so the header displays the exact count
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

                // Single clean full-width header bar (no redundant sidebar!)
                full_width_bar(ui, BG_DARK, Margin::symmetric(10, 6), |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("PROJECTS ({})", filtered.len()))
                                .color(ACCENT)
                                .family(egui::FontFamily::Name("bold".into())),
                        );
                        ui.add_space(6.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut self.search)
                                .hint_text("Filter name, tag, or path...")
                                .desired_width(260.0),
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if primary_button(ui, "+ NEW PROJECT").clicked() {
                                self.show_new_form = !self.show_new_form;
                                if self.new_parent_dir.is_none() {
                                    self.new_parent_dir = workspace.workspace_dirs.first().cloned();
                                }
                            }
                            if subtle_button(ui, "OPEN...").clicked() {
                                action = ProjectHubAction::OpenProjectDialog;
                            }
                            if subtle_button(
                                ui,
                                &format!("FOLDERS ({})", workspace.workspace_dirs.len()),
                            )
                            .on_hover_text("Manage workspace folders in Settings (Ctrl+,)")
                            .clicked()
                            {
                                action = ProjectHubAction::OpenWorkspaceSettings;
                            }
                            if subtle_button(ui, "RESCAN").clicked() {
                                workspace.rescan();
                            }
                        });
                    });
                });

                ui.add_space(8.0);

                // Optional full-width New Project form
                if self.show_new_form {
                    Frame::new()
                        .fill(BG_DARK)
                        .stroke(Stroke::new(1.0, ACCENT))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(
                                RichText::new("NEW BLANK PROJECT")
                                    .color(ACCENT)
                                    .family(egui::FontFamily::Name("bold".into()))
                                    .small(),
                            );
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Name:").color(TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.new_name)
                                        .desired_width(240.0),
                                );
                                ui.separator();
                                ui.label(RichText::new("Mode:").color(TEXT_MUTED));
                                if toggle_button(
                                    ui,
                                    "3D EM",
                                    self.new_mode == ProjectMode::Em3d,
                                )
                                .clicked()
                                {
                                    self.new_mode = ProjectMode::Em3d;
                                }
                                if toggle_button(
                                    ui,
                                    "SCHEMATIC",
                                    self.new_mode == ProjectMode::Schematic,
                                )
                                .clicked()
                                {
                                    self.new_mode = ProjectMode::Schematic;
                                }
                            });
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Folder:").color(TEXT_MUTED));
                                let dir_full = self
                                    .new_parent_dir
                                    .as_ref()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "<pick parent directory>".into());
                                let dir_short = self
                                    .new_parent_dir
                                    .as_deref()
                                    .map(|p| tail_truncated_path(p, 52))
                                    .unwrap_or_else(|| "<pick parent directory>".into());
                                ui.label(RichText::new(dir_short).color(TEXT).small())
                                    .on_hover_text(dir_full);
                                if subtle_button(ui, "BROWSE...").clicked()
                                    && let Some(folder) = rfd::FileDialog::new().pick_folder()
                                {
                                    self.new_parent_dir = Some(folder);
                                }

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let can_create = self.new_parent_dir.is_some()
                                            && !self.new_name.trim().is_empty();
                                        if ui
                                            .add_enabled(
                                                can_create,
                                                egui::Button::new(
                                                    RichText::new("CREATE & OPEN")
                                                        .color(BG_DARK)
                                                        .family(egui::FontFamily::Name(
                                                            "bold".into(),
                                                        )),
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
                                        if subtle_button(ui, "CANCEL").clicked() {
                                            self.show_new_form = false;
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(8.0);
                }

                if filtered.is_empty() {
                    Frame::new()
                        .fill(BG_DARK)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(CornerRadius::ZERO)
                        .inner_margin(Margin::same(16))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(
                                RichText::new("No matching *.gpuems.json projects found.")
                                    .color(TEXT),
                            );
                            ui.label(
                                RichText::new(
                                    "Click + NEW PROJECT to create a blank project, OPEN... to browse for one, or FOLDERS to add a workspace directory.",
                                )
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
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let gap = 10.0;
                        let usable_w = (ui.available_width() - 12.0).max(280.0);
                        let cols = ((usable_w + gap) / 420.0).floor().clamp(1.0, 4.0) as usize;
                        let card_w =
                            ((usable_w - gap * (cols.saturating_sub(1) as f32)) / cols as f32)
                                .floor()
                                .max(260.0);
                        let card_h = 166.0;
                        let inner_pad = 12.0;
                        let inner_w = (card_w - inner_pad * 2.0).max(180.0);

                        for chunk in filtered.chunks(cols) {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for card in chunk {
                                    let is_active = active_canon
                                        .as_ref()
                                        .is_some_and(|a| *a == card.path);

                                    let (card_rect, card_resp) = ui.allocate_exact_size(
                                        egui::Vec2::new(card_w, card_h),
                                        egui::Sense::click(),
                                    );
                                    let hovered = card_resp.hovered();
                                    let stroke = if is_active || hovered {
                                        Stroke::new(if is_active { 1.5 } else { 1.0 }, ACCENT)
                                    } else {
                                        Stroke::new(1.0, BORDER)
                                    };
                                    let fill = if is_active {
                                        ACCENT_DARK
                                    } else if hovered {
                                        BG_HOVER
                                    } else {
                                        BG_DARK
                                    };

                                    let p = ui.painter();
                                    p.rect_filled(card_rect, CornerRadius::ZERO, fill);
                                    p.rect_stroke(
                                        card_rect,
                                        CornerRadius::ZERO,
                                        stroke,
                                        egui::StrokeKind::Inside,
                                    );

                                    let content_rect = card_rect.shrink(inner_pad);
                                    let mut card_ui = ui.new_child(
                                        egui::UiBuilder::new()
                                            .max_rect(content_rect)
                                            .layout(egui::Layout::top_down(egui::Align::LEFT)),
                                    );
                                    card_ui.set_clip_rect(content_rect);
                                    card_ui.set_max_width(inner_w);

                                    let mut dup_clicked = false;

                                    // Row 1 (22px): Flush-left title + right-pinned ACTIVE badge & DUP button
                                    card_ui.horizontal(|ui| {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if subtle_button(ui, "DUP")
                                                    .on_hover_text("Duplicate project folder")
                                                    .clicked()
                                                {
                                                    dup_clicked = true;
                                                }
                                                if is_active {
                                                    badge(ui, "ACTIVE", ACCENT);
                                                } else if card.is_recent {
                                                    badge(ui, "RECENT", TEXT_MUTED);
                                                }
                                                let title_w = ui.available_width().max(80.0);
                                                left_truncated_label(
                                                    ui,
                                                    title_w,
                                                    RichText::new(&card.project.name)
                                                        .color(if is_active {
                                                            ACCENT
                                                        } else {
                                                            TEXT
                                                        })
                                                        .family(egui::FontFamily::Name(
                                                            "bold".into(),
                                                        )),
                                                )
                                                .on_hover_text(&card.project.name);
                                            },
                                        );
                                    });

                                    card_ui.add_space(6.0);

                                    // Row 2 (40px): Clipped 2-line description (full text on hover)
                                    let desc_h = 40.0;
                                    let (desc_rect, desc_resp) = card_ui.allocate_exact_size(
                                        egui::Vec2::new(inner_w, desc_h),
                                        egui::Sense::hover(),
                                    );
                                    if !card.project.description.is_empty() {
                                        let mut desc_ui = card_ui.new_child(
                                            egui::UiBuilder::new()
                                                .max_rect(desc_rect)
                                                .layout(egui::Layout::top_down(egui::Align::LEFT)),
                                        );
                                        desc_ui.set_clip_rect(desc_rect);
                                        desc_ui.add(
                                            egui::Label::new(
                                                RichText::new(&card.project.description)
                                                    .color(TEXT_MUTED)
                                                    .small(),
                                            )
                                            .wrap(),
                                        );
                                        desc_resp.on_hover_text(&card.project.description);
                                    }

                                    card_ui.add_space(6.0);

                                    // Row 3 (22px): Single non-wrapping badge row (never splits words mid-badge)
                                    let badge_h = 22.0;
                                    let (badge_rect, _) = card_ui.allocate_exact_size(
                                        egui::Vec2::new(inner_w, badge_h),
                                        egui::Sense::hover(),
                                    );
                                    let mut badge_ui = card_ui.new_child(
                                        egui::UiBuilder::new()
                                            .max_rect(badge_rect)
                                            .layout(egui::Layout::left_to_right(
                                                egui::Align::Center,
                                            )),
                                    );
                                    badge_ui.set_clip_rect(badge_rect);
                                    badge_ui.spacing_mut().item_spacing.x = 5.0;
                                    badge(&mut badge_ui, card.project.backend.label(), ACCENT);
                                    if card.has_schematic {
                                        badge(&mut badge_ui, "SCHEMATIC", OK);
                                    }
                                    if !card.project.variants.is_empty() {
                                        badge(
                                            &mut badge_ui,
                                            &format!("{} VAR", card.project.variants.len()),
                                            TEXT,
                                        );
                                    }
                                    if card.custom_parts_count > 0 {
                                        badge(
                                            &mut badge_ui,
                                            &format!("{} PARTS", card.custom_parts_count),
                                            OK,
                                        );
                                    }
                                    for tag in card.project.tags.iter().take(2) {
                                        if badge_ui.available_width() > 64.0 {
                                            badge(&mut badge_ui, tag, TEXT_MUTED);
                                        }
                                    }

                                    card_ui.add_space(6.0);

                                    // Row 4 (18px): Crisp unclipped end-preserving path footer
                                    let path_lbl = tail_truncated_path(&card.path, 54);
                                    left_truncated_label(
                                        &mut card_ui,
                                        inner_w,
                                        RichText::new(path_lbl).color(TEXT_MUTED).small(),
                                    )
                                    .on_hover_text(card.path.display().to_string());

                                    if dup_clicked {
                                        action =
                                            ProjectHubAction::DuplicateProject(card.path.clone());
                                    } else if card_resp.clicked() {
                                        action = ProjectHubAction::OpenProject(card.path.clone());
                                    }
                                }
                            });
                            ui.add_space(gap);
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
            ui.add(egui::Label::new(RichText::new(text).color(color).small()).extend());
        });
}
