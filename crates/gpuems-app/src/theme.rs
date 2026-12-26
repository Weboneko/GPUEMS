use std::path::Path;

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Frame, Margin, Pos2, Rect,
    RichText, Stroke, TextStyle, Vec2, Visuals,
};

/// Core visual palette (strictly enforced by AGENTS.md).
pub const BG: Color32 = Color32::from_rgb(0x21, 0x21, 0x21);
pub const BG_DARK: Color32 = Color32::from_rgb(0x18, 0x18, 0x18);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(0x2a, 0x2a, 0x2a);
pub const BG_HOVER: Color32 = Color32::from_rgb(0x33, 0x33, 0x33);
pub const BORDER: Color32 = Color32::from_rgb(0x38, 0x38, 0x38);
pub const ACCENT: Color32 = Color32::from_rgb(0xff, 0xab, 0x40);
pub const ACCENT_DARK: Color32 = Color32::from_rgb(0x3b, 0x2a, 0x14);
pub const TEXT: Color32 = Color32::from_rgb(0xe8, 0xe8, 0xe8);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x9a, 0x9a, 0x9a);
pub const ERR: Color32 = Color32::from_rgb(0xff, 0x52, 0x52);
pub const OK: Color32 = Color32::from_rgb(0x69, 0xf0, 0xae);

const IBM_PLEX_MONO_REGULAR: &[u8] =
    include_bytes!("../../../assets/fonts/IBMPlexMono-Regular.ttf");
const IBM_PLEX_MONO_MEDIUM: &[u8] = include_bytes!("../../../assets/fonts/IBMPlexMono-Medium.ttf");
const IBM_PLEX_MONO_BOLD: &[u8] = include_bytes!("../../../assets/fonts/IBMPlexMono-Bold.ttf");

/// Install bundled IBM Plex Mono fonts and strict `#212121` / `#ffab40` / `0px`-radius theme.
pub fn apply_theme(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "ibm_plex_mono_regular".to_owned(),
        FontData::from_static(IBM_PLEX_MONO_REGULAR).into(),
    );
    fonts.font_data.insert(
        "ibm_plex_mono_medium".to_owned(),
        FontData::from_static(IBM_PLEX_MONO_MEDIUM).into(),
    );
    fonts.font_data.insert(
        "ibm_plex_mono_bold".to_owned(),
        FontData::from_static(IBM_PLEX_MONO_BOLD).into(),
    );

    // Use IBM Plex Mono for ALL text (Proportional and Monospace).
    if let Some(family) = fonts.families.get_mut(&FontFamily::Proportional) {
        family.insert(0, "ibm_plex_mono_regular".to_owned());
    }
    if let Some(family) = fonts.families.get_mut(&FontFamily::Monospace) {
        family.insert(0, "ibm_plex_mono_regular".to_owned());
    }
    fonts.families.insert(
        FontFamily::Name("bold".into()),
        vec!["ibm_plex_mono_bold".to_owned()],
    );
    ctx.set_fonts(fonts);

    let mut style = (*ctx.global_style()).clone();
    style.text_styles.insert(
        TextStyle::Heading,
        egui::FontId::new(14.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        TextStyle::Body,
        egui::FontId::new(12.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        egui::FontId::new(12.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        TextStyle::Button,
        egui::FontId::new(11.5, FontFamily::Monospace),
    );
    style.text_styles.insert(
        TextStyle::Small,
        egui::FontId::new(11.0, FontFamily::Monospace),
    );

    // Sharp spacing, zero rounding, dark muted scrollbars (never bright white).
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(8.0, 3.5);
    style.spacing.window_margin = Margin::same(8);
    style.spacing.scroll.bar_width = 7.0;
    style.spacing.scroll.floating = false;
    style.spacing.scroll.foreground_color = false;
    style.spacing.scroll.bar_inner_margin = 2.0;
    style.spacing.scroll.bar_outer_margin = 1.0;

    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG;
    visuals.window_fill = BG;
    visuals.faint_bg_color = BG_DARK;
    visuals.extreme_bg_color = BG_DARK;
    visuals.override_text_color = Some(TEXT);
    visuals.hyperlink_color = ACCENT;
    visuals.warn_fg_color = ACCENT;
    visuals.error_fg_color = ERR;

    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.window_stroke = Stroke::new(1.0, BORDER);
    visuals.window_shadow = egui::epaint::Shadow::NONE;
    visuals.popup_shadow = egui::epaint::Shadow::NONE;

    visuals.selection.bg_fill = ACCENT_DARK;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);

    // Zero corner radius on every widget state.
    visuals.widgets.noninteractive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.noninteractive.bg_fill = BG;
    visuals.widgets.noninteractive.weak_bg_fill = BG_DARK;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);

    visuals.widgets.inactive.corner_radius = CornerRadius::ZERO;
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0x3a, 0x3a, 0x3a);
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);

    visuals.widgets.hovered.corner_radius = CornerRadius::ZERO;
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x4c, 0x4c, 0x4c);
    visuals.widgets.hovered.weak_bg_fill = BG_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.corner_radius = CornerRadius::ZERO;
    visuals.widgets.active.bg_fill = ACCENT;
    visuals.widgets.active.weak_bg_fill = ACCENT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, BG_DARK);
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.corner_radius = CornerRadius::ZERO;
    visuals.widgets.open.bg_fill = BG_ELEVATED;
    visuals.widgets.open.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, ACCENT);

    style.visuals = visuals;
    ctx.set_global_style(style);
}

/// Primary CTA button — solid `#ffab40` fill, dark bold text, `0px` radius.
/// Strictly reserved for the single main action per screen (e.g. `RUN`, `COMPILE -> 3D EM`, `CREATE & OPEN`).
pub fn primary_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .color(BG_DARK)
            .family(FontFamily::Name("bold".into())),
    )
    .fill(ACCENT)
    .stroke(Stroke::new(1.0, ACCENT))
    .corner_radius(CornerRadius::ZERO);
    ui.add(btn)
}

/// Quiet secondary button (`#2a2a2a` fill, hairline border, `0px` radius).
pub fn subtle_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).color(TEXT))
        .fill(BG_ELEVATED)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO);
    ui.add(btn)
}

/// State toggle button — subtle amber tint (`ACCENT_DARK`) + `1px #ffab40` stroke when active,
/// preventing "orange fatigue" when multiple toggles are active at once.
pub fn toggle_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let (fill, text_color, stroke) = if active {
        (ACCENT_DARK, ACCENT, Stroke::new(1.0, ACCENT))
    } else {
        (BG_ELEVATED, TEXT_MUTED, Stroke::new(1.0, BORDER))
    };
    let btn = egui::Button::new(RichText::new(label).color(text_color))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::ZERO);
    ui.add(btn)
}

/// Navigation / viewport tab button with a sharp `2px` bottom `#ffab40` indicator bar when active.
pub fn tab_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let (fill, text_color) = if active {
        (BG_ELEVATED, ACCENT)
    } else {
        (Color32::TRANSPARENT, TEXT_MUTED)
    };
    let text = if active {
        RichText::new(label)
            .color(text_color)
            .family(FontFamily::Name("bold".into()))
    } else {
        RichText::new(label).color(text_color)
    };
    let btn = egui::Button::new(text)
        .fill(fill)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::ZERO);
    let resp = ui.add(btn);
    if active {
        let r = resp.rect;
        let underline = Rect::from_min_max(
            Pos2::new(r.left(), r.bottom() - 2.0),
            Pos2::new(r.right(), r.bottom()),
        );
        ui.painter()
            .rect_filled(underline, CornerRadius::ZERO, ACCENT);
    } else if resp.hovered() {
        let r = resp.rect;
        let underline = Rect::from_min_max(
            Pos2::new(r.left(), r.bottom() - 1.0),
            Pos2::new(r.right(), r.bottom()),
        );
        ui.painter()
            .rect_filled(underline, CornerRadius::ZERO, BORDER);
    }
    resp
}

/// Frameless top-menu-bar dropdown trigger (standard desktop style, no boxy button outline).
pub fn menu_bar_button<R>(
    ui: &mut egui::Ui,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) {
    ui.scope(|ui| {
        let v = &mut ui.style_mut().visuals;
        v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
        v.widgets.inactive.bg_fill = Color32::TRANSPARENT;
        v.widgets.inactive.bg_stroke = Stroke::NONE;
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
        v.widgets.hovered.weak_bg_fill = BG_ELEVATED;
        v.widgets.hovered.bg_stroke = Stroke::NONE;
        v.widgets.open.weak_bg_fill = BG_ELEVATED;
        v.widgets.open.bg_stroke = Stroke::NONE;
        v.widgets.open.fg_stroke = Stroke::new(1.0, ACCENT);
        ui.menu_button(title, add_contents);
    });
}

/// Backward-compatible helper mapped to the cleaner `toggle_button` hierarchy.
pub fn accent_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    toggle_button(ui, label, active)
}

/// Render a crisp edge-to-edge full-width bar `Frame` (never shrink-wraps into ragged boxes).
pub fn full_width_bar<R>(
    ui: &mut egui::Ui,
    fill: Color32,
    margin: Margin,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(margin)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui)
        })
}

/// Render a flush-left single-line truncated label inside an exact width (never centers inside `add_sized`).
pub fn left_truncated_label(ui: &mut egui::Ui, width: f32, text: RichText) -> egui::Response {
    let w = width.max(24.0);
    ui.allocate_ui_with_layout(
        Vec2::new(w, 18.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_max_width(w);
            ui.add(egui::Label::new(text).truncate())
        },
    )
    .inner
}

/// Strip Windows verbatim `\\?\` prefix for clean display in logs and UI.
pub fn clean_display_path(path: &Path) -> String {
    let s = path.display().to_string();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_owned()
}

/// End-preserving path truncation (`.../GPUEMS/examples`) so the leaf folder/file name stays visible.
pub fn tail_truncated_path(path: &Path, max_chars: usize) -> String {
    let clean = clean_display_path(path);
    let chars: Vec<char> = clean.chars().collect();
    if chars.len() <= max_chars || max_chars < 6 {
        clean
    } else {
        let tail: String = chars[chars.len() - (max_chars - 3)..].iter().collect();
        format!("...{tail}")
    }
}
