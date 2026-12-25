use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Margin, Stroke, TextStyle,
    Visuals,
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
        egui::FontId::new(15.0, FontFamily::Monospace),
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
        egui::FontId::new(12.0, FontFamily::Monospace),
    );
    style.text_styles.insert(
        TextStyle::Small,
        egui::FontId::new(11.0, FontFamily::Monospace),
    );

    // Sharp spacing and zero rounding everywhere.
    style.spacing.item_spacing = egui::vec2(6.0, 4.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    style.spacing.window_margin = Margin::same(8);
    style.spacing.scroll.bar_width = 8.0;
    style.spacing.scroll.floating = false;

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
    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);

    visuals.widgets.hovered.corner_radius = CornerRadius::ZERO;
    visuals.widgets.hovered.bg_fill = BG_HOVER;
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

/// Render a sharp 0px-radius accent button (`#ffab40` fill when active, charcoal otherwise).
pub fn accent_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let (fill, text_color, stroke) = if active {
        (ACCENT, BG_DARK, Stroke::new(1.0, ACCENT))
    } else {
        (BG_ELEVATED, TEXT, Stroke::new(1.0, BORDER))
    };
    let btn = egui::Button::new(egui::RichText::new(label).color(text_color))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::ZERO);
    ui.add(btn)
}
