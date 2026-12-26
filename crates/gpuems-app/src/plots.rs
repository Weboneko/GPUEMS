use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use gpuems_openems::SParamMatrix;

use crate::theme::{
    ACCENT, BG, BG_DARK, BORDER, OK, TEXT, TEXT_MUTED, full_width_bar, left_truncated_label,
    toggle_button,
};

const TRACE_COLORS: &[Color32] = &[
    ACCENT,                              // #ffab40 (S11)
    Color32::from_rgb(0x4f, 0xc3, 0xf7), // cyan (S21)
    OK,                                  // green (S31)
    Color32::from_rgb(0xce, 0x93, 0xd8), // purple (S41)
    Color32::from_rgb(0xff, 0x8a, 0x65), // coral
    Color32::from_rgb(0xff, 0xf1, 0x76), // yellow
    Color32::from_rgb(0x80, 0xcb, 0xc4), // teal
    Color32::from_rgb(0xf4, 0x8f, 0xb1), // pink
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YScalePreset {
    Db50,
    Db35,
    Db20,
    Auto,
}

impl YScalePreset {
    const ALL: [Self; 4] = [Self::Db50, Self::Db35, Self::Db20, Self::Auto];

    fn label(self) -> &'static str {
        match self {
            Self::Db50 => "-50..0 dB",
            Self::Db35 => "-35..0 dB",
            Self::Db20 => "-20..0 dB",
            Self::Auto => "Auto",
        }
    }
}

/// Interactive Cartesian S-Parameter dB + Smith Chart viewer (reused by 3D EM & Schematic Fast Preview).
pub struct SParamPlotView {
    pub excited_col: usize,
    pub min_db: f32,
    pub max_db: f32,
    pub y_preset: YScalePreset,
    pub show_smith: bool,
    pub show_minus10_db: bool,
    pub max_traces: usize,
    hidden_mask: u64,
}

impl Default for SParamPlotView {
    fn default() -> Self {
        Self {
            excited_col: 0,
            min_db: -50.0,
            max_db: 0.0,
            y_preset: YScalePreset::Db50,
            show_smith: true,
            show_minus10_db: true,
            max_traces: 8,
            hidden_mask: 0,
        }
    }
}

impl SParamPlotView {
    fn effective_db_range(&self, m: &SParamMatrix, col: usize) -> (f64, f64) {
        match self.y_preset {
            YScalePreset::Db50 => (-50.0, 0.0),
            YScalePreset::Db35 => (-35.0, 0.0),
            YScalePreset::Db20 => (-20.0, 0.0),
            YScalePreset::Auto => {
                let mut lo = -10.0f64;
                let trace_count = m.num_ports.min(self.max_traces);
                for row in 0..trace_count {
                    if (self.hidden_mask & (1u64 << row)) != 0 {
                        continue;
                    }
                    for fi in 0..m.freqs_hz.len() {
                        let v = m.mag_db(fi, row, col);
                        if v.is_finite() {
                            lo = lo.min(v);
                        }
                    }
                }
                let floored = ((lo.max(-80.0) / 5.0).floor() * 5.0 - 5.0).clamp(-80.0, -15.0);
                (floored, self.max_db as f64)
            }
        }
    }

    fn reflection_dip(m: &SParamMatrix, col: usize) -> Option<(usize, f64, f64)> {
        if m.freqs_hz.is_empty() || col >= m.num_ports {
            return None;
        }
        let mut best_i = 0usize;
        let mut best_db = f64::INFINITY;
        for fi in 0..m.freqs_hz.len() {
            let db = m.mag_db(fi, col, col);
            if db.is_finite() && db < best_db {
                best_db = db;
                best_i = fi;
            }
        }
        best_db
            .is_finite()
            .then_some((best_i, m.freqs_hz[best_i], best_db))
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, matrix: Option<&SParamMatrix>, title: &str) {
        full_width_bar(ui, BG, Margin::symmetric(8, 3), |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(title)
                        .color(ACCENT)
                        .family(egui::FontFamily::Name("bold".into()))
                        .small(),
                );
                if let Some(m) = matrix {
                    let col = self.excited_col.min(m.num_ports.saturating_sub(1));
                    self.excited_col = col;
                    // Lay out right-aligned controls FIRST so left/middle metadata truncates cleanly and never collides
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.menu_button("DISPLAY", |ui| {
                            ui.checkbox(&mut self.show_smith, "Smith Chart");
                            ui.checkbox(&mut self.show_minus10_db, "-10 dB Reference Line");
                            ui.separator();
                            ui.label(RichText::new("Y-AXIS SCALE").color(TEXT_MUTED).small());
                            for preset in YScalePreset::ALL {
                                ui.selectable_value(&mut self.y_preset, preset, preset.label());
                            }
                            if m.num_ports > 1 {
                                ui.separator();
                                ui.label(RichText::new("TRACES").color(TEXT_MUTED).small());
                                let trace_count = m.num_ports.min(self.max_traces);
                                for row in 0..trace_count {
                                    let bit = 1u64 << row;
                                    let mut vis = (self.hidden_mask & bit) == 0;
                                    if ui
                                        .checkbox(&mut vis, format!("S{},{}", row + 1, col + 1))
                                        .changed()
                                    {
                                        if vis {
                                            self.hidden_mask &= !bit;
                                        } else {
                                            self.hidden_mask |= bit;
                                        }
                                    }
                                }
                            }
                        });
                        if m.num_ports > 1 {
                            egui::ComboBox::from_id_salt(format!("sparam_col_{title}"))
                                .selected_text(format!("P{}", col + 1))
                                .width(54.0)
                                .show_ui(ui, |ui| {
                                    for c in 0..m.num_ports {
                                        ui.selectable_value(
                                            &mut self.excited_col,
                                            c,
                                            format!("SRC P{}", c + 1),
                                        );
                                    }
                                });
                        }
                        let mut summary = format!(
                            "{}P | {:.2}-{:.2}G",
                            m.num_ports,
                            m.freqs_hz.first().copied().unwrap_or(0.0) * 1e-9,
                            m.freqs_hz.last().copied().unwrap_or(0.0) * 1e-9,
                        );
                        let mut col_txt = TEXT_MUTED;
                        if let Some((_, f_hz, dip_db)) = Self::reflection_dip(m, col) {
                            summary.push_str(&format!(
                                " | min S{p},{p} {dip_db:.1}dB @ {:.2}G",
                                f_hz * 1e-9,
                                p = col + 1,
                            ));
                            col_txt = if dip_db <= -10.0 { OK } else { ACCENT };
                        }
                        let meta_w = (ui.available_width() - 6.0).max(40.0);
                        left_truncated_label(
                            ui,
                            meta_w,
                            RichText::new(&summary).color(col_txt).small(),
                        )
                        .on_hover_text(&summary);
                    });
                }
            });
        });

        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                let Some(m) = matrix else {
                    let avail = ui.available_size().max(Vec2::splat(80.0));
                    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "NO S-PARAMETERS YET — PRESS RUN (F5) ON A SCENE WITH PORTS",
                        egui::FontId::monospace(11.5),
                        TEXT_MUTED,
                    );
                    return;
                };

                let avail = ui.available_size().max(Vec2::new(180.0, 140.0));
                if self.show_smith && avail.x >= 500.0 && avail.x >= avail.y * 1.15 {
                    // Wide pane: Cartesian left + Smith Chart right
                    let smith_w = (avail.x * 0.36).clamp(190.0, 360.0);
                    let cart_w = (avail.x - smith_w - 8.0).max(180.0);
                    ui.horizontal_top(|ui| {
                        self.paint_cartesian(ui, m, Vec2::new(cart_w, avail.y));
                        self.paint_smith(ui, m, Vec2::new(smith_w, avail.y));
                    });
                } else if self.show_smith && avail.y >= 310.0 {
                    // Tall narrow sidebar (e.g. Schematic Fast RF): stack Cartesian top + Smith bottom
                    let cart_h = (avail.y * 0.54).max(160.0);
                    let smith_h = (avail.y - cart_h - 6.0).max(140.0);
                    ui.vertical(|ui| {
                        self.paint_cartesian(ui, m, Vec2::new(avail.x, cart_h));
                        ui.add_space(4.0);
                        self.paint_smith(ui, m, Vec2::new(avail.x, smith_h));
                    });
                } else {
                    self.paint_cartesian(ui, m, avail);
                }
            });
    }

    fn paint_cartesian(&mut self, ui: &mut egui::Ui, m: &SParamMatrix, size: Vec2) {
        let col = self.excited_col.min(m.num_ports.saturating_sub(1));
        let trace_count = m.num_ports.min(self.max_traces);

        // Optional clickable multi-port trace filter strip only when >1 port
        let mut plot_size = size;
        if trace_count > 1 {
            let strip_h = 20.0;
            plot_size.y = (plot_size.y - strip_h - 2.0).max(80.0);
            ui.allocate_ui_with_layout(
                Vec2::new(size.x, strip_h),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    for row in 0..trace_count {
                        let bit = 1u64 << row;
                        let vis = (self.hidden_mask & bit) == 0;
                        let lbl = format!("S{},{}", row + 1, col + 1);
                        if toggle_button(ui, &lbl, vis).clicked() {
                            if vis {
                                self.hidden_mask |= bit;
                            } else {
                                self.hidden_mask &= !bit;
                            }
                        }
                    }
                },
            );
        }

        let (rect, resp) = ui.allocate_exact_size(plot_size, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);

        let pad_l = 44.0;
        let pad_r = 26.0; // Generous right padding so rightmost frequency tick (e.g. 6.80G) never clips
        let pad_t = 20.0;
        let pad_b = 24.0;
        let plot = Rect::from_min_max(
            rect.min + Vec2::new(pad_l, pad_t),
            rect.max - Vec2::new(pad_r, pad_b),
        );
        if !plot.is_positive() {
            return;
        }

        p.rect_filled(
            plot,
            CornerRadius::ZERO,
            Color32::from_rgb(0x14, 0x14, 0x14),
        );
        p.rect_stroke(
            plot,
            CornerRadius::ZERO,
            Stroke::new(1.0, BORDER),
            egui::StrokeKind::Outside,
        );

        let f0 = m.freqs_hz.first().copied().unwrap_or(0.0);
        let f1 = m.freqs_hz.last().copied().unwrap_or(1.0).max(f0 + 1.0);
        let (db_min, db_max) = self.effective_db_range(m, col);
        self.min_db = db_min as f32;

        // Horizontal dB grid lines
        let grid_stroke = Stroke::new(1.0, Color32::from_rgb(0x28, 0x28, 0x28));
        for step in 0..=5 {
            let frac = step as f32 / 5.0;
            let y = plot.top() + frac * plot.height();
            let db = db_max - (db_max - db_min) * frac as f64;
            p.line_segment(
                [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
                grid_stroke,
            );
            p.text(
                Pos2::new(plot.left() - 6.0, y),
                egui::Align2::RIGHT_CENTER,
                format!("{db:>3.0}"),
                egui::FontId::monospace(10.0),
                TEXT_MUTED,
            );
        }

        // Dashed -10 dB return-loss reference line
        if self.show_minus10_db && -10.0 > db_min && -10.0 < db_max {
            let ny = ((db_max - (-10.0)) / (db_max - db_min)) as f32;
            let y10 = plot.top() + ny * plot.height();
            let dash_stroke =
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xff, 0xab, 0x40, 95));
            let mut x = plot.left();
            while x < plot.right() {
                let x_end = (x + 6.0).min(plot.right());
                p.line_segment([Pos2::new(x, y10), Pos2::new(x_end, y10)], dash_stroke);
                x += 10.0;
            }
            p.text(
                Pos2::new(plot.right() - 3.0, y10 - 3.0),
                egui::Align2::RIGHT_BOTTOM,
                "-10 dB",
                egui::FontId::monospace(9.5),
                Color32::from_rgba_unmultiplied(0xff, 0xab, 0x40, 175),
            );
        }

        // Vertical frequency grid lines
        let f_steps = if plot.width() < 260.0 { 4 } else { 5 };
        for step in 0..=f_steps {
            let frac = step as f32 / f_steps as f32;
            let x = plot.left() + frac * plot.width();
            let f_ghz = (f0 + (f1 - f0) * frac as f64) * 1e-9;
            p.line_segment(
                [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                grid_stroke,
            );
            let align = if step == 0 {
                egui::Align2::LEFT_TOP
            } else if step == f_steps {
                egui::Align2::RIGHT_TOP
            } else {
                egui::Align2::CENTER_TOP
            };
            p.text(
                Pos2::new(x, plot.bottom() + 4.0),
                align,
                format!("{f_ghz:.2}G"),
                egui::FontId::monospace(10.0),
                TEXT_MUTED,
            );
        }

        let mut legend_x = plot.left() + 4.0;
        for row in 0..trace_count {
            if (self.hidden_mask & (1u64 << row)) != 0 {
                continue;
            }
            let color = TRACE_COLORS[row % TRACE_COLORS.len()];
            let mut pts = Vec::with_capacity(m.freqs_hz.len());
            for (fi, &f) in m.freqs_hz.iter().enumerate() {
                let db = m.mag_db(fi, row, col).clamp(db_min, db_max);
                let nx = ((f - f0) / (f1 - f0)) as f32;
                let ny = ((db_max - db) / (db_max - db_min)) as f32;
                pts.push(Pos2::new(
                    plot.left() + nx * plot.width(),
                    plot.top() + ny * plot.height(),
                ));
            }
            if pts.len() >= 2 {
                p.add(egui::Shape::line(pts, Stroke::new(1.6, color)));
            }
            if trace_count == 1 {
                let lbl = format!("S{},{}", row + 1, col + 1);
                p.text(
                    Pos2::new(legend_x, rect.top() + 9.0),
                    egui::Align2::LEFT_CENTER,
                    &lbl,
                    egui::FontId::monospace(10.5),
                    color,
                );
                legend_x += 44.0;
            }
        }

        // Auto-mark deepest reflection dip on S_{col,col}
        if (self.hidden_mask & (1u64 << col)) == 0
            && let Some((_, f_dip, db_dip)) = Self::reflection_dip(m, col)
            && db_dip < -3.0
        {
            let nx = ((f_dip - f0) / (f1 - f0)) as f32;
            let ny = ((db_max - db_dip.clamp(db_min, db_max)) / (db_max - db_min)) as f32;
            let dip_pt = Pos2::new(
                plot.left() + nx * plot.width(),
                plot.top() + ny * plot.height(),
            );
            p.circle_stroke(dip_pt, 4.0, Stroke::new(1.5, OK));
        }

        // Interactive hover cursor readout
        if let Some(pos) = resp.hover_pos()
            && plot.contains(pos)
            && !m.freqs_hz.is_empty()
        {
            let frac = ((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
            let fi =
                ((frac * (m.freqs_hz.len() - 1) as f32).round() as usize).min(m.freqs_hz.len() - 1);
            let fx =
                plot.left() + (fi as f32 / (m.freqs_hz.len() - 1).max(1) as f32) * plot.width();
            p.line_segment(
                [Pos2::new(fx, plot.top()), Pos2::new(fx, plot.bottom())],
                Stroke::new(1.0, ACCENT),
            );
            let f_ghz = m.freqs_hz[fi] * 1e-9;
            let s11_db = m.mag_db(fi, col, col);
            let mut readout = format!("f={f_ghz:.3}G  S{},{}={s11_db:.1}dB", col + 1, col + 1);
            if m.num_ports > 1 {
                let other = usize::from(col == 0);
                let s21_db = m.mag_db(fi, other, col);
                readout.push_str(&format!("  S{},{}={s21_db:.1}dB", other + 1, col + 1));
            }
            p.text(
                Pos2::new(plot.right() - 2.0, rect.top() + 9.0),
                egui::Align2::RIGHT_CENTER,
                readout,
                egui::FontId::monospace(10.0),
                TEXT,
            );
        }
    }

    fn paint_smith(&self, ui: &mut egui::Ui, m: &SParamMatrix, size: Vec2) {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);

        let r_max = (rect.width().min(rect.height() - 28.0) * 0.5 - 12.0).max(24.0);
        let c = Pos2::new(rect.center().x, rect.center().y + 4.0);

        p.text(
            Pos2::new(rect.left() + 4.0, rect.top() + 9.0),
            egui::Align2::LEFT_CENTER,
            format!("SMITH S{},{}", self.excited_col + 1, self.excited_col + 1),
            egui::FontId::monospace(10.0),
            ACCENT,
        );
        // Start / Stop marker legend (green = f_min, white = f_max)
        p.circle_filled(Pos2::new(rect.right() - 78.0, rect.top() + 9.0), 2.8, OK);
        p.text(
            Pos2::new(rect.right() - 72.0, rect.top() + 9.0),
            egui::Align2::LEFT_CENTER,
            "f0",
            egui::FontId::monospace(9.5),
            TEXT_MUTED,
        );
        p.circle_filled(
            Pos2::new(rect.right() - 42.0, rect.top() + 9.0),
            2.8,
            Color32::WHITE,
        );
        p.text(
            Pos2::new(rect.right() - 36.0, rect.top() + 9.0),
            egui::Align2::LEFT_CENTER,
            "f1",
            egui::FontId::monospace(9.5),
            TEXT_MUTED,
        );

        let grid_s = Stroke::new(1.0, Color32::from_rgb(0x30, 0x30, 0x30));
        p.circle_filled(c, r_max, Color32::from_rgb(0x14, 0x14, 0x14));
        p.circle_stroke(c, r_max, Stroke::new(1.0, BORDER));
        p.line_segment(
            [Pos2::new(c.x - r_max, c.y), Pos2::new(c.x + r_max, c.y)],
            grid_s,
        );

        // Constant-resistance circles + normalized ticks (0.5, 1, 2)
        for &r in &[0.2f32, 0.5, 1.0, 2.0, 5.0] {
            let cx = c.x + (r / (1.0 + r)) * r_max;
            let rad = (1.0 / (1.0 + r)) * r_max;
            p.circle_stroke(Pos2::new(cx, c.y), rad, grid_s);
            if r_max > 65.0 && (r == 0.5 || r == 1.0 || r == 2.0) {
                let left_x = cx - rad;
                p.text(
                    Pos2::new(left_x + 2.0, c.y + 3.0),
                    egui::Align2::LEFT_TOP,
                    if r == 0.5 {
                        "0.5"
                    } else if r == 1.0 {
                        "1"
                    } else {
                        "2"
                    },
                    egui::FontId::monospace(8.5),
                    Color32::from_rgb(0x66, 0x66, 0x66),
                );
            }
        }

        // Constant-reactance arcs
        for &x in &[-2.0f32, -1.0, -0.5, 0.5, 1.0, 2.0] {
            let mut arc_pts = Vec::with_capacity(40);
            for s in 0..=40 {
                let r = (s as f32 / 40.0).powi(2) * 20.0;
                let dr = r + 1.0;
                let den = dr * dr + x * x;
                let gr = (r * r - 1.0 + x * x) / den;
                let gi = (2.0 * x) / den;
                arc_pts.push(Pos2::new(c.x + gr * r_max, c.y - gi * r_max));
            }
            p.add(egui::Shape::line(arc_pts, grid_s));
        }

        // Plot reflection coefficient S_{col, col}
        let col = self.excited_col.min(m.num_ports.saturating_sub(1));
        let mut curve = Vec::with_capacity(m.freqs_hz.len());
        for fi in 0..m.freqs_hz.len() {
            let (re, im) = m.get(fi, col, col);
            let mag = (re * re + im * im).sqrt();
            let (re_c, im_c) = if mag > 1.05 {
                (re / mag * 1.05, im / mag * 1.05)
            } else {
                (re, im)
            };
            curve.push(Pos2::new(
                c.x + re_c as f32 * r_max,
                c.y - im_c as f32 * r_max,
            ));
        }
        if curve.len() >= 2 {
            p.add(egui::Shape::line(curve.clone(), Stroke::new(1.8, ACCENT)));
            p.circle_filled(curve[0], 3.0, OK);
            p.circle_filled(*curve.last().unwrap(), 3.0, Color32::WHITE);
        }

        // Hover impedance readout
        if let Some(hp) = resp.hover_pos()
            && !curve.is_empty()
        {
            let mut best_i = 0;
            let mut best_d = f32::INFINITY;
            for (i, &pt) in curve.iter().enumerate() {
                let d = pt.distance_sq(hp);
                if d < best_d {
                    best_d = d;
                    best_i = i;
                }
            }
            if best_d < 400.0 {
                let (gr, gi) = m.get(best_i, col, col);
                let dr = 1.0 - gr;
                let di = -gi;
                let den = (dr * dr + di * di).max(1e-12);
                let zr = ((1.0 + gr) * dr + gi * di) / den * m.r0;
                let zi = (gi * dr - (1.0 + gr) * di) / den * m.r0;
                p.circle_stroke(curve[best_i], 4.5, Stroke::new(1.5, Color32::WHITE));
                p.text(
                    Pos2::new(rect.center().x, rect.bottom() - 7.0),
                    egui::Align2::CENTER_CENTER,
                    format!("{:.2}G: Z={zr:.1}{zi:+.1}j", m.freqs_hz[best_i] * 1e-9),
                    egui::FontId::monospace(10.0),
                    TEXT,
                );
            }
        }
    }
}

/// 2D E-plane & H-plane polar far-field directivity plot (`dBi`).
pub fn farfield_polar_ui(ui: &mut egui::Ui, pattern: Option<&gpuems_gpu::FarFieldPattern>) {
    full_width_bar(ui, BG, Margin::symmetric(8, 3), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("FAR-FIELD (NF2FF)")
                    .color(ACCENT)
                    .family(egui::FontFamily::Name("bold".into()))
                    .small(),
            );
            if let Some(p) = pattern {
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "f = {:.3} GHz  |  Peak = {:.2} dBi  |  P_rad = {:.2e}",
                        p.freq_hz * 1e-9,
                        p.peak_dbi,
                        p.total_radiated_power,
                    ))
                    .color(OK)
                    .small(),
                );
            }
        });
    });

    Frame::new()
        .fill(BG_DARK)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            let Some(pat) = pattern else {
                let avail = ui.available_size().max(Vec2::splat(80.0));
                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "NO FAR-FIELD DATA YET — RUN A CPML SIMULATION (F5)",
                    egui::FontId::monospace(11.5),
                    TEXT_MUTED,
                );
                return;
            };

            let avail = ui.available_size().max(Vec2::new(220.0, 160.0));
            let e_cut = pat.e_plane_cut_dbi();
            let h_cut = pat.h_plane_cut_dbi();

            if avail.x < 420.0 && avail.y > avail.x {
                // Narrow tall window: stack E-plane and H-plane vertically so neither clips
                let half_h = ((avail.y - 8.0) * 0.5).max(120.0);
                ui.vertical(|ui| {
                    paint_polar_cut(
                        ui,
                        Vec2::new(avail.x, half_h),
                        "E-PLANE (PHI = 0 DEG)",
                        &e_cut,
                        pat.peak_dbi,
                        ACCENT,
                    );
                    ui.add_space(6.0);
                    paint_polar_cut(
                        ui,
                        Vec2::new(avail.x, half_h),
                        "H-PLANE (PHI = 90 DEG)",
                        &h_cut,
                        pat.peak_dbi,
                        Color32::from_rgb(0x4f, 0xc3, 0xf7),
                    );
                });
            } else {
                let half_w = ((avail.x - 12.0) * 0.5).max(110.0);
                ui.horizontal_top(|ui| {
                    paint_polar_cut(
                        ui,
                        Vec2::new(half_w, avail.y),
                        "E-PLANE (PHI = 0 DEG)",
                        &e_cut,
                        pat.peak_dbi,
                        ACCENT,
                    );
                    ui.add_space(8.0);
                    paint_polar_cut(
                        ui,
                        Vec2::new(half_w, avail.y),
                        "H-PLANE (PHI = 90 DEG)",
                        &h_cut,
                        pat.peak_dbi,
                        Color32::from_rgb(0x4f, 0xc3, 0xf7),
                    );
                });
            }
        });
}

fn paint_polar_cut(
    ui: &mut egui::Ui,
    size: Vec2,
    title: &str,
    cut: &[(f64, f64)],
    peak_dbi: f64,
    trace_color: Color32,
) {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.text(
        Pos2::new(rect.center().x, rect.top() + 10.0),
        egui::Align2::CENTER_CENTER,
        title,
        egui::FontId::monospace(10.5),
        trace_color,
    );

    // Reserve generous 32px horizontal / 26px vertical margins so 270° and 90° labels never clip or collide
    let max_rx = rect.width() * 0.5 - 32.0;
    let max_ry = (rect.height() - 34.0) * 0.5 - 18.0;
    let r_max = max_rx.min(max_ry).max(24.0);
    let c = Pos2::new(rect.center().x, rect.center().y + 8.0);
    let grid_s = Stroke::new(1.0, Color32::from_rgb(0x30, 0x30, 0x30));

    p.circle_filled(c, r_max, Color32::from_rgb(0x14, 0x14, 0x14));
    let db_top = (peak_dbi / 5.0).ceil() * 5.0;
    let db_span = 30.0;
    let db_floor = db_top - db_span;

    for ring in 1..=3 {
        let frac = ring as f32 / 3.0;
        let rad = r_max * frac;
        p.circle_stroke(c, rad, grid_s);
        let lbl_db = db_floor + db_span * frac as f64;
        p.text(
            Pos2::new(c.x + 3.0, c.y - rad + 2.0),
            egui::Align2::LEFT_TOP,
            format!("{lbl_db:.0}"),
            egui::FontId::monospace(9.0),
            TEXT_MUTED,
        );
    }

    for deg in (0..360).step_by(30) {
        let a = (deg as f32).to_radians();
        let dx = a.sin();
        let dy = -a.cos();
        p.line_segment([c, Pos2::new(c.x + dx * r_max, c.y + dy * r_max)], grid_s);
        if deg % 90 == 0 {
            let offset = if deg == 90 || deg == 270 { 16.0 } else { 11.0 };
            p.text(
                Pos2::new(c.x + dx * (r_max + offset), c.y + dy * (r_max + offset)),
                egui::Align2::CENTER_CENTER,
                format!("{deg}°"),
                egui::FontId::monospace(9.5),
                TEXT_MUTED,
            );
        }
    }

    let mut pts = Vec::with_capacity(cut.len());
    for &(theta, dbi) in cut {
        let norm = ((dbi - db_floor) / db_span).clamp(0.0, 1.0) as f32;
        let rad = norm * r_max;
        let a = theta as f32;
        pts.push(Pos2::new(c.x + a.sin() * rad, c.y - a.cos() * rad));
    }
    if pts.len() >= 2 {
        p.add(egui::Shape::line(
            pts.clone(),
            Stroke::new(2.0, trace_color),
        ));
    }

    // Interactive polar hover cursor readout
    if let Some(hp) = resp.hover_pos()
        && !cut.is_empty()
        && hp.distance(c) <= r_max + 20.0
    {
        let mut hover_ang = (hp.x - c.x).atan2(-(hp.y - c.y)) as f64;
        if hover_ang < 0.0 {
            hover_ang += std::f64::consts::TAU;
        }
        let mut best_i = 0usize;
        let mut best_da = f64::INFINITY;
        for (i, &(th, _)) in cut.iter().enumerate() {
            let mut t = th % std::f64::consts::TAU;
            if t < 0.0 {
                t += std::f64::consts::TAU;
            }
            let diff = (t - hover_ang)
                .abs()
                .min(std::f64::consts::TAU - (t - hover_ang).abs());
            if diff < best_da {
                best_da = diff;
                best_i = i;
            }
        }
        let (th, dbi) = cut[best_i];
        let a = th as f32;
        p.line_segment(
            [c, Pos2::new(c.x + a.sin() * r_max, c.y - a.cos() * r_max)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, 90)),
        );
        if let Some(&pt) = pts.get(best_i) {
            p.circle_filled(pt, 3.5, Color32::WHITE);
        }
        let deg = th.to_degrees().rem_euclid(360.0);
        p.text(
            Pos2::new(rect.left() + 6.0, rect.bottom() - 6.0),
            egui::Align2::LEFT_BOTTOM,
            format!("theta={deg:.0}°  D={dbi:+.2} dBi"),
            egui::FontId::monospace(9.5),
            TEXT,
        );
    }
}
