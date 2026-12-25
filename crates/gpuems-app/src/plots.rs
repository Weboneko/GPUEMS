use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Stroke, Vec2,
};
use gpuems_openems::SParamMatrix;

use crate::theme::{ACCENT, BG, BG_DARK, BORDER, OK, TEXT, TEXT_MUTED};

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

/// Interactive Cartesian S-Parameter dB + Smith Chart viewer (reused by 3D EM & Schematic Fast Preview).
pub struct SParamPlotView {
    pub excited_col: usize,
    pub min_db: f32,
    pub max_db: f32,
    pub show_smith: bool,
    pub max_traces: usize,
}

impl Default for SParamPlotView {
    fn default() -> Self {
        Self {
            excited_col: 0,
            min_db: -50.0,
            max_db: 0.0,
            show_smith: true,
            max_traces: 8,
        }
    }
}

impl SParamPlotView {
    pub fn ui(&mut self, ui: &mut egui::Ui, matrix: Option<&SParamMatrix>, title: &str) {
        self.ui_with_baseline(ui, matrix, None, title);
    }

    /// Render S-Parameters + Smith Chart with an optional Baseline overlay (drawn as dashed muted gray).
    pub fn ui_with_baseline(
        &mut self,
        ui: &mut egui::Ui,
        matrix: Option<&SParamMatrix>,
        baseline: Option<&SParamMatrix>,
        title: &str,
    ) {
        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(title).color(ACCENT));
                    if let Some(m) = matrix {
                        ui.separator();
                        ui.label(
                            RichText::new(format!(
                                "{} ports | {:.2}-{:.2} GHz ({} pts)",
                                m.num_ports,
                                m.freqs_hz.first().copied().unwrap_or(0.0) * 1e-9,
                                m.freqs_hz.last().copied().unwrap_or(0.0) * 1e-9,
                                m.freqs_hz.len(),
                            ))
                            .color(TEXT_MUTED)
                            .small(),
                        );
                        if baseline.is_some() {
                            ui.separator();
                            ui.label(
                                RichText::new("SOLID = SELECTED  |  DASHED = BASELINE")
                                    .color(TEXT_MUTED)
                                    .small(),
                            );
                        }
                        if m.num_ports > 1 {
                            ui.separator();
                            let col = self.excited_col.min(m.num_ports - 1);
                            self.excited_col = col;
                            egui::ComboBox::from_id_salt(format!("sparam_col_{title}"))
                                .selected_text(format!("SRC P{}", col + 1))
                                .width(78.0)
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
                        ui.checkbox(&mut self.show_smith, "SMITH");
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
                        "NO S-PARAMETERS YET — RUN A SIMULATION WITH LUMPED PORTS",
                        egui::FontId::monospace(12.0),
                        TEXT_MUTED,
                    );
                    return;
                };

                let avail = ui.available_size().max(Vec2::new(200.0, 140.0));
                if self.show_smith && avail.x > 460.0 {
                    let smith_w = (avail.x * 0.38).clamp(180.0, 340.0);
                    let cart_w = (avail.x - smith_w - 8.0).max(160.0);
                    ui.horizontal_top(|ui| {
                        self.paint_cartesian(ui, m, baseline, Vec2::new(cart_w, avail.y));
                        self.paint_smith(ui, m, baseline, Vec2::new(smith_w, avail.y));
                    });
                } else {
                    self.paint_cartesian(ui, m, baseline, avail);
                }
            });
    }

    fn paint_cartesian(
        &self,
        ui: &mut egui::Ui,
        m: &SParamMatrix,
        baseline: Option<&SParamMatrix>,
        size: Vec2,
    ) {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);

        let pad_l = 48.0;
        let pad_r = 12.0;
        let pad_t = 22.0;
        let pad_b = 26.0;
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
        let db_min = self.min_db as f64;
        let db_max = self.max_db as f64;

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
                egui::FontId::monospace(10.5),
                TEXT_MUTED,
            );
        }

        // Vertical frequency grid lines
        for step in 0..=5 {
            let frac = step as f32 / 5.0;
            let x = plot.left() + frac * plot.width();
            let f_ghz = (f0 + (f1 - f0) * frac as f64) * 1e-9;
            p.line_segment(
                [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
                grid_stroke,
            );
            p.text(
                Pos2::new(x, plot.bottom() + 4.0),
                egui::Align2::CENTER_TOP,
                format!("{f_ghz:.2}G"),
                egui::FontId::monospace(10.5),
                TEXT_MUTED,
            );
        }

        let col = self.excited_col.min(m.num_ports.saturating_sub(1));
        let trace_count = m.num_ports.min(self.max_traces);
        let mut legend_x = plot.left() + 4.0;

        // Optional dashed baseline overlay (behind active traces)
        if let Some(bm) = baseline
            && col < bm.num_ports
            && !bm.freqs_hz.is_empty()
        {
            let b_traces = bm.num_ports.min(self.max_traces);
            let base_stroke = Stroke::new(1.3, Color32::from_rgb(0x78, 0x78, 0x78));
            for row in 0..b_traces {
                let mut pts = Vec::with_capacity(bm.freqs_hz.len());
                for (fi, &f) in bm.freqs_hz.iter().enumerate() {
                    let db = bm.mag_db(fi, row, col).clamp(db_min, db_max);
                    let nx = ((f - f0) / (f1 - f0)) as f32;
                    let ny = ((db_max - db) / (db_max - db_min)) as f32;
                    pts.push(Pos2::new(
                        plot.left() + nx * plot.width(),
                        plot.top() + ny * plot.height(),
                    ));
                }
                paint_dashed_polyline(&p, &pts, base_stroke, 5.0, 4.0);
            }
        }

        for row in 0..trace_count {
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
            let lbl = format!("S{},{}", row + 1, col + 1);
            p.text(
                Pos2::new(legend_x, rect.top() + 10.0),
                egui::Align2::LEFT_CENTER,
                &lbl,
                egui::FontId::monospace(10.5),
                color,
            );
            legend_x += 46.0;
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
            let mut readout = format!("f={f_ghz:.3} GHz | S{},{}={s11_db:.1} dB", col + 1, col + 1);
            if let Some(bm) = baseline
                && col < bm.num_ports
                && fi < bm.freqs_hz.len()
            {
                let b_db = bm.mag_db(fi, col, col);
                readout.push_str(&format!(" (base {b_db:.1}, Δ{:+.1})", s11_db - b_db));
            } else if m.num_ports > 1 {
                let other = usize::from(col == 0);
                let s21_db = m.mag_db(fi, other, col);
                readout.push_str(&format!(" | S{},{}={s21_db:.1} dB", other + 1, col + 1));
            }
            p.text(
                Pos2::new(plot.right() - 4.0, rect.top() + 10.0),
                egui::Align2::RIGHT_CENTER,
                readout,
                egui::FontId::monospace(10.5),
                TEXT,
            );
        }
    }

    fn paint_smith(
        &self,
        ui: &mut egui::Ui,
        m: &SParamMatrix,
        baseline: Option<&SParamMatrix>,
        size: Vec2,
    ) {
        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::hover());
        let p = ui.painter().with_clip_rect(rect);

        let r_max = (rect.width().min(rect.height()) * 0.5 - 18.0).max(24.0);
        let c = rect.center() + Vec2::new(0.0, 4.0);

        p.text(
            Pos2::new(rect.left() + 4.0, rect.top() + 10.0),
            egui::Align2::LEFT_CENTER,
            format!("SMITH S{},{}", self.excited_col + 1, self.excited_col + 1),
            egui::FontId::monospace(10.5),
            ACCENT,
        );

        let grid_s = Stroke::new(1.0, Color32::from_rgb(0x30, 0x30, 0x30));
        // Outer unit circle + real axis
        p.circle_filled(c, r_max, Color32::from_rgb(0x14, 0x14, 0x14));
        p.circle_stroke(c, r_max, Stroke::new(1.0, BORDER));
        p.line_segment(
            [Pos2::new(c.x - r_max, c.y), Pos2::new(c.x + r_max, c.y)],
            grid_s,
        );

        // Constant-resistance circles: center (r/(1+r), 0), radius 1/(1+r)
        for &r in &[0.2f32, 0.5, 1.0, 2.0, 5.0] {
            let cx = c.x + (r / (1.0 + r)) * r_max;
            let rad = (1.0 / (1.0 + r)) * r_max;
            p.circle_stroke(Pos2::new(cx, c.y), rad, grid_s);
        }

        // Constant-reactance arcs: center (1, 1/x), radius |1/x|, clipped to unit circle
        for &x in &[-2.0f32, -1.0, -0.5, 0.5, 1.0, 2.0] {
            let mut arc_pts = Vec::with_capacity(40);
            for s in 0..=40 {
                let r = (s as f32 / 40.0).powi(2) * 20.0;
                // Gamma = (r + jx - 1) / (r + jx + 1)
                let dr = r + 1.0;
                let den = dr * dr + x * x;
                let gr = (r * r - 1.0 + x * x) / den;
                let gi = (2.0 * x) / den;
                arc_pts.push(Pos2::new(c.x + gr * r_max, c.y - gi * r_max));
            }
            p.add(egui::Shape::line(arc_pts, grid_s));
        }

        // Plot optional baseline Smith trajectory behind active curve
        let col = self.excited_col.min(m.num_ports.saturating_sub(1));
        if let Some(bm) = baseline
            && col < bm.num_ports
            && !bm.freqs_hz.is_empty()
        {
            let mut bcurve = Vec::with_capacity(bm.freqs_hz.len());
            for fi in 0..bm.freqs_hz.len() {
                let (re, im) = bm.get(fi, col, col);
                let mag = (re * re + im * im).sqrt();
                let (re_c, im_c) = if mag > 1.05 {
                    (re / mag * 1.05, im / mag * 1.05)
                } else {
                    (re, im)
                };
                bcurve.push(Pos2::new(
                    c.x + re_c as f32 * r_max,
                    c.y - im_c as f32 * r_max,
                ));
            }
            paint_dashed_polyline(
                &p,
                &bcurve,
                Stroke::new(1.3, Color32::from_rgb(0x78, 0x78, 0x78)),
                4.0,
                3.5,
            );
        }

        // Plot reflection coefficient S_{col, col}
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
                // z = (1 + Gamma) / (1 - Gamma)
                let dr = 1.0 - gr;
                let di = -gi;
                let den = (dr * dr + di * di).max(1e-12);
                let zr = ((1.0 + gr) * dr + gi * di) / den * m.r0;
                let zi = (gi * dr - (1.0 + gr) * di) / den * m.r0;
                p.circle_stroke(curve[best_i], 4.5, Stroke::new(1.5, Color32::WHITE));
                p.text(
                    Pos2::new(rect.center().x, rect.bottom() - 8.0),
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
    farfield_polar_ui_with_baseline(ui, pattern, None);
}

/// 2D E-plane & H-plane polar far-field directivity plot with optional Baseline dashed overlay.
pub fn farfield_polar_ui_with_baseline(
    ui: &mut egui::Ui,
    pattern: Option<&gpuems_gpu::FarFieldPattern>,
    baseline: Option<&gpuems_gpu::FarFieldPattern>,
) {
    Frame::new()
        .fill(BG)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("FAR-FIELD RADIATION PATTERN (NF2FF)").color(ACCENT));
                if let Some(p) = pattern {
                    ui.separator();
                    let delta = baseline
                        .map(|b| {
                            format!(
                                " (base {:.2}, Δ{:+.2} dBi)",
                                b.peak_dbi,
                                p.peak_dbi - b.peak_dbi
                            )
                        })
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!(
                            "f = {:.3} GHz | Peak = {:.2} dBi{delta} | P_rad = {:.3e}",
                            p.freq_hz * 1e-9,
                            p.peak_dbi,
                            p.total_radiated_power,
                        ))
                        .color(OK),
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
                    "NO FAR-FIELD DATA YET — RUN A CPML SIMULATION (WITH ems.nf2ff OR CLICK COMPUTE)",
                    egui::FontId::monospace(11.5),
                    TEXT_MUTED,
                );
                return;
            };

            let avail = ui.available_size().max(Vec2::new(260.0, 180.0));
            let half_w = ((avail.x - 10.0) * 0.5).max(120.0);
            let e_cut = pat.e_plane_cut_dbi();
            let h_cut = pat.h_plane_cut_dbi();
            let base_e = baseline.map(|b| b.e_plane_cut_dbi());
            let base_h = baseline.map(|b| b.h_plane_cut_dbi());
            let scale_peak = baseline
                .map_or(pat.peak_dbi, |b| pat.peak_dbi.max(b.peak_dbi));

            ui.horizontal_top(|ui| {
                paint_polar_cut(
                    ui,
                    Vec2::new(half_w, avail.y),
                    "E-PLANE (PHI = 0 DEG)",
                    &e_cut,
                    base_e.as_deref(),
                    scale_peak,
                    ACCENT,
                );
                paint_polar_cut(
                    ui,
                    Vec2::new(half_w, avail.y),
                    "H-PLANE (PHI = 90 DEG)",
                    &h_cut,
                    base_h.as_deref(),
                    scale_peak,
                    Color32::from_rgb(0x4f, 0xc3, 0xf7),
                );
            });
        });
}

fn paint_polar_cut(
    ui: &mut egui::Ui,
    size: Vec2,
    title: &str,
    cut: &[(f64, f64)],
    base_cut: Option<&[(f64, f64)]>,
    peak_dbi: f64,
    trace_color: Color32,
) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.text(
        Pos2::new(rect.center().x, rect.top() + 10.0),
        egui::Align2::CENTER_CENTER,
        title,
        egui::FontId::monospace(11.0),
        trace_color,
    );

    let r_max = (rect.width().min(rect.height() - 28.0) * 0.5 - 16.0).max(24.0);
    let c = Pos2::new(rect.center().x, rect.center().y + 10.0);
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
            egui::FontId::monospace(9.5),
            TEXT_MUTED,
        );
    }

    for deg in (0..360).step_by(30) {
        let a = (deg as f32).to_radians();
        let dx = a.sin();
        let dy = -a.cos();
        p.line_segment([c, Pos2::new(c.x + dx * r_max, c.y + dy * r_max)], grid_s);
        if deg % 90 == 0 {
            p.text(
                Pos2::new(c.x + dx * (r_max + 10.0), c.y + dy * (r_max + 10.0)),
                egui::Align2::CENTER_CENTER,
                format!("{deg}°"),
                egui::FontId::monospace(9.5),
                TEXT_MUTED,
            );
        }
    }

    if let Some(bc) = base_cut {
        let mut bpts = Vec::with_capacity(bc.len());
        for &(theta, dbi) in bc {
            let norm = ((dbi - db_floor) / db_span).clamp(0.0, 1.0) as f32;
            let rad = norm * r_max;
            let a = theta as f32;
            bpts.push(Pos2::new(c.x + a.sin() * rad, c.y - a.cos() * rad));
        }
        paint_dashed_polyline(
            &p,
            &bpts,
            Stroke::new(1.4, Color32::from_rgb(0x78, 0x78, 0x78)),
            4.5,
            3.5,
        );
    }

    let mut pts = Vec::with_capacity(cut.len());
    for &(theta, dbi) in cut {
        let norm = ((dbi - db_floor) / db_span).clamp(0.0, 1.0) as f32;
        let rad = norm * r_max;
        let a = theta as f32;
        pts.push(Pos2::new(c.x + a.sin() * rad, c.y - a.cos() * rad));
    }
    if pts.len() >= 2 {
        p.add(egui::Shape::line(pts, Stroke::new(2.0, trace_color)));
    }
}

/// Draw a dashed polyline using crisp 0px screen-space segments.
fn paint_dashed_polyline(
    painter: &egui::Painter,
    pts: &[Pos2],
    stroke: Stroke,
    dash_len: f32,
    gap_len: f32,
) {
    if pts.len() < 2 {
        return;
    }
    let period = (dash_len + gap_len).max(1.0);
    let mut dist = 0.0f32;
    for w in pts.windows(2) {
        let a = w[0];
        let b = w[1];
        let seg = b - a;
        let len = seg.length();
        if len < 1e-4 {
            continue;
        }
        let dir = seg / len;
        let mut pos = 0.0f32;
        while pos < len {
            let phase = dist % period;
            if phase < dash_len {
                let rem = (dash_len - phase).min(len - pos);
                let p0 = a + dir * pos;
                let p1 = a + dir * (pos + rem);
                painter.line_segment([p0, p1], stroke);
                pos += rem;
                dist += rem;
            } else {
                let skip = (period - phase).min(len - pos);
                pos += skip;
                dist += skip;
            }
        }
    }
}
