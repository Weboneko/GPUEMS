//! Crisp 2D vector preview renderer for built-in RF/antenna symbols and custom `*.part.json` footprints.

use std::collections::BTreeMap;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
use gpuems_qucs::{PartDefinition, Substrate, evaluate_part_2d};

use crate::theme::{ACCENT, ACCENT_DARK, BG_DARK, BG_ELEVATED, BORDER, OK, TEXT, TEXT_MUTED};

const COPPER: Color32 = ACCENT;
const COPPER_EDGE: Color32 = Color32::from_rgb(0xff, 0xd8, 0x99);
const PIN_COL: Color32 = Color32::from_rgb(0x80, 0xcb, 0xc4);
const SUB_BG: Color32 = Color32::from_rgb(0x1b, 0x2e, 0x20);

/// Render a sharp `0px` palette preview tile (`~86 x 58 px`) with a vector icon above its label.
/// Supports drag-to-place onto the schematic canvas as well as click-to-inspect / double-click drop.
pub fn palette_tile(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    draw_icon: impl FnOnce(&egui::Painter, Rect),
) -> egui::Response {
    let size = Vec2::new(86.0, 58.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
    if resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
    let p = ui.painter().with_clip_rect(rect);

    let is_lit = active || resp.dragged();
    let fill = if is_lit {
        ACCENT_DARK
    } else if resp.hovered() {
        Color32::from_rgb(0x2c, 0x2c, 0x2c)
    } else {
        BG_ELEVATED
    };
    let border = if is_lit || resp.hovered() {
        ACCENT
    } else {
        BORDER
    };

    p.rect_filled(rect, CornerRadius::ZERO, fill);
    p.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(if is_lit { 1.5 } else { 1.0 }, border),
        egui::StrokeKind::Inside,
    );

    let icon_rect = Rect::from_min_max(
        rect.min + Vec2::new(5.0, 4.0),
        Pos2::new(rect.right() - 5.0, rect.bottom() - 16.0),
    );
    draw_icon(&p, icon_rect);

    let text_col = if is_lit { ACCENT } else { TEXT };
    let display = if label.len() > 11 {
        &label[..11]
    } else {
        label
    };
    p.text(
        Pos2::new(rect.center().x, rect.bottom() - 8.0),
        egui::Align2::CENTER_CENTER,
        display,
        egui::FontId::monospace(9.5),
        text_col,
    );
    resp
}

/// Draw a built-in RF / antenna schematic or copper footprint symbol inside `rect`, rotated by `rot_deg`.
pub fn draw_builtin_symbol(p: &egui::Painter, rect: Rect, kind: &str, rot_deg: i32) {
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.45;
    let r = rot_deg.rem_euclid(360);

    // Map normalized local coordinates `[-1..1]` -> screen pixels with rotation
    let pt = |lx: f32, ly: f32| -> Pos2 {
        let (rx, ry) = match r {
            90 => (-ly, lx),
            180 => (-lx, -ly),
            270 => (ly, -lx),
            _ => (lx, ly),
        };
        Pos2::new(c.x + rx * s, c.y + ry * s)
    };
    let draw_rect = |x0: f32, y0: f32, x1: f32, y1: f32, fill: Color32| {
        let a = pt(x0, y0);
        let b = pt(x1, y1);
        let rr = Rect::from_two_pos(a, b);
        p.rect_filled(rr, CornerRadius::ZERO, fill);
        p.rect_stroke(
            rr,
            CornerRadius::ZERO,
            Stroke::new(0.8, COPPER_EDGE),
            egui::StrokeKind::Inside,
        );
    };
    let pin = |x: f32, y: f32| {
        p.circle_filled(pt(x, y), (s * 0.12).clamp(2.0, 3.5), PIN_COL);
    };

    match kind {
        "MLIN" => {
            draw_rect(-0.85, -0.25, 0.85, 0.25, COPPER);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
        }
        "MTEE" => {
            draw_rect(-0.85, -0.22, 0.85, 0.22, COPPER);
            draw_rect(-0.22, 0.0, 0.22, 0.85, COPPER);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
            pin(0.0, 0.9);
        }
        "MCROSS" => {
            draw_rect(-0.85, -0.20, 0.85, 0.20, COPPER);
            draw_rect(-0.20, -0.85, 0.20, 0.85, COPPER);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
            pin(0.0, -0.9);
            pin(0.0, 0.9);
        }
        "MBEND" => {
            draw_rect(-0.85, -0.25, 0.25, 0.25, COPPER);
            draw_rect(-0.25, -0.25, 0.25, 0.85, COPPER);
            pin(-0.9, 0.0);
            pin(0.0, 0.9);
        }
        "MMBEND" => {
            let poly = vec![
                pt(-0.85, -0.25),
                pt(-0.05, -0.25),
                pt(0.25, 0.05),
                pt(0.25, 0.85),
                pt(-0.25, 0.85),
                pt(-0.25, 0.25),
                pt(-0.85, 0.25),
            ];
            p.add(egui::Shape::convex_polygon(
                poly,
                COPPER,
                Stroke::new(0.8, COPPER_EDGE),
            ));
            pin(-0.9, 0.0);
            pin(0.0, 0.9);
        }
        "MSTEP" => {
            draw_rect(-0.85, -0.38, 0.0, 0.38, COPPER);
            draw_rect(0.0, -0.16, 0.85, 0.16, COPPER);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
        }
        "MCOUPLED" => {
            draw_rect(-0.85, -0.58, 0.85, -0.18, COPPER);
            draw_rect(-0.85, 0.18, 0.85, 0.58, COPPER);
            pin(-0.9, -0.38);
            pin(0.9, -0.38);
            pin(-0.9, 0.38);
            pin(0.9, 0.38);
        }
        "MGAP" => {
            draw_rect(-0.85, -0.24, -0.18, 0.24, COPPER);
            draw_rect(0.18, -0.24, 0.85, 0.24, COPPER);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
        }
        "MVIA" => {
            p.circle_filled(c, s * 0.52, COPPER);
            p.circle_filled(c, s * 0.24, BG_DARK);
            p.circle_stroke(c, s * 0.52, Stroke::new(1.0, COPPER_EDGE));
            pin(0.0, 0.0);
        }
        "MOPEN" => {
            draw_rect(-0.85, -0.24, 0.35, 0.24, COPPER);
            let st = Stroke::new(1.0, PIN_COL);
            p.line_segment([pt(0.55, -0.35), pt(0.55, 0.35)], st);
            p.line_segment([pt(0.75, -0.20), pt(0.75, 0.20)], st);
            pin(-0.9, 0.0);
        }
        "MPATCH" => {
            // Inset-fed rectangular microstrip patch antenna
            draw_rect(-0.92, -0.10, -0.05, 0.10, COPPER); // feed neck into inset
            draw_rect(-0.45, -0.78, 0.85, -0.22, COPPER); // upper wing
            draw_rect(-0.45, 0.22, 0.85, 0.78, COPPER); // lower wing
            draw_rect(-0.05, -0.78, 0.85, 0.78, COPPER); // main body behind inset
            pin(-0.95, 0.0);
        }
        "MDIPOLE" => {
            // Two printed dipole arms + center feed gap
            draw_rect(-0.92, -0.16, -0.14, 0.16, COPPER);
            draw_rect(0.14, -0.16, 0.92, 0.16, COPPER);
            pin(-0.14, 0.0);
            pin(0.14, 0.0);
        }
        "MSTUB" => {
            draw_rect(-0.88, -0.22, 0.68, 0.22, COPPER);
            p.circle_filled(pt(0.50, 0.0), (s * 0.15).clamp(2.0, 3.5), Color32::WHITE);
            pin(-0.92, 0.0);
        }
        "R" => {
            let st = Stroke::new(1.6, TEXT);
            let pts = [
                pt(-0.9, 0.0),
                pt(-0.55, 0.0),
                pt(-0.40, -0.35),
                pt(-0.20, 0.35),
                pt(0.0, -0.35),
                pt(0.20, 0.35),
                pt(0.40, -0.35),
                pt(0.55, 0.0),
                pt(0.9, 0.0),
            ];
            for w in pts.windows(2) {
                p.line_segment([w[0], w[1]], st);
            }
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
        }
        "L" => {
            let st = Stroke::new(1.6, TEXT);
            p.line_segment([pt(-0.9, 0.0), pt(-0.6, 0.0)], st);
            for k in 0..3 {
                let x0 = -0.6 + k as f32 * 0.4;
                let xm = x0 + 0.2;
                let x1 = x0 + 0.4;
                p.line_segment([pt(x0, 0.0), pt(xm, -0.38)], st);
                p.line_segment([pt(xm, -0.38), pt(x1, 0.0)], st);
            }
            p.line_segment([pt(0.6, 0.0), pt(0.9, 0.0)], st);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
        }
        "C" => {
            let st = Stroke::new(1.8, TEXT);
            p.line_segment([pt(-0.9, 0.0), pt(-0.18, 0.0)], st);
            p.line_segment([pt(-0.18, -0.52), pt(-0.18, 0.52)], st);
            p.line_segment([pt(0.18, -0.52), pt(0.18, 0.52)], st);
            p.line_segment([pt(0.18, 0.0), pt(0.9, 0.0)], st);
            pin(-0.9, 0.0);
            pin(0.9, 0.0);
        }
        "Pac" => {
            let poly = vec![pt(-0.65, 0.0), pt(0.0, -0.58), pt(0.65, 0.0), pt(0.0, 0.58)];
            p.add(egui::Shape::convex_polygon(
                poly,
                Color32::from_rgb(0x4a, 0x1d, 0x1d),
                Stroke::new(1.4, Color32::from_rgb(0xff, 0x52, 0x52)),
            ));
            p.text(
                c,
                egui::Align2::CENTER_CENTER,
                "P",
                egui::FontId::monospace((s * 0.65).clamp(8.5, 13.0)),
                TEXT,
            );
            pin(0.0, 0.0);
        }
        "GND" => {
            let st = Stroke::new(1.6, OK);
            p.line_segment([pt(0.0, -0.65), pt(0.0, 0.0)], st);
            p.line_segment([pt(-0.65, 0.0), pt(0.65, 0.0)], st);
            p.line_segment([pt(-0.42, 0.28), pt(0.42, 0.28)], st);
            p.line_segment([pt(-0.20, 0.56), pt(0.20, 0.56)], st);
            pin(0.0, -0.65);
        }
        _ => {
            draw_rect(-0.6, -0.4, 0.6, 0.4, TEXT_MUTED);
        }
    }
}

/// Render an auto-scaled miniature copper/3D footprint preview of any custom `*.part.json` definition!
pub fn draw_custom_part_preview(
    p: &egui::Painter,
    rect: Rect,
    def: &PartDefinition,
    overrides: &BTreeMap<String, f64>,
    sub: &Substrate,
    rot_deg: i32,
) {
    let eval = evaluate_part_2d(def, overrides, sub);

    // Compute rotated bounding box across all rects, vias, and pins
    let r = rot_deg.rem_euclid(360);
    let rot = |x: f64, y: f64| -> (f64, f64) {
        match r {
            90 => (-y, x),
            180 => (-x, -y),
            270 => (y, -x),
            _ => (x, y),
        }
    };

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut expand = |x: f64, y: f64| {
        let (rx, ry) = rot(x, y);
        min_x = min_x.min(rx);
        max_x = max_x.max(rx);
        min_y = min_y.min(ry);
        max_y = max_y.max(ry);
    };

    for &[x0, y0, x1, y1] in &eval.copper_rects {
        expand(x0, y0);
        expand(x1, y1);
    }
    for &(vx, vy, rad) in &eval.vias {
        expand(vx - rad, vy - rad);
        expand(vx + rad, vy + rad);
    }
    for &(px, py) in &eval.pins {
        expand(px, py);
    }
    if !min_x.is_finite() {
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "JSON",
            egui::FontId::monospace(10.0),
            TEXT_MUTED,
        );
        return;
    }

    let dx = (max_x - min_x).max(0.5);
    let dy = (max_y - min_y).max(0.5);
    let pad = 3.0;
    let scale = (((rect.width() - pad * 2.0) / dx as f32)
        .min((rect.height() - pad * 2.0) / dy as f32))
    .max(0.1);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let map = |x: f64, y: f64| -> Pos2 {
        let (rx, ry) = rot(x, y);
        Pos2::new(
            rect.center().x + ((rx - cx) as f32) * scale,
            rect.center().y - ((ry - cy) as f32) * scale,
        )
    };

    // Subtle substrate backdrop
    let sb = Rect::from_two_pos(
        map(min_x, max_y) - Vec2::splat(2.0),
        map(max_x, min_y) + Vec2::splat(2.0),
    )
    .intersect(rect);
    p.rect_filled(sb, CornerRadius::ZERO, SUB_BG);

    // Copper rects
    for &[x0, y0, x1, y1] in &eval.copper_rects {
        let rr = Rect::from_two_pos(map(x0, y0), map(x1, y1));
        p.rect_filled(rr, CornerRadius::ZERO, COPPER);
        p.rect_stroke(
            rr,
            CornerRadius::ZERO,
            Stroke::new(0.7, COPPER_EDGE),
            egui::StrokeKind::Inside,
        );
    }

    // Cutouts
    for &[x0, y0, x1, y1] in &eval.cutouts {
        let rr = Rect::from_two_pos(map(x0, y0), map(x1, y1));
        p.rect_filled(rr, CornerRadius::ZERO, SUB_BG);
    }

    // Vias
    for &(vx, vy, rad) in &eval.vias {
        p.circle_filled(
            map(vx, vy),
            (rad as f32 * scale).clamp(2.0, 5.0),
            Color32::WHITE,
        );
    }

    // Pins
    for &(px, py) in &eval.pins {
        p.circle_filled(map(px, py), 2.5, PIN_COL);
    }
}
