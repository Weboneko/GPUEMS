//! GPUEMS desktop application (`wgpu` + `egui`).

mod app;
mod console;
mod editor;
mod part_preview;
mod plots;
mod preview_worker;
mod projects_ui;
mod schematic_ui;
mod theme;
mod viewport;
mod viewport3d;
mod worker;
mod workspace;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("GPUEMS — Portable GPU FDTD Simulator")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "GPUEMS",
        options,
        Box::new(|cc| Ok(Box::new(app::GpuemsApp::new(cc)))),
    )
}
