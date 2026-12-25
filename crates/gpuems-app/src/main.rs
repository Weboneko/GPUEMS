//! GPUEMS desktop application (`wgpu` + `egui`).

mod app;
mod console;
mod editor;
mod part_preview;
mod plots;
mod preview_worker;
mod projects_ui;
mod schematic_ui;
mod synth_ui;
mod synth_worker;
mod theme;
mod viewport;
mod viewport3d;
mod worker;
mod workspace;

use eframe::egui;
use eframe::egui_wgpu::{self, SurfaceConfig, WgpuSetup, WgpuSetupCreateNew, wgpu};

fn main() -> eframe::Result<()> {
    let mut create_new = WgpuSetupCreateNew::without_display_handle();
    create_new.power_preference = wgpu::PowerPreference::HighPerformance;

    let wgpu_options = egui_wgpu::WgpuConfiguration {
        surface: SurfaceConfig {
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: Some(2),
        },
        wgpu_setup: WgpuSetup::CreateNew(create_new),
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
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
