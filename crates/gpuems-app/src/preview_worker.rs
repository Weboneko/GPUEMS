//! Lightweight background Luau evaluator for smooth, non-blocking live 3D geometry pre-renders.
//!
//! Runs strictly `eval_scene_named` (1–5 ms, zero 3D voxelization or GPU allocation), coalescing
//! rapid typing bursts so only the latest edit is evaluated and streamed back to `Viewport3D`.

use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use eframe::egui;
use gpuems_core::SceneSpec;
use gpuems_lua::eval_scene_named;

pub struct PreviewRequest {
    pub generation: u64,
    pub source: String,
    pub label: String,
}

pub struct PreviewOutcome {
    pub generation: u64,
    pub result: Result<Box<SceneSpec>, (Option<usize>, String)>,
}

enum PreviewCmd {
    Eval(PreviewRequest),
    Shutdown,
}

pub struct PreviewWorker {
    tx: Sender<PreviewCmd>,
    rx: Receiver<PreviewOutcome>,
    handle: Option<JoinHandle<()>>,
}

impl PreviewWorker {
    pub fn spawn(ctx: Option<egui::Context>) -> Self {
        let (tx, cmd_rx) = mpsc::channel::<PreviewCmd>();
        let (out_tx, rx) = mpsc::channel::<PreviewOutcome>();

        let handle = thread::Builder::new()
            .name("gpuems-preview".into())
            .spawn(move || preview_loop(cmd_rx, out_tx, ctx))
            .expect("failed to spawn preview worker thread");

        Self {
            tx,
            rx,
            handle: Some(handle),
        }
    }

    pub fn request(&self, generation: u64, source: String, label: String) {
        let _ = self.tx.send(PreviewCmd::Eval(PreviewRequest {
            generation,
            source,
            label,
        }));
    }

    pub fn try_recv(&self) -> Option<PreviewOutcome> {
        self.rx.try_recv().ok()
    }
}

impl Drop for PreviewWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(PreviewCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn preview_loop(
    cmd_rx: Receiver<PreviewCmd>,
    out_tx: Sender<PreviewOutcome>,
    ctx: Option<egui::Context>,
) {
    while let Ok(first) = cmd_rx.recv() {
        let mut latest = match first {
            PreviewCmd::Shutdown => break,
            PreviewCmd::Eval(req) => req,
        };

        // Drain any queued older typing edits so only the freshest script is evaluated.
        while let Ok(next) = cmd_rx.try_recv() {
            match next {
                PreviewCmd::Shutdown => return,
                PreviewCmd::Eval(req) => latest = req,
            }
        }

        let result = match eval_scene_named(&latest.source, &latest.label) {
            Ok(eval) => Ok(Box::new(eval.scene)),
            Err(err) => Err((err.line(), err.to_string())),
        };

        if out_tx
            .send(PreviewOutcome {
                generation: latest.generation,
                result,
            })
            .is_err()
        {
            break;
        }
        if let Some(c) = &ctx {
            c.request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn preview_worker_evaluates_valid_and_reports_syntax_errors() {
        let worker = PreviewWorker::spawn(None);

        let valid = r#"
ems.uniform_grid({ nx = 24, ny = 24, nz = 24, dx = 1e-3 })
ems.material("copper", { pec = true })
ems.box("copper", { start = { 0, 0, 0 }, stop = { 5e-3, 5e-3, 1e-3 }, priority = 10 })
"#;
        worker.request(1, valid.into(), "test.luau".into());
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut got_ok = false;
        while Instant::now() < deadline {
            if let Some(out) = worker.try_recv() {
                assert_eq!(out.generation, 1);
                let scene = out.result.expect("valid Luau should parse");
                assert_eq!(scene.primitives.len(), 1);
                got_ok = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(got_ok, "timed out waiting for valid preview");

        worker.request(2, "local a = 1\nlocal b = @@@\n".into(), "bad.luau".into());
        let deadline2 = Instant::now() + Duration::from_secs(3);
        let mut got_err = false;
        while Instant::now() < deadline2 {
            if let Some(out) = worker.try_recv() {
                assert_eq!(out.generation, 2);
                let (line, _msg) = out.result.expect_err("syntax error expected");
                assert_eq!(line, Some(2));
                got_err = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(got_err, "timed out waiting for error preview");
    }
}
