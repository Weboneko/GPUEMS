use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use gpuems_core::OpenEmsConfig;

use crate::error::{OpenEmsError, OpenEmsResult};

/// Locate an external OpenEMS CLI binary (`openEMS` or `nf2ff`) without linking GPL libraries.
pub fn find_binary(override_path: Option<&str>, tool_name: &str) -> Option<PathBuf> {
    if let Some(p) = override_path
        && !p.trim().is_empty()
    {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }

    // Check PATH
    let exe_name = if cfg!(windows) && !tool_name.ends_with(".exe") {
        format!("{tool_name}.exe")
    } else {
        tool_name.to_string()
    };

    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join(&exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    // Common install locations
    let common: &[&str] = if cfg!(windows) {
        &[r"C:\openEMS", r"C:\Program Files\openEMS"]
    } else {
        &["/usr/local/bin", "/usr/bin", "/opt/openEMS/bin"]
    };
    for dir in common {
        let cand = Path::new(dir).join(&exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }

    None
}

/// Invoke external `openEMS` CLI on a CSX XML file and stream stdout/stderr lines to `on_log`.
pub fn run_openems_cli(
    xml_path: &Path,
    config: &OpenEmsConfig,
    mut on_log: impl FnMut(String),
) -> OpenEmsResult<()> {
    let bin = find_binary(config.openems_bin.as_deref(), "openEMS").ok_or_else(|| {
        OpenEmsError::BinaryNotFound {
            tool: "openEMS".into(),
        }
    })?;

    let mut child = Command::new(&bin)
        .arg(xml_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            on_log(line);
        }
    }
    if let Some(stderr) = child.stderr.take() {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            on_log(format!("[stderr] {line}"));
        }
    }

    let status = child.wait()?;
    if !status.success() {
        return Err(OpenEmsError::ProcessFailed {
            tool: "openEMS".into(),
            code: status.code(),
        });
    }
    Ok(())
}
