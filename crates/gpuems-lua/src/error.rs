use gpuems_core::CoreError;
use thiserror::Error;

/// Error returned while evaluating a Luau simulation script.
#[derive(Debug, Error)]
pub enum ScriptError {
    #[error("Luau error{}: {message}", line.map(|l| format!(" (line {l})")).unwrap_or_default())]
    Luau {
        line: Option<usize>,
        message: String,
    },

    #[error("scene error: {0}")]
    Scene(#[from] CoreError),
}

impl ScriptError {
    pub fn from_mlua(err: mlua::Error) -> Self {
        let message = err.to_string();
        let line = extract_line_number(&message);
        Self::Luau { line, message }
    }

    pub fn line(&self) -> Option<usize> {
        match self {
            Self::Luau { line, .. } => *line,
            Self::Scene(_) => None,
        }
    }
}

/// Extract line number from Luau error formats such as:
/// - `[string "scene.luau"]:12: ...`
/// - `syntax error: scene.luau:12: ...`
fn extract_line_number(msg: &str) -> Option<usize> {
    if let Some(idx) = msg.find("]:") {
        let after = &msg[idx + 2..];
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(line) = digits.parse::<usize>() {
            return Some(line);
        }
    }
    // Fallback: look for `:<digits>:` pattern in the first line.
    let first_line = msg.lines().next().unwrap_or(msg);
    let bytes = first_line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b':' {
            let rest = &first_line[i + 1..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty()
                && rest[digits.len()..].starts_with(':')
                && let Ok(line) = digits.parse::<usize>()
            {
                return Some(line);
            }
        }
    }
    None
}
