pub mod pipe;
pub mod probe;
pub mod synthetic;
pub mod traits;

pub use pipe::{
    EncodeOptions, FfmpegPipeDecoder, FfmpegPipeEncoder, remux_with_source_tracks,
    resolve_effective_color,
};
pub use probe::{
    FfmpegCapabilities, MediaInfo, RecommendedCodecs, probe_ffmpeg, probe_media,
};
pub use synthetic::{SyntheticClipInfo, generate_test_suite};
pub use traits::{VideoDecoder, VideoEncoder};

/// Resolves a companion media CLI binary (`ffmpeg` or `ffprobe`), preferring a bundled
/// executable next to the running Motiq binary (`<exe_dir>/`, `<exe_dir>/ffmpeg/`,
/// `<exe_dir>/ffmpeg/bin/`, or `<exe_dir>/bin/`) before falling back to system `PATH`.
pub fn resolve_tool_bin(tool_name: &str) -> String {
    let file_name = if cfg!(windows) && !tool_name.to_ascii_lowercase().ends_with(".exe") {
        format!("{tool_name}.exe")
    } else {
        tool_name.to_string()
    };

    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            let Some(dir) = cur else { break };
            for rel in ["", "ffmpeg", "ffmpeg/bin", "bin"] {
                let candidate = if rel.is_empty() {
                    dir.join(&file_name)
                } else {
                    dir.join(rel).join(&file_name)
                };
                if candidate.is_file() {
                    return candidate.to_string_lossy().to_string();
                }
            }
            cur = dir.parent();
        }
    }

    tool_name.to_string()
}

pub fn resolve_ffmpeg_bin() -> String {
    resolve_tool_bin("ffmpeg")
}

pub fn resolve_ffprobe_bin() -> String {
    resolve_tool_bin("ffprobe")
}

/// Builds a subprocess `Command` that does not flash a visible console window
/// when launched from a Windows GUI (`windows_subsystem = "windows"`) process.
pub fn silent_command(bin: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(bin);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("failed to spawn {bin}: {source}")]
    SpawnFailed {
        bin: String,
        #[source]
        source: std::io::Error,
    },
    #[error("{bin} exited with status {code:?}: {stderr}")]
    CommandFailed {
        bin: String,
        code: Option<i32>,
        stderr: String,
    },
    #[error("failed to parse ffprobe JSON: {0}")]
    ProbeParse(String),
    #[error("no video stream found in {0}")]
    NoVideoStream(String),
    #[error("core error: {0}")]
    Core(#[from] motiq_core::CoreError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_tool_bin_returns_name_for_missing_binary() {
        let name = "motiq_nonexistent_test_bin_xyz";
        assert_eq!(resolve_tool_bin(name), name);
    }
}
