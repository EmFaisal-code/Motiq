use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::MediaError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticClipInfo {
    pub name: String,
    pub path: PathBuf,
    pub purpose: String,
}

fn run_ffmpeg(ffmpeg_bin: &str, args: &[&str]) -> Result<(), MediaError> {
    let output = crate::silent_command(ffmpeg_bin)
        .args(args)
        .output()
        .map_err(|source| MediaError::SpawnFailed {
            bin: ffmpeg_bin.to_string(),
            source,
        })?;
    if !output.status.success() {
        return Err(MediaError::CommandFailed {
            bin: ffmpeg_bin.to_string(),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    Ok(())
}

/// Generates deterministic synthetic clips for automated testing of Anime 2s/3s cadence,
/// hard scene cuts, 3D Game static HUD masking, and BT.709 color fidelity.
pub fn generate_test_suite(
    ffmpeg_bin: &str,
    out_dir: &Path,
) -> Result<Vec<SyntheticClipInfo>, MediaError> {
    fs::create_dir_all(out_dir)?;
    let mut clips = Vec::new();

    // 1. Anime 2s cadence + hard scene cuts at exact NTSC 24000/1001 fps with stereo audio
    let anime_path = out_dir.join("anime_2s_cuts_23976.mkv");
    let anime_str = anime_path.to_string_lossy().to_string();
    let anime_filter = concat!(
        "[0:v]fps=12000/1001,fps=24000/1001[a];",
        "[1:v]fps=12000/1001,fps=24000/1001[b];",
        "[a][b]concat=n=2:v=1:a=0,format=yuv420p[v]"
    );
    run_ffmpeg(
        ffmpeg_bin,
        &[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=24000/1001:duration=2",
            "-f",
            "lavfi",
            "-i",
            "smptehdbars=size=1280x720:rate=24000/1001:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-filter_complex",
            anime_filter,
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            &anime_str,
        ],
    )?;
    clips.push(SyntheticClipInfo {
        name: "anime_2s_cuts_23976.mkv".to_string(),
        path: anime_path,
        purpose: "NTSC 24000/1001fps, simulated anime on-2s cadence, hard scene cut at 2.0s, stereo audio".to_string(),
    });

    // 2. Game 3D 60fps high-motion + static HUD overlay boxes (top-left minimap + bottom health bar)
    let game_path = out_dir.join("game3d_hud_60fps.mkv");
    let game_str = game_path.to_string_lossy().to_string();
    let hud_filter = "drawbox=x=32:y=32:w=220:h=220:color=black@0.85:t=fill,drawbox=x=32:y=32:w=220:h=220:color=white:t=3,drawbox=x=440:y=636:w=400:h=44:color=0xC8371C@0.95:t=fill,format=yuv420p";
    run_ffmpeg(
        ffmpeg_bin,
        &[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=size=1280x720:rate=60:maxiter=64",
            "-t",
            "3",
            "-vf",
            hud_filter,
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            &game_str,
        ],
    )?;
    clips.push(SyntheticClipInfo {
        name: "game3d_hud_60fps.mkv".to_string(),
        path: game_path,
        purpose: "60fps high-motion background with fixed top-left minimap and bottom HUD bar for ROI mask tests".to_string(),
    });

    // 3. BT.709 color fidelity reference clip
    let color_path = out_dir.join("color_bt709_24fps.mkv");
    let color_str = color_path.to_string_lossy().to_string();
    run_ffmpeg(
        ffmpeg_bin,
        &[
            "-y",
            "-f",
            "lavfi",
            "-i",
            "smptehdbars=size=1280x720:rate=24:duration=2",
            "-vf",
            "format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            &color_str,
        ],
    )?;
    clips.push(SyntheticClipInfo {
        name: "color_bt709_24fps.mkv".to_string(),
        path: color_path,
        purpose: "24fps explicit BT.709 TV-range reference for color-shift regression checks".to_string(),
    });

    Ok(clips)
}
