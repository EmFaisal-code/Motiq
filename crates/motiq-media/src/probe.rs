use std::path::Path;

use motiq_core::{ColorMetadata, ColorRange, RationalFps};
use serde::{Deserialize, Serialize};

use crate::MediaError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedCodecs {
    pub hw_decode: Option<String>,
    pub fast_h264_encode: String,
    pub fast_hevc_encode: String,
    pub archival_10bit_encode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfmpegCapabilities {
    pub ffmpeg_version: String,
    pub ffprobe_version: String,
    pub hwaccels: Vec<String>,
    pub hw_encoders: Vec<String>,
    pub sw_encoders: Vec<String>,
    pub recommended: RecommendedCodecs,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: String,
    pub format_name: String,
    pub duration_sec: Option<f64>,
    pub width: u32,
    pub height: u32,
    pub codec_name: String,
    pub r_frame_rate: RationalFps,
    pub avg_frame_rate: Option<RationalFps>,
    pub is_vfr: bool,
    pub estimated_frames: Option<u64>,
    pub color: ColorMetadata,
    pub audio_streams: usize,
    pub subtitle_streams: usize,
    pub attachment_streams: usize,
}

fn run_capture(bin: &str, args: &[&str]) -> Result<String, MediaError> {
    let output = crate::silent_command(bin)
        .args(args)
        .output()
        .map_err(|source| MediaError::SpawnFailed {
            bin: bin.to_string(),
            source,
        })?;
    if !output.status.success() {
        return Err(MediaError::CommandFailed {
            bin: bin.to_string(),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

pub fn probe_ffmpeg(
    ffmpeg_bin: &str,
    ffprobe_bin: &str,
    preferred_vendor_hint: Option<&str>,
) -> Result<FfmpegCapabilities, MediaError> {
    let ffmpeg_ver_raw = run_capture(ffmpeg_bin, &["-version"])?;
    let ffmpeg_version = ffmpeg_ver_raw.lines().next().unwrap_or("unknown").trim().to_string();

    let ffprobe_ver_raw = run_capture(ffprobe_bin, &["-version"])?;
    let ffprobe_version = ffprobe_ver_raw.lines().next().unwrap_or("unknown").trim().to_string();

    let hwaccels_raw = run_capture(ffmpeg_bin, &["-hide_banner", "-hwaccels"])?;
    let hwaccels: Vec<String> = hwaccels_raw
        .lines()
        .skip(1)
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    let encoders_raw = run_capture(ffmpeg_bin, &["-hide_banner", "-encoders"])?;
    let hw_targets = [
        "h264_amf",
        "hevc_amf",
        "av1_amf",
        "h264_nvenc",
        "hevc_nvenc",
        "av1_nvenc",
        "h264_qsv",
        "hevc_qsv",
        "av1_qsv",
    ];
    let sw_targets = ["libx264", "libx265", "libsvtav1", "prores_ks", "ffv1"];

    let mut hw_encoders = Vec::new();
    let mut sw_encoders = Vec::new();
    for line in encoders_raw.lines() {
        let mut parts = line.split_whitespace();
        let _flags = parts.next();
        if let Some(name) = parts.next() {
            if hw_targets.contains(&name) {
                hw_encoders.push(name.to_string());
            } else if sw_targets.contains(&name) {
                sw_encoders.push(name.to_string());
            }
        }
    }

    let vendor = preferred_vendor_hint.unwrap_or("").to_ascii_lowercase();
    let has_hw = |name: &str| hw_encoders.iter().any(|e| e == name);
    let has_sw = |name: &str| sw_encoders.iter().any(|e| e == name);
    let has_accel = |name: &str| hwaccels.iter().any(|a| a == name);

    let (hw_decode, fast_h264_encode, fast_hevc_encode) = if vendor.contains("nvidia") {
        (
            has_accel("cuda").then(|| "cuda".to_string()).or_else(|| has_accel("d3d11va").then(|| "d3d11va".to_string())),
            if has_hw("h264_nvenc") { "h264_nvenc" } else { "libx264" }.to_string(),
            if has_hw("hevc_nvenc") { "hevc_nvenc" } else { "libx265" }.to_string(),
        )
    } else if vendor.contains("amd") || vendor.contains("radeon") {
        (
            has_accel("d3d11va").then(|| "d3d11va".to_string()),
            if has_hw("h264_amf") { "h264_amf" } else { "libx264" }.to_string(),
            if has_hw("hevc_amf") { "hevc_amf" } else { "libx265" }.to_string(),
        )
    } else if vendor.contains("intel") {
        (
            has_accel("d3d11va").then(|| "d3d11va".to_string()).or_else(|| has_accel("qsv").then(|| "qsv".to_string())),
            if has_hw("h264_qsv") { "h264_qsv" } else { "libx264" }.to_string(),
            if has_hw("hevc_qsv") { "hevc_qsv" } else { "libx265" }.to_string(),
        )
    } else {
        (
            has_accel("d3d11va").then(|| "d3d11va".to_string()),
            "libx264".to_string(),
            "libx265".to_string(),
        )
    };

    let archival_10bit_encode = if has_sw("libx265") {
        "libx265".to_string()
    } else if has_sw("libsvtav1") {
        "libsvtav1".to_string()
    } else {
        fast_hevc_encode.clone()
    };

    Ok(FfmpegCapabilities {
        ffmpeg_version,
        ffprobe_version,
        hwaccels,
        hw_encoders,
        sw_encoders,
        recommended: RecommendedCodecs {
            hw_decode,
            fast_h264_encode,
            fast_hevc_encode,
            archival_10bit_encode,
        },
    })
}

#[derive(Deserialize)]
struct FfprobeRoot {
    format: Option<FfprobeFormat>,
    streams: Vec<FfprobeStream>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    format_name: Option<String>,
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    pix_fmt: Option<String>,
    bits_per_raw_sample: Option<String>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    nb_frames: Option<String>,
    color_space: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    color_range: Option<String>,
}

fn infer_bit_depth(pix_fmt: &str, bits_per_raw_sample: Option<&str>) -> u8 {
    if let Some(b) = bits_per_raw_sample.and_then(|v| v.parse::<u8>().ok()) {
        if b > 0 {
            return b;
        }
    }
    if pix_fmt.contains("12le") || pix_fmt.contains("12be") || pix_fmt.contains("p12") {
        12
    } else if pix_fmt.contains("10le") || pix_fmt.contains("10be") || pix_fmt.contains("p10") {
        10
    } else if pix_fmt.contains("16le") || pix_fmt.contains("16be") || pix_fmt.contains("48le") {
        16
    } else {
        8
    }
}

pub fn probe_media(ffprobe_bin: &str, path: &Path) -> Result<MediaInfo, MediaError> {
    let path_str = path.to_string_lossy().to_string();
    let json_raw = run_capture(
        ffprobe_bin,
        &[
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            &path_str,
        ],
    )?;

    let root: FfprobeRoot =
        serde_json::from_str(&json_raw).map_err(|e| MediaError::ProbeParse(e.to_string()))?;

    let mut video_stream = None;
    let mut audio_streams = 0;
    let mut subtitle_streams = 0;
    let mut attachment_streams = 0;

    for stream in root.streams {
        match stream.codec_type.as_deref() {
            Some("video") if video_stream.is_none() => video_stream = Some(stream),
            Some("audio") => audio_streams += 1,
            Some("subtitle") => subtitle_streams += 1,
            Some("attachment") => attachment_streams += 1,
            _ => {}
        }
    }

    let video = video_stream.ok_or_else(|| MediaError::NoVideoStream(path_str.clone()))?;
    let r_frame_rate: RationalFps = video
        .r_frame_rate
        .as_deref()
        .unwrap_or("24/1")
        .parse()?;

    let avg_frame_rate = video
        .avg_frame_rate
        .as_deref()
        .filter(|s| *s != "0/0")
        .and_then(|s| s.parse::<RationalFps>().ok());

    let is_vfr = avg_frame_rate
        .map(|avg| (avg.as_f64() - r_frame_rate.as_f64()).abs() > 0.15)
        .unwrap_or(false);

    let duration_sec = root
        .format
        .as_ref()
        .and_then(|f| f.duration.as_deref())
        .and_then(|d| d.parse::<f64>().ok());

    let estimated_frames = video
        .nb_frames
        .as_deref()
        .and_then(|n| n.parse::<u64>().ok())
        .or_else(|| duration_sec.map(|dur| (dur * r_frame_rate.as_f64()).round() as u64));

    let pix_fmt = video.pix_fmt.unwrap_or_else(|| "yuv420p".to_string());
    let bit_depth = infer_bit_depth(&pix_fmt, video.bits_per_raw_sample.as_deref());

    let color = ColorMetadata {
        pixel_format: pix_fmt,
        bit_depth,
        color_space: video.color_space,
        color_transfer: video.color_transfer,
        color_primaries: video.color_primaries,
        color_range: ColorRange::from_ffprobe(video.color_range.as_deref()),
        mastering_display: None,
        content_light_level: None,
    };

    Ok(MediaInfo {
        path: path_str,
        format_name: root
            .format
            .and_then(|f| f.format_name)
            .unwrap_or_else(|| "unknown".to_string()),
        duration_sec,
        width: video.width.unwrap_or(0),
        height: video.height.unwrap_or(0),
        codec_name: video.codec_name.unwrap_or_else(|| "unknown".to_string()),
        r_frame_rate,
        avg_frame_rate,
        is_vfr,
        estimated_frames,
        color,
        audio_streams,
        subtitle_streams,
        attachment_streams,
    })
}
