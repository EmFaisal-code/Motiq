use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::thread::{self, JoinHandle};

use motiq_core::{
    AudioMode, ColorMetadata, ColorProfileOverride, ColorRange, EncodeSpeedPreset, FrameDescriptor,
    OutputGeometryConfig, PixelFormat, PooledFrame, RateControlMode, RationalFps,
};

use crate::{MediaError, MediaInfo, VideoDecoder, VideoEncoder};

fn map_ffmpeg_color_matrix(cs: Option<&str>) -> &'static str {
    match cs.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("bt709") => "bt709",
        Some("bt2020nc" | "bt2020ncl" | "bt2020c" | "bt2020") => "bt2020",
        Some("smpte170m" | "bt470bg" | "fcc") => "bt601",
        _ => "bt709",
    }
}

pub fn resolve_effective_color(
    source: &ColorMetadata,
    override_mode: ColorProfileOverride,
    force_10bit: bool,
) -> ColorMetadata {
    let mut out = source.clone();
    if force_10bit && out.bit_depth < 10 {
        out.bit_depth = 10;
    }
    match override_mode {
        ColorProfileOverride::Auto => out,
        ColorProfileOverride::Rec709 => {
            out.color_space = Some("bt709".to_string());
            out.color_transfer = Some("bt709".to_string());
            out.color_primaries = Some("bt709".to_string());
            if out.color_range == ColorRange::Unknown {
                out.color_range = ColorRange::Limited;
            }
            out
        }
        ColorProfileOverride::Hdr10Pq => {
            out.bit_depth = out.bit_depth.max(10);
            out.color_space = Some("bt2020nc".to_string());
            out.color_transfer = Some("smpte2084".to_string());
            out.color_primaries = Some("bt2020".to_string());
            out.color_range = ColorRange::Limited;
            out
        }
        ColorProfileOverride::Hlg => {
            out.bit_depth = out.bit_depth.max(10);
            out.color_space = Some("bt2020nc".to_string());
            out.color_transfer = Some("arib-std-b67".to_string());
            out.color_primaries = Some("bt2020".to_string());
            out.color_range = ColorRange::Limited;
            out
        }
    }
}

fn spawn_stderr_collector(stderr: impl Read + Send + 'static) -> JoinHandle<String> {
    thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut buf = String::new();
        let _ = reader.read_to_string(&mut buf);
        buf
    })
}

pub struct FfmpegPipeDecoder {
    child: Child,
    stdout: BufReader<ChildStdout>,
    stderr_handle: Option<JoinHandle<String>>,
    descriptor: FrameDescriptor,
    frame_index: u64,
    frame_duration_us: f64,
}

impl FfmpegPipeDecoder {
    pub fn open(
        ffmpeg_bin: &str,
        input_path: &Path,
        media: &MediaInfo,
        hw_decode: Option<&str>,
        pixel_format: PixelFormat,
        crop_x: u32,
        crop_y: u32,
    ) -> Result<Self, MediaError> {
        let eff_w = media
            .width
            .saturating_sub(crop_x.saturating_mul(2))
            .max(16)
            & !1;
        let eff_h = media
            .height
            .saturating_sub(crop_y.saturating_mul(2))
            .max(16)
            & !1;

        let descriptor = FrameDescriptor {
            width: eff_w,
            height: eff_h,
            format: pixel_format,
        };

        let mut cmd = crate::silent_command(ffmpeg_bin);
        cmd.args(["-v", "error", "-nostdin", "-threads", "0"]);

        let codec_lc = media.codec_name.to_ascii_lowercase();
        let hw_codec_supported = matches!(
            codec_lc.as_str(),
            "h264" | "hevc" | "av1" | "vp9" | "mpeg2video" | "vc1"
        );
        if hw_codec_supported {
            if let Some(hw) = hw_decode {
                if !hw.is_empty() && hw != "software" {
                    cmd.args(["-hwaccel", hw]);
                }
            }
        }

        cmd.arg("-i").arg(input_path);
        cmd.args(["-map", "0:v:0"]);

        let mut filters = Vec::new();
        if media.is_vfr {
            filters.push(format!("fps={}", media.r_frame_rate.ffmpeg_string()));
        }
        if crop_x > 0 || crop_y > 0 {
            filters.push(format!("crop={eff_w}:{eff_h}:{crop_x}:{crop_y}"));
        }

        let in_matrix = map_ffmpeg_color_matrix(media.color.color_space.as_deref());
        let in_range = match media.color.color_range {
            ColorRange::Full => "pc",
            ColorRange::Limited | ColorRange::Unknown => "tv",
        };
        filters.push(format!(
            "scale=in_color_matrix={in_matrix}:in_range={in_range}:out_range=full:flags=bicubic,format={}",
            pixel_format.ffmpeg_pix_fmt()
        ));

        cmd.args(["-vf", &filters.join(",")]);
        cmd.args([
            "-f",
            "rawvideo",
            "-pix_fmt",
            pixel_format.ffmpeg_pix_fmt(),
            "pipe:1",
        ]);

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|source| MediaError::SpawnFailed {
            bin: ffmpeg_bin.to_string(),
            source,
        })?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| MediaError::Io(std::io::Error::other("missing ffmpeg stdout pipe")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| MediaError::Io(std::io::Error::other("missing ffmpeg stderr pipe")))?;

        let frame_duration_us = 1_000_000.0 / media.r_frame_rate.as_f64();

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(4 * 1024 * 1024, stdout),
            stderr_handle: Some(spawn_stderr_collector(stderr)),
            descriptor,
            frame_index: 0,
            frame_duration_us,
        })
    }

    pub fn close(mut self) -> Result<(), MediaError> {
        let status = self.child.wait()?;
        let stderr = self
            .stderr_handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(MediaError::CommandFailed {
                bin: "ffmpeg (decode)".to_string(),
                code: status.code(),
                stderr: stderr.trim().to_string(),
            });
        }
        Ok(())
    }
}

impl VideoDecoder for FfmpegPipeDecoder {
    fn descriptor(&self) -> FrameDescriptor {
        self.descriptor
    }

    fn read_next_frame(&mut self, dst: &mut PooledFrame) -> Result<bool, MediaError> {
        let buf = dst.as_mut_slice();
        let mut total = 0;
        while total < buf.len() {
            let n = self.stdout.read(&mut buf[total..])?;
            if n == 0 {
                if total == 0 {
                    return Ok(false);
                }
                return Err(MediaError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "truncated video frame from ffmpeg pipe: expected {} bytes, got {}",
                        buf.len(),
                        total
                    ),
                )));
            }
            total += n;
        }

        dst.frame_index = self.frame_index;
        dst.pts_us = (self.frame_index as f64 * self.frame_duration_us).round() as i64;
        self.frame_index += 1;
        Ok(true)
    }
}

impl Drop for FfmpegPipeDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub encoder: String,
    pub rate_control: RateControlMode,
    pub crf: u8,
    pub target_bitrate_mbps: f32,
    pub speed_preset: EncodeSpeedPreset,
    pub force_10bit: bool,
    pub geometry: OutputGeometryConfig,
    pub output_image_sequence: bool,
    pub image_format: String,
}

fn x265_color_token(val: Option<&str>, fallback: &str) -> String {
    match val.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("bt709") => "bt709".to_string(),
        Some("bt2020nc" | "bt2020ncl") => "bt2020nc".to_string(),
        Some("bt2020c") => "bt2020c".to_string(),
        Some("bt2020") => "bt2020".to_string(),
        Some("smpte2084") => "smpte2084".to_string(),
        Some("arib-std-b67") => "arib-std-b67".to_string(),
        Some("smpte170m") => "smpte170m".to_string(),
        Some("bt470bg") => "bt470bg".to_string(),
        _ => fallback.to_string(),
    }
}

fn encoder_writes_native_vui(encoder: &str) -> bool {
    matches!(encoder, "libx264" | "libx265" | "libsvtav1" | "prores_ks")
}

fn temp_remux_path(final_output: &Path) -> PathBuf {
    let ext = final_output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("mkv");
    let stem = final_output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("motiq_out");
    let pid = std::process::id();
    let parent = final_output.parent().unwrap_or_else(|| Path::new(""));
    let name = format!("{stem}.motiq_remux_{pid}.{ext}");
    if parent.as_os_str().is_empty() {
        PathBuf::from(name)
    } else {
        parent.join(name)
    }
}

pub struct FfmpegPipeEncoder {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_handle: Option<JoinHandle<String>>,
    output_path: PathBuf,
}

impl FfmpegPipeEncoder {
    pub fn open(
        ffmpeg_bin: &str,
        output_path: &Path,
        descriptor: FrameDescriptor,
        output_fps: RationalFps,
        color: &ColorMetadata,
        opts: &EncodeOptions,
    ) -> Result<Self, MediaError> {
        if opts.output_image_sequence {
            std::fs::create_dir_all(output_path)?;
        } else if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let size_arg = format!("{}x{}", descriptor.width, descriptor.height);
        let fps_arg = output_fps.ffmpeg_string();

        let mut filters = Vec::new();
        let target_w = opts.geometry.width & !1;
        let target_h = opts.geometry.height & !1;
        if target_w > 0 && target_h > 0 {
            if opts.geometry.pad_to_fit {
                filters.push(format!(
                    "scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:black"
                ));
            } else {
                filters.push(format!("scale={target_w}:{target_h}:flags=lanczos"));
            }
        } else if target_w > 0 {
            filters.push(format!("scale={target_w}:-2:flags=lanczos"));
        } else if target_h > 0 {
            filters.push(format!("scale=-2:{target_h}:flags=lanczos"));
        }

        let mut cmd = crate::silent_command(ffmpeg_bin);
        cmd.args([
            "-y",
            "-v",
            "error",
            "-threads",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            descriptor.format.ffmpeg_pix_fmt(),
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "pipe:0",
        ]);

        if opts.output_image_sequence {
            if !filters.is_empty() {
                cmd.args(["-vf", &filters.join(",")]);
            }
            let ext = match opts.image_format.to_ascii_lowercase().as_str() {
                "jpg" | "jpeg" => "jpg",
                _ => "png",
            };
            if ext == "jpg" {
                cmd.args(["-q:v", "2"]);
            }
            let pattern = output_path.join(format!("frame_%06d.{ext}"));
            cmd.arg(pattern);
        } else {
            let encoder = opts.encoder.as_str();
            let out_matrix = map_ffmpeg_color_matrix(color.color_space.as_deref());
            let out_range = match color.color_range {
                ColorRange::Full => "pc",
                ColorRange::Limited | ColorRange::Unknown => "tv",
            };

            let supports_10bit = encoder.contains("hevc")
                || encoder.contains("x265")
                || encoder.contains("av1")
                || encoder == "prores_ks";

            let is_mp4_mov = output_path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov"))
                .unwrap_or(false);
            let want_10bit = opts.force_10bit || color.is_hdr();
            let out_pix_fmt = if matches!(descriptor.format, PixelFormat::Rgba8 | PixelFormat::Rgba16)
                && encoder == "prores_ks"
            {
                "yuva444p10le"
            } else if want_10bit && supports_10bit {
                if encoder.contains("amf") || encoder.contains("nvenc") || encoder.contains("qsv") {
                    "p010le"
                } else {
                    "yuv420p10le"
                }
            } else {
                "yuv420p"
            };

            filters.push(format!(
                "scale=in_range=full:out_color_matrix={out_matrix}:out_range={out_range}:flags=bicubic,format={out_pix_fmt}"
            ));
            cmd.args(["-vf", &filters.join(",")]);
            cmd.args(["-c:v", encoder]);
            if is_mp4_mov && (encoder.contains("hevc") || encoder.contains("x265")) {
                cmd.args(["-tag:v", "hvc1"]);
            }

            let crf_str = opts.crf.to_string();
            let gop_frames = output_fps.as_f64().round().clamp(24.0, 240.0) as u32;
            let keyint_min = (gop_frames / 2).max(12);
            let gop_str = gop_frames.to_string();
            let keyint_min_str = keyint_min.to_string();

            let bitrate_kbps = (opts.target_bitrate_mbps.clamp(1.0, 500.0) * 1000.0).round() as u32;
            let bitrate_str = format!("{bitrate_kbps}k");
            let maxrate_str = format!("{}k", (bitrate_kbps as f32 * 1.25).round() as u32);
            let bufsize_str = format!("{}k", bitrate_kbps * 2);

            let x264_preset = match opts.speed_preset {
                EncodeSpeedPreset::Fast => "superfast",
                EncodeSpeedPreset::Balanced => "veryfast",
                EncodeSpeedPreset::Slow => "fast",
            };
            let x265_preset = match opts.speed_preset {
                EncodeSpeedPreset::Fast => "ultrafast",
                EncodeSpeedPreset::Balanced => "superfast",
                EncodeSpeedPreset::Slow => "veryfast",
            };
            let amf_quality = match opts.speed_preset {
                EncodeSpeedPreset::Fast => "speed",
                EncodeSpeedPreset::Balanced => "balanced",
                EncodeSpeedPreset::Slow => "quality",
            };
            let nvenc_preset = match opts.speed_preset {
                EncodeSpeedPreset::Fast => "p3",
                EncodeSpeedPreset::Balanced => "p5",
                EncodeSpeedPreset::Slow => "p7",
            };
            let svt_preset = match opts.speed_preset {
                EncodeSpeedPreset::Fast => "8",
                EncodeSpeedPreset::Balanced => "6",
                EncodeSpeedPreset::Slow => "4",
            };

            match (encoder, opts.rate_control) {
                ("libx264", rc_mode) => {
                    let color_prim = x265_color_token(color.color_primaries.as_deref(), "bt709");
                    let color_trc = x265_color_token(color.color_transfer.as_deref(), "bt709");
                    let color_mat = x265_color_token(color.color_space.as_deref(), "bt709");
                    let fullrange_tok = match color.color_range {
                        ColorRange::Full => "on",
                        ColorRange::Limited | ColorRange::Unknown => "off",
                    };
                    let x264_params = format!(
                        "open_gop=0:colorprim={color_prim}:transfer={color_trc}:colormatrix={color_mat}:fullrange={fullrange_tok}"
                    );
                    cmd.args([
                        "-preset",
                        x264_preset,
                        "-profile:v",
                        "high",
                        "-g",
                        &gop_str,
                        "-keyint_min",
                        &keyint_min_str,
                        "-bf",
                        "2",
                        "-x264-params",
                        &x264_params,
                    ]);
                    match rc_mode {
                        RateControlMode::Crf => {
                            cmd.args(["-crf", &crf_str]);
                        }
                        RateControlMode::Bitrate => {
                            cmd.args([
                                "-b:v",
                                &bitrate_str,
                                "-maxrate",
                                &maxrate_str,
                                "-bufsize",
                                &bufsize_str,
                            ]);
                        }
                    }
                }
                ("libx265", rc_mode) => {
                    let color_prim = x265_color_token(color.color_primaries.as_deref(), "bt709");
                    let color_trc = x265_color_token(color.color_transfer.as_deref(), "bt709");
                    let color_mat = x265_color_token(color.color_space.as_deref(), "bt709");
                    let range_tok = match color.color_range {
                        ColorRange::Full => "full",
                        ColorRange::Limited | ColorRange::Unknown => "limited",
                    };
                    let x265_profile = if out_pix_fmt == "yuv420p10le" {
                        "main10"
                    } else {
                        "main"
                    };
                    // Keep hvcC compact (no-info=1) and decode-friendly (ctu=32, no-sao, bframes=2).
                    // Omit repeat-headers on MP4/MOV so hvcC stays ~114 bytes like SVFI; keep it on MKV/TS.
                    let header_flag = if is_mp4_mov { "" } else { "repeat-headers=1:" };
                    let mut x265_params = format!(
                        "{header_flag}no-info=1:open-gop=0:keyint={gop_frames}:min-keyint={keyint_min}:ctu=32:no-sao=1:no-strong-intra-smoothing=1:bframes=2:b-adapt=0:colorprim={color_prim}:transfer={color_trc}:colormatrix={color_mat}:range={range_tok}"
                    );
                    cmd.args(["-preset", x265_preset, "-profile:v", x265_profile]);
                    match rc_mode {
                        RateControlMode::Crf => {
                            cmd.args(["-crf", &crf_str]);
                        }
                        RateControlMode::Bitrate => {
                            cmd.args(["-b:v", &bitrate_str]);
                            x265_params.push_str(&format!(
                                ":vbv-maxrate={}:vbv-bufsize={}",
                                (bitrate_kbps as f32 * 1.25).round() as u32,
                                bitrate_kbps * 2
                            ));
                        }
                    }
                    cmd.args(["-x265-params", &x265_params]);
                }
                ("libsvtav1", RateControlMode::Crf) => {
                    cmd.args(["-crf", &crf_str, "-preset", svt_preset, "-g", &gop_str]);
                }
                ("libsvtav1", RateControlMode::Bitrate) => {
                    cmd.args(["-b:v", &bitrate_str, "-preset", svt_preset, "-g", &gop_str]);
                }
                ("h264_amf" | "hevc_amf" | "av1_amf", RateControlMode::Crf) => {
                    let amf_qp = opts.crf.clamp(16, 40).to_string();
                    cmd.args([
                        "-usage",
                        "transcoding",
                        "-rc",
                        "cqp",
                        "-qp_i",
                        &amf_qp,
                        "-qp_p",
                        &amf_qp,
                        "-quality",
                        amf_quality,
                        "-g",
                        &gop_str,
                        "-header_insertion_mode",
                        "idr",
                        "-aud",
                        "1",
                    ]);
                    if encoder == "hevc_amf" {
                        let amf_profile = if out_pix_fmt == "p010le" {
                            "main10"
                        } else {
                            "main"
                        };
                        cmd.args(["-profile", amf_profile, "-profile_tier", "main"]);
                    }
                }
                ("h264_amf" | "hevc_amf" | "av1_amf", RateControlMode::Bitrate) => {
                    cmd.args([
                        "-usage",
                        "transcoding",
                        "-rc",
                        "vbr_peak",
                        "-b:v",
                        &bitrate_str,
                        "-maxrate",
                        &maxrate_str,
                        "-bufsize",
                        &bufsize_str,
                        "-quality",
                        amf_quality,
                        "-g",
                        &gop_str,
                        "-header_insertion_mode",
                        "idr",
                        "-aud",
                        "1",
                    ]);
                    if encoder == "hevc_amf" {
                        let amf_profile = if out_pix_fmt == "p010le" {
                            "main10"
                        } else {
                            "main"
                        };
                        cmd.args(["-profile", amf_profile, "-profile_tier", "main"]);
                    }
                }
                ("h264_nvenc" | "hevc_nvenc" | "av1_nvenc", rc_mode) => {
                    cmd.args([
                        "-preset",
                        nvenc_preset,
                        "-tune",
                        "hq",
                        "-rc",
                        "vbr",
                        "-spatial-aq",
                        "1",
                        "-g",
                        &gop_str,
                        "-keyint_min",
                        &keyint_min_str,
                    ]);
                    if encoder == "h264_nvenc" {
                        cmd.args(["-profile:v", "high", "-bf", "2"]);
                    } else if encoder == "hevc_nvenc" {
                        let nv_profile = if out_pix_fmt == "p010le" {
                            "main10"
                        } else {
                            "main"
                        };
                        cmd.args(["-profile:v", nv_profile, "-bf", "2"]);
                    }
                    match rc_mode {
                        RateControlMode::Crf => {
                            cmd.args(["-cq", &crf_str]);
                        }
                        RateControlMode::Bitrate => {
                            cmd.args([
                                "-b:v",
                                &bitrate_str,
                                "-maxrate",
                                &maxrate_str,
                                "-bufsize",
                                &bufsize_str,
                            ]);
                        }
                    }
                }
                ("h264_qsv" | "hevc_qsv" | "av1_qsv", RateControlMode::Crf) => {
                    cmd.args(["-global_quality", &crf_str, "-g", &gop_str]);
                }
                ("h264_qsv" | "hevc_qsv" | "av1_qsv", RateControlMode::Bitrate) => {
                    cmd.args([
                        "-b:v",
                        &bitrate_str,
                        "-maxrate",
                        &maxrate_str,
                        "-g",
                        &gop_str,
                    ]);
                }
                ("prores_ks", _) => {
                    let profile = if matches!(
                        descriptor.format,
                        PixelFormat::Rgba8 | PixelFormat::Rgba16
                    ) {
                        "4"
                    } else {
                        "3"
                    };
                    cmd.args(["-profile:v", profile]);
                }
                (_, RateControlMode::Crf) => {
                    cmd.args(["-crf", &crf_str, "-g", &gop_str]);
                }
                (_, RateControlMode::Bitrate) => {
                    cmd.args(["-b:v", &bitrate_str, "-g", &gop_str]);
                }
            }

            for arg in color.to_ffmpeg_encode_args() {
                cmd.arg(arg);
            }

            cmd.arg(output_path);
        }

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|source| MediaError::SpawnFailed {
            bin: ffmpeg_bin.to_string(),
            source,
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| MediaError::Io(std::io::Error::other("missing ffmpeg stdin pipe")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| MediaError::Io(std::io::Error::other("missing ffmpeg stderr pipe")))?;

        Ok(Self {
            child,
            stdin: Some(BufWriter::with_capacity(4 * 1024 * 1024, stdin)),
            stderr_handle: Some(spawn_stderr_collector(stderr)),
            output_path: output_path.to_path_buf(),
        })
    }

    pub fn output_path(&self) -> &Path {
        &self.output_path
    }
}

impl VideoEncoder for FfmpegPipeEncoder {
    fn write_frame(&mut self, frame: &PooledFrame) -> Result<(), MediaError> {
        let write_res = {
            let stdin = self.stdin.as_mut().ok_or_else(|| {
                MediaError::Io(std::io::Error::other("encoder stdin already closed"))
            })?;
            stdin.write_all(frame.as_slice())
        };

        if let Err(io_err) = write_res {
            self.stdin.take();
            let status = self.child.wait().ok();
            let stderr = self
                .stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let trimmed = stderr.trim();
            if !trimmed.is_empty() {
                return Err(MediaError::CommandFailed {
                    bin: "ffmpeg (encode)".to_string(),
                    code: status.and_then(|s| s.code()),
                    stderr: trimmed.to_string(),
                });
            }
            return Err(MediaError::Io(io_err));
        }

        Ok(())
    }

    fn finish(mut self: Box<Self>) -> Result<(), MediaError> {
        if let Some(mut stdin) = self.stdin.take() {
            stdin.flush()?;
            drop(stdin);
        }
        let status = self.child.wait()?;
        let stderr = self
            .stderr_handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if !status.success() {
            return Err(MediaError::CommandFailed {
                bin: "ffmpeg (encode)".to_string(),
                code: status.code(),
                stderr: stderr.trim().to_string(),
            });
        }
        Ok(())
    }
}

impl Drop for FfmpegPipeEncoder {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.wait();
    }
}

/// Remuxes the freshly rendered video stream with the original source's audio, subtitles (ASS/SRT/PGS),
/// chapters, and MKV font attachments without re-encoding video.
#[allow(clippy::too_many_arguments)]
pub fn remux_with_source_tracks(
    ffmpeg_bin: &str,
    rendered_video: &Path,
    original_source: &Path,
    final_output: &Path,
    encoder_used: &str,
    color: &ColorMetadata,
    audio_mode: AudioMode,
    keep_subtitles: bool,
    slow_motion_factor: f32,
    max_source_duration_sec: Option<f64>,
) -> Result<(), MediaError> {
    if let Some(parent) = final_output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let speed_normal = (slow_motion_factor - 1.0).abs() < 1e-3;
    let want_audio = speed_normal && audio_mode != AudioMode::Mute;
    let ext_lc = final_output
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let is_mkv = ext_lc == "mkv";
    let is_mp4_mov = ext_lc == "mp4" || ext_lc == "mov";
    let want_subs = speed_normal && keep_subtitles && is_mkv;

    let tmp_out = temp_remux_path(final_output);
    let mut cmd = crate::silent_command(ffmpeg_bin);
    cmd.args(["-y", "-v", "error"]);
    cmd.arg("-i").arg(rendered_video);

    if want_audio || want_subs {
        // Clamp source audio/subtitles to the exact rendered video duration so trailing
        // audio padding never freezes the last video frame, while keeping video untouched
        // even if audio or subtitles end earlier than the video.
        if let Some(dur) = max_source_duration_sec.filter(|d| d.is_finite() && *d > 0.0) {
            cmd.args(["-t", &format!("{dur:.6}")]);
        }
        cmd.arg("-i").arg(original_source);
        cmd.args(["-map", "0:v:0"]);
        if want_audio {
            cmd.args(["-map", "1:a?"]);
        }
        if want_subs {
            cmd.args(["-map", "1:s?", "-map", "1:t?"]);
        }
        cmd.args(["-map_chapters", "1"]);
        cmd.args(["-c:v", "copy"]);
        if want_audio {
            match audio_mode {
                AudioMode::Copy => {
                    cmd.args(["-c:a", "copy"]);
                }
                AudioMode::EncodeAac => {
                    cmd.args(["-c:a", "aac", "-b:a", "192k"]);
                }
                AudioMode::Mute => {}
            }
        }
        if want_subs {
            cmd.args(["-c:s", "copy"]);
        }
    } else {
        cmd.args(["-map", "0:v:0", "-c:v", "copy"]);
    }

    for arg in color.to_ffmpeg_encode_args() {
        cmd.arg(arg);
    }
    if !encoder_writes_native_vui(encoder_used) {
        if let Some(bsf) = color.to_vui_metadata_bsf(encoder_used) {
            cmd.args(["-bsf:v", &bsf]);
        }
    }
    if is_mp4_mov {
        if encoder_used.contains("hevc") || encoder_used.contains("x265") {
            cmd.args(["-tag:v", "hvc1"]);
        }
        cmd.args(["-movflags", "+faststart"]);
    }

    cmd.arg(&tmp_out);

    let output = cmd.output().map_err(|source| {
        let _ = std::fs::remove_file(&tmp_out);
        MediaError::SpawnFailed {
            bin: ffmpeg_bin.to_string(),
            source,
        }
    })?;

    if !output.status.success() {
        let _ = std::fs::remove_file(&tmp_out);
        return Err(MediaError::CommandFailed {
            bin: "ffmpeg (remux)".to_string(),
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    let tmp_len = std::fs::metadata(&tmp_out).map(|m| m.len()).unwrap_or(0);
    if tmp_len == 0 {
        let _ = std::fs::remove_file(&tmp_out);
        return Err(MediaError::CommandFailed {
            bin: "ffmpeg (remux)".to_string(),
            code: output.status.code(),
            stderr: "remux produced an empty output file".to_string(),
        });
    }

    std::fs::rename(&tmp_out, final_output).or_else(|_| {
        let res = std::fs::copy(&tmp_out, final_output).map(|_| ());
        let _ = std::fs::remove_file(&tmp_out);
        res
    })?;

    Ok(())
}
