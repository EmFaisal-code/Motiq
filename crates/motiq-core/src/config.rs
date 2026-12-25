use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{CoreError, RationalFps};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentProfile {
    Anime,
    Game3d,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DedupMode {
    Off,
    StaticSkip {
        threshold: f32,
    },
    SingleThreshold {
        threshold: f32,
    },
    AnimeCadence {
        threshold: f32,
        max_pass: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneDetectMode {
    Disabled,
    Adaptive,
    Fixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SceneCutAction {
    #[default]
    Hold,
    Blend,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SceneDetectConfig {
    pub mode: SceneDetectMode,
    /// Adaptive sensitivity (lower = more sensitive, typical 9.0..18.0, default 12.0).
    pub adaptive_threshold: f32,
    /// Fixed maximum cut score threshold (0..100, typical 45.0..85.0).
    pub fixed_threshold: f32,
    #[serde(default)]
    pub action: SceneCutAction,
}

impl Default for SceneDetectConfig {
    fn default() -> Self {
        Self {
            mode: SceneDetectMode::Adaptive,
            adaptive_threshold: 12.0,
            fixed_threshold: 65.0,
            action: SceneCutAction::Hold,
        }
    }
}

/// Normalized [0.0, 1.0] rectangle used for 3D Game HUD/Minimap exclusion masking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl NormalizedRect {
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Result<Self, CoreError> {
        if !(0.0..=1.0).contains(&x)
            || !(0.0..=1.0).contains(&y)
            || width <= 0.0
            || height <= 0.0
            || x + width > 1.0001
            || y + height > 1.0001
        {
            return Err(CoreError::InvalidRoi(format!(
                "rect ({x}, {y}, {width}, {height}) out of [0, 1] bounds"
            )));
        }
        Ok(Self {
            x,
            y,
            width: width.min(1.0 - x),
            height: height.min(1.0 - y),
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RoiMask {
    pub enabled: bool,
    pub regions: Vec<NormalizedRect>,
    pub feather_px: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileConfig {
    pub enabled: bool,
    pub tile_width: u32,
    pub tile_height: u32,
    pub overlap_px: u32,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            tile_width: 512,
            tile_height: 512,
            overlap_px: 32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkConfig {
    pub enabled: bool,
    pub frames_per_chunk: u64,
    pub keep_chunks_on_finish: bool,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            frames_per_chunk: 300,
            keep_chunks_on_finish: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineOrder {
    VfiOnly,
    SrOnly,
    VfiThenSr,
    SrThenVfi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RateControlMode {
    #[default]
    Crf,
    Bitrate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EncodeSpeedPreset {
    Fast,
    #[default]
    Balanced,
    Slow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ColorProfileOverride {
    #[default]
    Auto,
    Rec709,
    Hdr10Pq,
    Hlg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AudioMode {
    #[default]
    Copy,
    EncodeAac,
    Mute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OutputGeometryConfig {
    /// Target output width (0 = keep source width).
    pub width: u32,
    /// Target output height (0 = keep source height).
    pub height: u32,
    /// Symmetrical horizontal crop in pixels removed from each left/right side.
    pub crop_x: u32,
    /// Symmetrical vertical crop in pixels removed from each top/bottom side.
    pub crop_y: u32,
    /// Keep aspect ratio and pad with black bars if custom width/height differs.
    pub pad_to_fit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobConfig {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub profile: ContentProfile,
    pub pipeline_order: PipelineOrder,
    pub target_fps: RationalFps,
    pub safe_fps: bool,
    pub slow_motion_factor: f32,
    pub vfi_model_id: String,
    pub sr_model_id: Option<String>,
    pub flow_scale: f32,
    pub fp16: bool,
    pub tta_ensemble: bool,
    pub dedup: DedupMode,
    pub scene_detect: SceneDetectConfig,
    pub roi_mask: RoiMask,
    pub tile: TileConfig,
    pub chunk: ChunkConfig,
    pub preserve_hdr: bool,
    pub copy_audio_and_subtitles: bool,
    pub ram_pool_budget_mb: usize,
    pub encoder: String,
    pub crf: u8,
    #[serde(default)]
    pub rate_control: RateControlMode,
    #[serde(default = "default_bitrate_mbps")]
    pub target_bitrate_mbps: f32,
    #[serde(default)]
    pub encode_preset: EncodeSpeedPreset,
    #[serde(default)]
    pub force_10bit: bool,
    #[serde(default)]
    pub keep_alpha: bool,
    #[serde(default)]
    pub color_override: ColorProfileOverride,
    #[serde(default)]
    pub audio_mode: AudioMode,
    #[serde(default = "default_true")]
    pub keep_subtitles: bool,
    #[serde(default)]
    pub output_image_sequence: bool,
    #[serde(default = "default_image_format")]
    pub image_format: String,
    #[serde(default)]
    pub geometry: OutputGeometryConfig,
    #[serde(default)]
    pub inference_threads: usize,
    /// When true, overlaps GPU midpoint flow estimation for pair N+1 with CPU warping for pair N.
    /// Set false for Relaxed sequential execution (cooler and gentler for multitasking).
    #[serde(default = "default_true")]
    pub gpu_cpu_overlap: bool,
}

fn default_bitrate_mbps() -> f32 {
    40.0
}

fn default_true() -> bool {
    true
}

fn default_image_format() -> String {
    "png".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preset {
    pub id: String,
    pub name: String,
    pub profile: ContentProfile,
    pub description: String,
    pub target_nominal_fps: u32,
    pub safe_fps: bool,
    pub slow_motion_factor: f32,
    pub vfi_model_id: String,
    pub flow_scale: f32,
    pub fp16: bool,
    pub dedup: DedupMode,
    pub scene_detect: SceneDetectConfig,
}

pub fn builtin_presets() -> Vec<Preset> {
    vec![
        Preset {
            id: "anime-2s3s-60".to_string(),
            name: "Anime 2s/3s Clean 60fps".to_string(),
            profile: ContentProfile::Anime,
            description: "Multi-pass deduplication for anime on twos/threes with sharp scene-cut protection and NTSC Safe FPS.".to_string(),
            target_nominal_fps: 60,
            safe_fps: true,
            slow_motion_factor: 1.0,
            vfi_model_id: "rife-v4.26".to_string(),
            flow_scale: 0.5,
            fp16: true,
            dedup: DedupMode::AnimeCadence {
                threshold: 0.65,
                max_pass: 3,
            },
            scene_detect: SceneDetectConfig {
                mode: SceneDetectMode::Adaptive,
                adaptive_threshold: 12.0,
                fixed_threshold: 65.0,
                action: SceneCutAction::Hold,
            },
        },
        Preset {
            id: "anime-smooth-60".to_string(),
            name: "Anime Smooth 60fps".to_string(),
            profile: ContentProfile::Anime,
            description: "Balanced anime interpolation skipping static frames and duplicate holds.".to_string(),
            target_nominal_fps: 60,
            safe_fps: true,
            slow_motion_factor: 1.0,
            vfi_model_id: "rife-v4.26".to_string(),
            flow_scale: 0.5,
            fp16: true,
            dedup: DedupMode::SingleThreshold { threshold: 0.45 },
            scene_detect: SceneDetectConfig::default(),
        },
        Preset {
            id: "game3d-120".to_string(),
            name: "3D Game High-FPS 120".to_string(),
            profile: ContentProfile::Game3d,
            description: "Tuned for 3D gameplay with fast camera tolerance; pair with HUD Mask to keep UI sharp.".to_string(),
            target_nominal_fps: 120,
            safe_fps: false,
            slow_motion_factor: 1.0,
            vfi_model_id: "rife-v4.26".to_string(),
            flow_scale: 0.5,
            fp16: true,
            dedup: DedupMode::StaticSkip { threshold: 0.15 },
            scene_detect: SceneDetectConfig {
                mode: SceneDetectMode::Adaptive,
                adaptive_threshold: 16.0,
                fixed_threshold: 78.0,
                action: SceneCutAction::Hold,
            },
        },
        Preset {
            id: "game3d-slowmo-4x".to_string(),
            name: "3D Game Slow-Mo 4x".to_string(),
            profile: ContentProfile::Game3d,
            description: "Generates 4x temporal frames at 60fps playback (0.25x speed) for fluid montages.".to_string(),
            target_nominal_fps: 60,
            safe_fps: false,
            slow_motion_factor: 0.25,
            vfi_model_id: "rife-v4.26".to_string(),
            flow_scale: 0.5,
            fp16: true,
            dedup: DedupMode::Off,
            scene_detect: SceneDetectConfig {
                mode: SceneDetectMode::Adaptive,
                adaptive_threshold: 15.0,
                fixed_threshold: 75.0,
                action: SceneCutAction::Hold,
            },
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobCheckpoint {
    pub schema_version: u32,
    pub job_id: String,
    pub config_hash: String,
    pub completed_chunks: u64,
    pub next_input_frame: u64,
    pub emitted_output_frames: u64,
    pub chunk_files: Vec<PathBuf>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub rpt_ms: f32,
    pub infer_ms: f32,
    pub wpt_ms: f32,
    pub queue_decode_len: usize,
    pub queue_encode_len: usize,
    pub decode_pressure: u8,
    pub render_pressure: u8,
    pub output_fps: f32,
    pub completed_frames: u64,
    pub total_frames_est: Option<u64>,
    pub current_chunk: u64,
    pub vram_used_mb: Option<u64>,
    pub eta_sec: Option<f64>,
    #[serde(default)]
    pub scene_cuts_detected: u64,
    #[serde(default)]
    pub duplicates_skipped: u64,
}
