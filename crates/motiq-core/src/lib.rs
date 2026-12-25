pub mod color;
pub mod config;
pub mod frame;
pub mod rational;

pub use color::{ColorMetadata, ColorRange};
pub use config::{
    AudioMode, ChunkConfig, ColorProfileOverride, ContentProfile, DedupMode, EncodeSpeedPreset,
    JobCheckpoint, JobConfig, NormalizedRect, OutputGeometryConfig, PipelineOrder, Preset,
    RateControlMode, RoiMask, SceneCutAction, SceneDetectConfig, SceneDetectMode,
    TelemetrySnapshot, TileConfig, builtin_presets,
};
pub use frame::{FrameDescriptor, FramePool, PixelFormat, PooledFrame};
pub use rational::RationalFps;

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("invalid rational frame rate string: {0}")]
    InvalidRational(String),
    #[error("frame rate denominator cannot be zero")]
    ZeroDenominator,
    #[error("frame buffer pool exhausted (budget: {budget_bytes} bytes)")]
    PoolExhausted { budget_bytes: usize },
    #[error("invalid ROI rectangle: {0}")]
    InvalidRoi(String),
}
