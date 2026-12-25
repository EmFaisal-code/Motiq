use motiq_core::{FrameDescriptor, PooledFrame};

use crate::MediaError;

/// Abstraction over video decode backends (Phase 1: FFmpeg pipe; v1.0: native FFI / Vulkan Video).
pub trait VideoDecoder: Send {
    fn descriptor(&self) -> FrameDescriptor;
    fn read_next_frame(&mut self, dst: &mut PooledFrame) -> Result<bool, MediaError>;
}

/// Abstraction over video encode backends (Phase 1: FFmpeg pipe chunk writer).
pub trait VideoEncoder: Send {
    fn write_frame(&mut self, frame: &PooledFrame) -> Result<(), MediaError>;
    fn finish(self: Box<Self>) -> Result<(), MediaError>;
}
