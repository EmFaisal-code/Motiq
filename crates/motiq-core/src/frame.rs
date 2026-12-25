use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crossbeam_channel::{Receiver, Sender, bounded};
use serde::{Deserialize, Serialize};

use crate::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelFormat {
    Rgb8,
    Rgba8,
    Rgb16,
    Rgba16,
}

impl PixelFormat {
    pub const fn channels(self) -> usize {
        match self {
            Self::Rgb8 | Self::Rgb16 => 3,
            Self::Rgba8 | Self::Rgba16 => 4,
        }
    }

    pub const fn bytes_per_channel(self) -> usize {
        match self {
            Self::Rgb8 | Self::Rgba8 => 1,
            Self::Rgb16 | Self::Rgba16 => 2,
        }
    }

    pub const fn bytes_per_pixel(self) -> usize {
        self.channels() * self.bytes_per_channel()
    }

    pub const fn ffmpeg_pix_fmt(self) -> &'static str {
        match self {
            Self::Rgb8 => "rgb24",
            Self::Rgba8 => "rgba",
            Self::Rgb16 => "rgb48le",
            Self::Rgba16 => "rgba64le",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrameDescriptor {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
}

impl FrameDescriptor {
    pub fn byte_len(self) -> usize {
        self.width as usize * self.height as usize * self.format.bytes_per_pixel()
    }
}

struct FramePoolInner {
    descriptor: FrameDescriptor,
    max_frames: usize,
    budget_bytes: usize,
    allocated_frames: AtomicUsize,
    free_tx: Sender<Vec<u8>>,
    free_rx: Receiver<Vec<u8>>,
}

/// Bounded, reusable frame buffer pool to eliminate per-frame heap allocation churn.
#[derive(Clone)]
pub struct FramePool {
    inner: Arc<FramePoolInner>,
}

impl FramePool {
    pub fn new(descriptor: FrameDescriptor, max_budget_bytes: usize) -> Result<Self, CoreError> {
        let frame_bytes = descriptor.byte_len();
        if frame_bytes == 0 || max_budget_bytes < frame_bytes {
            return Err(CoreError::PoolExhausted {
                budget_bytes: max_budget_bytes,
            });
        }
        let max_frames = (max_budget_bytes / frame_bytes).max(2);
        let (free_tx, free_rx) = bounded(max_frames);
        Ok(Self {
            inner: Arc::new(FramePoolInner {
                descriptor,
                max_frames,
                budget_bytes: max_frames * frame_bytes,
                allocated_frames: AtomicUsize::new(0),
                free_tx,
                free_rx,
            }),
        })
    }

    pub fn descriptor(&self) -> FrameDescriptor {
        self.inner.descriptor
    }

    pub fn max_frames(&self) -> usize {
        self.inner.max_frames
    }

    pub fn budget_bytes(&self) -> usize {
        self.inner.budget_bytes
    }

    pub fn allocated_frames(&self) -> usize {
        self.inner.allocated_frames.load(Ordering::Relaxed)
    }

    /// Acquires a pooled buffer, blocking with backpressure if the memory budget is full.
    pub fn acquire(&self, frame_index: u64, pts_us: i64) -> PooledFrame {
        if let Ok(buf) = self.inner.free_rx.try_recv() {
            return PooledFrame {
                frame_index,
                pts_us,
                descriptor: self.inner.descriptor,
                data: Some(buf),
                pool: Arc::clone(&self.inner),
            };
        }

        let current = self.inner.allocated_frames.load(Ordering::Acquire);
        if current < self.inner.max_frames
            && self
                .inner
                .allocated_frames
                .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let buf = vec![0u8; self.inner.descriptor.byte_len()];
            return PooledFrame {
                frame_index,
                pts_us,
                descriptor: self.inner.descriptor,
                data: Some(buf),
                pool: Arc::clone(&self.inner),
            };
        }

        let buf = self
            .inner
            .free_rx
            .recv()
            .expect("FramePool channel cannot close while pool is alive");
        PooledFrame {
            frame_index,
            pts_us,
            descriptor: self.inner.descriptor,
            data: Some(buf),
            pool: Arc::clone(&self.inner),
        }
    }
}

/// RAII handle to a frame buffer that automatically returns its backing allocation to `FramePool`.
pub struct PooledFrame {
    pub frame_index: u64,
    pub pts_us: i64,
    pub descriptor: FrameDescriptor,
    data: Option<Vec<u8>>,
    pool: Arc<FramePoolInner>,
}

impl PooledFrame {
    pub fn as_slice(&self) -> &[u8] {
        self.data.as_deref().unwrap_or(&[])
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.data.as_deref_mut().unwrap_or(&mut [])
    }
}

impl Drop for PooledFrame {
    fn drop(&mut self) {
        if let Some(buf) = self.data.take() {
            if buf.len() == self.pool.descriptor.byte_len() {
                let _ = self.pool.free_tx.try_send(buf);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_pool_recycles_buffers_within_budget() {
        let desc = FrameDescriptor {
            width: 64,
            height: 64,
            format: PixelFormat::Rgb8,
        };
        let frame_bytes = desc.byte_len();
        let pool = FramePool::new(desc, frame_bytes * 2).unwrap();
        assert_eq!(pool.max_frames(), 2);

        let f1 = pool.acquire(0, 0);
        let f2 = pool.acquire(1, 16_667);
        assert_eq!(pool.allocated_frames(), 2);
        drop(f1);

        let f3 = pool.acquire(2, 33_333);
        assert_eq!(pool.allocated_frames(), 2);
        assert_eq!(f3.as_slice().len(), frame_bytes);
        drop(f2);
        drop(f3);
    }
}
