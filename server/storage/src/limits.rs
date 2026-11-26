use std::{num::NonZeroUsize, time::Duration};

pub(crate) const MAX_SPEC_BYTES: usize = 64 * 1024;
pub(crate) const MAX_SPACES: usize = u16::MAX as usize;
pub(crate) const BATCH_INTERVAL: Duration = Duration::from_millis(50);
pub(crate) const CHECKPOINT_BATCHES: u16 = 32;

/// 排队、预留和故障保留共用同一容量，三个预算都必须有剩余空间。
#[derive(Clone, Copy, Debug)]
pub struct SaveLimits {
    /// 最大未耐久提交包数，即使提交不含 Chunk 也计一份。
    pub packages: NonZeroUsize,
    /// 最大未耐久快照引用数，按各包计费。
    pub chunks: NonZeroUsize,
    /// 最大未耐久保留字节，按调用方在发布前估计的载荷和队列开销计费。
    pub bytes: NonZeroUsize,
}

impl Default for SaveLimits {
    fn default() -> Self {
        Self {
            packages: NonZeroUsize::new(256).unwrap_or(NonZeroUsize::MIN),
            chunks: NonZeroUsize::new(4096).unwrap_or(NonZeroUsize::MIN),
            bytes: NonZeroUsize::new(256 * 1024 * 1024).unwrap_or(NonZeroUsize::MIN),
        }
    }
}
