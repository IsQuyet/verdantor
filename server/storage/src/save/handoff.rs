use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock},
    time::{Duration, Instant},
};

use world_state::{ChunkSnapshot, CommitPoint, CommitSeq, SavedWatermark};

use crate::{ReserveError, SaveFault, SaveLimits, StorageError};

use super::CommitPackage;

const CHUNK_OVERHEAD: usize = size_of::<ChunkSnapshot>()
    + 3 * voxel::BRICKS_PER_CHUNK * size_of::<CommitSeq>()
    + 2 * size_of::<usize>();

#[derive(Clone, Copy, Default)]
pub(super) struct Charge {
    packages: usize,
    pub(super) chunks: usize,
    pub(super) payload: usize,
    bytes: usize,
}

impl Charge {
    fn for_request(chunks: usize, payload: usize) -> Option<Self> {
        let bytes = chunks
            .checked_mul(CHUNK_OVERHEAD)?
            .checked_add(size_of::<Item>())?
            .checked_add(payload)?;
        Some(Self {
            packages: 1,
            chunks,
            payload,
            bytes,
        })
    }

    fn claim(&mut self, charge: Self, limits: SaveLimits) -> Result<(), ReserveError> {
        let fits = charge.packages <= limits.packages.get() - self.packages
            && charge.chunks <= limits.chunks.get() - self.chunks
            && charge.bytes <= limits.bytes.get() - self.bytes;
        if !fits {
            return Err(ReserveError::Backpressure);
        }
        self.packages += charge.packages;
        self.chunks += charge.chunks;
        self.bytes += charge.bytes;
        Ok(())
    }

    fn release(&mut self, charge: Self) {
        self.packages -= charge.packages;
        self.chunks -= charge.chunks;
        self.bytes -= charge.bytes;
    }
}

pub(super) struct Item {
    pub(super) package: CommitPackage,
    pub(super) charge: Charge,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Lifecycle {
    Open,
    Draining,
    Abandoned,
    Closed,
}

pub(super) struct Inner {
    pub(super) queue: VecDeque<Item>,
    pub(super) first: Option<Instant>,
    pub(super) saved: SavedWatermark,
    pub(super) fault: Option<Arc<SaveFault>>,
    pub(super) retry_requested: bool,
    pub(super) flush_requested: bool,
    pub(super) lifecycle: Lifecycle,
    pub(super) shutdown_error: Option<StorageError>,
    pub(super) checkpoint_requested: bool,
    outstanding: usize,
    used: Charge,
}

impl Inner {
    pub(super) fn release(&mut self, charge: Charge) {
        self.used.release(charge);
    }

    pub(super) const fn outstanding(&self) -> usize {
        self.outstanding
    }
}

pub(crate) struct Shared {
    limits: SaveLimits,
    mutex: Mutex<Inner>,
    pub(super) changed: Condvar,
    pub(crate) read_gate: RwLock<bool>,
}

impl Shared {
    pub(crate) fn new(limits: SaveLimits, saved: SavedWatermark) -> Result<Self, StorageError> {
        let mut queue = VecDeque::new();
        queue
            .try_reserve_exact(limits.packages.get())
            .map_err(|_| StorageError::Invalid("无法分配已配置的包队列"))?;
        Ok(Self {
            limits,
            mutex: Mutex::new(Inner {
                queue,
                first: None,
                saved,
                fault: None,
                retry_requested: false,
                flush_requested: false,
                lifecycle: Lifecycle::Open,
                shutdown_error: None,
                checkpoint_requested: false,
                outstanding: 0,
                used: Charge::default(),
            }),
            changed: Condvar::new(),
            read_gate: RwLock::new(true),
        })
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, Inner> {
        self.mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn wait<'a>(&self, guard: MutexGuard<'a, Inner>) -> MutexGuard<'a, Inner> {
        self.changed
            .wait(guard)
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn wait_with_timeout<'a>(
        &self,
        guard: MutexGuard<'a, Inner>,
        timeout: Duration,
    ) -> MutexGuard<'a, Inner> {
        self.changed
            .wait_timeout(guard, timeout)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    }

    pub(crate) fn saved(&self) -> SavedWatermark {
        self.lock().saved
    }

    pub(crate) fn close(&self) -> Result<(), StorageError> {
        let mut inner = self.lock();
        if inner.outstanding != 0 {
            return Err(StorageError::OutstandingTickets(inner.outstanding));
        }
        if inner.lifecycle != Lifecycle::Closed {
            inner.lifecycle = Lifecycle::Draining;
            inner.checkpoint_requested = true;
            self.changed.notify_all();
        }
        loop {
            if inner.lifecycle == Lifecycle::Closed {
                return Ok(());
            }
            if let Some(error) = inner.shutdown_error.take() {
                return Err(error);
            }
            if let Some(fault) = &inner.fault
                && !inner.retry_requested
            {
                return Err(StorageError::SaveFault(Arc::clone(fault)));
            }
            inner = self.wait(inner);
        }
    }

    pub(crate) fn abandon(&self) {
        let mut inner = self.lock();
        if inner.lifecycle == Lifecycle::Closed {
            return;
        }
        inner.lifecycle = Lifecycle::Abandoned;
        inner.checkpoint_requested = false;
        inner.flush_requested = false;
        inner.first = None;
        while let Some(item) = inner.queue.pop_front() {
            inner.release(item.charge);
        }
        self.changed.notify_all();
    }
}

/// 某一瞬间可观察到的持久水位与故障状态。
#[derive(Clone, Debug)]
pub struct SaveStatus {
    /// 存储线程已经确认的完整前缀。
    pub saved: SavedWatermark,
    /// 当前未确认故障；成功重试才会清空。
    pub fault: Option<Arc<SaveFault>>,
    /// 已开始关闭，停止签发容量票。
    pub closing: bool,
}

/// 模拟线程持有的轻量异步写入入口。每次发布都先取得票，发布成功后按序移交。
#[derive(Clone)]
pub struct SaveHandle(pub(crate) Arc<Shared>);

impl SaveHandle {
    /// 预留下一次不可变提交包的 Chunk 数与体素可达字节。
    ///
    /// # Errors
    ///
    /// 保存故障、关闭或任何一个容量预算不足时拒绝，原有额度不变。
    pub fn try_reserve(&self, chunks: usize, bytes: usize) -> Result<SaveTicket, ReserveError> {
        let shared = &self.0;
        let mut inner = shared.lock();
        if let Some(fault) = &inner.fault {
            return Err(ReserveError::SaveFault(Arc::clone(fault)));
        }
        if inner.lifecycle != Lifecycle::Open {
            return Err(ReserveError::Closed);
        }
        let charge = Charge::for_request(chunks, bytes).ok_or(ReserveError::Backpressure)?;
        inner.used.claim(charge, shared.limits)?;
        inner.outstanding += 1;
        Ok(SaveTicket {
            shared: Arc::clone(shared),
            charge: Some(charge),
        })
    }

    /// 读取最新耐久水位和故障状态，模拟线程可在每轮调度中消费变化。
    #[must_use]
    pub fn status(&self) -> SaveStatus {
        let inner = self.0.lock();
        SaveStatus {
            saved: inner.saved,
            fault: inner.fault.clone(),
            closing: inner.lifecycle != Lifecycle::Open,
        }
    }

    /// 唤醒后台写线程立即刷写当前已移交批次，不改变服务打开状态，用于优雅关闭前预排空。
    pub fn flush(&self) {
        let mut inner = self.0.lock();
        if inner.lifecycle == Lifecycle::Open && inner.fault.is_none() && !inner.queue.is_empty() {
            inner.flush_requested = true;
            self.0.changed.notify_all();
        }
    }

    /// 请求重新提交正在保留的原始批次。返回值表示是否有待重试的故障。
    #[must_use]
    pub fn retry(&self) -> bool {
        let mut inner = self.0.lock();
        if inner.fault.is_none()
            || matches!(inner.lifecycle, Lifecycle::Abandoned | Lifecycle::Closed)
            || inner.retry_requested
        {
            return false;
        }
        inner.retry_requested = true;
        self.0.changed.notify_all();
        true
    }

    /// 等待此运行确认为耐久，主要供需要同步确认的边界使用。超时返回 `false`。
    /// 已触发重试时继续等待新确认或下一次失败。
    ///
    /// # Errors
    ///
    /// 收到新保存故障、运行状态不匹配或在目标耐久前关闭时返回错误。
    pub fn wait_for(&self, point: CommitPoint, timeout: Duration) -> Result<bool, StorageError> {
        let start = Instant::now();
        let mut inner = self.0.lock();
        loop {
            if inner.saved.covers(point)? {
                return Ok(true);
            }
            if let Some(fault) = &inner.fault
                && !inner.retry_requested
            {
                return Err(StorageError::SaveFault(Arc::clone(fault)));
            }
            if matches!(inner.lifecycle, Lifecycle::Abandoned | Lifecycle::Closed) {
                return Err(StorageError::Closed);
            }
            let left = timeout.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Ok(false);
            }
            inner = self.0.wait_with_timeout(inner, left);
        }
    }
}

/// 发布前签发的容量票。票移交后其额度由提交包持有，直到确认耐久。
#[must_use]
pub struct SaveTicket {
    shared: Arc<Shared>,
    charge: Option<Charge>,
}

impl SaveTicket {
    /// 移交已发布的包。发布方保证体素载荷和 Chunk 数在票的预算内并按切点顺序移交。
    /// 已获票的包在故障或正常排空关闭期间也可移交；若存储已放弃关闭则直接归还额度。
    pub fn commit(mut self, package: CommitPackage) {
        if let Some(charge) = self.charge.take() {
            let mut inner = self.shared.lock();
            inner.outstanding -= 1;
            if matches!(inner.lifecycle, Lifecycle::Abandoned | Lifecycle::Closed) {
                inner.release(charge);
            } else {
                if inner.queue.is_empty() {
                    inner.first = Some(Instant::now());
                }
                inner.queue.push_back(Item { package, charge });
            }
            self.shared.changed.notify_all();
        }
    }
}

impl Drop for SaveTicket {
    fn drop(&mut self) {
        if let Some(charge) = self.charge.take() {
            let mut inner = self.shared.lock();
            inner.outstanding -= 1;
            inner.release(charge);
            self.shared.changed.notify_all();
        }
    }
}
