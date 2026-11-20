use std::{
    collections::BTreeMap,
    num::NonZeroU32,
    ops::Bound::{Excluded, Unbounded},
    sync::Arc,
    time::Instant,
};

use content::ContentId;
use net::{CacheEntry, ClientControl};
use space::ChunkKey;
use world_state::{ChunkContentId, ChunkSnapshot, WorldId};

use crate::{CacheError, ClientCacheLimits, ClientFault};

type OrderKey = (u32, [i64; 3]);

struct CachedChunk {
    snapshot: Arc<ChunkSnapshot>,
    content: ChunkContentId,
}

/// 应用移交给新连接的有界候选载荷，只用于报价和重建当前冻结目标。
///
/// 缓存由本对象唯一管理，快照可以与旧确认视图共享。费用仍按每个候选全额计算，
/// 不抵扣共享，不包含内容表、树节点指针和分配器开销。
/// 移交后由连接保留至连接结束；载荷不会因报价完成而成为新连接的确认事实。
pub struct CachedChunks {
    world: WorldId,
    content: ContentId,
    limits: ClientCacheLimits,
    chunks: BTreeMap<OrderKey, CachedChunk>,
    bytes: usize,
}

impl std::fmt::Debug for CachedChunks {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CachedChunks")
            .field("world", &self.world)
            .field("content", &self.content)
            .field("chunks", &self.chunks.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl CachedChunks {
    /// 建立指定世界与内容解释上下文的候选目录，预留单页和协议状态的逻辑预算。
    ///
    /// # Errors
    ///
    /// 时间预算无效或固定元数据及单页费用超过字节限额时拒绝。
    pub fn new(
        world: WorldId,
        content: ContentId,
        limits: ClientCacheLimits,
    ) -> Result<Self, CacheError> {
        let bytes = Self::fixed_bytes(limits).ok_or(CacheError::Capacity)?;
        if limits.max_duration.is_zero()
            || Instant::now().checked_add(limits.max_duration).is_none()
        {
            return Err(CacheError::InvalidLimits);
        }
        if bytes > limits.bytes.get() {
            return Err(CacheError::Capacity);
        }
        Ok(Self {
            world,
            content,
            limits,
            chunks: BTreeMap::new(),
            bytes,
        })
    }

    /// 加入一个实际候选，定位、条目与字节检查通过后才计算并保存报价哈希。
    ///
    /// # Errors
    ///
    /// 来源不符、重复区域或容量不足时返回原因与原快照，目录保持不变。
    pub fn try_insert(
        &mut self,
        snapshot: Arc<ChunkSnapshot>,
    ) -> Result<(), (CacheError, Arc<ChunkSnapshot>)> {
        if snapshot.changed_at().run().world != self.world
            || snapshot.data().content().id() != self.content
        {
            return Err((CacheError::SourceMismatch, snapshot));
        }
        let key = order_key(snapshot.key());
        if self.chunks.contains_key(&key) {
            return Err((CacheError::DuplicateChunk, snapshot));
        }
        let Some(bytes) = chunk_bytes(&snapshot).and_then(|bytes| self.bytes.checked_add(bytes))
        else {
            return Err((CacheError::Capacity, snapshot));
        };
        if self.chunks.len() >= self.limits.chunks.get() || bytes > self.limits.bytes.get() {
            return Err((CacheError::Capacity, snapshot));
        }
        let content = snapshot.content_id();
        self.chunks.insert(key, CachedChunk { snapshot, content });
        self.bytes = bytes;
        Ok(())
    }

    /// 当前候选条目数。
    #[must_use]
    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    /// 当前是否没有候选载荷。
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// 候选、快照编码和协议单页预留的当前保守逻辑费用。
    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn compatible(&self, world: WorldId, content: ContentId) -> bool {
        self.world == world && self.content == content
    }

    pub(crate) fn fixed_bytes(limits: ClientCacheLimits) -> Option<usize> {
        let page = usize::try_from(limits.page_entries.get())
            .ok()?
            .min(limits.chunks.get());
        size_of::<CacheExchange>().checked_add(page.checked_mul(size_of::<CacheEntry>())?)
    }

    pub(crate) fn metadata_bytes(entries: usize) -> Option<usize> {
        entries.checked_mul(
            size_of::<(OrderKey, CachedChunk)>()
                .checked_add(size_of::<ChunkSnapshot>())?
                .checked_add(2 * size_of::<usize>())?,
        )
    }

    fn get(&self, key: ChunkKey) -> Option<&ChunkSnapshot> {
        self.chunks
            .get(&order_key(key))
            .map(|entry| entry.snapshot.as_ref())
    }

    fn retire_step(&mut self, work: usize) -> bool {
        for _ in 0..work {
            let Some((_, chunk)) = self.chunks.pop_first() else {
                break;
            };
            if let Some(bytes) = chunk_bytes(&chunk.snapshot) {
                self.bytes -= bytes;
            }
        }
        self.chunks.is_empty()
    }
}

fn chunk_bytes(snapshot: &ChunkSnapshot) -> Option<usize> {
    CachedChunks::metadata_bytes(1)?
        .checked_add(snapshot.data().data().memory_usage().heap_bytes)?
        .checked_add(snapshot.brick_changes().memory_usage().heap_bytes)
}

struct Page {
    offset: u64,
    length: usize,
    after: Option<OrderKey>,
    entries: Vec<CacheEntry>,
}

enum Phase {
    Offering,
    AwaitingRead,
    Building(Page),
    Queued,
    AwaitingReady,
    Ready,
    Retiring,
}

pub(crate) struct CacheExchange {
    cache: CachedChunks,
    started: Option<Instant>,
    sent: u64,
    last_sent: Option<OrderKey>,
    phase: Phase,
    outgoing: Option<ClientControl>,
}

#[derive(Clone, Copy)]
pub(crate) enum CacheSent {
    Offer,
    Page {
        offset: u64,
        length: usize,
        last: ChunkKey,
    },
}

impl CacheExchange {
    pub(crate) fn new(cache: CachedChunks, entries: u64) -> Self {
        let empty = cache.is_empty();
        let outgoing = (!empty).then_some(ClientControl::CacheOffer {
            world: cache.world,
            content: cache.content,
            entries,
            page_entries: cache.limits.page_entries,
        });
        Self {
            cache,
            started: None,
            sent: 0,
            last_sent: None,
            phase: if empty { Phase::Ready } else { Phase::Offering },
            outgoing,
        }
    }

    pub(crate) fn ready(&self) -> bool {
        matches!(self.phase, Phase::Ready | Phase::Retiring)
    }

    pub(crate) fn get(&self, key: ChunkKey) -> Option<&ChunkSnapshot> {
        self.cache.get(key)
    }

    pub(crate) fn read(
        &mut self,
        offset: u64,
        credit: NonZeroU32,
        now: Instant,
    ) -> Result<(), ClientFault> {
        self.check_deadline(now)?;
        if !matches!(self.phase, Phase::AwaitingRead)
            || offset != self.sent
            || credit > self.cache.limits.page_entries
        {
            return Err(ClientFault::CacheProtocol);
        }
        let total = u64::try_from(self.cache.len()).map_err(|_| ClientFault::CacheProtocol)?;
        let remaining = total
            .checked_sub(offset)
            .ok_or(ClientFault::CacheProtocol)?;
        let length = usize::try_from(remaining.min(u64::from(credit.get())))
            .map_err(|_| ClientFault::CacheProtocol)?;
        if length == 0 {
            return Err(ClientFault::CacheProtocol);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(length)
            .map_err(|_| ClientFault::CacheCapacity)?;
        self.phase = Phase::Building(Page {
            offset,
            length,
            after: self.last_sent,
            entries,
        });
        Ok(())
    }

    pub(crate) fn finish(&mut self, accepted: bool, now: Instant) -> Result<(), ClientFault> {
        self.check_deadline(now)?;
        if accepted {
            if !matches!(self.phase, Phase::AwaitingReady) {
                return Err(ClientFault::CacheProtocol);
            }
            self.phase = Phase::Ready;
        } else {
            if !matches!(self.phase, Phase::AwaitingRead) || self.sent != 0 {
                return Err(ClientFault::CacheProtocol);
            }
            self.phase = Phase::Retiring;
        }
        Ok(())
    }

    fn check_deadline(&self, now: Instant) -> Result<(), ClientFault> {
        if !self.ready()
            && self.started.is_some_and(|started| {
                now.saturating_duration_since(started) >= self.cache.limits.max_duration
            })
        {
            return Err(ClientFault::CacheTimedOut);
        }
        Ok(())
    }

    pub(crate) fn advance(&mut self, now: Instant) -> Result<(), ClientFault> {
        self.check_deadline(now)?;
        if matches!(self.phase, Phase::Retiring) {
            self.cache
                .retire_step(self.cache.limits.entries_per_tick.get());
            return Ok(());
        }
        let Phase::Building(page) = &mut self.phase else {
            return Ok(());
        };
        for _ in 0..self.cache.limits.entries_per_tick.get() {
            if page.entries.len() == page.length {
                break;
            }
            let next = match page.after {
                Some(after) => self.cache.chunks.range((Excluded(after), Unbounded)).next(),
                None => self.cache.chunks.first_key_value(),
            };
            let Some((&key, chunk)) = next else {
                return Err(ClientFault::CacheProtocol);
            };
            page.entries.push(CacheEntry {
                key: chunk.snapshot.key(),
                content: chunk.content,
            });
            page.after = Some(key);
        }
        if page.entries.len() == page.length {
            let previous = std::mem::replace(&mut self.phase, Phase::Queued);
            let Phase::Building(page) = previous else {
                return Err(ClientFault::CacheProtocol);
            };
            self.outgoing = Some(ClientControl::CachePage {
                offset: page.offset,
                entries: page.entries.into_boxed_slice(),
            });
        }
        Ok(())
    }

    pub(crate) fn take_control(
        &mut self,
        now: Instant,
    ) -> Result<Option<(ClientControl, CacheSent)>, ClientFault> {
        self.check_deadline(now)?;
        let Some(control) = self.outgoing.take() else {
            return Ok(None);
        };
        let sent = match &control {
            ClientControl::CacheOffer { .. } => CacheSent::Offer,
            ClientControl::CachePage { offset, entries } => CacheSent::Page {
                offset: *offset,
                length: entries.len(),
                last: entries.last().ok_or(ClientFault::CacheProtocol)?.key,
            },
            _ => return Err(ClientFault::CacheProtocol),
        };
        self.started.get_or_insert(now);
        Ok(Some((control, sent)))
    }

    pub(crate) fn return_control(&mut self, control: ClientControl) {
        self.outgoing = Some(control);
    }

    pub(crate) fn control_sent(
        &mut self,
        sent: CacheSent,
        now: Instant,
    ) -> Result<(), ClientFault> {
        self.check_deadline(now)?;
        match sent {
            CacheSent::Offer if matches!(self.phase, Phase::Offering) => {
                self.phase = Phase::AwaitingRead;
            }
            CacheSent::Page {
                offset,
                length,
                last,
            } if matches!(self.phase, Phase::Queued) => {
                if offset != self.sent {
                    return Err(ClientFault::CacheProtocol);
                }
                self.last_sent = Some(order_key(last));
                self.sent = self
                    .sent
                    .checked_add(u64::try_from(length).map_err(|_| ClientFault::CacheProtocol)?)
                    .ok_or(ClientFault::CacheProtocol)?;
                self.phase = if self.sent
                    == u64::try_from(self.cache.len()).map_err(|_| ClientFault::CacheProtocol)?
                {
                    Phase::AwaitingReady
                } else {
                    Phase::AwaitingRead
                };
            }
            _ => return Err(ClientFault::CacheProtocol),
        }
        Ok(())
    }

    pub(crate) fn retire_disconnected(&mut self) -> bool {
        self.outgoing = None;
        self.phase = Phase::Retiring;
        self.cache
            .retire_step(self.cache.limits.entries_per_tick.get())
    }
}

fn order_key(key: ChunkKey) -> OrderKey {
    (key.space().0, key.coords())
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroUsize, time::Duration};

    use content::{ContentChunk, compile};
    use space::SpaceId;
    use voxel::{ChunkData, VoxelSample};
    use world_state::{GenerationId, RunEpoch, WorldRun};

    use super::*;

    fn limits() -> ClientCacheLimits {
        ClientCacheLimits {
            chunks: NonZeroUsize::new(4).unwrap(),
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
            entries_per_tick: NonZeroUsize::MIN,
            page_entries: NonZeroU32::new(3).unwrap(),
            max_duration: Duration::from_secs(5),
        }
    }

    fn snapshot(x: i64) -> Arc<ChunkSnapshot> {
        Arc::new(ChunkSnapshot::baseline(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap(),
            GenerationId::from_hash(blake3::hash(b"cache")),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        ))
    }

    fn source(entries: usize) -> CachedChunks {
        let first = snapshot(0);
        let mut cache = CachedChunks::new(
            first.changed_at().run().world,
            first.data().content().id(),
            limits(),
        )
        .unwrap();
        for x in 0..entries {
            cache
                .try_insert(snapshot(i64::try_from(x).unwrap()))
                .unwrap();
        }
        cache
    }

    // 精确费用可接纳，少一字节及重复定位均退还原载荷且不改变目录。
    #[test]
    fn cache_budget_rejections_return_the_original_payload_without_mutation() {
        let payload = snapshot(0);
        let mut limits = limits();
        let exact = CachedChunks::fixed_bytes(limits).unwrap() + chunk_bytes(&payload).unwrap();
        limits.bytes = NonZeroUsize::new(exact - 1).unwrap();
        let mut cache = CachedChunks::new(
            payload.changed_at().run().world,
            payload.data().content().id(),
            limits,
        )
        .unwrap();
        let before = cache.retained_bytes();
        let (error, returned) = cache.try_insert(Arc::clone(&payload)).unwrap_err();
        assert_eq!(error, CacheError::Capacity);
        assert!(Arc::ptr_eq(&returned, &payload));
        assert_eq!((cache.len(), cache.retained_bytes()), (0, before));
        limits.bytes = NonZeroUsize::new(exact).unwrap();
        let mut cache = CachedChunks::new(
            payload.changed_at().run().world,
            payload.data().content().id(),
            limits,
        )
        .unwrap();
        cache.try_insert(Arc::clone(&payload)).unwrap();
        assert_eq!((cache.len(), cache.retained_bytes()), (1, exact));
        let (error, returned) = cache.try_insert(Arc::clone(&payload)).unwrap_err();
        assert_eq!(error, CacheError::DuplicateChunk);
        assert!(Arc::ptr_eq(&returned, &payload));
        assert_eq!((cache.len(), cache.retained_bytes()), (1, exact));
    }

    // 页面逐项复制，背压退还的同一盒装页面不会重排、重算哈希或推进发送偏移。
    #[test]
    fn page_copying_and_backpressure_preserve_the_same_owned_page() {
        let now = Instant::now();
        let mut exchange = CacheExchange::new(source(3), 3);
        let (_, offered) = exchange.take_control(now).unwrap().unwrap();
        exchange.control_sent(offered, now).unwrap();
        exchange.read(0, NonZeroU32::new(3).unwrap(), now).unwrap();
        for expected in 1..3 {
            exchange.advance(now).unwrap();
            assert!(exchange.take_control(now).unwrap().is_none());
            let Phase::Building(page) = &exchange.phase else {
                panic!("仍在按预算复制");
            };
            assert_eq!(page.entries.len(), expected);
        }
        exchange.advance(now).unwrap();
        let (message, notification) = exchange.take_control(now).unwrap().unwrap();
        let ClientControl::CachePage { offset, entries } = &message else {
            panic!("完整报价页");
        };
        assert_eq!((*offset, entries.len()), (0, 3));
        let allocation = entries.as_ptr();
        let expected = entries.to_vec();
        exchange.return_control(message);
        exchange.advance(now).unwrap();
        let (message, _) = exchange.take_control(now).unwrap().unwrap();
        let ClientControl::CachePage { offset, entries } = &message else {
            panic!("背压原页");
        };
        assert_eq!((*offset, entries.as_ref()), (0, expected.as_slice()));
        assert_eq!(entries.as_ptr(), allocation);
        assert_eq!(exchange.sent, 0);
        exchange.control_sent(notification, now).unwrap();
        assert_eq!(exchange.sent, 3);
        assert!(!exchange.ready());
        exchange.finish(true, now).unwrap();
        assert!(exchange.ready());
    }

    // 初始报价或等待页的背压重试不改变最初的绝对期限。
    #[test]
    fn repeated_offer_attempts_do_not_extend_the_absolute_deadline() {
        let now = Instant::now();
        let mut exchange = CacheExchange::new(source(1), 1);
        let duration = exchange.cache.limits.max_duration;
        let (offer, _) = exchange.take_control(now).unwrap().unwrap();
        exchange.return_control(offer);
        let (offer, _) = exchange.take_control(now + duration / 2).unwrap().unwrap();
        exchange.return_control(offer);
        assert_eq!(
            exchange.advance(now + duration),
            Err(ClientFault::CacheTimedOut)
        );
        assert_eq!(exchange.started, Some(now));
    }

    // 只有当前分页偏移和已声明credit有效，拒绝报价后恢复正常订阅且清理仍逐项推进。
    #[test]
    fn invalid_credit_and_offsets_do_not_change_the_quote_state() {
        let now = Instant::now();
        let mut exchange = CacheExchange::new(source(3), 3);
        assert_eq!(
            exchange.read(0, NonZeroU32::MIN, now),
            Err(ClientFault::CacheProtocol)
        );
        let (_, offered) = exchange.take_control(now).unwrap().unwrap();
        exchange.control_sent(offered, now).unwrap();
        assert_eq!(
            exchange.read(1, NonZeroU32::MIN, now),
            Err(ClientFault::CacheProtocol)
        );
        assert_eq!(
            exchange.read(0, NonZeroU32::new(4).unwrap(), now),
            Err(ClientFault::CacheProtocol)
        );
        assert_eq!(exchange.finish(true, now), Err(ClientFault::CacheProtocol));
        exchange.finish(false, now).unwrap();
        assert!(exchange.ready());
        assert_eq!(exchange.cache.len(), 3);
        exchange.advance(now).unwrap();
        assert_eq!(exchange.cache.len(), 2);
        assert!(exchange.get(snapshot(2).key()).is_some());
    }

    // Ready 与 Read 在期限边界先报超时，迟到成功消息不能越过后续 advance 发布状态。
    #[test]
    fn late_read_and_ready_cannot_advance_the_quote_phase() {
        let now = Instant::now();
        let mut exchange = CacheExchange::new(source(1), 1);
        let duration = exchange.cache.limits.max_duration;
        let (_, offered) = exchange.take_control(now).unwrap().unwrap();
        exchange.control_sent(offered, now).unwrap();
        assert_eq!(
            exchange.read(0, NonZeroU32::MIN, now + duration),
            Err(ClientFault::CacheTimedOut)
        );
        assert!(matches!(exchange.phase, Phase::AwaitingRead));

        let mut exchange = CacheExchange::new(source(1), 1);
        let (_, offered) = exchange.take_control(now).unwrap().unwrap();
        exchange.control_sent(offered, now).unwrap();
        exchange.read(0, NonZeroU32::MIN, now).unwrap();
        exchange.advance(now).unwrap();
        let (_, sent) = exchange.take_control(now).unwrap().unwrap();
        exchange.control_sent(sent, now).unwrap();
        assert_eq!(
            exchange.finish(true, now + duration),
            Err(ClientFault::CacheTimedOut)
        );
        assert!(!exchange.ready());
    }

    // 断线后候选逐条释放，目录清空前不提前释放其余旧快照。
    #[test]
    fn disconnected_cache_releases_only_the_per_tick_number_of_candidates() {
        let mut exchange = CacheExchange::new(source(3), 3);
        let retained = Arc::clone(&exchange.cache.chunks.last_key_value().unwrap().1.snapshot);
        assert_eq!(Arc::strong_count(&retained), 2);
        assert!(!exchange.retire_disconnected());
        assert_eq!(exchange.cache.len(), 2);
        assert_eq!(Arc::strong_count(&retained), 2);
        assert!(!exchange.retire_disconnected());
        assert!(exchange.retire_disconnected());
        assert_eq!(Arc::strong_count(&retained), 1);
    }
}
