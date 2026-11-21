use std::{
    collections::{BTreeMap, btree_map::Entry},
    num::NonZeroU32,
    time::Instant,
};

use net::{CacheEntry, SendRejected, ServerControl, ServerTransport};
use space::ChunkKey;
use world_state::{ChunkContentId, WorldId};

use crate::{DisconnectReason, HostCacheLimits};

type OrderKey = (u32, [i64; 3]);
type Entries = BTreeMap<OrderKey, CacheEntry>;

#[derive(Clone, Copy)]
pub(crate) struct CacheClaim {
    pub(crate) world: WorldId,
    pub(crate) content: content::ContentId,
    pub(crate) entries: u64,
    pub(crate) page_entries: NonZeroU32,
    pub(crate) at: Instant,
}

struct Receiving {
    total: u64,
    received: u64,
    credit: NonZeroU32,
    requested: bool,
    page: Option<std::vec::IntoIter<CacheEntry>>,
    entries: Entries,
}

enum Stage {
    Unoffered,
    Receiving(Box<Receiving>),
    Publishing(Option<Entries>),
    Ready(Entries),
    Declined,
    Retiring(Entries),
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheControlId {
    Read { offset: u64, credit: NonZeroU32 },
    Ready { accepted: bool },
}

/// 连接报价只有完整验证后才成为只读提示，从不承担确认持有账的职责。
pub(crate) struct CacheExchange {
    stage: Stage,
    started: Option<Instant>,
    max_duration: Option<std::time::Duration>,
    control: Option<ServerControl>,
    #[cfg(test)]
    work_done: usize,
}

impl CacheExchange {
    pub(crate) fn new() -> Self {
        Self {
            stage: Stage::Unoffered,
            started: None,
            max_duration: None,
            control: None,
            #[cfg(test)]
            work_done: 0,
        }
    }

    pub(crate) fn required_bytes(entries: usize, page: usize) -> Option<usize> {
        size_of::<Self>()
            .checked_add(size_of::<Receiving>())?
            .checked_add(entries.checked_mul(size_of::<(OrderKey, CacheEntry)>())?)?
            .checked_add(entries.min(page).checked_mul(size_of::<CacheEntry>())?)
    }

    pub(crate) fn offer(
        &mut self,
        claim: CacheClaim,
        expected: (WorldId, content::ContentId),
        limits: HostCacheLimits,
    ) -> Result<(), DisconnectReason> {
        let CacheClaim {
            world,
            content,
            entries,
            page_entries,
            at,
        } = claim;
        if !matches!(self.stage, Stage::Unoffered) || (world, content) != expected {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.started = Some(at);
        self.max_duration = Some(limits.max_duration);
        let count = usize::try_from(entries).ok();
        let accepted = count.is_some_and(|count| {
            count <= limits.entries_per_connection.get()
                && Self::required_bytes(count, limits.page_entries.get() as usize)
                    .is_some_and(|bytes| bytes <= limits.metadata_bytes_per_connection.get())
        });
        if !accepted || entries == 0 {
            self.stage = Stage::Publishing(accepted.then(Entries::new));
            self.control = Some(ServerControl::CacheReady { accepted });
            return Ok(());
        }
        let work_credit =
            u32::try_from(limits.entries_per_tick_per_connection.get()).unwrap_or(u32::MAX);
        let credit = NonZeroU32::new(
            page_entries
                .get()
                .min(limits.page_entries.get())
                .min(work_credit),
        )
        .ok_or(DisconnectReason::Capacity)?;
        self.stage = Stage::Receiving(Box::new(Receiving {
            total: entries,
            received: 0,
            credit,
            requested: false,
            page: None,
            entries: Entries::new(),
        }));
        self.control = Some(ServerControl::CacheRead { offset: 0, credit });
        Ok(())
    }

    pub(crate) fn page(
        &mut self,
        offset: u64,
        entries: Box<[CacheEntry]>,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(now)?;
        let Stage::Receiving(receiving) = &mut self.stage else {
            return Err(DisconnectReason::InvalidRequest);
        };
        let remaining = receiving
            .total
            .checked_sub(receiving.received)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let expected = remaining.min(u64::from(receiving.credit.get()));
        if !receiving.requested
            || receiving.page.is_some()
            || offset != receiving.received
            || expected == 0
            || u64::try_from(entries.len()).ok() != Some(expected)
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        receiving.requested = false;
        receiving.page = Some(entries.into_vec().into_iter());
        Ok(())
    }

    pub(crate) fn check_deadline(&self, now: Instant) -> Result<(), DisconnectReason> {
        if self
            .started
            .zip(self.max_duration)
            .is_some_and(|(started, duration)| now.saturating_duration_since(started) >= duration)
        {
            return Err(DisconnectReason::TimedOut);
        }
        Ok(())
    }

    pub(crate) fn advance(
        &mut self,
        limits: HostCacheLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(now)?;
        #[cfg(test)]
        {
            self.work_done = 0;
        }
        for _ in 0..limits.entries_per_tick_per_connection.get() {
            if !self.step()? {
                break;
            }
            #[cfg(test)]
            {
                self.work_done += 1;
            }
        }
        Ok(())
    }

    fn step(&mut self) -> Result<bool, DisconnectReason> {
        let Stage::Receiving(receiving) = &mut self.stage else {
            return Ok(false);
        };
        let Some(page) = &mut receiving.page else {
            return Ok(false);
        };
        if let Some(entry) = page.next() {
            let Entry::Vacant(slot) = receiving.entries.entry(order_key(entry.key)) else {
                return Err(DisconnectReason::InvalidRequest);
            };
            slot.insert(entry);
            receiving.received = receiving
                .received
                .checked_add(1)
                .ok_or(DisconnectReason::Capacity)?;
            return Ok(true);
        }
        receiving.page = None;
        if receiving.received == receiving.total {
            let previous = std::mem::replace(&mut self.stage, Stage::Declined);
            let Stage::Receiving(receiving) = previous else {
                return Err(DisconnectReason::InvalidRequest);
            };
            self.stage = Stage::Publishing(Some(receiving.entries));
            self.control = Some(ServerControl::CacheReady { accepted: true });
        } else {
            self.control = Some(ServerControl::CacheRead {
                offset: receiving.received,
                credit: receiving.credit,
            });
        }
        Ok(true)
    }

    pub(crate) fn control_id(&self) -> Option<CacheControlId> {
        match self.control.as_ref()? {
            ServerControl::CacheRead { offset, credit } => Some(CacheControlId::Read {
                offset: *offset,
                credit: *credit,
            }),
            ServerControl::CacheReady { accepted } => Some(CacheControlId::Ready {
                accepted: *accepted,
            }),
            _ => None,
        }
    }

    pub(crate) fn send(
        &mut self,
        transport: &mut dyn ServerTransport,
        budget: &mut usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(now)?;
        if *budget == 0 {
            return Ok(());
        }
        let Some(control) = self.control.take() else {
            return Ok(());
        };
        match transport.try_send_control(control) {
            Ok(()) => {
                *budget -= 1;
                match &mut self.stage {
                    Stage::Receiving(receiving) => receiving.requested = true,
                    Stage::Publishing(_) => {
                        let previous = std::mem::replace(&mut self.stage, Stage::Declined);
                        if let Stage::Publishing(Some(entries)) = previous {
                            self.stage = Stage::Ready(entries);
                        }
                        self.started = None;
                    }
                    _ => return Err(DisconnectReason::InvalidRequest),
                }
                Ok(())
            }
            Err(SendRejected::Full(control)) => {
                self.control = Some(control);
                Ok(())
            }
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }

    pub(crate) fn seal(&mut self, now: Instant) -> Result<(), DisconnectReason> {
        self.check_deadline(now)?;
        match self.stage {
            Stage::Unoffered => self.stage = Stage::Declined,
            Stage::Ready(_) | Stage::Declined => {}
            _ => return Err(DisconnectReason::InvalidRequest),
        }
        Ok(())
    }

    pub(crate) fn matches(&self, key: ChunkKey, content: ChunkContentId) -> bool {
        let Stage::Ready(entries) = &self.stage else {
            return false;
        };
        entries
            .get(&order_key(key))
            .is_some_and(|entry| entry.content == content)
    }

    pub(crate) fn disconnect(&mut self) {
        let previous = std::mem::replace(&mut self.stage, Stage::Retired);
        self.stage = match previous {
            Stage::Receiving(receiving) => Stage::Retiring(receiving.entries),
            Stage::Publishing(Some(entries)) | Stage::Ready(entries) | Stage::Retiring(entries) => {
                Stage::Retiring(entries)
            }
            _ => Stage::Retired,
        };
        self.control = None;
        self.started = None;
    }

    pub(crate) const fn retired(&self) -> bool {
        matches!(self.stage, Stage::Retired)
    }

    pub(crate) fn retire_step(&mut self, work: usize) -> bool {
        #[cfg(test)]
        {
            self.work_done = 0;
        }
        let Stage::Retiring(entries) = &mut self.stage else {
            return true;
        };
        for _ in 0..work {
            if entries.pop_first().is_none() {
                break;
            }
            #[cfg(test)]
            {
                self.work_done += 1;
            }
        }
        if entries.is_empty() {
            self.stage = Stage::Retired;
            return true;
        }
        false
    }

    #[cfg(test)]
    pub(crate) const fn work_done(&self) -> usize {
        self.work_done
    }

    #[cfg(test)]
    pub(crate) fn retained_entries(&self) -> usize {
        match &self.stage {
            Stage::Receiving(receiving) => receiving.entries.len(),
            Stage::Publishing(Some(entries)) | Stage::Ready(entries) | Stage::Retiring(entries) => {
                entries.len()
            }
            _ => 0,
        }
    }
}

fn order_key(key: ChunkKey) -> OrderKey {
    (key.space().0, key.coords())
}

#[cfg(test)]
mod tests {
    use crate::tests::support::RECEIVE_LIMITS;

    use std::{num::NonZeroUsize, time::Duration};

    use net::{ClientTransport, LocalLimits, QueueLimits, ReceiveError, local_connection};
    use space::SpaceId;

    use super::*;

    fn limits() -> HostCacheLimits {
        HostCacheLimits::for_capacity(NonZeroUsize::new(4).unwrap(), Duration::from_secs(5))
            .unwrap()
    }

    fn context() -> (WorldId, content::ContentId) {
        (
            WorldId::new(uuid::Uuid::from_u128(1)),
            content::compile(&[]).unwrap().id(),
        )
    }

    fn claim(entries: u64, at: Instant) -> CacheClaim {
        let (world, content) = context();
        CacheClaim {
            world,
            content,
            entries,
            page_entries: NonZeroU32::new(2).unwrap(),
            at,
        }
    }

    fn entry(x: i64) -> CacheEntry {
        CacheEntry {
            key: ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap(),
            content: ChunkContentId::from_hash(blake3::hash(&x.to_be_bytes())),
        }
    }

    fn connection() -> (net::LocalClient, net::LocalServer) {
        let queue = QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(100_000).unwrap(),
        };
        local_connection(LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        })
    }

    // 页 credit 由双方页长与处理预算共同约束，完整输入及 Ready 接纳前不公开提示。
    #[test]
    fn complete_inventory_becomes_visible_only_after_ready_is_accepted() {
        let now = Instant::now();
        let mut limits = limits();
        limits.entries_per_tick_per_connection = NonZeroUsize::MIN;
        let mut cache = CacheExchange::new();
        let (mut client, mut server) = connection();
        cache.offer(claim(2, now), context(), limits).unwrap();
        assert!(cache.seal(now).is_err());
        assert!(!cache.matches(entry(0).key, entry(0).content));
        assert!(
            cache
                .page(0, vec![entry(0)].into_boxed_slice(), now)
                .is_err()
        );
        cache.send(&mut server, &mut 1, now).unwrap();
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::CacheRead {
                offset: 0,
                credit: NonZeroU32::MIN
            }
        );
        cache
            .page(0, vec![entry(0)].into_boxed_slice(), now)
            .unwrap();
        cache.advance(limits, now).unwrap();
        assert_eq!(cache.work_done(), 1);
        assert!(!cache.matches(entry(0).key, entry(0).content));
        cache.advance(limits, now).unwrap();
        cache.send(&mut server, &mut 1, now).unwrap();
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::CacheRead {
                offset: 1,
                credit: NonZeroU32::MIN
            }
        );
        cache
            .page(1, vec![entry(1)].into_boxed_slice(), now)
            .unwrap();
        cache.advance(limits, now).unwrap();
        cache.advance(limits, now).unwrap();
        assert!(!cache.matches(entry(1).key, entry(1).content));
        assert!(cache.seal(now).is_err());
        cache.send(&mut server, &mut 1, now).unwrap();
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::CacheReady { accepted: true }
        );
        cache.seal(now).unwrap();
        assert!(cache.matches(entry(0).key, entry(0).content));
        assert!(cache.matches(entry(1).key, entry(1).content));
    }

    // 不同世界、不同解释上下文与首订阅后的迟到报价均不改变现有生命周期。
    #[test]
    fn wrong_context_duplicate_offer_and_late_offer_are_rejected() {
        let now = Instant::now();
        let mut cache = CacheExchange::new();
        let mut wrong = claim(0, now);
        wrong.world = WorldId::new(uuid::Uuid::from_u128(2));
        assert!(cache.offer(wrong, context(), limits()).is_err());
        let source = content::PackSource::parse(
            &format!(
                r#"{{"format_version":{},"id":"cache-test","dependencies":[]}}"#,
                content::SOURCE_FORMAT_VERSION
            ),
            r#"[{"operation":"define","id":"cache-test:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        let wrong_content = content::compile(&[source]).unwrap().id();
        wrong = claim(0, now);
        wrong.content = wrong_content;
        assert!(cache.offer(wrong, context(), limits()).is_err());
        cache.offer(claim(0, now), context(), limits()).unwrap();
        assert!(cache.offer(claim(0, now), context(), limits()).is_err());
        let mut sealed = CacheExchange::new();
        sealed.seal(now).unwrap();
        assert!(sealed.offer(claim(0, now), context(), limits()).is_err());
    }

    // 容量不足明确拒绝优化，空清单正常接纳；两者均等待响应接纳后才允许订阅。
    #[test]
    fn empty_and_over_capacity_offers_finish_without_requesting_pages() {
        let now = Instant::now();
        for (entries, accepted) in [(0, true), (5, false), (u64::MAX, false)] {
            let mut cache = CacheExchange::new();
            let (mut client, mut server) = connection();
            cache
                .offer(claim(entries, now), context(), limits())
                .unwrap();
            assert!(cache.seal(now).is_err());
            cache.send(&mut server, &mut 1, now).unwrap();
            assert_eq!(
                client.try_receive_control(RECEIVE_LIMITS).unwrap(),
                ServerControl::CacheReady { accepted }
            );
            assert_eq!(
                client.try_receive_control(RECEIVE_LIMITS),
                Err(ReceiveError::Empty)
            );
            cache.seal(now).unwrap();
            assert!(!cache.matches(entry(0).key, entry(0).content));
        }
    }

    // 精确元数据费用可接纳，少一字节只拒绝本次报价，溢出配置保留明确错误。
    #[test]
    fn metadata_budget_is_checked_at_the_exact_boundary() {
        let now = Instant::now();
        let required = CacheExchange::required_bytes(2, 2).unwrap();
        for (bytes, accepted) in [(required, true), (required - 1, false)] {
            let mut limits = limits();
            limits.page_entries = NonZeroU32::new(2).unwrap();
            limits.metadata_bytes_per_connection = NonZeroUsize::new(bytes).unwrap();
            let mut cache = CacheExchange::new();
            let (mut client, mut server) = connection();
            cache.offer(claim(2, now), context(), limits).unwrap();
            cache.send(&mut server, &mut 1, now).unwrap();
            match client.try_receive_control(RECEIVE_LIMITS).unwrap() {
                ServerControl::CacheRead { .. } => assert!(accepted),
                ServerControl::CacheReady { accepted: false } => assert!(!accepted),
                other => panic!("unexpected control: {other:?}"),
            }
        }
        assert!(CacheExchange::required_bytes(usize::MAX, 2).is_none());
        assert!(HostCacheLimits::for_capacity(NonZeroUsize::MAX, Duration::from_secs(1)).is_err());
    }

    // 未发 credit、错误偏移、短页、长页和同 credit 的第二页均拒绝且不启用候选。
    #[test]
    fn page_offset_length_and_single_credit_are_validated() {
        let now = Instant::now();
        let mut cache = CacheExchange::new();
        let (_client, mut server) = connection();
        cache.offer(claim(3, now), context(), limits()).unwrap();
        assert!(
            cache
                .page(0, vec![entry(0), entry(1)].into_boxed_slice(), now)
                .is_err()
        );
        cache.send(&mut server, &mut 1, now).unwrap();
        assert!(
            cache
                .page(1, vec![entry(0), entry(1)].into_boxed_slice(), now)
                .is_err()
        );
        assert!(
            cache
                .page(0, vec![entry(0)].into_boxed_slice(), now)
                .is_err()
        );
        assert!(
            cache
                .page(
                    0,
                    vec![entry(0), entry(1), entry(2)].into_boxed_slice(),
                    now
                )
                .is_err()
        );
        cache
            .page(0, vec![entry(0), entry(1)].into_boxed_slice(), now)
            .unwrap();
        assert!(
            cache
                .page(0, vec![entry(0), entry(1)].into_boxed_slice(), now)
                .is_err()
        );
        assert!(!cache.matches(entry(0).key, entry(0).content));
    }

    // 重复键在逐项验证时终止，已经收集的前缀保持私有并可分预算退休。
    #[test]
    fn duplicate_entries_never_publish_a_partial_inventory() {
        let now = Instant::now();
        let mut cache = CacheExchange::new();
        let (_client, mut server) = connection();
        cache.offer(claim(2, now), context(), limits()).unwrap();
        cache.send(&mut server, &mut 1, now).unwrap();
        cache
            .page(0, vec![entry(0), entry(0)].into_boxed_slice(), now)
            .unwrap();
        assert!(matches!(
            cache.advance(limits(), now),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(cache.retained_entries(), 1);
        assert!(!cache.matches(entry(0).key, entry(0).content));
        cache.disconnect();
        assert!(!cache.retire_step(0));
        assert!(cache.retire_step(1));
        assert_eq!(cache.retained_entries(), 0);
    }

    // 发送背压保留原 credit 和固定期限，清空队列后才允许响应该页。
    #[test]
    fn backpressure_preserves_credit_and_the_absolute_deadline() {
        let now = Instant::now();
        let mut cache = CacheExchange::new();
        let (mut client, mut server) = connection();
        server
            .try_send_control(ServerControl::CacheReady { accepted: false })
            .unwrap();
        cache.offer(claim(2, now), context(), limits()).unwrap();
        cache.send(&mut server, &mut 1, now).unwrap();
        assert!(
            cache
                .page(0, vec![entry(0), entry(1)].into_boxed_slice(), now)
                .is_err()
        );
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::CacheReady { accepted: false }
        );
        cache.send(&mut server, &mut 1, now).unwrap();
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::CacheRead {
                offset: 0,
                credit: NonZeroU32::new(2).unwrap()
            }
        );
        cache
            .page(0, vec![entry(0), entry(1)].into_boxed_slice(), now)
            .unwrap();
        assert!(matches!(
            cache.advance(limits(), now + limits().max_duration),
            Err(DisconnectReason::TimedOut)
        ));
        assert!(!cache.matches(entry(0).key, entry(0).content));
    }

    // Page 与 Ready 发送在期限边界先终止报价，不等待 advance 才识别迟到状态推进。
    #[test]
    fn expired_page_and_ready_send_are_rejected_before_state_changes() {
        let now = Instant::now();
        let limits = limits();
        let mut cache = CacheExchange::new();
        let (_client, mut server) = connection();
        cache.offer(claim(1, now), context(), limits).unwrap();
        cache.send(&mut server, &mut 1, now).unwrap();
        assert!(matches!(
            cache.page(
                0,
                vec![entry(0)].into_boxed_slice(),
                now + limits.max_duration
            ),
            Err(DisconnectReason::TimedOut)
        ));
        assert_eq!(cache.retained_entries(), 0);

        let mut cache = CacheExchange::new();
        cache.offer(claim(0, now), context(), limits).unwrap();
        assert!(matches!(
            cache.send(&mut server, &mut 1, now + limits.max_duration),
            Err(DisconnectReason::TimedOut)
        ));
    }

    // 完整提示与断线中的接收前缀均逐条退休，不随连接报告继续持有元数据。
    #[test]
    fn disconnect_retires_the_inventory_across_bounded_steps() {
        let now = Instant::now();
        let mut cache = CacheExchange::new();
        let (mut client, mut server) = connection();
        cache.offer(claim(2, now), context(), limits()).unwrap();
        cache.send(&mut server, &mut 1, now).unwrap();
        client.try_receive_control(RECEIVE_LIMITS).unwrap();
        cache
            .page(0, vec![entry(1), entry(0)].into_boxed_slice(), now)
            .unwrap();
        cache.advance(limits(), now).unwrap();
        cache.send(&mut server, &mut 1, now).unwrap();
        assert!(cache.matches(entry(0).key, entry(0).content));
        cache.disconnect();
        assert_eq!(cache.retained_entries(), 2);
        assert!(!cache.retire_step(1));
        assert_eq!(cache.retained_entries(), 1);
        assert!(cache.retire_step(1));
        assert_eq!(cache.retained_entries(), 0);
    }
}
