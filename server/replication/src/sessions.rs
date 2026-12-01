use std::{any::Any, cmp::Ordering, num::NonZeroU64, time::Instant};

use edit::EditCommand;
use net::{
    EditOutcome, EditRejectReason, MotionInput, MotionPose, MotionRejection, MotionResponse,
    SessionId,
};
use space::ChunkKey;
use world::Residency;
use world_state::SavedWatermark;
use worldgen::Generator;

use crate::{
    AdmissionControl, DisconnectReason, EditDispatch, EditTicket, PickDispatch, SessionLimits,
    session::{MotionWork, Session, apply_default_edit},
};

/// 逐连接同步、对账、缓存报价与持有账审计的聚合会话表。
pub struct ServerSessions {
    sessions: Vec<Session>,
    next_interest: u64,
    request_start: usize,
    motion_start: usize,
    limits: SessionLimits,
    watermark: Option<SavedWatermark>,
}

impl ServerSessions {
    /// 按连接上限预分配会话表并保存本轮运行预算。
    #[must_use]
    pub fn new(limits: SessionLimits) -> Self {
        Self {
            sessions: Vec::with_capacity(limits.connections.get()),
            next_interest: 0,
            request_start: 0,
            motion_start: 0,
            limits,
            watermark: None,
        }
    }

    /// 从接纳控制端取出当前排队连接并安装到会话表，单次最多取满连接上限。
    pub fn accept_queued(&mut self, control: &AdmissionControl) {
        for _ in 0..self.limits.connections.get() {
            let Some(connection) = control.take_connection() else {
                break;
            };
            let mut session = Session::new(connection);
            if let Some(watermark) = self.watermark {
                session.queue_watermark(watermark);
            }
            self.sessions.push(session);
        }
    }

    /// 按会话注册顺序枚举仍持有活连接的身份。
    pub fn active_session_ids(&self) -> impl Iterator<Item = SessionId> + '_ {
        self.sessions
            .iter()
            .filter(|session| session.is_active())
            .map(Session::id)
    }

    /// 逐活跃会话最多推进一个待处理运动输入，并保存准备完成的响应。
    ///
    /// `advance` 返回 `None` 时原输入保持在会话槽中等待后续地形就绪。范围谓词只对
    /// 会话当前获准且未退役的订阅范围返回 true，其中包含批准的输入 halo。每次调用
    /// 从上次之后的会话开始轮转，避免共享准备预算长期偏向固定会话。
    pub fn advance_motion(
        &mut self,
        mut advance: impl FnMut(
            SessionId,
            MotionInput,
            &dyn Fn(ChunkKey) -> bool,
        ) -> Option<MotionResponse>,
    ) {
        let count = self.sessions.len();
        if count == 0 {
            return;
        }
        let cursor = self.motion_start % count;
        let Some(start) = (0..count)
            .map(|offset| (cursor + offset) % count)
            .find(|&index| self.sessions[index].is_active())
        else {
            self.motion_start = (cursor + 1) % count;
            return;
        };
        self.motion_start = (start + 1) % count;
        let (before, after) = self.sessions.split_at_mut(start);
        for session in after.iter_mut().chain(before) {
            if session.is_active() {
                session.advance_motion(&mut advance);
            }
        }
    }

    /// 在宿主固定 tick 接纳出生请求并结束已出生会话的输入槽。
    ///
    /// 每个不同的实际宿主 tick 对每个流最多调用一次 `step`。出生等待以 `None`
    /// 表示；出生拒绝和成功分别产生明确结果。已出生流每 tick 都调用 `Step`，其中
    /// `None` 意图表示该槽没有输入，回调未成功推进时仍会生成处理进度。输入批只保留
    /// 当前已结束 tick 之后、`future_ticks` 窗口以内的首个目标意图。范围谓词只允许
    /// 当前获准且未退役的订阅区域读取。
    pub fn advance_motion_stream(
        &mut self,
        tick: NonZeroU64,
        future_ticks: NonZeroU64,
        mut step: impl FnMut(
            SessionId,
            MotionWork,
            &dyn Fn(ChunkKey) -> bool,
        ) -> Option<Result<MotionPose, MotionRejection>>,
    ) {
        let count = self.sessions.len();
        if count == 0 {
            return;
        }
        let cursor = self.motion_start % count;
        self.motion_start = (cursor + 1) % count;
        let (before, after) = self.sessions.split_at_mut(cursor);
        for session in after.iter_mut().chain(before) {
            if session.is_active() {
                session.advance_motion_stream(tick, future_ticks, &mut step);
            }
        }
    }

    /// 记录并向全部活跃连接广播最新已保存耐久水位，新接入连接会自动取得该初值。
    pub fn set_watermark(&mut self, watermark: SavedWatermark) {
        if let Some(existing) = self.watermark
            && existing
                .point()
                .compare(watermark.point())
                .is_ok_and(|order| order != Ordering::Less)
        {
            return;
        }
        self.watermark = Some(watermark);
        for session in &mut self.sessions {
            session.queue_watermark(watermark);
        }
    }

    /// 逐连接接收并处理客户端控制消息，故障连接立即转入退役并发布终态。
    pub fn receive_requests<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        budget_per_connection: usize,
        clock: &mut impl FnMut() -> Instant,
    ) {
        self.receive_requests_with_edits(
            residency,
            budget_per_connection,
            clock,
            apply_default_edit,
        );
    }

    /// 逐连接接收控制消息，并通过外部回调执行编辑命令与存储容量预留。
    pub fn receive_requests_with_edits<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        budget_per_connection: usize,
        clock: &mut impl FnMut() -> Instant,
        mut handle_edit: impl FnMut(&mut Residency<G>, &EditCommand) -> EditOutcome,
    ) {
        self.receive_requests_with_dispatch(
            residency,
            budget_per_connection,
            clock,
            None,
            |world, _, command| EditDispatch::Ready(handle_edit(world, command)),
        );
    }

    /// 接纳编辑并提供后台回报凭证；返回延迟时为本操作保留有界回执槽。
    ///
    /// `after` 指定本轮从该会话的下一位开始；该会话已移出会话表或未指定时沿用普通轮转。
    /// 每个会话仍按原控制消息顺序处理，普通轮转从本轮起点的下一位接续。
    pub fn receive_requests_with_dispatch<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        budget_per_connection: usize,
        clock: &mut impl FnMut() -> Instant,
        after: Option<SessionId>,
        mut handle_edit: impl FnMut(&mut Residency<G>, EditTicket, &EditCommand) -> EditDispatch,
    ) {
        self.receive_requests_with_picks(
            residency,
            budget_per_connection,
            clock,
            after,
            |world, ticket, command, picked| {
                if picked.is_some() {
                    EditDispatch::Ready(EditOutcome::Rejected(EditRejectReason::InvalidContent))
                } else {
                    handle_edit(world, ticket, command)
                }
            },
        );
    }

    /// 接纳普通编辑和选取编辑，由宿主实现原视线的地形复核。
    ///
    /// 提供 `PickDispatch` 时，命令仅用于预检编辑范围，尚未经权威地形验证。
    /// 该回调必须先验证命中，才可执行或准备影响世界的操作。
    pub fn receive_requests_with_picks<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        budget_per_connection: usize,
        clock: &mut impl FnMut() -> Instant,
        after: Option<SessionId>,
        mut handle_edit: impl FnMut(
            &mut Residency<G>,
            EditTicket,
            &EditCommand,
            Option<PickDispatch<'_>>,
        ) -> EditDispatch,
    ) {
        let count = self.sessions.len();
        if count == 0 {
            return;
        }
        let start = after
            .and_then(|id| self.sessions.iter().position(|session| session.id() == id))
            .map_or(self.request_start, |index| index + 1)
            % count;
        self.request_start = (start + 1) % count;
        let (before, after) = self.sessions.split_at_mut(start);
        for session in after.iter_mut().chain(before) {
            if let Err(reason) = session.requests_with_edits(
                residency,
                &mut self.next_interest,
                self.limits,
                budget_per_connection,
                clock,
                &mut handle_edit,
            ) {
                session.disconnect(reason, residency);
            }
        }
    }

    /// 核对仍持有后台操作的会话当前能否读取指定区块。
    #[must_use]
    pub fn edit_allows(&self, ticket: EditTicket, key: ChunkKey) -> bool {
        self.sessions
            .iter()
            .any(|session| session.holds_edit(ticket) && session.wants_active(key))
    }

    /// 在模拟线程按原会话和操作凭证完成后台编辑。
    ///
    /// 旧凭证直接丢弃；兴趣已改变时产生拒绝回执，均不调用发布回调。返回延迟可保留槽位重试。
    pub fn complete_edit<G: Generator + 'static>(
        &mut self,
        ticket: EditTicket,
        residency: &mut Residency<G>,
        finish: impl FnOnce(&mut Residency<G>, &EditCommand) -> EditDispatch,
    ) {
        let Some(session) = self
            .sessions
            .iter_mut()
            .find(|session| session.holds_edit(ticket))
        else {
            return;
        };
        if let Err(reason) = session.finish_edit(ticket, residency, finish) {
            session.disconnect(reason, residency);
        }
    }

    /// 按会话注册顺序断开所有仍订阅包含指定 Chunk 的会话。
    pub fn disconnect_wanting<G: Generator + 'static>(
        &mut self,
        key: ChunkKey,
        reason: DisconnectReason,
        residency: &mut Residency<G>,
    ) {
        let mut targets = self
            .sessions
            .iter_mut()
            .filter(|session| session.wants(key))
            .peekable();
        let mut remaining = Some(reason);
        while let Some(session) = targets.next() {
            let Some(current) = (if targets.peek().is_some() {
                remaining.clone()
            } else {
                remaining.take()
            }) else {
                break;
            };
            session.disconnect(current, residency);
        }
    }

    /// 逐连接推进准备、发送、审计与分步退役，并回收已完全退役的会话槽。
    pub fn supply<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        budget_per_connection: usize,
        clock: &mut impl FnMut() -> Instant,
    ) {
        for session in &mut self.sessions {
            if let Err(reason) =
                session.supply_with_clock(residency, self.limits, budget_per_connection, clock)
            {
                session.disconnect(reason, residency);
            }
        }
        let mut index = 0;
        let request_start = self.request_start;
        let motion_start = self.motion_start;
        self.sessions.retain(|session| {
            let keep = !session.retirement_complete();
            if !keep {
                if index < request_start {
                    self.request_start -= 1;
                }
                if index < motion_start {
                    self.motion_start -= 1;
                }
            }
            index += 1;
            keep
        });
        if self.request_start >= self.sessions.len() {
            self.request_start = 0;
        }
        if self.motion_start >= self.sessions.len() {
            self.motion_start = 0;
        }
    }

    /// 在独立 panic 防护内逐条结束全部活跃及退役中的会话，确保所有连接均完成清理。
    ///
    /// # Errors
    ///
    /// 任一会话析构或清理过程中发生 panic 时，完成剩余会话清理后返回首个捕获的 panic 载荷。
    pub fn finish<G: Generator + 'static>(
        self,
        residency: &mut Residency<G>,
    ) -> Result<(), Box<dyn Any + Send>> {
        let mut first_panic = None;
        for session in self.sessions {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                session.finish(residency);
            }));
            if let Err(payload) = result
                && first_panic.is_none()
            {
                first_panic = Some(payload);
            }
        }
        match first_panic {
            Some(payload) => Err(payload),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::{NonZeroU64, NonZeroUsize},
        sync::{Arc, Mutex},
        time::Duration,
    };

    use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
    use net::{
        ChunkResult, ClientControl, InterestCapacity, InterestRequest, InterestVersion,
        PayloadSharing, ReceiveError, ReceiveLimits, SendRejected, ServerControl, ServerTransport,
        SubscriptionId,
    };
    use space::{RegionId, SpaceId, WorldPos};
    use voxel::{ChunkData, ChunkIndex, VoxelSample};
    use world::ResidencyLimits;
    use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
    use worldgen::DensityBounds;

    use super::*;
    use crate::{AdmissionGuard, AuditLimits, CacheLimits, ConnectionEnd, InterestLimits};

    struct AirGenerator {
        content: Arc<CompiledContent>,
    }

    impl Generator for AirGenerator {
        type Scratch = ();

        fn content(&self) -> &Arc<CompiledContent> {
            &self.content
        }

        fn input_id(&self, _space: SpaceId) -> GenerationId {
            GenerationId::from_hash(blake3::hash(b"replication-sessions-test"))
        }

        fn point(&self, _pos: WorldPos) -> VoxelSample {
            VoxelSample::AIR
        }

        fn bounds(&self, _region: RegionId) -> DensityBounds {
            DensityBounds { min: 255, max: 255 }
        }

        fn chunk(
            &self,
            _key: ChunkKey,
            _scratch: &mut Self::Scratch,
        ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
            ContentChunk::new(
                Arc::clone(&self.content),
                ChunkData::uniform(VoxelSample::AIR),
            )
        }
    }

    struct RecordingTransport {
        id: usize,
        dropped: Arc<Mutex<Vec<usize>>>,
        panic_on_drop: Option<&'static str>,
    }

    impl ServerTransport for RecordingTransport {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Shared
        }

        fn try_send_control(
            &mut self,
            _: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            Ok(())
        }

        fn try_send_chunk(&mut self, _: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
            Ok(())
        }

        fn try_receive(&mut self, _: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
            Err(ReceiveError::Empty)
        }
    }

    impl Drop for RecordingTransport {
        fn drop(&mut self) {
            self.dropped.lock().unwrap().push(self.id);
            if let Some(message) = self.panic_on_drop {
                panic!("{message}");
            }
        }
    }

    struct TrackedLocalServer {
        id: usize,
        inner: net::LocalServer,
        dropped: Arc<Mutex<Vec<usize>>>,
    }

    impl ServerTransport for TrackedLocalServer {
        fn payload_sharing(&self) -> PayloadSharing {
            self.inner.payload_sharing()
        }

        fn try_send_control(
            &mut self,
            message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            self.inner.try_send_control(message)
        }

        fn try_send_chunk(
            &mut self,
            message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            self.inner.try_send_chunk(message)
        }

        fn try_receive(&mut self, limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
            self.inner.try_receive(limits)
        }
    }

    impl Drop for TrackedLocalServer {
        fn drop(&mut self) {
            self.dropped.lock().unwrap().push(self.id);
        }
    }

    fn test_residency() -> Residency<AirGenerator> {
        let source = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let generator = Arc::new(AirGenerator {
            content: Arc::new(compile(&[source]).unwrap()),
        });
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(11)),
            epoch: RunEpoch::FIRST,
        };
        Residency::new(
            run,
            generator,
            ResidencyLimits {
                max_interest_work: NonZeroUsize::new(16).unwrap(),
                max_in_flight: NonZeroUsize::new(16).unwrap(),
                max_resident_chunks: NonZeroUsize::new(16).unwrap(),
                max_resident_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            },
        )
    }

    fn test_limits(connections: usize) -> SessionLimits {
        let count = |value| NonZeroUsize::new(value).unwrap();
        let max_wait = Duration::from_secs(5);
        SessionLimits {
            connections: count(connections),
            subscriptions_per_connection: NonZeroUsize::MIN,
            interest: InterestLimits {
                max_display_radius: 0,
                max_retention_extra: 0,
                max_input_halo: 0,
            },
            held_chunks_per_subscription: NonZeroUsize::MIN,
            receive: ReceiveLimits {
                owned_bytes: count(1_000_000),
                construction_extra_bytes: 0,
            },
            pending_payload_bytes: count(1_000_000),
            batch_max_age: max_wait,
            audit: AuditLimits::for_capacity(NonZeroUsize::MIN, max_wait).unwrap(),
            cache: CacheLimits::for_capacity(NonZeroUsize::MIN, max_wait).unwrap(),
        }
    }

    fn subscribe(session: net::SessionId, center: ChunkKey) -> ClientControl {
        ClientControl::Subscribe {
            subscription: SubscriptionId::new(session, NonZeroU64::MIN),
            request: InterestRequest::new(
                InterestVersion::new(NonZeroU64::MIN),
                center,
                0,
                0,
                0,
                0,
                InterestCapacity::new(1, 1, 1),
            ),
        }
    }

    // 命中同一区域的多个会话按原注册正序断开，未订阅该区域的会话保持在线。
    #[test]
    fn disconnect_wanting_preserves_session_order_and_skips_unrelated_sessions() {
        let mut residency = test_residency();
        let limits = test_limits(3);
        let guard = AdmissionGuard::new(limits.connections).unwrap();
        let control = guard.control();
        let acceptor = guard.acceptor();
        let dropped = Arc::new(Mutex::new(Vec::new()));
        let key_a = ChunkKey::new(SpaceId(1), [0, 0, 0]).unwrap();
        let key_b = ChunkKey::new(SpaceId(1), [10, 0, 0]).unwrap();
        let queue = net::QueueLimits {
            messages: NonZeroUsize::new(4).unwrap(),
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
        };
        let mut clients = Vec::new();
        let mut receipts = Vec::new();
        for (id, key) in [(0, key_a), (1, key_b), (2, key_a)] {
            let (mut client, server) = net::local_connection(net::LocalLimits {
                requests: queue,
                control: queue,
                chunks: queue,
            });
            let receipt = acceptor
                .accept(TrackedLocalServer {
                    id,
                    inner: server,
                    dropped: Arc::clone(&dropped),
                })
                .unwrap();
            net::ClientTransport::try_send(&mut client, subscribe(receipt.session(), key)).unwrap();
            clients.push(client);
            receipts.push(receipt);
        }

        let mut sessions = ServerSessions::new(limits);
        sessions.accept_queued(&control);
        let now = Instant::now();
        let mut clock = || now;
        sessions.receive_requests(&mut residency, 4, &mut clock);

        sessions.disconnect_wanting(key_a, DisconnectReason::Capacity, &mut residency);

        assert_eq!(*dropped.lock().unwrap(), vec![0, 2]);
        assert!(matches!(
            receipts[0].end(),
            Some(ConnectionEnd::Disconnected(DisconnectReason::Capacity))
        ));
        assert!(receipts[1].end().is_none());
        assert!(matches!(
            receipts[2].end(),
            Some(ConnectionEnd::Disconnected(DisconnectReason::Capacity))
        ));
        sessions.finish(&mut residency).unwrap();
        assert_eq!(*dropped.lock().unwrap(), vec![0, 2, 1]);
        assert!(matches!(receipts[1].end(), Some(ConnectionEnd::HostEnded)));
        drop(clients);
    }

    // 多个会话析构连续发生 panic 时仍完成全部清理与终态发布，并返回首个 panic 载荷。
    #[test]
    fn finish_cleans_all_sessions_and_preserves_the_first_drop_panic() {
        let mut residency = test_residency();
        let limits = test_limits(3);
        let guard = AdmissionGuard::new(limits.connections).unwrap();
        let control = guard.control();
        let acceptor = guard.acceptor();
        let dropped = Arc::new(Mutex::new(Vec::new()));
        let receipts: Vec<_> = [
            (0, Some("第一个会话析构故障")),
            (1, Some("第二个会话析构故障")),
            (2, None),
        ]
        .into_iter()
        .map(|(id, panic_on_drop)| {
            acceptor
                .accept(RecordingTransport {
                    id,
                    dropped: Arc::clone(&dropped),
                    panic_on_drop,
                })
                .unwrap()
        })
        .collect();

        let mut sessions = ServerSessions::new(limits);
        sessions.accept_queued(&control);

        let payload = sessions.finish(&mut residency).unwrap_err();
        assert_eq!(
            payload.downcast_ref::<String>().map(String::as_str),
            Some("第一个会话析构故障")
        );
        assert_eq!(*dropped.lock().unwrap(), vec![0, 1, 2]);
        assert!(
            receipts
                .iter()
                .all(|receipt| matches!(receipt.end(), Some(ConnectionEnd::HostEnded)))
        );
    }

    // 每次共享地形准备遍历都从上一轮后继会话开始，活跃身份排除已断开的连接。
    #[test]
    fn advance_motion_rotates_live_session_order_and_skips_disconnected_sessions() {
        let mut residency = test_residency();
        let limits = test_limits(2);
        let guard = AdmissionGuard::new(limits.connections).unwrap();
        let control = guard.control();
        let acceptor = guard.acceptor();
        let queue = net::QueueLimits {
            messages: NonZeroUsize::new(4).unwrap(),
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
        };
        let mut clients = Vec::new();
        for _ in 0..2 {
            let (mut client, server) = net::local_connection(net::LocalLimits {
                requests: queue,
                control: queue,
                chunks: queue,
            });
            net::ClientTransport::try_send(
                &mut client,
                ClientControl::MoveCharacter(net::MotionInput {
                    sequence: NonZeroU64::MIN,
                    intent: character::WalkIntent::IDLE,
                }),
            )
            .unwrap();
            acceptor.accept(server).unwrap();
            clients.push(client);
        }

        let mut sessions = ServerSessions::new(limits);
        sessions.accept_queued(&control);
        let expected = sessions.active_session_ids().collect::<Vec<_>>();
        assert_eq!(expected.len(), 2);
        let now = Instant::now();
        sessions.receive_requests(&mut residency, 1, &mut || now);
        let mut first_visit = Vec::new();
        sessions.advance_motion(|session, _, _| {
            first_visit.push(session);
            None
        });
        let mut second_visit = Vec::new();
        sessions.advance_motion(|session, _, _| {
            second_visit.push(session);
            None
        });
        assert_eq!(first_visit, expected);
        assert_eq!(second_visit, [expected[1], expected[0]]);

        drop(clients.remove(0));
        sessions.receive_requests(&mut residency, 1, &mut || now);
        assert_eq!(
            sessions.active_session_ids().collect::<Vec<_>>(),
            [expected[1]]
        );
        sessions.finish(&mut residency).unwrap();
    }
}
