use std::{any::Any, time::Instant};

use space::ChunkKey;
use world::Residency;
use worldgen::Generator;

use crate::{DisconnectReason, ServerAcceptor, SessionLimits, session::Session};

/// 逐连接同步、对账、缓存报价与持有账审计的聚合会话表。
pub struct ServerSessions {
    sessions: Vec<Session>,
    next_interest: u64,
    limits: SessionLimits,
}

impl ServerSessions {
    /// 按连接上限预分配会话表并保存本轮运行预算。
    #[must_use]
    pub fn new(limits: SessionLimits) -> Self {
        Self {
            sessions: Vec::with_capacity(limits.connections.get()),
            next_interest: 0,
            limits,
        }
    }

    /// 从接纳器中取出当前排队连接并安装到会话表，单次最多取满连接上限。
    pub fn accept_queued(&mut self, acceptor: &ServerAcceptor) {
        for _ in 0..self.limits.connections.get() {
            let Some(connection) = acceptor.take_connection() else {
                break;
            };
            self.sessions.push(Session::new(connection));
        }
    }

    /// 逐连接接收并处理客户端控制消息，故障连接立即转入退役并发布终态。
    pub fn receive_requests<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        budget_per_connection: usize,
        clock: &mut impl FnMut() -> Instant,
    ) {
        for session in &mut self.sessions {
            if let Err(reason) = session.requests_with_clock(
                residency,
                &mut self.next_interest,
                self.limits,
                budget_per_connection,
                clock,
            ) {
                session.disconnect(reason, residency);
            }
        }
    }

    /// 断开所有仍订阅包含指定 Chunk 的会话。
    pub fn disconnect_wanting<G: Generator + 'static>(
        &mut self,
        key: ChunkKey,
        reason: DisconnectReason,
        residency: &mut Residency<G>,
    ) {
        let mut targets = self
            .sessions
            .iter_mut()
            .filter(|session| session.wants(key));
        if let Some(first) = targets.next() {
            for session in targets {
                session.disconnect(reason.clone(), residency);
            }
            first.disconnect(reason, residency);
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
        self.sessions
            .retain(|session| !session.retirement_complete());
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
