use std::time::Instant;

use replica::{ClientSession, ConnectionStatus};
use replication::{ConnectionEnd, ConnectionReceipt};

use crate::{
    connection::{ClientConnector, ConnectAttempt, PendingConnection},
    error::RecoveryError,
    limits::{MAX_RECOVERY_ACCEPTS, RECOVERY_TIMEOUT},
};

struct RecoveryRound {
    deadline: Instant,
    accepted: usize,
    pending: Option<PendingConnection>,
}

/// 应用持有的连接生命周期；回执与其连接上下文始终一起存在。
///
/// 恢复回合跨新会话保留同一截止时刻，显示完成交接才结束回合。
pub(crate) struct ConnectionLifecycle {
    connector: ClientConnector,
    receipt: ConnectionReceipt,
    round: Option<RecoveryRound>,
}

impl ConnectionLifecycle {
    pub(crate) fn new(connector: ClientConnector, receipt: ConnectionReceipt) -> Self {
        Self {
            connector,
            receipt,
            round: None,
        }
    }

    pub(crate) const fn is_recovering(&self) -> bool {
        self.round.is_some()
    }

    /// 接收阶段和发送阶段都可能刚结束连接，因此观察与实际重新接纳分开推进。
    pub(crate) fn observe(
        &mut self,
        status: ConnectionStatus,
        now: Instant,
    ) -> Result<(), RecoveryError> {
        if let ConnectionStatus::Failed(fault) = status {
            return Err(RecoveryError::Sync(fault));
        }
        if matches!(self.receipt.end(), Some(ConnectionEnd::HostEnded)) {
            return Err(RecoveryError::HostEnded);
        }
        if status == ConnectionStatus::Disconnected && self.round.is_none() {
            self.round = Some(RecoveryRound {
                deadline: now
                    .checked_add(RECOVERY_TIMEOUT)
                    .ok_or(RecoveryError::DeadlineOverflow)?,
                accepted: 0,
                pending: None,
            });
        }
        if self
            .round
            .as_ref()
            .is_some_and(|round| now >= round.deadline)
        {
            return Err(RecoveryError::TimedOut);
        }
        Ok(())
    }

    /// 只在下一轮接收之前替换会话，不重复安装 replica 的 ECS 驱动。
    pub(crate) fn advance(
        &mut self,
        status: ConnectionStatus,
        now: Instant,
    ) -> Result<Option<ClientSession>, RecoveryError> {
        self.observe(status, now)?;
        if status == ConnectionStatus::Online {
            return Ok(None);
        }
        let Some(round) = &mut self.round else {
            return Ok(None);
        };
        if round.accepted >= MAX_RECOVERY_ACCEPTS {
            return Err(RecoveryError::AttemptsExhausted);
        }
        let pending = round
            .pending
            .take()
            .unwrap_or_else(|| self.connector.begin());
        match self
            .connector
            .accept(pending)
            .map_err(RecoveryError::Config)?
        {
            ConnectAttempt::Accepted(connection) => {
                round.accepted += 1;
                self.receipt = connection.receipt;
                Ok(Some(connection.session))
            }
            ConnectAttempt::Full(pending) => {
                round.pending = Some(pending);
                Ok(None)
            }
            ConnectAttempt::Closed => Err(RecoveryError::AdmissionClosed),
        }
    }

    /// 调用方以新会话的有效确认已成功交给显示为前提；交接耗时也计入同一期限。
    pub(crate) fn complete(&mut self, now: Instant) -> Result<(), RecoveryError> {
        if self
            .round
            .as_ref()
            .is_some_and(|round| now >= round.deadline)
        {
            return Err(RecoveryError::TimedOut);
        }
        self.round = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{ContentInput, Options, ViewDistance},
        startup::{Integrated, start},
    };
    use std::{path::PathBuf, thread, time::Duration};

    fn connection_state() -> (ConnectionLifecycle, ClientSession, host::ServerHandle) {
        let mut options = Options::parse([]).unwrap().unwrap();
        options.content = ContentInput::Packs(vec![
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
        ]);
        options.view_distance = ViewDistance::new(16.0).unwrap();
        let Integrated {
            connection,
            connector,
            display,
            host,
            ..
        } = start(&options).unwrap().1;
        assert!(display.shutdown().wait().unwrap().fault.is_none());
        (
            ConnectionLifecycle::new(connector, connection.receipt),
            connection.session,
            host,
        )
    }

    // 成功接纳和在线等待均沿用回合的绝对期限，交接耗时也计入期限。
    #[test]
    fn accepted_sessions_and_online_waiting_preserve_the_absolute_deadline() {
        let (mut lifecycle, mut session, host) = connection_state();
        let now = Instant::now();
        let first = session.id();
        session.disconnect();
        session = lifecycle.advance(session.status(), now).unwrap().unwrap();
        assert_ne!(session.id(), first);
        let deadline = lifecycle.round.as_ref().unwrap().deadline;
        assert_eq!(deadline, now + RECOVERY_TIMEOUT);
        lifecycle
            .observe(
                session.status(),
                deadline.checked_sub(Duration::from_secs(1)).unwrap(),
            )
            .unwrap();
        assert_eq!(lifecycle.round.as_ref().unwrap().deadline, deadline);
        assert!(matches!(
            lifecycle.complete(deadline),
            Err(RecoveryError::TimedOut)
        ));
        assert!(lifecycle.is_recovering());
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }

    // Full 每次只保留一个待接纳对，不增加成功接纳数，也不延长等待期限。
    #[test]
    fn full_retries_keep_one_pending_pair_without_spending_accepts() {
        let (mut lifecycle, mut session, host) = connection_state();
        let ConnectAttempt::Accepted(extra) = lifecycle
            .connector
            .accept(lifecycle.connector.begin())
            .unwrap()
        else {
            panic!("第二责任槽应接纳");
        };
        let now = Instant::now();
        // 将断开信号作为状态机输入，同时保留真实端点占满两个宿主责任槽。
        for elapsed in [0, 1, 2] {
            assert!(
                lifecycle
                    .advance(
                        ConnectionStatus::Disconnected,
                        now + Duration::from_secs(elapsed)
                    )
                    .unwrap()
                    .is_none()
            );
            let round = lifecycle.round.as_ref().unwrap();
            assert!(round.pending.is_some());
            assert_eq!(round.accepted, 0);
            assert_eq!(round.deadline, now + RECOVERY_TIMEOUT);
        }
        assert!(matches!(
            lifecycle.observe(ConnectionStatus::Disconnected, now + RECOVERY_TIMEOUT),
            Err(RecoveryError::TimedOut)
        ));
        session.disconnect();
        drop(extra);
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }

    // 连续接纳后再次断开仍属于同一回合，达到次数上限后立即结束恢复。
    #[test]
    fn repeated_disconnects_exhaust_successful_accepts_in_the_same_round() {
        let (mut lifecycle, mut session, host) = connection_state();
        let now = Instant::now();
        for accepted in 1..=MAX_RECOVERY_ACCEPTS {
            let previous = session.id();
            session.disconnect();
            let guard = Instant::now() + Duration::from_secs(10);
            session = loop {
                if let Some(next) = lifecycle.advance(session.status(), now).unwrap() {
                    break next;
                }
                assert!(Instant::now() < guard, "责任槽未及时回收");
                thread::sleep(Duration::from_millis(1));
            };
            assert_ne!(session.id(), previous);
            let round = lifecycle.round.as_ref().unwrap();
            assert_eq!(round.accepted, accepted);
            assert_eq!(round.deadline, now + RECOVERY_TIMEOUT);
        }
        session.disconnect();
        assert!(matches!(
            lifecycle.advance(session.status(), now),
            Err(RecoveryError::AttemptsExhausted)
        ));
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }

    // 同步合同故障直接返回原始故障，保留当前身份并停止新接纳。
    #[test]
    fn synchronization_failure_does_not_start_a_recovery_round() {
        let (mut lifecycle, session, host) = connection_state();
        let original = lifecycle.receipt.session();
        assert!(matches!(
            lifecycle.advance(
                ConnectionStatus::Failed(replica::ClientFault::CounterExhausted),
                Instant::now()
            ),
            Err(RecoveryError::Sync(replica::ClientFault::CounterExhausted))
        ));
        assert!(!lifecycle.is_recovering());
        assert_eq!(lifecycle.receipt.session(), original);
        assert_eq!(session.id(), original);
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }

    // 即使接收驱动尚未看到断开，宿主终态仍立即终止应用的恢复路径。
    #[test]
    fn host_end_is_terminal_even_before_the_receive_driver_observes_it() {
        let (mut lifecycle, session, host) = connection_state();
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
        assert_eq!(session.status(), ConnectionStatus::Online);
        assert!(matches!(
            lifecycle.advance(session.status(), Instant::now()),
            Err(RecoveryError::HostEnded)
        ));
        assert!(!lifecycle.is_recovering());
    }

    // 只有完成交接才结束回合，随后独立发生的断开取得自己的新期限。
    #[test]
    fn a_completed_handoff_allows_a_new_independent_recovery_round() {
        let (mut lifecycle, mut session, host) = connection_state();
        let now = Instant::now();
        session.disconnect();
        session = lifecycle.advance(session.status(), now).unwrap().unwrap();
        lifecycle.complete(now + Duration::from_secs(1)).unwrap();
        assert!(!lifecycle.is_recovering());
        session.disconnect();
        let later = now + Duration::from_secs(10);
        lifecycle.observe(session.status(), later).unwrap();
        let round = lifecycle.round.as_ref().unwrap();
        assert_eq!(round.deadline, later + RECOVERY_TIMEOUT);
        assert_eq!(round.accepted, 0);
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }
}
