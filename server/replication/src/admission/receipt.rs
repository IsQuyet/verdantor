use std::{
    num::NonZeroUsize,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use net::{ServerTransport, SessionId};

use crate::DisconnectReason;

/// 一条已接纳连接的终态；宿主最终运行结果仍由外层运行报告表达。
#[derive(Debug, Clone)]
pub enum ConnectionEnd {
    /// 连接因自身的输入、交付或对端故障结束。
    Disconnected(DisconnectReason),
    /// 宿主结束服务，包含接纳后尚未安装的连接。
    HostEnded,
}

/// 单次接纳的身份与一次性终态读端，不持有连接槽位、端点或世界数据。
///
/// 终态可在连接自有清理完成前读取；保留或克隆本回执不会延迟槽位归还。
#[derive(Clone, Debug)]
pub struct ConnectionReceipt {
    session: SessionId,
    end: Arc<OnceLock<ConnectionEnd>>,
}

impl ConnectionReceipt {
    /// 宿主为本次接纳分配的会话身份。
    #[must_use]
    pub const fn session(&self) -> SessionId {
        self.session
    }

    /// 已发布的终态；尚在服务或尚未安装时为 None。
    #[must_use]
    pub fn end(&self) -> Option<&ConnectionEnd> {
        self.end.get()
    }
}

pub(super) struct Slots {
    limit: NonZeroUsize,
    used: AtomicUsize,
}

impl Slots {
    pub(super) fn new(limit: NonZeroUsize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            used: AtomicUsize::new(0),
        })
    }

    pub(super) fn reserve(self: &Arc<Self>) -> Option<ConnectionSlot> {
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(1).filter(|next| *next <= self.limit.get())
            })
            .ok()?;
        Some(ConnectionSlot(Arc::clone(self)))
    }
}

pub(super) struct ConnectionSlot(Arc<Slots>);

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.used.fetch_sub(1, Ordering::Release);
    }
}

/// 唯一终结写入方和责任槽。字段顺序保证读端先释放、责任槽最后归还。
pub(crate) struct ConnectionResponsibility {
    receipt: ConnectionReceipt,
    _slot: ConnectionSlot,
}

impl ConnectionResponsibility {
    pub(super) fn new(session: SessionId, slot: ConnectionSlot) -> (ConnectionReceipt, Self) {
        let receipt = ConnectionReceipt {
            session,
            end: Arc::new(OnceLock::new()),
        };
        (
            receipt.clone(),
            Self {
                receipt,
                _slot: slot,
            },
        )
    }

    pub(crate) const fn terminal_bytes() -> usize {
        size_of::<OnceLock<ConnectionEnd>>()
    }

    pub(crate) const fn session(&self) -> SessionId {
        self.receipt.session
    }

    pub(crate) fn publish(&self, end: ConnectionEnd) {
        self.receipt.end.get_or_init(|| end);
    }

    #[cfg(test)]
    pub(crate) fn receipt(&self) -> ConnectionReceipt {
        self.receipt.clone()
    }
}

impl Drop for ConnectionResponsibility {
    fn drop(&mut self) {
        // 排队项或已安装会话在展开路径中仍完成同一终结责任，既有终态不会被覆盖。
        self.publish(ConnectionEnd::HostEnded);
    }
}

/// 端点先于终结凭证析构；凭证随后发布终态并归还尚未安装项的槽位。
pub(crate) struct AcceptedConnection {
    pub(crate) transport: Box<dyn ServerTransport + Send + Sync>,
    pub(crate) local_player: bool,
    pub(crate) responsibility: ConnectionResponsibility,
}

impl AcceptedConnection {
    #[cfg(test)]
    pub(crate) fn fixture(
        session: SessionId,
        transport: impl ServerTransport + Send + Sync + 'static,
    ) -> Self {
        let slot = Slots::new(NonZeroUsize::MIN).reserve().unwrap();
        let (_, responsibility) = ConnectionResponsibility::new(session, slot);
        Self {
            transport: Box::new(transport),
            local_player: false,
            responsibility,
        }
    }
}
