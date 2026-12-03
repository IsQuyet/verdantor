use std::sync::Arc;

use content::CompiledContent;
use net::{LocalClient, LocalLimits, LocalServer, local_connection};
use replica::{ClientLimits, ClientSession};
use replication::{AcceptRejected, ConnectionReceipt, ServerAcceptor};
use world_state::WorldRun;

use crate::{error::ClientConfigError, walk};

/// 已由宿主接纳并绑定身份的一次客户端连接。
pub(crate) struct ConnectedClient {
    pub session: ClientSession,
    pub receipt: ConnectionReceipt,
}

/// 一次接纳尝试所持有的本地端点对；Full 时原样保留并重试。
pub(crate) struct PendingConnection {
    client: LocalClient,
    server: LocalServer,
}

/// 运行期建立新会话所需的长期不可变上下文。
pub(crate) struct ClientConnector {
    run: WorldRun,
    content: Arc<CompiledContent>,
    acceptor: ServerAcceptor,
    local_limits: LocalLimits,
    client_limits: ClientLimits,
    walking: Option<Arc<walk::Setup>>,
    #[cfg(test)]
    programmatic: bool,
}

pub(crate) enum ConnectAttempt {
    Accepted(Box<ConnectedClient>),
    Full(PendingConnection),
    Closed,
}

impl ClientConnector {
    pub(crate) fn new(
        run: WorldRun,
        content: Arc<CompiledContent>,
        acceptor: ServerAcceptor,
        local_limits: LocalLimits,
        client_limits: ClientLimits,
        walking: Option<Arc<walk::Setup>>,
    ) -> Self {
        Self {
            run,
            content,
            acceptor,
            local_limits,
            client_limits,
            walking,
            #[cfg(test)]
            programmatic: false,
        }
    }

    #[cfg(test)]
    pub(crate) const fn with_programmatic_edits(mut self, enabled: bool) -> Self {
        self.programmatic = enabled;
        self
    }

    #[cfg(test)]
    pub(crate) fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    pub(crate) fn spawn_pose(&self) -> Option<character::Pose> {
        self.walking.as_ref().and_then(|setup| setup.host.spawn)
    }

    pub(crate) fn supports_movement_switch(&self) -> bool {
        #[cfg(test)]
        if self.programmatic {
            return false;
        }
        self.walking.is_some()
    }

    pub(crate) fn begin(&self) -> PendingConnection {
        let (client, server) = local_connection(self.local_limits);
        PendingConnection { client, server }
    }

    pub(crate) fn accept(
        &self,
        pending: PendingConnection,
    ) -> Result<ConnectAttempt, ClientConfigError> {
        match self.admit(pending.server) {
            Ok(receipt) => {
                let mut session = ClientSession::new(
                    self.run,
                    Arc::clone(&self.content),
                    receipt.session(),
                    self.client_limits,
                    pending.client,
                )?;
                if let Some(setup) = &self.walking {
                    session
                        .enable_motion_stream(setup.walker, walk::INPUT_WINDOW)
                        .map_err(ClientConfigError::Motion)?;
                }
                Ok(ConnectAttempt::Accepted(Box::new(ConnectedClient {
                    session,
                    receipt,
                })))
            }
            Err(AcceptRejected::Full(server)) => Ok(ConnectAttempt::Full(PendingConnection {
                client: pending.client,
                server,
            })),
            Err(AcceptRejected::Closed(_server)) => Ok(ConnectAttempt::Closed),
        }
    }

    fn admit(&self, server: LocalServer) -> Result<ConnectionReceipt, AcceptRejected<LocalServer>> {
        #[cfg(test)]
        if self.programmatic {
            return self.acceptor.accept(server);
        }
        self.acceptor.accept_local_player(server)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::NonZeroU64,
        thread,
        time::{Duration, Instant},
    };

    use net::{ClientControl, ClientTransport, ReceiveError, ServerTransport, SubscriptionId};

    use super::ConnectAttempt;
    use crate::startup::tests::connector_fixture;

    // Full 原样保留同一 Local 队列，旧连接退役后重试得到新的宿主身份。
    #[test]
    fn full_admission_preserves_the_pending_local_pair_for_retry() {
        let (connector, host) = connector_fixture(None);
        let ConnectAttempt::Accepted(mut first) = connector.accept(connector.begin()).unwrap()
        else {
            panic!("空宿主应接纳首条连接");
        };
        let sub = SubscriptionId::new(first.receipt.session(), NonZeroU64::MIN);
        let mut pending = connector.begin();
        pending.client.try_send(ClientControl::Cancel(sub)).unwrap();
        let ConnectAttempt::Full(mut pending) = connector.accept(pending).unwrap() else {
            panic!("唯一责任槽应由首条连接持有");
        };
        assert!(
            matches!(pending.server.try_receive(connector.client_limits.receive),
            Ok(ClientControl::Cancel(actual)) if actual == sub)
        );
        assert_eq!(
            pending
                .client
                .try_receive_control(connector.client_limits.receive),
            Err(ReceiveError::Empty)
        );
        first.session.disconnect();
        let deadline = Instant::now() + Duration::from_secs(10);
        let next = loop {
            match connector.accept(pending).unwrap() {
                ConnectAttempt::Accepted(connection) => break connection,
                ConnectAttempt::Full(returned) => pending = returned,
                ConnectAttempt::Closed => panic!("仍在运行的宿主应继续接纳"),
            }
            assert!(Instant::now() < deadline, "退役连接未归还责任槽");
            thread::sleep(Duration::from_millis(1));
        };
        assert_ne!(next.receipt.session(), first.receipt.session());
        assert_eq!(next.session.id(), next.receipt.session());
        assert!(matches!(
            first.receipt.end(),
            Some(replication::ConnectionEnd::Disconnected(
                replication::DisconnectReason::PeerClosed
            ))
        ));
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }
}
