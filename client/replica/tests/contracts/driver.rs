//! 验证 App 收发调度与会话资源各自的生命周期。

use bevy_app::App;
use net::{
    ClientControl, InterestApproval, InterestOutcome, InterestResponse, LocalServer, ReceiveError,
    ServerControl, ServerTransport, SessionId,
};
use replica::{ClientError, ClientSession, GroupId, install_client};

use super::{
    connection::{connection, limits},
    fixtures::{content, count, key, receive_limits, run},
};

fn response(server: &mut LocalServer, session: SessionId) -> ServerControl {
    let ClientControl::Subscribe {
        subscription,
        request,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("预期收到新会话的订阅需求");
    };
    assert_eq!(subscription.session(), session);
    let approval = InterestApproval::from_request(subscription, request, 0, 0).unwrap();
    ServerControl::InterestResult(Box::new(
        InterestResponse::new(
            subscription,
            request,
            InterestOutcome::Accepted,
            Some(approval),
        )
        .unwrap(),
    ))
}

// 会话空窗允许 App 跨帧；重复安装保留在位会话，换会话后收发仍分别遵守单帧额度。
#[test]
fn replacing_a_session_preserves_one_receive_and_send_budget_per_frame() {
    let mut limits = limits();
    limits.receive_control = count(1);
    limits.send_control = count(1);
    let old = SessionId::new(uuid::Uuid::from_u128(2));
    let new = SessionId::new(uuid::Uuid::from_u128(3));
    let (old_run, new_run) = (
        run(),
        world_state::WorldRun {
            world: world_state::WorldId::new(uuid::Uuid::from_u128(4)),
            ..run()
        },
    );
    let mut app = App::new();
    let (transport, mut old_server) = connection(8);
    install_client(
        &mut app,
        ClientSession::new(old_run, content(), old, limits, transport).unwrap(),
    )
    .unwrap();
    let (transport, _unused_server) = connection(8);
    assert_eq!(
        install_client(
            &mut app,
            ClientSession::new(new_run, content(), new, limits, transport).unwrap(),
        ),
        Err(ClientError::AlreadyInstalled)
    );
    let previous = app.world_mut().remove_resource::<ClientSession>().unwrap();
    assert_eq!(previous.id(), old);
    drop(previous);
    app.update();
    app.update();
    assert!(!app.world().contains_resource::<ClientSession>());
    assert_eq!(
        old_server.try_receive(receive_limits()),
        Err(ReceiveError::Disconnected)
    );

    let (transport, mut server) = connection(8);
    install_client(
        &mut app,
        ClientSession::new(new_run, content(), new, limits, transport).unwrap(),
    )
    .unwrap();
    let groups = [GroupId(0), GroupId(1)];
    for (group, x) in groups.into_iter().zip([0, 1]) {
        app.world_mut()
            .resource_mut::<ClientSession>()
            .request(group, key(x), 0, 0, 0, 0)
            .unwrap();
    }
    app.update();
    let first = response(&mut server, new);
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    app.update();
    let second = response(&mut server, new);
    server.try_send_control(first).unwrap();
    server.try_send_control(second).unwrap();

    let approvals = |app: &App| {
        let session = app.world().resource::<ClientSession>();
        groups
            .iter()
            .filter(|&&group| session.interest_approval(group).is_some())
            .count()
    };
    app.update();
    assert_eq!(approvals(&app), 1);
    app.update();
    assert_eq!(approvals(&app), 2);
}
