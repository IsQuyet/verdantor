use std::time::Instant;

use net::{ClientControl, InterestOutcome, ReceiveError, ServerTransport};

use super::super::session::Link;
use super::fixtures::{
    approval_for_request, established_client, interest_result, receive_limits, test_key,
};
use crate::{ClientError, GroupId};

// 重复观察相同偏好不分配新需求版本，也不产生重复控制消息。
#[test]
fn unchanged_interest_preferences_do_not_advance_the_version() {
    let (mut client, mut server, subscription, _) = established_client();
    let request = client.groups[&GroupId(0)].interest.last_request.unwrap();

    assert_eq!(
        client.request(
            GroupId(0),
            request.center(),
            request.display_radius(),
            request.required_input_halo(),
            request.retention_extra(),
            request.priority(),
        ),
        Ok(subscription)
    );
    client.send();

    assert_eq!(
        client.groups[&GroupId(0)].interest.last_request.unwrap(),
        request
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 明确重试只创建一个义务，背压期间保留版本，成功发送后才推进。
#[test]
fn explicit_interest_retry_coalesces_and_waits_for_transport_acceptance() {
    let (mut client, mut server, subscription, _) = established_client();
    let request1 = client.groups[&GroupId(0)].interest.last_request.unwrap();
    let approval1 = approval_for_request(subscription, request1, 0, 0);
    server
        .try_send_control(interest_result(
            subscription,
            request1,
            InterestOutcome::Accepted,
            Some(approval1),
        ))
        .unwrap();
    client.receive(Instant::now());

    client.request(GroupId(0), test_key(1), 2, 1, 3, 0).unwrap();
    client.send();
    let ClientControl::UpdateInterest {
        request: request2, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第二版兴趣需求");
    };
    server
        .try_send_control(interest_result(
            subscription,
            request2,
            InterestOutcome::Rejected(net::InterestRejection::Capacity),
            Some(approval1),
        ))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval1));

    assert_eq!(
        client.request(
            GroupId(0),
            request2.center(),
            request2.display_radius(),
            request2.required_input_halo(),
            request2.retention_extra(),
            request2.priority(),
        ),
        Ok(subscription)
    );
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );

    let Link::Online(transport) = &mut client.link else {
        panic!("在线连接");
    };
    for _ in 0..client.limits.send_control.get() {
        transport
            .try_send(ClientControl::Cancel(subscription))
            .unwrap();
    }
    client.retry_interest(GroupId(0)).unwrap();
    client.retry_interest(GroupId(0)).unwrap();
    client.send();
    let group = &client.groups[&GroupId(0)];
    assert!(group.interest.retry_pending);
    assert_eq!(group.interest.last_request, Some(request2));
    assert_eq!(group.interest.next_version.unwrap().get().get(), 3);

    for _ in 0..client.limits.send_control.get() {
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::Cancel(subscription)
        );
    }
    client.send();
    let ClientControl::UpdateInterest {
        subscription: retried_subscription,
        request: request3,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("显式重试");
    };
    assert_eq!(retried_subscription, subscription);
    assert_eq!(request3.version().get().get(), 3);
    assert_eq!(request3.center(), request2.center());
    assert_eq!(request3.display_radius(), request2.display_radius());
    assert_eq!(
        request3.required_input_halo(),
        request2.required_input_halo()
    );
    assert_eq!(request3.retention_extra(), request2.retention_extra());
    assert_eq!(request3.priority(), request2.priority());
    assert!(!client.groups[&GroupId(0)].interest.retry_pending);
    assert_eq!(
        client.groups[&GroupId(0)]
            .interest
            .next_version
            .unwrap()
            .get()
            .get(),
        4
    );
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval1));
}

// 迟到旧接受结果不能覆盖新批准，后续容量拒绝继续保留此前有效批准。
#[test]
fn interest_results_ignore_old_versions_and_rejections_preserve_approval() {
    let (mut client, mut server, subscription, _) = established_client();
    let request1 = client.groups[&GroupId(0)].interest.last_request.unwrap();
    let approval1 = approval_for_request(subscription, request1, 0, 0);

    client.request(GroupId(0), test_key(1), 2, 1, 3, 0).unwrap();
    client.send();
    let ClientControl::UpdateInterest {
        subscription: sent_subscription,
        request: request2,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第二版兴趣需求");
    };
    assert_eq!(sent_subscription, subscription);
    assert_eq!(request2.version().get().get(), 2);
    let approval2 = approval_for_request(subscription, request2, 1, 2);
    server
        .try_send_control(interest_result(
            subscription,
            request2,
            InterestOutcome::Accepted,
            Some(approval2),
        ))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval2));

    server
        .try_send_control(interest_result(
            subscription,
            request1,
            InterestOutcome::Accepted,
            Some(approval1),
        ))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.groups[&GroupId(0)].interest.processed_version,
        Some(request2.version())
    );
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval2));

    client.request(GroupId(0), test_key(1), 2, 1, 3, 1).unwrap();
    client.send();
    let ClientControl::UpdateInterest {
        request: request3, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第三版兴趣需求");
    };
    assert_eq!(request3.version().get().get(), 3);
    server
        .try_send_control(interest_result(
            subscription,
            request3,
            InterestOutcome::Rejected(net::InterestRejection::Capacity),
            Some(approval2),
        ))
        .unwrap();
    client.receive(Instant::now());

    assert_eq!(
        client.groups[&GroupId(0)].interest.processed_version,
        Some(request3.version())
    );
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval2));
}

// 新订阅重新从版本一开始，旧订阅结果不迁入新的批准状态。
#[test]
fn new_subscription_restarts_interest_versions_and_approval_state() {
    let (mut client, mut server, old_subscription, _) = established_client();
    let old_request = client.groups[&GroupId(0)].interest.last_request.unwrap();
    let old_approval = approval_for_request(old_subscription, old_request, 0, 0);
    server
        .try_send_control(interest_result(
            old_subscription,
            old_request,
            InterestOutcome::Accepted,
            Some(old_approval),
        ))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(client.interest_approval(GroupId(0)), Some(old_approval));

    client.cancel(GroupId(0));
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(old_subscription)
    );
    let new_subscription = client.request(GroupId(0), test_key(2), 1, 1, 0, 0).unwrap();
    client.send();
    let ClientControl::Subscribe {
        subscription,
        request,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("新订阅");
    };
    assert_eq!(subscription, new_subscription);
    assert_eq!(request.version().get().get(), 1);
    assert_eq!(client.groups[&GroupId(0)].interest.processed_version, None);
    assert_eq!(client.interest_approval(GroupId(0)), None);

    server
        .try_send_control(interest_result(
            old_subscription,
            old_request,
            InterestOutcome::Accepted,
            Some(old_approval),
        ))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(client.groups[&GroupId(0)].interest.processed_version, None);
    assert_eq!(client.interest_approval(GroupId(0)), None);
}

// 需求版本耗尽时拒绝偏好变化并保留当前批准与已发送请求。
#[test]
fn exhausted_interest_version_rejects_changes_without_losing_approval() {
    let (mut client, mut server, subscription, _) = established_client();
    let request = client.groups[&GroupId(0)].interest.last_request.unwrap();
    let approval = approval_for_request(subscription, request, 0, 0);
    server
        .try_send_control(interest_result(
            subscription,
            request,
            InterestOutcome::Accepted,
            Some(approval),
        ))
        .unwrap();
    client.receive(Instant::now());
    client
        .groups
        .get_mut(&GroupId(0))
        .unwrap()
        .interest
        .next_version = None;

    assert_eq!(
        client.request(GroupId(0), test_key(1), 1, 0, 0, 0),
        Err(ClientError::InterestVersionExhausted)
    );
    assert_eq!(
        client.groups[&GroupId(0)].interest.last_request,
        Some(request)
    );
    assert_eq!(
        client.retry_interest(GroupId(0)),
        Err(ClientError::InterestVersionExhausted)
    );
    assert!(!client.groups[&GroupId(0)].interest.retry_pending);
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval));
}
