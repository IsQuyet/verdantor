use std::{num::NonZeroU64, sync::Arc, time::Instant};

use net::{
    ClientControl, InterestApproval, InterestCapacity, InterestOutcome, InterestRequest,
    InterestResponse, ServerControl, ServerTransport, SubscriptionId,
};
use space::ChunkKey;

use super::super::session::ConnectionStatus;
use super::fixtures::{
    approval_for_request, established_client, interest_result, receive_limits, test_key,
};
use crate::{ClientFault, GroupId};

fn altered_interest_response(
    subscription: SubscriptionId,
    previous: InterestRequest,
    current: InterestRequest,
    mutation: usize,
) -> InterestResponse {
    let alter = |request: InterestRequest, version, center, halo, capacity| {
        InterestRequest::new(
            version,
            center,
            request.display_radius(),
            halo,
            request.retention_extra(),
            request.priority(),
            capacity,
        )
    };
    let (processed, outcome, approved) = match mutation {
        0 => {
            let request = alter(
                current,
                current.version(),
                test_key(2),
                current.required_input_halo(),
                current.capacity(),
            );
            let approval = approval_for_request(subscription, request, 2, 3);
            (request, InterestOutcome::Accepted, Some(approval))
        }
        1 => {
            let request = alter(
                current,
                current.version(),
                current.center(),
                current.required_input_halo() + 1,
                current.capacity(),
            );
            let approval = approval_for_request(subscription, request, 2, 3);
            (request, InterestOutcome::Accepted, Some(approval))
        }
        2 => {
            let capacity = current.capacity();
            let altered_capacity = InterestCapacity::new(
                capacity.maintenance_chunks() + 1,
                capacity.required_per_batch(),
                capacity.staged_chunks(),
            );
            let request = alter(
                current,
                current.version(),
                current.center(),
                current.required_input_halo(),
                altered_capacity,
            );
            let approval = approval_for_request(subscription, request, 2, 3);
            (request, InterestOutcome::Accepted, Some(approval))
        }
        3 => {
            let request = alter(
                current,
                current.version().checked_next().unwrap(),
                current.center(),
                current.required_input_halo(),
                current.capacity(),
            );
            let approval = approval_for_request(subscription, request, 2, 3);
            (request, InterestOutcome::Accepted, Some(approval))
        }
        _ => {
            let request = alter(
                previous,
                previous.version(),
                test_key(3),
                previous.required_input_halo(),
                previous.capacity(),
            );
            let approval = approval_for_request(subscription, request, 0, 0);
            (
                current,
                InterestOutcome::Rejected(net::InterestRejection::Capacity),
                Some(approval),
            )
        }
    };
    InterestResponse::new(subscription, processed, outcome, approved).unwrap()
}

fn altered_manifest_approval(
    subscription: SubscriptionId,
    request: InterestRequest,
    mutation: usize,
) -> (InterestApproval, ChunkKey) {
    match mutation {
        0 => {
            let future = InterestRequest::new(
                request.version().checked_next().unwrap(),
                request.center(),
                request.display_radius(),
                request.required_input_halo(),
                request.retention_extra(),
                request.priority(),
                request.capacity(),
            );
            (
                approval_for_request(subscription, future, 1, 1),
                test_key(0),
            )
        }
        1 => {
            let capacity = request.capacity();
            let altered = InterestRequest::new(
                request.version(),
                request.center(),
                request.display_radius(),
                request.required_input_halo(),
                request.retention_extra(),
                request.priority(),
                InterestCapacity::new(
                    capacity.maintenance_chunks() + 1,
                    capacity.required_per_batch(),
                    capacity.staged_chunks(),
                ),
            );
            (
                approval_for_request(subscription, altered, 1, 1),
                test_key(0),
            )
        }
        2 => {
            let altered = InterestRequest::new(
                request.version(),
                test_key(1),
                request.display_radius(),
                request.required_input_halo(),
                request.retention_extra(),
                request.priority(),
                request.capacity(),
            );
            (
                approval_for_request(subscription, altered, 1, 1),
                test_key(1),
            )
        }
        _ => (
            approval_for_request(subscription, request, 0, 1),
            test_key(0),
        ),
    }
}

// 三项外发能力分别来自确认维护、单批必要项和全局暂存限额。
#[test]
fn interest_capacity_uses_the_three_replica_limits() {
    let (client, _server, _, _) = established_client();
    let request = client.groups[&GroupId(0)].interest.last_request.unwrap();

    assert_eq!(request.capacity(), InterestCapacity::new(5, 7, 11));
}

// 未知批准正文、固定能力或版本超出已发送事实时终止连接并保留旧确认状态。
#[test]
fn altered_interest_approvals_fail_against_known_requests_and_capabilities() {
    for mutation in 0..5 {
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

        client.request(GroupId(0), test_key(1), 2, 1, 3, 4).unwrap();
        client.send();
        let ClientControl::UpdateInterest {
            request: request2, ..
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("第二版兴趣需求");
        };
        let response = altered_interest_response(subscription, request1, request2, mutation);
        server
            .try_send_control(ServerControl::InterestResult(Box::new(response)))
            .unwrap();
        let previous_view = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
        client.receive(Instant::now());

        assert_eq!(
            client.status(),
            ConnectionStatus::Failed(ClientFault::InterestProtocol)
        );
        assert_eq!(client.interest_approval(GroupId(0)), Some(approval1));
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &previous_view
        ));
    }
}

// 批次批准必须符合已知请求、能力和同版批准事实。
#[test]
fn altered_manifest_approvals_fail_against_known_requests_and_capabilities() {
    for mutation in 0..4 {
        let (mut client, mut server, subscription, _) = established_client();
        client.request(GroupId(0), test_key(0), 2, 0, 2, 0).unwrap();
        client.send();
        let ClientControl::UpdateInterest { request, .. } =
            server.try_receive(receive_limits()).unwrap()
        else {
            panic!("扩展兴趣需求");
        };
        let current_approval = approval_for_request(subscription, request, 1, 1);
        server
            .try_send_control(interest_result(
                subscription,
                request,
                InterestOutcome::Accepted,
                Some(current_approval),
            ))
            .unwrap();
        client.receive(Instant::now());

        let (approval, member) = altered_manifest_approval(subscription, request, mutation);
        let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
        server
            .try_send_control(ServerControl::Manifest(
                net::BatchManifest::new(
                    batch,
                    net::BatchChange::Delta {
                        base: world_state::CommitPoint::baseline(client.run),
                        target: world_state::CommitPoint::new(
                            client.run,
                            world_state::CommitSeq::new(1),
                        ),
                    },
                    approval,
                    vec![member],
                )
                .unwrap(),
            ))
            .unwrap();
        let previous_view = Arc::clone(client.replica(GroupId(0)).unwrap().confirmed());
        client.receive(Instant::now());

        assert_eq!(
            client.status(),
            ConnectionStatus::Failed(ClientFault::InterestProtocol)
        );
        assert_eq!(client.interest_approval(GroupId(0)), Some(current_approval));
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &previous_view
        ));
    }
}

// 旧冻结批准的必要项即使超出当前目标也整体采用，回执不回写当前批准。
#[test]
fn old_manifest_context_adopts_required_members_outside_the_current_target() {
    let (mut client, mut server, subscription, _) = established_client();
    let current_center = test_key(10);
    client.request(GroupId(0), test_key(0), 1, 0, 0, 0).unwrap();
    client.send();
    let ClientControl::UpdateInterest {
        request: request2, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第二版兴趣需求");
    };
    let approval2 = approval_for_request(subscription, request2, 1, 0);
    server
        .try_send_control(interest_result(
            subscription,
            request2,
            InterestOutcome::Accepted,
            Some(approval2),
        ))
        .unwrap();
    client.receive(Instant::now());

    client
        .request(GroupId(0), current_center, 0, 0, 0, 0)
        .unwrap();
    client.send();
    let ClientControl::UpdateInterest {
        request: request3, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第三版兴趣需求");
    };
    let approval3 = approval_for_request(subscription, request3, 0, 0);
    server
        .try_send_control(interest_result(
            subscription,
            request3,
            InterestOutcome::Accepted,
            Some(approval3),
        ))
        .unwrap();
    client.receive(Instant::now());

    let run = client.run;
    let old_required = test_key(1);
    let batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                batch,
                net::BatchChange::Delta {
                    base: world_state::CommitPoint::baseline(run),
                    target: world_state::CommitPoint::new(run, world_state::CommitSeq::new(1)),
                },
                approval2,
                vec![old_required],
            )
            .unwrap(),
        ))
        .unwrap();
    server
        .try_send_chunk(net::ChunkResult {
            batch,
            update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                run,
                old_required,
                world_state::GenerationId::from_hash(blake3::hash(b"frozen approval batch")),
                content::ContentChunk::new(
                    Arc::clone(&client.content),
                    voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                )
                .unwrap(),
            )),
        })
        .unwrap();
    client.receive(Instant::now());
    let candidate = client.prepare(GroupId(0), Instant::now()).unwrap().unwrap();

    assert_eq!(candidate.approval(), approval2);
    assert!(candidate.view().maintains(old_required));
    assert!(!candidate.view().maintains(current_center));
    client.adopt(GroupId(0), candidate, Instant::now()).unwrap();
    client.send();

    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch,
            discarded: Box::new([]),
        }
    );
    assert_eq!(client.interest_approval(GroupId(0)), Some(approval3));
}
