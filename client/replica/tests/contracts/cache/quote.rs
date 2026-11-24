use std::{num::NonZeroU32, sync::Arc};

use bevy_app::App;
use content::compile;
use net::{
    ClientControl, LocalLimits, QueueLimits, ReceiveError, ServerControl, ServerTransport,
    SessionId, local_connection,
};
use replica::{
    CacheError, CachedChunks, ClientCacheLimits, ClientSession, ConnectionStatus, GroupId,
    install_client,
};

use super::super::fixtures::{count, key, receive_limits, run};
use super::fixtures::{
    app, candidates, connection, context, current_run, limits, request_single_chunk, snapshot,
};

// 首次订阅等待全部报价页确认，逐项工作预算和分页尾页都保持声明的完整清单。
#[test]
fn cache_quote_finishes_before_the_first_subscription_is_sent() {
    let (mut app, mut server) = app(candidates(&[
        snapshot(0, 1),
        snapshot(1, 1),
        snapshot(2, 1),
    ]));
    let sub = request_single_chunk(&mut app, key(0));
    app.update();
    let ClientControl::CacheOffer {
        world,
        content,
        entries,
        page_entries,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("缓存报价");
    };
    assert_eq!(
        (world, content, entries, page_entries.get()),
        (run().world, context().id(), 3, 2)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(ServerControl::CacheRead {
            offset: 0,
            credit: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    app.update();
    let ClientControl::CachePage { offset, entries } =
        server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第一页");
    };
    assert_eq!(offset, 0);
    assert_eq!(
        entries.iter().map(|entry| entry.key).collect::<Vec<_>>(),
        [key(0), key(1)]
    );
    assert_eq!(entries[0].content, snapshot(0, 1).content_id());
    server
        .try_send_control(ServerControl::CacheRead {
            offset: 2,
            credit: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    app.update();
    let ClientControl::CachePage { offset, entries } =
        server.try_receive(receive_limits()).unwrap()
    else {
        panic!("尾页");
    };
    assert_eq!((offset, entries.len(), entries[0].key), (2, 1, key(2)));
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(ServerControl::CacheReady { accepted: true })
        .unwrap();
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .at(),
        None
    );
}

// 容量拒绝只放弃候选报价，既有需求继续建立正常订阅且不发送无人请求的报价页。
#[test]
fn declined_cache_quote_unblocks_the_original_subscription() {
    let (mut app, mut server) = app(candidates(&[snapshot(0, 1), snapshot(1, 1)]));
    let sub = request_single_chunk(&mut app, key(0));
    app.update();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::CacheOffer { .. }
    ));
    server
        .try_send_control(ServerControl::CacheReady { accepted: false })
        .unwrap();
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        app.world().resource::<ClientSession>().status(),
        ConnectionStatus::Online
    );
}

// 首次请求之后导入的缓存会完整退还，不覆盖已经接纳的组或发送需求。
#[test]
fn rejected_cache_import_returns_the_complete_candidate_directory() {
    let (transport, _server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(22)),
        limits(),
        transport,
    )
    .unwrap();
    let sub = client.request(GroupId(0), key(0), 0, 0, 0, 0).unwrap();
    let cache = candidates(&[snapshot(0, 1), snapshot(1, 1)]);
    let bytes = cache.retained_bytes();
    let (error, returned) = client.import_cache(cache).unwrap_err();
    assert_eq!(error, CacheError::AlreadyActive);
    assert_eq!((returned.len(), returned.retained_bytes()), (2, bytes));
    assert_eq!(client.replica(GroupId(0)).unwrap().subscription(), sub);
    assert_eq!(client.status(), ConnectionStatus::Online);
}

// 其他世界的整个候选目录在请求前也会退还，单项内容解释错误不污染原缓存。
#[test]
fn cache_context_rejections_leave_the_original_candidates_owned_by_the_caller() {
    let payload = snapshot(0, 1);
    let budget = ClientCacheLimits::for_replica(limits().replica).unwrap();
    let mut foreign = CachedChunks::new(
        world_state::WorldId::new(uuid::Uuid::from_u128(99)),
        context().id(),
        budget,
    )
    .unwrap();
    let (error, returned) = foreign.try_insert(Arc::clone(&payload)).unwrap_err();
    assert_eq!(error, CacheError::SourceMismatch);
    assert!(Arc::ptr_eq(&returned, &payload));
    assert!(foreign.is_empty());
    let mut different_content =
        CachedChunks::new(run().world, compile(&[]).unwrap().id(), budget).unwrap();
    let (error, returned) = different_content
        .try_insert(Arc::clone(&payload))
        .unwrap_err();
    assert_eq!(error, CacheError::SourceMismatch);
    assert!(Arc::ptr_eq(&returned, &payload));
    assert!(different_content.is_empty());
    let (transport, _server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(24)),
        limits(),
        transport,
    )
    .unwrap();
    let bytes = foreign.retained_bytes();
    let (error, returned) = client.import_cache(foreign).unwrap_err();
    assert_eq!(error, CacheError::SourceMismatch);
    assert_eq!(returned.retained_bytes(), bytes);
    assert_eq!(client.group_count(), 0);
    assert_eq!(client.status(), ConnectionStatus::Online);
}

// 可靠控制队列背压不会丢失报价页，也不会提前发送订阅或重复推进页偏移。
#[test]
fn quote_page_survives_real_transport_backpressure() {
    let queue = QueueLimits {
        messages: count(1),
        bytes: count(2_000_000),
    };
    let (transport, mut server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(23)),
        limits(),
        transport,
    )
    .unwrap();
    client
        .import_cache(candidates(&[snapshot(0, 1), snapshot(1, 1)]))
        .unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    let sub = request_single_chunk(&mut app, key(0));
    app.update();
    server
        .try_send_control(ServerControl::CacheRead {
            offset: 0,
            credit: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    for _ in 0..4 {
        app.update();
    }
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::CacheOffer { entries: 2, .. }
    ));
    app.update();
    let ClientControl::CachePage { offset, entries } =
        server.try_receive(receive_limits()).unwrap()
    else {
        panic!("背压报价页");
    };
    assert_eq!((offset, entries.len()), (0, 2));
    assert_eq!(
        entries.iter().map(|entry| entry.key).collect::<Vec<_>>(),
        [key(0), key(1)]
    );
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(ServerControl::CacheReady { accepted: true })
        .unwrap();
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
}
