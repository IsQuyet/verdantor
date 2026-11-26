use net::{BatchChange, ServerControl};
use space::{ChunkKey, SpaceId};

use super::super::delivery::{Delivery, DeliveryItem};
use super::delivery::{assert_accounting, batch, result_at};
use crate::allocation::ExactVec;

// 世界相反角的三轴距离平方和保持完整整数精度，Full 与缓存目标共用同一评分。
#[test]
fn distance_order_covers_opposite_extreme_world_corners_for_every_encoding() {
    let low = ChunkKey::containing(space::WorldPos::new(SpaceId(1), [i64::MIN; 3]));
    let high = ChunkKey::containing(space::WorldPos::new(SpaceId(1), [i64::MAX; 3]));
    let span = u128::from(high.coords()[0].abs_diff(low.coords()[0]));
    for (center, target) in [(low, high), (high, low)] {
        let result = result_at(target, false);
        let cached = DeliveryItem::cached(result.update.target().clone());
        let full = DeliveryItem::payload(result);
        let expected = Some((3 * span.pow(2), target.space().0, target.coords()));
        assert_eq!(cached.distance_order(center), expected);
        assert_eq!(full.distance_order(center), expected);
    }
}

// 相同距离按区域键打破平局；manifest 在任何成员前，规范 required 顺序独立保持。
#[test]
fn equal_distances_use_region_identity_and_keep_the_manifest_prerequisite() {
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let targets = [[1, 0, 0], [-1, 0, 0], [0, 1, 0]]
        .map(|coords| result_at(ChunkKey::new(SpaceId(1), coords).unwrap(), false));
    let manifest = net::BatchManifest::new(
        batch(),
        BatchChange::Snapshot {
            at: targets[0].update.changed_at(),
        },
        crate::tests::support::approval(batch().subscription()),
        targets.iter().map(|result| result.update.key()).collect(),
    )
    .unwrap();
    let canonical = manifest.required().to_vec();
    let mut items = ExactVec::new(4).unwrap();
    items
        .push(DeliveryItem::payload(targets[0].clone()))
        .unwrap();
    items
        .push(DeliveryItem::cached(targets[1].update.target().clone()))
        .unwrap();
    items.push(DeliveryItem::manifest(manifest)).unwrap();
    items
        .push(DeliveryItem::payload(targets[2].clone()))
        .unwrap();
    let mut delivery = Delivery::initial(batch(), items, center).unwrap();
    assert_accounting(&delivery);
    let mut transport = super::delivery::Transport::default();
    for _ in 0..4 {
        delivery.send_one(&mut transport).unwrap();
    }
    assert_eq!(
        transport.order,
        [
            ('M', None),
            ('C', Some(targets[1].update.key())),
            ('P', Some(targets[2].update.key())),
            ('P', Some(targets[0].update.key()))
        ]
    );
    let ServerControl::Manifest(sent) = &transport.controls[0] else {
        panic!("先决 manifest");
    };
    assert_eq!(sent.required(), canonical);
    assert_accounting(&delivery);
}

// send_one 为成功、Full 与致命传输错误各记录一次原始队首结果。
#[cfg(feature = "profiling")]
#[test]
fn scoped_subscriber_records_each_send_result_once_with_call_time_head() {
    use std::sync::{Arc, Mutex};
    use tracing_subscriber::layer::SubscriberExt;

    use super::super::delivery::SendOutcome;
    use super::delivery::{Attempt, Transport, mixed_delivery};
    use super::fixtures::ProfilingCapture;
    use crate::DisconnectReason;

    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let mut delivery = mixed_delivery();
        let mut transport = Transport::default();
        assert!(matches!(
            delivery.send_one(&mut transport),
            Ok(SendOutcome::Accepted {
                repair: None,
                finished: false,
            })
        ));
        let head = delivery.head();
        let bytes = delivery.owned_bytes();
        transport
            .chunk_attempts
            .extend([Attempt::Full, Attempt::TooLarge]);
        assert!(matches!(
            delivery.send_one(&mut transport),
            Ok(SendOutcome::Full)
        ));
        assert_eq!(delivery.head(), head);
        assert_eq!(delivery.owned_bytes(), bytes);
        assert_accounting(&delivery);
        assert!(matches!(
            delivery.send_one(&mut transport),
            Err(DisconnectReason::MessageTooLarge)
        ));
        assert_eq!(delivery.initial_items().count(), 2);
        assert_accounting(&delivery);

        transport.control_attempts.push_back(Attempt::Disconnected);
        assert!(matches!(
            delivery.send_one(&mut transport),
            Err(DisconnectReason::PeerClosed)
        ));
        assert_eq!(delivery.initial_items().count(), 1);
        assert_accounting(&delivery);
    });
    let records = records.lock().unwrap();
    let events = records
        .iter()
        .filter(|record| record.contains("replication.sync.send.result"))
        .collect::<Vec<_>>();
    assert_eq!(events.len(), 4);
    assert!(events[0].contains("outcome=\"sent\""));
    assert!(events[0].contains("batch="));
    assert!(events[0].contains("position=Some(Initial(0))"));
    assert!(events[1].contains("outcome=\"capacity_blocked\""));
    assert!(events[1].contains("position=Some(Initial(1))"));
    assert!(events[2].contains("outcome=\"failed\""));
    assert!(events[2].contains("error=MessageTooLarge"));
    assert!(events[2].contains("position=Some(Initial(1))"));
    assert!(events[3].contains("outcome=\"failed\""));
    assert!(events[3].contains("error=PeerClosed"));
    assert!(events[3].contains("position=Some(Initial(1))"));
}
