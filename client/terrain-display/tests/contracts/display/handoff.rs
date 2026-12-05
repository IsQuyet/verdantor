//! 同一显示所有者在场景接管后释放成品，并可按预算构建新票。

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use replica::ViewChangeScope;
use terrain_display::{DisplayBudget, DisplayGroupId, NaturalDisplay};

use super::fixtures::{await_mesh, budget, key, limits, pool, record, run, view};

#[test]
fn receipt_releases_only_the_matching_unshared_payload_and_rebuilds_from_current_inputs() {
    let root = key(0);
    let full = view(run(), Some(16), 0, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    let other = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, root);
    let original = record(&display, root);
    assert!(!original.is_empty());
    let ticket = original.ticket();
    let counts = original.natural_counts();
    let bytes = display.stats().mesh_bytes;
    let lease = Arc::clone(original.payload().unwrap());
    let weak = Arc::downgrade(&lease);
    let owner = display.owner();
    display.release_payload(&owner, root, ticket);
    assert_eq!(display.stats().mesh_bytes, bytes);
    drop(lease);
    display.release_payload(&other.owner(), root, ticket);
    assert_eq!(display.stats().mesh_bytes, bytes);
    display.release_payload(&owner, root, ticket);
    let detached = record(&display, root);
    assert!(weak.upgrade().is_none());
    assert!(detached.payload().is_none());
    assert_eq!(detached.natural_counts(), counts);
    assert!(!detached.is_empty());
    assert_eq!(detached.ticket(), ticket);
    assert!(detached.sources().matches(|key| full.snapshot(key)));
    assert!(display.stats().mesh_bytes < bytes);
    assert_eq!(
        display.memory_breakdown().memory_usage().total_bytes(),
        display.stats().mesh_bytes
    );
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);

    display.request_payload(&other.owner(), root, ticket);
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    display.request_payload(&owner, root, ticket);
    display
        .apply_view_changes(DisplayGroupId(0), &full, &ViewChangeScope::Reset)
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                requests: 0,
                results: 8
            })
            .unwrap()
            .submitted,
        0
    );
    assert_eq!(display.advance(budget()).unwrap().submitted, 1);
    let deadline = Instant::now() + Duration::from_secs(10);
    while display.stats().in_flight != 0 {
        assert!(Instant::now() < deadline, "按需重建未及时完成");
        display.advance(budget()).unwrap();
        thread::yield_now();
    }
    let new = record(&display, root);
    assert!(new.ticket().value() > ticket.value());
    assert_eq!(new.natural_counts(), counts);
    assert_eq!(display.stats().mesh_bytes, bytes);
    display.release_payload(&owner, root, ticket);
    assert!(record(&display, root).payload().is_some());
    assert_eq!(display.stats().mesh_bytes, bytes);
}
