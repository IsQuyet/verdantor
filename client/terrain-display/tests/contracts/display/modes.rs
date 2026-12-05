use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use terrain_display::{DisplayBudget, DisplayGroupId, NaturalDisplay, NaturalView};
use voxel::Lookup;

use super::fixtures::{MODES, await_mesh, budget, face_keys, key, limits, pool, record, run, view};

// 同一确认输入可切换三种显示且相同模式不触发重建。
#[test]
fn confirmed_input_supports_all_modes_and_repeated_mode_keeps_the_mesh() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    assert_eq!(display.mode(), NaturalView::default());
    await_mesh(&mut display, key(0));
    let first = record(&display, key(0)).clone();
    let mut previous_ticket = first.ticket();
    for mode in [MODES[0], MODES[1], MODES[2], MODES[0]] {
        let changed = display.mode() != mode;
        display.set_mode(mode).unwrap();
        if changed {
            assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
            assert_eq!((display.stats().meshes, display.stats().mesh_bytes), (0, 0));
            await_mesh(&mut display, key(0));
            assert!(record(&display, key(0)).ticket().value() > previous_ticket.value());
        }
        let current = record(&display, key(0)).clone();
        assert_eq!(current.payload().unwrap().mesh().mode(), mode);
        assert_eq!(current.payload().unwrap().mesh().key(), key(0));
        assert!(
            current
                .payload()
                .unwrap()
                .mesh()
                .sources()
                .matches(|key| input.snapshot(key))
        );
        match mode {
            NaturalView::Surface(method) => {
                assert_eq!(
                    current
                        .payload()
                        .unwrap()
                        .mesh()
                        .surface()
                        .unwrap()
                        .method(),
                    method
                );
                assert!(current.payload().unwrap().mesh().raw_cubes().is_none());
            }
            NaturalView::RawCubes => {
                assert!(current.payload().unwrap().mesh().surface().is_none());
                let raw = current.payload().unwrap().mesh().raw_cubes().unwrap();
                assert!(!raw.geometry().indices().is_empty());
                // y<8 的根块占据仅触及 -Y，不读取 +Y，其余四个面和根块都有实读。
                let unread = key(0).checked_offset([0, 1, 0]).unwrap();
                assert!(raw.sources().matches(|source| if source == unread {
                    Lookup::NotResident
                } else {
                    input.snapshot(source)
                }));
                for required in face_keys().into_iter().filter(|&source| source != unread) {
                    assert!(!raw.sources().matches(|source| if source == required {
                        Lookup::NotResident
                    } else {
                        input.snapshot(source)
                    }));
                }
            }
        }
        display.set_mode(mode).unwrap();
        assert_eq!(display.advance(budget()).unwrap().submitted, 0);
        let unchanged = record(&display, key(0));
        assert_eq!(unchanged.ticket(), current.ticket());
        assert!(Arc::ptr_eq(
            unchanged.payload().unwrap(),
            current.payload().unwrap()
        ));
        previous_ticket = current.ticket();
    }
    assert_eq!(first.payload().unwrap().mesh().mode(), MODES[0]);
    assert!(
        first
            .payload()
            .unwrap()
            .mesh()
            .sources()
            .matches(|key| input.snapshot(key))
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 任意两种模式切换都保留在途预算并拒收迟到结果。
#[test]
fn mode_changes_keep_in_flight_charges_and_reject_late_results() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    for [old_mode, new_mode] in [
        [MODES[0], MODES[1]],
        [MODES[0], MODES[2]],
        [MODES[1], MODES[0]],
        [MODES[1], MODES[2]],
        [MODES[2], MODES[0]],
        [MODES[2], MODES[1]],
    ] {
        let shared = pool();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        shared.spawn(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut display = NaturalDisplay::new(run(), shared, limits());
        display.set_mode(old_mode).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
            .unwrap();
        let first = display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        assert_eq!(first.submitted, 1);
        let bytes = display.stats().input_bytes;
        assert!(bytes > 0);
        display.set_mode(new_mode).unwrap();
        assert_eq!(display.stats().in_flight, 1);
        assert_eq!(display.stats().input_bytes, bytes);
        assert_eq!(
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 8,
                })
                .unwrap()
                .submitted,
            0
        );
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut stale = 0;
        while display.stats().in_flight != 0 {
            let progress = display
                .advance(DisplayBudget {
                    results: 8,
                    requests: 0,
                })
                .unwrap();
            assert_eq!(progress.installed, 0);
            stale += progress.stale;
            assert!(Instant::now() < deadline, "{old_mode:?} 到 {new_mode:?}");
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stale, 1);
        assert_eq!(display.stats().input_bytes, 0);
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        await_mesh(&mut display, key(0));
        let current = record(&display, key(0));
        assert_eq!(current.payload().unwrap().mesh().mode(), new_mode);
        assert!(current.ticket().value() > 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 切回原模式仍拒绝已经失效的旧票号，并以新票号安装当前结果。
#[test]
fn returning_to_the_original_mode_rejects_invalidated_tickets() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    for [original, intermediate] in [
        [MODES[0], MODES[2]],
        [MODES[1], MODES[0]],
        [MODES[2], MODES[1]],
    ] {
        let shared = pool();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        shared.spawn(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(10));
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut display = NaturalDisplay::new(run(), shared, limits());
        display.set_mode(original).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
            .unwrap();
        assert_eq!(
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 1,
                })
                .unwrap()
                .submitted,
            1
        );
        display.set_mode(intermediate).unwrap();
        display.set_mode(original).unwrap();
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut stale = 0;
        while display.stats().in_flight != 0 {
            let progress = display
                .advance(DisplayBudget {
                    results: 8,
                    requests: 0,
                })
                .unwrap();
            assert_eq!(progress.installed, 0);
            stale += progress.stale;
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(stale, 1);
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        await_mesh(&mut display, key(0));
        assert_eq!(
            record(&display, key(0)).payload().unwrap().mesh().mode(),
            original
        );
        assert!(record(&display, key(0)).ticket().value() > 1);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}
