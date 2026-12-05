//! 从冻结输入构建独立的 CPU 参考成品，供已交接场景逐资产对照。

use std::{
    num::NonZeroUsize,
    thread,
    time::{Duration, Instant},
};

use replica::{ClientSession, GroupId};
use terrain_display::{DisplayBudget, DisplayGroupId, DisplayLimits, NaturalDisplay, NaturalView};

use super::{
    lifecycle_support::LIFECYCLE_WAIT,
    waiting::{WaitGuard, WaitState},
};

// 正式场景不再保留 CPU 成品；参考侧用同一冻结输入独立构建，以保留逐属性对照。
pub(super) fn rebuild_reference_display(
    session: &ClientSession,
    display: &NaturalDisplay,
    mode: NaturalView,
) -> NaturalDisplay {
    let targets: Vec<_> = display.scene_keys().collect();
    let count = NonZeroUsize::new(targets.len()).unwrap();
    let work = display.downstream_work();
    let mut reference = NaturalDisplay::new(
        session.run(),
        work.pool,
        DisplayLimits {
            max_targets: count,
            max_meshes: count,
            max_in_flight: work.max_in_flight,
            max_mesh_bytes: work.max_input_bytes,
            max_input_bytes: work.max_input_bytes,
            max_build_bytes: work.max_input_bytes,
        },
    );
    reference.set_mode(mode).unwrap();
    let view = session.presentation(GroupId(0)).unwrap();
    let center = targets
        .iter()
        .copied()
        .min_by_key(|&key| display.priority(key))
        .unwrap();
    reference
        .set_presentation_targets(DisplayGroupId(0), center, &targets, view)
        .unwrap();
    let mut wait = WaitGuard::new("冻结输入的参考显示", LIFECYCLE_WAIT);
    loop {
        reference
            .advance(DisplayBudget {
                results: 8,
                requests: 8,
            })
            .unwrap();
        let stats = reference.stats();
        let completion = if stats.meshes == count.get() {
            WaitState::Ready
        } else {
            WaitState::Pending
        };
        if wait.check(Instant::now(), completion, || format!("{stats:?}")) {
            return reference;
        }
        thread::sleep(Duration::from_millis(1));
    }
}
