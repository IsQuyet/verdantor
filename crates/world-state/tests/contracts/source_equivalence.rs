use std::sync::Arc;

use voxel::{BrickPosition, ColumnKind, Lookup};
use world_state::{ChunkSnapshot, SourceManifest};

use super::{source::snapshot, support::input};

// 派生等价关系只在同一解释上下文中生效，并收到完整实读掩码。
#[test]
fn derivative_rebind_keeps_context_and_actual_read_masks() {
    let before = snapshot(0, [0; 3], 0);
    let changed = snapshot(0, [1, 0, 0], 1);
    let run = before.changed_at().run();
    let foreign =
        ChunkSnapshot::baseline(run, before.key(), input(b"other"), before.data().clone());
    let position = BrickPosition::new(5).unwrap();
    let mut sources = SourceManifest::new(run, Arc::clone(before.data().content()));
    sources
        .record_brick(&before, ColumnKind::Natural, position)
        .unwrap();
    let rebound = sources
        .rebound_using(
            |_| Lookup::Known(&changed),
            |old, new, masks| {
                assert_eq!(old.changed_at(), before.changed_at());
                assert_eq!(new.changed_at(), changed.changed_at());
                masks == [1 << position.linear(), 0, 0]
            },
        )
        .unwrap();
    assert!(rebound.matches(|_| Lookup::Known(&changed)));
    assert!(
        sources
            .rebound_using(
                |_| Lookup::Known(&foreign),
                |_, _, _| {
                    panic!("不同的生成身份不能进入等价判断");
                }
            )
            .is_none()
    );
}
