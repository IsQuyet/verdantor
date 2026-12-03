use std::{
    thread,
    time::{Duration, Instant},
};

use render::{SceneBudget, SceneProgress, SceneStats};

#[track_caller]
pub(crate) fn wait_packing_reports(mut stats: impl FnMut() -> SceneStats) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let current = stats();
        if current.packing_reports >= current.packing {
            return;
        }
        assert!(Instant::now() < deadline, "场景打包未及时交回：{current:?}");
        thread::sleep(Duration::from_millis(1));
    }
}

// 允许单次测试动作等待刚派出的批次，但保留原更新、上传和回收额度。
#[track_caller]
pub(crate) fn advance_scene<T, E>(
    fixture: &mut T,
    budget: SceneBudget,
    stats: impl Fn(&T) -> SceneStats,
    mut advance_frame: impl FnMut(&mut T, SceneBudget) -> Result<SceneProgress, E>,
) -> Result<SceneProgress, E> {
    let before = stats(fixture);
    if budget.updates > 0 {
        wait_packing_reports(|| stats(fixture));
    }
    let mut progress = advance_frame(fixture, budget)?;
    if before.packing == 0
        && before.prepared == 0
        && progress.installed < budget.updates
        && progress.uploaded_bytes == 0
        && stats(fixture).packing > 0
    {
        wait_packing_reports(|| stats(fixture));
        let next = advance_frame(
            fixture,
            SceneBudget {
                updates: budget.updates - progress.installed,
                removals: budget.removals - progress.removed,
                ..budget
            },
        )?;
        progress.prepared += next.prepared;
        progress.installed += next.installed;
        progress.removed += next.removed;
        progress.uploaded_bytes += next.uploaded_bytes;
    }
    Ok(progress)
}
