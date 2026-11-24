use std::sync::Arc;

use mesh::{ContactScratch, MeshError, NaturalMethod, contact_surface};
use voxel::Lookup;
use world_state::SourceReadSession;

use super::super::fixtures::{Placed, root};
use super::scene::{METHODS, Scene, extract};

// 空自然输出仍受完整来源载荷预算限制。
#[test]
fn empty_natural_output_still_obeys_full_source_payload_budget() {
    let scene = Scene::new(root(), [0; 3], 0, vec![Placed::new([15; 3], "window")]);
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    for method in METHODS {
        let before = extract(&natural, method);
        let mut scratch = ContactScratch::default();
        let after = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
        assert!(Arc::ptr_eq(before.geometry(), after.geometry()));
        assert!(after.geometry().vertices().is_empty());
        assert_eq!(after.geometry().bounds(), None);
        assert!(
            after
                .sources()
                .matches(|key| Lookup::Known(&scene.snapshots[&key]))
        );
        let required = after.memory_usage().total_bytes()
            + scratch.memory_usage().total_bytes()
            + SourceReadSession::reserved_memory_usage(0).total_bytes();
        assert_eq!(
            contact_surface(&natural, &blocks, &before, &mut scratch, required - 1).unwrap_err(),
            MeshError::OutputBytes {
                required,
                limit: required - 1
            }
        );
        assert!(contact_surface(&natural, &blocks, &before, &mut scratch, required).is_ok());
    }
}

// 复用历史工作容量不应把全新缓冲可完成的未裁输入判为超限。
#[test]
fn retained_scratch_capacity_does_not_reject_unclipped_input_that_fresh_scratch_accepts() {
    let clipped_scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], "window")]);
    let plain_scene = Scene::new(root(), [0, 8, 0], 248, vec![]);
    for method in METHODS {
        let mut reused = ContactScratch::default();
        let clipped_input = clipped_scene.natural(root());
        let clipped_mesh = extract(&clipped_input, method);
        contact_surface(
            &clipped_input,
            &clipped_scene.blocks(root()),
            &clipped_mesh,
            &mut reused,
            usize::MAX,
        )
        .unwrap();
        assert!(reused.memory_usage().heap_bytes > 0);
        let input = plain_scene.natural(root());
        let blocks = plain_scene.blocks(root());
        let before = extract(&input, method);
        let baseline = contact_surface(
            &input,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        let limit = baseline.memory_usage().total_bytes()
            + size_of::<ContactScratch>()
            + SourceReadSession::reserved_memory_usage(27).total_bytes();
        let fresh = contact_surface(
            &input,
            &blocks,
            &before,
            &mut ContactScratch::default(),
            limit,
        )
        .unwrap();
        let after = contact_surface(&input, &blocks, &before, &mut reused, limit).unwrap();
        assert_eq!(after.memory_usage(), fresh.memory_usage());
        assert!(Arc::ptr_eq(after.geometry(), before.geometry()));
        assert_eq!(after.geometry().indices(), fresh.geometry().indices());
        assert!(after.memory_usage().total_bytes() + reused.memory_usage().total_bytes() <= limit);
    }
}

// 历史大窗框缓存不改变小实体实际裁剪在同一预算下的结果。
#[test]
fn large_historical_window_scratch_preserves_small_solid_clipping_under_the_same_budget() {
    let history = Scene::new(
        root(),
        [4, 8, 2],
        434,
        vec![
            Placed::new([15; 3], "window"),
            Placed::new([16, 15, 15], "window"),
            Placed::new([15, 15, 16], "window"),
        ],
    );
    let history_input = history.natural(root());
    let history_blocks = history.blocks(root());
    for kind in ["solid", "half"] {
        let scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], kind)]);
        let input = scene.natural(root());
        let blocks = scene.blocks(root());
        for method in METHODS {
            let before = extract(&input, method);
            let mut fresh_scratch = ContactScratch::default();
            let baseline =
                contact_surface(&input, &blocks, &before, &mut fresh_scratch, usize::MAX).unwrap();
            let limit = baseline.memory_usage().total_bytes()
                + fresh_scratch.memory_usage().total_bytes()
                + SourceReadSession::reserved_memory_usage(27).total_bytes();
            let fresh = contact_surface(
                &input,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                limit,
            )
            .unwrap();
            assert!(
                !Arc::ptr_eq(before.geometry(), fresh.geometry()),
                "本例必须发生实际裁剪"
            );
            let mut reused = ContactScratch::default();
            let history_mesh = extract(&history_input, method);
            contact_surface(
                &history_input,
                &history_blocks,
                &history_mesh,
                &mut reused,
                usize::MAX,
            )
            .unwrap();
            assert!(
                reused.memory_usage().heap_bytes > fresh_scratch.memory_usage().heap_bytes,
                "历史工作容量必须大于本次必要容量：{kind}, {method:?}"
            );
            let after = contact_surface(&input, &blocks, &before, &mut reused, limit).unwrap();
            assert_eq!(after.geometry().vertices(), fresh.geometry().vertices());
            assert_eq!(after.geometry().indices(), fresh.geometry().indices());
            assert_eq!(after.method(), method);
            assert_eq!(after.geometry().key(), root());
            assert!(
                after
                    .sources()
                    .matches(|key| Lookup::Known(&scene.snapshots[&key]))
            );
            assert!(
                after.memory_usage().total_bytes() + reused.memory_usage().total_bytes() <= limit
            );

            let insufficient = limit - 1;
            let fresh_error = contact_surface(
                &input,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                insufficient,
            )
            .unwrap_err();
            contact_surface(
                &history_input,
                &history_blocks,
                &history_mesh,
                &mut reused,
                usize::MAX,
            )
            .unwrap();
            let reused_error =
                contact_surface(&input, &blocks, &before, &mut reused, insufficient).unwrap_err();
            assert_eq!(reused_error, fresh_error);
            assert!(
                matches!(reused_error, MeshError::OutputBytes { required, limit } if required > limit && limit == insufficient)
            );
        }
    }
}

// 候选碎片和输出共同受预算限制且失败不污染下次完整结果。
#[test]
fn candidate_fragments_and_output_share_the_budget_and_failure_preserves_retry_results() {
    let scene = Scene::new(
        root(),
        [4, 8, 2],
        434,
        vec![
            Placed::new([15; 3], "window"),
            Placed::new([16, 15, 15], "step"),
        ],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let mut scratch = ContactScratch::default();
    let complete = contact_surface(&natural, &blocks, &before, &mut scratch, usize::MAX).unwrap();
    let required = complete.memory_usage().total_bytes()
        + scratch.memory_usage().total_bytes()
        + SourceReadSession::reserved_memory_usage(27).total_bytes();
    for limit in [0, 1024, required / 4, required / 2, required - 1] {
        assert!(
            matches!(contact_surface(&natural, &blocks, &before, &mut scratch, limit), Err(MeshError::OutputBytes { required, limit: actual }) if required > limit && actual == limit)
        );
    }
    let exact = contact_surface(&natural, &blocks, &before, &mut scratch, required).unwrap();
    assert_eq!(exact.geometry().vertices(), complete.geometry().vertices());
    assert_eq!(exact.geometry().indices(), complete.geometry().indices());
    assert!(exact.memory_usage().total_bytes() + scratch.memory_usage().total_bytes() <= required);
    assert_eq!(
        before.geometry().vertices(),
        extract(&natural, NaturalMethod::SurfaceNets)
            .geometry()
            .vertices()
    );
}
