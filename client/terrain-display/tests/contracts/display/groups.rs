use std::{collections::HashSet, sync::Arc};

use mesh::NaturalMethod;
use replica::ViewChangeScope;
use terrain_display::{
    DisplayBudget, DisplayError, DisplayGroupId, DisplayIssue, NaturalDisplay, NaturalView,
};
use voxel::BrickPosition;

use super::fixtures::{
    await_mesh, budget, face_keys, key, limits, pool, record, run, view, view_with_brick_change,
    view_with_keys,
};

// 连续缺失通过 gather 前缀和首次缺失键逐次唤醒，每次重试发现后续缺失。
#[test]
fn incremental_waiting_recovers_each_successive_missing_input() {
    let mut keys = vec![key(0)];
    let mut current = view_with_keys(run(), Some(8), 1, 1, keys.clone(), 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&current))
        .unwrap();
    let mut missing_count = 0;
    loop {
        let progress = display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        if progress.submitted == 1 {
            break;
        }
        let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(key(0)) else {
            panic!("每次停下都必须指出当前首次缺失");
        };
        assert!(!keys.contains(&missing));
        keys.push(missing);
        missing_count += 1;
        assert!(missing_count <= 26);
        current = view_with_keys(run(), Some(8), 1, 1, keys.clone(), 0);
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &current,
                &ViewChangeScope::Keys([missing].into()),
            )
            .unwrap();
    }
    assert!(missing_count > 1);
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .sources()
            .matches(|key| current.snapshot(key))
    );
    assert_eq!(display.issue(key(0)), None);
}

// 多组各自重绑定和更新来源，重复、归属冲突、总预算及运行错误均保留全部原状态。
#[test]
fn groups_isolate_changes_and_reject_invalid_rebinds_atomically() {
    let original = view(run(), Some(8), 1, 1, true, 0);
    let changed = view(run(), Some(12), 2, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    for (group, root) in [(DisplayGroupId(0), key(0)), (DisplayGroupId(1), key(1))] {
        display
            .set_targets(group, key(0), &[root], Arc::clone(&original))
            .unwrap();
        await_mesh(&mut display, root);
    }
    let second = record(&display, key(1)).clone();
    let before = display.stats();
    for result in [
        display.set_targets(
            DisplayGroupId(0),
            key(7),
            &[key(2), key(2)],
            Arc::clone(&changed),
        ),
        display.set_targets(
            DisplayGroupId(0),
            key(7),
            &[key(2), key(1)],
            Arc::clone(&changed),
        ),
        display.set_targets(
            DisplayGroupId(2),
            key(7),
            &(2..9).map(key).collect::<Vec<_>>(),
            Arc::clone(&changed),
        ),
    ] {
        assert!(result.is_err());
    }
    assert_eq!(display.stats(), before);
    assert_eq!(record(&display, key(1)).ticket(), second.ticket());
    assert!(matches!(
        display.apply_view_changes(DisplayGroupId(9), &changed, &ViewChangeScope::Reset),
        Err(DisplayError::UnknownGroup {
            group: DisplayGroupId(9)
        })
    ));
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &changed,
            &ViewChangeScope::Keys([key(0)].into()),
        )
        .unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 8
            })
            .unwrap()
            .submitted,
        1
    );
    assert_eq!(record(&display, key(1)).ticket(), second.ticket());
    assert!(Arc::ptr_eq(
        record(&display, key(1)).payload().unwrap(),
        second.payload().unwrap()
    ));
    display
        .set_targets(DisplayGroupId(0), key(0), &[], Arc::clone(&original))
        .unwrap();
    assert!(matches!(
        display.apply_view_changes(DisplayGroupId(0), &changed, &ViewChangeScope::Reset),
        Err(DisplayError::UnknownGroup { .. })
    ));
    display.remove_group(DisplayGroupId(0)).unwrap();
    assert_eq!(display.stats().targets, 1);
}

// 纯切点只替换组视图；随后扩大模式依赖必须从最新图读取新出现的对角输入。
#[test]
fn mode_expansion_gathers_from_latest_view_after_empty_change() {
    let partial = view_with_keys(run(), Some(8), 1, 1, face_keys(), 0);
    let full = view(run(), Some(8), 1, 1, true, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display.set_mode(NaturalView::RawCubes).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], partial)
        .unwrap();
    await_mesh(&mut display, key(0));
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &full,
            &ViewChangeScope::Keys(HashSet::new()),
        )
        .unwrap();
    display.set_mode(NaturalView::default()).unwrap();
    assert_eq!(
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1
            })
            .unwrap()
            .submitted,
        1
    );
    await_mesh(&mut display, key(0));
    assert!(
        record(&display, key(0))
            .sources()
            .matches(|key| full.snapshot(key))
    );
}

// 已安装来源暂缺后按同一来源补齐，可直接恢复 Fresh，票号与旧显示均保持原样。
#[test]
fn waiting_reuses_display_when_identical_sources_return() {
    let full = view(run(), Some(8), 1, 1, true, 0);
    let partial = view(run(), Some(8), 1, 1, false, 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
        .unwrap();
    await_mesh(&mut display, key(0));
    let original = record(&display, key(0)).clone();
    display
        .apply_view_changes(DisplayGroupId(0), &partial, &ViewChangeScope::Reset)
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert_eq!(display.stats().waiting, 1);
    let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(key(0)) else {
        panic!("已移除边带应等待");
    };
    display
        .apply_view_changes(
            DisplayGroupId(0),
            &full,
            &ViewChangeScope::Keys([missing].into()),
        )
        .unwrap();
    assert_eq!(display.advance(budget()).unwrap().submitted, 0);
    assert_eq!(display.issue(key(0)), None);
    assert_eq!(record(&display, key(0)).ticket(), original.ticket());
    assert!(Arc::ptr_eq(
        record(&display, key(0)).payload().unwrap(),
        original.payload().unwrap()
    ));
}

// 显示直接复用同一实际读集：邻块内部变化不重建，边带或根块变化会补建。
#[test]
fn display_rebuilds_only_when_actual_brick_dependencies_change() {
    let baseline = view(run(), Some(8), 1, 1, true, 0);
    let neighbor = key(0).checked_offset([1, 0, 0]).unwrap();
    for method in [NaturalMethod::SurfaceNets, NaturalMethod::MarchingCubes] {
        for (changed_key, column, position, rebuild) in [
            (neighbor, voxel::ColumnKind::Natural, [1; 3], false),
            (neighbor, voxel::ColumnKind::Natural, [0, 1, 1], true),
            (key(0), voxel::ColumnKind::Natural, [1; 3], true),
            (key(0), voxel::ColumnKind::Liquid, [1; 3], false),
        ] {
            let mut display = NaturalDisplay::new(run(), pool(), limits());
            display.set_mode(NaturalView::Surface(method)).unwrap();
            display
                .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&baseline))
                .unwrap();
            await_mesh(&mut display, key(0));
            let first = record(&display, key(0)).clone();
            let changed = view_with_brick_change(
                &baseline,
                changed_key,
                column,
                BrickPosition::from_coords(position).unwrap(),
            );
            assert_eq!(
                first
                    .sources()
                    .matches(|requested| changed.snapshot(requested)),
                !rebuild
            );
            display
                .apply_view_changes(
                    DisplayGroupId(0),
                    &changed,
                    &ViewChangeScope::Keys([changed_key].into()),
                )
                .unwrap();
            assert_eq!(
                display.advance(budget()).unwrap().submitted,
                usize::from(rebuild),
                "{method:?} {changed_key:?} {column:?} {position:?}"
            );
            if !rebuild {
                assert_eq!(record(&display, key(0)).ticket(), first.ticket());
                assert!(Arc::ptr_eq(
                    record(&display, key(0)).payload().unwrap(),
                    first.payload().unwrap()
                ));
            }
            assert!(display.shutdown().wait().unwrap().fault.is_none());
        }
    }
}
