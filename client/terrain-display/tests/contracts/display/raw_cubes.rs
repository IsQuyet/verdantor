use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayIssue, DisplayLimits, DisplayMesh, DisplayRecord,
    NaturalDisplay, NaturalView,
};
use voxel::Lookup;

use super::fixtures::{
    MODES, await_mesh, budget, count, face_keys, input_requirement, key, limits, mesh_requirement,
    pool, record, run, view, view_with_keys,
};

// 缺全部对角仍可从同一确认输入构建原始格盒而曲面继续等待。
#[test]
fn raw_cubes_build_without_diagonal_neighbors_while_surfaces_wait() {
    let keys = face_keys();
    let input = view_with_keys(run(), Some(8), 1, 1, keys.clone(), 0);
    let mut display = NaturalDisplay::new(run(), pool(), limits());
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    for mode in MODES {
        display.set_mode(mode).unwrap();
        match mode {
            NaturalView::Surface(_) => {
                assert_eq!(display.advance(budget()).unwrap().submitted, 0);
                let Some(DisplayIssue::MissingInput { key: missing }) = display.issue(key(0))
                else {
                    panic!("曲面必须等待对角输入");
                };
                assert!(!keys.contains(&missing));
                assert_eq!(display.stats().waiting, 1);
                assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
            }
            NaturalView::RawCubes => {
                await_mesh(&mut display, key(0));
                let current = record(&display, key(0));
                let raw = current.payload().unwrap().mesh().raw_cubes().unwrap();
                assert!(!raw.geometry().indices().is_empty());
                let unread = key(0).checked_offset([0, 1, 0]).unwrap();
                assert!(raw.sources().matches(|source| if source == unread {
                    Lookup::NotResident
                } else {
                    input.snapshot(source)
                }));
                for &required in keys.iter().filter(|&&source| source != unread) {
                    assert!(!raw.sources().matches(|source| if source == required {
                        Lookup::NotResident
                    } else {
                        input.snapshot(source)
                    }));
                }
                assert!(
                    current
                        .payload()
                        .unwrap()
                        .mesh()
                        .sources()
                        .matches(|key| input.snapshot(key))
                );
                assert_eq!(display.stats().waiting, 0);
                assert_eq!(display.issue(key(0)), None);
            }
        }
    }
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒缺任一合法面邻居都等待而不把缺块当空气。
#[test]
fn raw_cubes_wait_for_each_missing_legal_face_neighbor() {
    let complete = face_keys();
    for &missing in &complete[1..] {
        let keys = complete
            .iter()
            .copied()
            .filter(|&key| key != missing)
            .collect();
        let partial = view_with_keys(run(), Some(8), 1, 1, keys, 0);
        let mut display = NaturalDisplay::new(run(), pool(), limits());
        display.set_mode(NaturalView::RawCubes).unwrap();
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&partial))
            .unwrap();
        assert_eq!(display.advance(budget()).unwrap().submitted, 0);
        assert_eq!(
            display.issue(key(0)),
            Some(DisplayIssue::MissingInput { key: missing })
        );
        assert_eq!(display.stats().waiting, 1);
        assert_eq!(
            (display.stats().meshes, display.stats().input_bytes),
            (0, 0)
        );
        assert!(matches!(display.displayed(key(0)), Lookup::NotResident));
        for _ in 0..4 {
            assert_eq!(display.advance(budget()).unwrap().submitted, 0);
        }
        let full = view_with_keys(run(), Some(8), 1, 1, complete.clone(), 0);
        display
            .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&full))
            .unwrap();
        await_mesh(&mut display, key(0));
        assert!(
            !record(&display, key(0))
                .payload()
                .unwrap()
                .mesh()
                .raw_cubes()
                .unwrap()
                .geometry()
                .indices()
                .is_empty()
        );
        assert_eq!(display.issue(key(0)), None);
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 原始格盒输入只计费实际七块且切换模式解除曲面预算阻塞。
#[test]
fn raw_cube_input_charges_seven_chunks_and_mode_change_releases_surface_blocking() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let raw_bytes = input_requirement(&input, NaturalView::RawCubes);
    let surface_bytes = input_requirement(&input, NaturalView::default());
    assert!(raw_bytes < surface_bytes);
    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(raw_bytes),
            ..limits()
        },
    );
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    display.advance(budget()).unwrap();
    assert_eq!(
        display.issue(key(0)),
        Some(DisplayIssue::InputBytes {
            required: Some(surface_bytes),
            limit: raw_bytes,
        })
    );
    display.set_mode(NaturalView::RawCubes).unwrap();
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
    assert_eq!(display.stats().input_bytes, raw_bytes);
    await_mesh(&mut display, key(0));
    assert_eq!(
        record(&display, key(0)).payload().unwrap().mesh().mode(),
        NaturalView::RawCubes
    );
    assert_eq!(display.stats().input_bytes, 0);
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 原始格盒结果按真实载荷计费且超限不重算撤销后释放所有者预算。
#[test]
fn raw_cube_results_charge_actual_payload_and_release_owner_budget_on_removal() {
    let input = view(run(), Some(8), 1, 1, true, 0);
    let required = mesh_requirement(key(0), &input, NaturalView::RawCubes);
    let mut limited = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(required - 1),
            max_build_bytes: count(required - 1),
            ..limits()
        },
    );
    limited.set_mode(NaturalView::RawCubes).unwrap();
    limited
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while limited.stats().blocked == 0 {
        limited.advance(budget()).unwrap();
        assert!(Instant::now() < deadline);
        thread::yield_now();
    }
    assert_eq!(
        limited.issue(key(0)),
        Some(DisplayIssue::MeshBytes {
            required,
            available: required - 1,
        })
    );
    assert_eq!((limited.stats().meshes, limited.stats().mesh_bytes), (0, 0));
    assert!(matches!(limited.displayed(key(0)), Lookup::NotResident));
    for _ in 0..4 {
        assert_eq!(limited.advance(budget()).unwrap().submitted, 0);
    }
    assert!(limited.shutdown().wait().unwrap().fault.is_none());

    let mut display = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_mesh_bytes: count(required),
            max_build_bytes: count(required),
            ..limits()
        },
    );
    display.set_mode(NaturalView::RawCubes).unwrap();
    display
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(&input))
        .unwrap();
    await_mesh(&mut display, key(0));
    let held = record(&display, key(0)).clone();
    let payload = held.payload().unwrap();
    let raw = payload.mesh().raw_cubes().unwrap();
    assert_eq!(
        payload.mesh().memory_usage().total_bytes(),
        size_of::<DisplayMesh>() + raw.memory_usage().heap_bytes
    );
    assert_eq!(payload.materials().len(), raw.materials().len());
    for (vertex, &material) in raw.materials().iter().enumerate() {
        let influences = payload
            .materials()
            .vertex(u32::try_from(vertex).unwrap())
            .unwrap();
        assert_eq!(influences.len(), 1);
        assert_eq!(influences[0].material(), material);
        assert_eq!(influences[0].weight().to_bits(), 1.0_f32.to_bits());
    }
    assert_eq!(
        held.memory_usage().total_bytes(),
        size_of::<DisplayRecord>()
            + size_of::<[usize; 4]>()
            + size_of::<terrain_display::DisplayPayload>()
            + payload.mesh().memory_usage().heap_bytes
            + payload.materials().memory_usage().heap_bytes
            + payload.blocks().memory_usage().heap_bytes
            + held.sources().memory_usage().total_bytes()
    );
    assert_eq!(
        (display.stats().meshes, display.stats().mesh_bytes),
        (1, required)
    );
    display.remove_group(DisplayGroupId(0)).unwrap();
    assert_eq!((display.stats().meshes, display.stats().mesh_bytes), (0, 0));
    assert!(!raw.geometry().indices().is_empty());
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}
