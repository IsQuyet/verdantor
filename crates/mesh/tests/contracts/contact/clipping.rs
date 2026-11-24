use content::QuarterTurn;
use mesh::{ContactScratch, MeshError, NaturalMethod, NaturalVertex, contact_surface};

use super::super::fixtures::{Placed, TURNS, root};
use super::oracle::{
    area, assert_surface_contract, covers, cross, dot, horizontal_removed_area, sub, triangles,
};
use super::scene::{METHODS, Scene, block_id, extract};

// 平面墙脚半阶薄墙与多盒并集都只移除实际覆盖。
#[test]
fn flat_contacts_remove_only_actual_box_union_coverage() {
    for kind in ["solid", "half", "step", "wall", "overlap"] {
        let scene = Scene::new(root(), [0, 8, 0], 248, vec![Placed::new([15; 3], kind)]);
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        let boxes = scene.boxes();
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &boxes, [0.0, 1.0, 0.0]);
            let removed = triangles(&before).into_iter().map(area).sum::<f64>()
                - triangles(&after).into_iter().map(area).sum::<f64>();
            assert!(
                (removed - horizontal_removed_area(&boxes, 15.5)).abs() < 1e-9,
                "{kind:?} {method:?}: {removed}"
            );
        }
    }
}

// 斜面内外角不改原坡面且不生成封口。
#[test]
fn sloped_inner_and_outer_corners_preserve_the_original_surface_without_caps() {
    for placed in [
        vec![Placed::new([15; 3], "solid")],
        vec![
            Placed::new([15; 3], "solid"),
            Placed::new([16, 15, 15], "solid"),
            Placed::new([15, 15, 16], "solid"),
        ],
        vec![
            Placed::new([15; 3], "wall"),
            Placed {
                cell: [16, 15, 15],
                kind: "wall",
                turn: QuarterTurn::R90,
            },
        ],
    ] {
        let scene = Scene::new(root(), [4, 8, 2], 434, placed);
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &scene.boxes(), [4.0, 8.0, 2.0]);
            for vertex in after.geometry().vertices() {
                assert!(
                    (dot(vertex.position(), [4.0, 8.0, 2.0]) - 217.0).abs() < 1e-11,
                    "接触点离开真实原坡面"
                );
            }
        }
    }
}

// 窗框开口与四种旋转始终保留自然面。
#[test]
fn window_openings_preserve_natural_surfaces_in_every_rotation() {
    for turn in TURNS {
        let scene = Scene::new(
            root(),
            [0, 8, 0],
            248,
            vec![Placed {
                cell: [15; 3],
                kind: "window",
                turn,
            }],
        );
        let natural = scene.natural(root());
        let blocks = scene.blocks(root());
        let boxes = scene.boxes();
        for method in METHODS {
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            assert_surface_contract(&before, &after, &boxes, [0.0, 1.0, 0.0]);
            assert!(
                triangles(&after)
                    .into_iter()
                    .any(|triangle| covers(triangle, [15.5; 3]))
            );
            let removed = triangles(&before).into_iter().map(area).sum::<f64>()
                - triangles(&after).into_iter().map(area).sum::<f64>();
            assert!((removed - horizontal_removed_area(&boxes, 15.5)).abs() < 1e-9);
        }
    }
}

// 非二进制盒交线保留真实position而不从fraction回算。
#[test]
fn non_binary_box_intersections_preserve_positions_without_reconstructing_from_fractions() {
    let scene = Scene::new(
        root(),
        [0, 8, 0],
        248,
        vec![Placed::new([0, 15, 15], "wall")],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let after = contact_surface(
        &natural,
        &blocks,
        &before,
        &mut ContactScratch::default(),
        usize::MAX,
    )
    .unwrap();
    let cut = after
        .geometry()
        .vertices()
        .iter()
        .find(|vertex| vertex.position()[0] == 0.1)
        .unwrap();
    assert_eq!(cut.position()[0].to_bits(), 0.1_f64.to_bits());
    assert_eq!(cut.cell()[0], -1);
    assert_ne!(
        (f64::from(cut.cell()[0]) + 0.5 + cut.fraction()[0]).to_bits(),
        cut.position()[0].to_bits()
    );
    assert_eq!(size_of::<NaturalVertex>(), 96);
}

// 极薄但可表示的剩余自然片不能因面积平方下溢被吞掉。
#[test]
fn representable_thin_natural_fragments_survive_squared_area_underflow() {
    let scene = Scene::new(
        root(),
        [0, 8, 0],
        248,
        vec![Placed::new([0, 15, 15], "precision_gap")],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    let before = extract(&natural, NaturalMethod::SurfaceNets);
    let after = contact_surface(
        &natural,
        &blocks,
        &before,
        &mut ContactScratch::default(),
        usize::MAX,
    )
    .unwrap();
    assert!(
        triangles(&after).into_iter().any(|triangle| {
            triangle
                .iter()
                .all(|point| (0.0..=f64::MIN_POSITIVE).contains(&point[0]))
                && triangle.iter().any(|point| point[0] == 0.0)
                && triangle.iter().any(|point| point[0] == f64::MIN_POSITIVE)
                && cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]))
                    .into_iter()
                    .any(|value| value != 0.0)
        }),
        "实际可表示的正面积薄片被丢弃"
    );
}

// 有效局部薄片在根坐标退化时明确拒绝而不是伪造零厚切面。
#[test]
fn locally_valid_fragments_degenerate_at_root_coordinates_are_rejected() {
    let scene = Scene::new(
        root(),
        [0, 8, 0],
        248,
        vec![Placed::new([15; 3], "precision")],
    );
    let natural = scene.natural(root());
    let blocks = scene.blocks(root());
    for method in METHODS {
        let before = extract(&natural, method);
        assert_eq!(
            contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX
            )
            .unwrap_err(),
            MeshError::InvalidBlockGeometry {
                block: block_id(&scene.content, scene.placed[0])
            }
        );
    }
}
