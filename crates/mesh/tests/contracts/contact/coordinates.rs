use std::collections::BTreeMap;

use content::QuarterTurn;
use mesh::{ContactScratch, NaturalMesh, contact_surface};
use space::{ChunkKey, SpaceId, WorldPos};

use super::super::fixtures::{Placed, root};
use super::oracle::{assert_surface_contract, dot, sub};
use super::scene::{METHODS, Scene, extract};

type PointKey = ([i128; 3], [u64; 3]);

type EdgeKey = [PointKey; 2];

// 根块平移到负坐标或极远坐标不改变局部几何。
#[test]
fn translating_the_root_to_negative_or_distant_coordinates_preserves_local_geometry() {
    for method in METHODS {
        let mut reference = None;
        for key in [
            root(),
            ChunkKey::new(SpaceId(1), [-71, -100, -32]).unwrap(),
            ChunkKey::new(SpaceId(1), [1_i64 << 48, -(1_i64 << 48), 1_i64 << 47]).unwrap(),
        ] {
            let scene = Scene::new(
                key,
                [4, 8, 2],
                434,
                vec![
                    Placed::new([15; 3], "window"),
                    Placed::new([16, 15, 15], "wall"),
                ],
            );
            let natural = scene.natural(key);
            let blocks = scene.blocks(key);
            let before = extract(&natural, method);
            let after = contact_surface(
                &natural,
                &blocks,
                &before,
                &mut ContactScratch::default(),
                usize::MAX,
            )
            .unwrap();
            let geometry = (
                after.geometry().vertices().to_vec(),
                after.geometry().indices().to_vec(),
            );
            if let Some(expected) = &reference {
                assert_eq!(&geometry, expected);
            } else {
                reference = Some(geometry);
            }
        }
    }
}

fn edges(mesh: &NaturalMesh, anchor: ChunkKey) -> BTreeMap<EdgeKey, [[f64; 3]; 2]> {
    let root = mesh.geometry().key();
    let shift: [i32; 3] = std::array::from_fn(|axis| {
        i32::try_from(32 * (root.coords()[axis] - anchor.coords()[axis])).unwrap()
    });
    let mut result = BTreeMap::new();
    for indices in mesh.geometry().indices().chunks_exact(3) {
        for edge in 0..3 {
            let vertices = [indices[edge], indices[(edge + 1) % 3]]
                .map(|index| usize::try_from(index).unwrap());
            let mut key = vertices.map(|index| {
                let vertex = mesh.samples()[index];
                (
                    std::array::from_fn(|axis| {
                        i128::from(vertex.cell()[axis] + shift[axis])
                            + i128::from(vertex.fraction()[axis] == 1.0)
                    }),
                    vertex.fraction().map(|fraction| {
                        if fraction == 1.0 {
                            0.0_f64.to_bits()
                        } else {
                            fraction.to_bits()
                        }
                    }),
                )
            });
            key.sort_unstable();
            let positions = vertices.map(|index| {
                let vertex = mesh.geometry().vertices()[index];
                std::array::from_fn(|axis| vertex.position()[axis] + f64::from(shift[axis]))
            });
            result.insert(key, positions);
        }
    }
    result
}

// 相邻块共享原始边的裁剪交点在负远坐标保持一致。
#[test]
fn shared_edge_clipping_intersections_match_at_negative_distant_coordinates() {
    let key = ChunkKey::new(SpaceId(1), [-(1_i64 << 48), -93, 1_i64 << 47]).unwrap();
    let neighbor = key.checked_offset([1, 0, 0]).unwrap();
    let scene = Scene::new(
        key,
        [4, 8, 2],
        566,
        vec![
            Placed {
                cell: [31, 15, 15],
                kind: "wall",
                turn: QuarterTurn::R90,
            },
            Placed {
                cell: [32, 15, 15],
                kind: "wall",
                turn: QuarterTurn::R90,
            },
        ],
    );
    for method in METHODS {
        let natural = scene.natural(key);
        let adjacent = scene.natural(neighbor);
        let before = extract(&natural, method);
        let other_before = extract(&adjacent, method);
        let after = contact_surface(
            &natural,
            &scene.blocks(key),
            &before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        let other_after = contact_surface(
            &adjacent,
            &scene.blocks(neighbor),
            &other_before,
            &mut ContactScratch::default(),
            usize::MAX,
        )
        .unwrap();
        let left = edges(&before, key);
        let right = edges(&other_before, key);
        let mut checked = 0;
        for (edge, &[a, b]) in &left {
            if !right.contains_key(edge) {
                continue;
            }
            for solid in scene.boxes() {
                for axis in 0..3 {
                    for boundary in [solid.min[axis], solid.max[axis]] {
                        if a[axis] == b[axis] {
                            continue;
                        }
                        let t = (boundary - a[axis]) / (b[axis] - a[axis]);
                        if !(0.0..1.0).contains(&t) {
                            continue;
                        }
                        let mut point =
                            std::array::from_fn(|axis| a[axis] + t * (b[axis] - a[axis]));
                        point[axis] = boundary;
                        if (0..3).any(|axis| {
                            point[axis] < solid.min[axis] - 1e-13
                                || point[axis] > solid.max[axis] + 1e-13
                        }) {
                            continue;
                        }
                        let nearest = |mesh: &NaturalMesh, shift: f64| {
                            mesh.geometry()
                                .vertices()
                                .iter()
                                .map(|vertex| {
                                    let mut actual = vertex.position();
                                    actual[0] += shift;
                                    dot(sub(actual, point), sub(actual, point)).sqrt()
                                })
                                .min_by(f64::total_cmp)
                                .unwrap()
                        };
                        assert!(
                            nearest(&after, 0.0) < 1e-12,
                            "左块缺少共享交点：{method:?}, {point:?}"
                        );
                        assert!(
                            nearest(&other_after, 32.0) < 1e-12,
                            "右块缺少共享交点：{method:?}, {point:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0, "测试必须实际跨块裁剪共享边：{method:?}");
    }
}

// 世界两端的裁剪不伪造外侧方块且保留真实范围。
#[test]
fn world_edge_clipping_preserves_real_bounds_without_fabricating_outside_blocks() {
    for coords in [[i64::MIN; 3], [i64::MAX; 3], [i64::MIN, 0, i64::MAX]] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let scene = Scene::new(
            key,
            [0, 8, 0],
            248,
            vec![
                Placed::new([0, 15, 0], "window"),
                Placed::new([31, 15, 31], "wall"),
            ],
        );
        let natural = scene.natural(key);
        let blocks = scene.blocks(key);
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
            assert_surface_contract(&before, &after, &scene.boxes(), [0.0, 1.0, 0.0]);
            for vertex in after.geometry().vertices() {
                for (axis, coordinate) in coords.into_iter().enumerate() {
                    if coordinate == i64::MIN {
                        assert!(vertex.position()[axis] >= 0.0);
                    }
                    if coordinate == i64::MAX {
                        assert!(vertex.position()[axis] <= 32.0);
                    }
                }
            }
        }
    }
}
