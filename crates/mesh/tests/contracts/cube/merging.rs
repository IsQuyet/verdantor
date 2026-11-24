use std::collections::HashMap;

use mesh::{CubeFace, CubeScratch, greedy_cubes};
use voxel::{BlockId, ChunkData, VoxelSample};

use super::super::fixtures::root;
use super::fixtures::{cells, content, expand, id, neighborhood, oracle, uniform};

// 单格六面表面方向与两个三角形绕序逐面匹配。
#[test]
fn single_cell_faces_match_surface_directions_and_both_triangle_windings() {
    let content = content();
    let input = neighborhood(
        root(),
        &content,
        &HashMap::from([(root(), cells(&[([8, 17, 29], id(&content, "e"))]))]),
    );
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(mesh.key(), root());
    assert_eq!(expand(&mesh), oracle(&input));
    assert_eq!(mesh.quads().len(), 6);
    for (slot, quad) in mesh.quads().iter().enumerate() {
        assert_eq!(quad.face(), CubeFace::ALL[slot]);
        assert_eq!(
            quad.surface(),
            content.surface_id(&format!("test:surface_{slot}")).unwrap()
        );
    }
}

// 整块开放边界合并为六个完整平面且单位面不漏不重。
#[test]
fn open_uniform_chunk_merges_into_six_complete_planes_without_missing_or_duplicate_unit_faces() {
    let content = content();
    let input = neighborhood(
        root(),
        &content,
        &HashMap::from([(root(), uniform(id(&content, "a")))]),
    );
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(expand(&mesh), oracle(&input));
    assert_eq!(mesh.quads().len(), 6);
    assert!(mesh.quads().iter().all(|quad| quad.size() == [32, 32]));
}

// 按逐面绘制语义合并而不是按方块编号或相似纹理参数合并。
#[test]
fn merging_uses_per_face_draw_semantics_not_block_ids_or_similar_texture_parameters() {
    let content = content();
    for (other, may_merge) in [("b", true), ("c", false), ("d", false), ("f", false)] {
        let input = neighborhood(
            root(),
            &content,
            &HashMap::from([(
                root(),
                cells(&[
                    ([8; 3], id(&content, "a")),
                    ([9, 8, 8], id(&content, other)),
                ]),
            )]),
        );
        let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
        assert_eq!(expand(&mesh), oracle(&input), "绘制语义案例 {other}");
        let top: Vec<_> = mesh
            .quads()
            .iter()
            .filter(|quad| quad.face() == CubeFace::PositiveY)
            .collect();
        assert_eq!(
            top.len(),
            if may_merge { 1 } else { 2 },
            "绘制语义案例 {other}"
        );
        if may_merge {
            assert_eq!(top[0].size(), [1, 2]);
        } else {
            assert!(top.iter().all(|quad| quad.size() == [1, 1]));
        }
    }
}

// 同一方块六面可有不同表面且不同方块只在相同面语义上合并。
#[test]
fn blocks_merge_only_on_matching_face_semantics_while_allowing_distinct_surfaces_per_face() {
    let content = content();
    let input = neighborhood(
        root(),
        &content,
        &HashMap::from([(
            root(),
            cells(&[([8; 3], id(&content, "a")), ([8, 8, 9], id(&content, "e"))]),
        )]),
    );
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(expand(&mesh), oracle(&input));
    let negative_x: Vec<_> = mesh
        .quads()
        .iter()
        .filter(|quad| quad.face() == CubeFace::NegativeX)
        .collect();
    assert_eq!(negative_x.len(), 1);
    assert_eq!(negative_x[0].size(), [2, 1]);
    assert_eq!(
        mesh.quads()
            .iter()
            .filter(|quad| quad.face() == CubeFace::PositiveX)
            .count(),
        2
    );
}

// 棋盘满空间与多材料平面洞穴不产生遗漏重复或跨语义矩形。
#[test]
fn dense_checkerboards_and_mixed_material_planes_and_caves_preserve_every_face_semantic() {
    let content = content();
    let mut scratch = CubeScratch::default();
    for fixture in 0..3 {
        let data = ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords();
            let block = match fixture {
                0 if (u16::from(x) + u16::from(y) + u16::from(z)).is_multiple_of(2) => {
                    id(&content, "e")
                }
                1 if y <= 16 && !(10..20).contains(&x) => {
                    id(&content, if x < 16 { "a" } else { "d" })
                }
                2 if x == 0 || y == 0 || z == 0 || x == 31 || y == 31 || z == 31 => {
                    id(&content, if z < 16 { "b" } else { "c" })
                }
                _ => BlockId(0),
            };
            VoxelSample {
                block,
                ..VoxelSample::AIR
            }
        });
        let input = neighborhood(root(), &content, &HashMap::from([(root(), data)]));
        let mesh = greedy_cubes(&input, &mut scratch).unwrap();
        assert_eq!(expand(&mesh), oracle(&input), "密集夹具 {fixture}");
    }
}
