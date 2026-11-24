use std::collections::HashMap;

use mesh::{CubeNeighborhood, CubeScratch, greedy_cubes};
use proptest::prelude::*;
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkIndex, Lookup};

use super::super::fixtures::root;
use super::fixtures::{
    NORMALS, cells, content, expand, id, neighborhood, oracle, snapshot, uniform,
};

// 六个跨块方向只输出本块所有者的非接触单位面。
#[test]
fn cross_chunk_faces_are_owned_only_by_the_root_in_all_six_directions() {
    let content = content();
    for normal in NORMALS {
        let axis = normal.iter().position(|&value| value != 0).unwrap();
        let neighbor = root().checked_offset(normal.map(i64::from)).unwrap();
        let mut here = [11; 3];
        let mut there = here;
        here[axis] = if normal[axis] > 0 { 31 } else { 0 };
        there[axis] = if normal[axis] > 0 { 0 } else { 31 };
        let chunks = HashMap::from([
            (root(), cells(&[(here, id(&content, "a"))])),
            (neighbor, cells(&[(there, id(&content, "c"))])),
        ]);
        let mut scratch = CubeScratch::default();
        for key in [root(), neighbor] {
            let input = neighborhood(key, &content, &chunks);
            let mesh = greedy_cubes(&input, &mut scratch).unwrap();
            assert_eq!(mesh.key(), key);
            let actual = expand(&mesh);
            assert_eq!(actual, oracle(&input));
            assert_eq!(actual.len(), 5);
        }
    }
}

// 世界两端与混合轴端点只依赖合法面邻块并按开放边界输出。
#[test]
fn world_and_mixed_axis_endpoints_use_only_legal_face_neighbors_and_remain_open() {
    let content = content();
    for coords in [[i64::MIN; 3], [i64::MAX; 3], [i64::MIN, 0, i64::MAX]] {
        let key = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
        let input = CubeNeighborhood::gather(key, |requested| {
            Lookup::Known(snapshot(requested, &content, uniform(id(&content, "a"))))
        })
        .unwrap();
        let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
        let outside_faces = coords
            .into_iter()
            .filter(|&coord| coord == i64::MIN || coord == i64::MAX)
            .count();
        assert_eq!(mesh.sources().len(), 7 - outside_faces);
        assert_eq!(mesh.quads().len(), outside_faces);
        assert_eq!(expand(&mesh), oracle(&input));
        for axis in 0..3 {
            if coords[axis] == 0 {
                continue;
            }
            let mut index = [15; 3];
            index[axis] = if coords[axis] == i64::MIN { -1 } else { 32 };
            assert_eq!(input.block(index, &mut input.new_sources()), Ok(None));
        }
    }
}

fn check_sparse_mixed_material_occupancy_matches_the_naive_unit_face_boundary(
    base: [i32; 3],
    entries: Vec<([u8; 3], usize)>,
) -> proptest::test_runner::TestCaseResult {
    let content = content();
    let blocks = [
        BlockId(0),
        id(&content, "a"),
        id(&content, "b"),
        id(&content, "c"),
        id(&content, "d"),
        id(&content, "e"),
        id(&content, "f"),
    ];
    let occupied: HashMap<[i32; 3], BlockId> = entries
        .into_iter()
        .map(|(offset, material)| {
            (
                std::array::from_fn(|axis| base[axis] + i32::from(offset[axis])),
                blocks[material],
            )
        })
        .collect();
    let input = CubeNeighborhood::gather(root(), |key| {
        let mut data = uniform(BlockId(0)).edit();
        for (&coords, &block) in &occupied {
            let pos = WorldPos::new(root().space(), coords.map(i64::from));
            if ChunkKey::containing(pos) == key {
                data.set_block(ChunkIndex::containing(pos), block);
            }
        }
        Lookup::Known(snapshot(key, &content, data.finish()))
    })
    .unwrap();
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    prop_assert_eq!(expand(&mesh), oracle(&input));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    // 任意稀疏异材占据展开后严格等于朴素单位面边界。
    #[test]
    fn sparse_mixed_material_occupancy_matches_the_naive_unit_face_boundary(
        base in prop::array::uniform3(prop::sample::select(vec![-1_i32, 6, 28])),
        entries in prop::collection::vec((prop::array::uniform3(0_u8..5), 0_usize..7), 0..192),
    ) {
        check_sparse_mixed_material_occupancy_matches_the_naive_unit_face_boundary(base, entries)?;
    }
}
