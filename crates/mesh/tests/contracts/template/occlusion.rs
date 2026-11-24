use content::QuarterTurn;
use mesh::{
    BlockScratch, CubeFace, CubeNeighborhood, CubeScratch, MeshError, block_mesh, greedy_cubes,
};
use proptest::prelude::*;
use voxel::Lookup;

use super::super::fixtures::{Placed, TURNS, root};
use super::fixtures::{NORMALS, content, data, id, neighborhood, snapshot};
use super::oracle::{area, expand, oracle};

// 四种旋转台阶的实体边界表面与绕序符合独立oracle。
#[test]
fn rotated_steps_match_the_independent_solid_boundary_surface_and_winding_oracle() {
    let content = content();
    for turn in TURNS {
        let placed = [Placed {
            cell: [8; 3],
            kind: "step",
            turn,
        }];
        let input = neighborhood(root(), &content, &placed);
        let mesh = block_mesh(&input, &mut BlockScratch::new(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(expand(&mesh), oracle(&content, &placed), "旋转 {turn:?}");
    }
}

// cube与台阶和薄墙只减去实际接触覆盖。
#[test]
fn cubes_steps_and_thin_walls_remove_only_actual_contact_coverage() {
    let content = content();
    for (kind, cell, turn) in [
        ("step", [9, 8, 8], QuarterTurn::R0),
        ("step", [9, 8, 8], QuarterTurn::R90),
        ("wall", [8, 8, 9], QuarterTurn::R0),
        ("wall", [9, 8, 8], QuarterTurn::R0),
    ] {
        let placed = [Placed::new([8; 3], "cube"), Placed { cell, kind, turn }];
        let input = neighborhood(root(), &content, &placed);
        let mesh =
            block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(
            expand(&mesh),
            oracle(&content, &placed),
            "接触形状 {kind} {turn:?}"
        );
    }
}

// 窗框不会把cube接触面开口填满或错误整面剔除。
#[test]
fn window_openings_do_not_fill_or_cull_entire_cube_contact_faces() {
    let content = content();
    let placed = [
        Placed::new([8; 3], "cube"),
        Placed::new([9, 8, 8], "window"),
    ];
    let input = neighborhood(root(), &content, &placed);
    let mesh = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
    assert_eq!(area(&mesh, CubeFace::PositiveX, 9.0), 0.25);
    assert_eq!(area(&mesh, CubeFace::NegativeX, 9.0), 0.0);
}

// template之间保留未覆盖面和格内台阶面。
#[test]
fn template_contacts_preserve_uncovered_faces_and_internal_step_surfaces() {
    let content = content();
    for other in ["step", "window", "wall", "slab", "cube"] {
        let placed = [Placed::new([8; 3], "step"), Placed::new([9, 8, 8], other)];
        let mesh = block_mesh(
            &neighborhood(root(), &content, &placed),
            &mut BlockScratch::default(),
            usize::MAX,
            usize::MAX,
        )
        .unwrap();
        assert_eq!(
            expand(&mesh),
            oracle(&content, &placed),
            "Template 接触 {other}"
        );
    }
    let placed = [Placed::new([8; 3], "slab"), Placed::new([8, 9, 8], "cube")];
    let mesh = block_mesh(
        &neighborhood(root(), &content, &placed),
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(area(&mesh, CubeFace::PositiveY, 8.5), 1.0);
    assert_eq!(expand(&mesh), oracle(&content, &placed));
}

// 重叠组件的并集不输出盒内相接或重叠面。
#[test]
fn overlapping_parts_do_not_emit_internal_contact_or_overlap_faces() {
    let content = content();
    let placed = [Placed::new([8; 3], "overlap")];
    let mesh = block_mesh(
        &neighborhood(root(), &content, &placed),
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
    assert_eq!(
        mesh.quads()
            .iter()
            .map(|quad| quad.size()[0] * quad.size()[1])
            .sum::<f64>(),
        6.0
    );
}

// 合并cube大面跨多个部分遮挡仍精确且不重复。
#[test]
fn merged_cube_faces_preserve_exact_nonduplicated_partial_occlusion() {
    let content = content();
    let mut placed = Vec::new();
    for z in 7..11 {
        for y in 7..11 {
            placed.push(Placed::new([8, y, z], "cube"));
            if (y + z) % 2 == 0 {
                placed.push(Placed::new([9, y, z], "window"));
            } else {
                placed.push(Placed::new([9, y, z], "slab"));
            }
        }
    }
    let mesh = block_mesh(
        &neighborhood(root(), &content, &placed),
        &mut BlockScratch::default(),
        usize::MAX,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(expand(&mesh), oracle(&content, &placed));
}

// 六向跨chunk部分遮挡只输出根块所有者。
#[test]
fn partial_occlusion_across_all_chunk_faces_publishes_only_root_owned_geometry() {
    let content = content();
    for normal in NORMALS {
        let axis = normal.iter().position(|&value| value != 0).unwrap();
        let mut here = [8; 3];
        here[axis] = if normal[axis] > 0 { 31 } else { 0 };
        let there = std::array::from_fn(|axis| here[axis] + normal[axis]);
        let placed = [Placed::new(here, "window"), Placed::new(there, "step")];
        let input = neighborhood(root(), &content, &placed);
        let mesh =
            block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
        assert_eq!(mesh.key(), root());
        assert_eq!(
            expand(&mesh),
            oracle(&content, &placed),
            "跨块方向 {normal:?}"
        );
    }
}

// 格内合法但根块坐标下退化的薄片明确拒绝。
#[test]
fn locally_valid_thin_fragments_degenerate_at_root_coordinates_are_rejected() {
    let content = content();
    let placed = [Placed::new([8; 3], "precision")];
    let input = neighborhood(root(), &content, &placed);
    assert_eq!(
        block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap_err(),
        MeshError::InvalidBlockGeometry {
            block: id(&content, placed[0])
        },
    );
}

fn check_random_shapes_rotations_and_neighbor_combinations_match_the_independent_solid_boundary_oracle(
    blocks: &[(u8, usize)],
) -> proptest::test_runner::TestCaseResult {
    let content = content();
    let mut placed = Vec::new();
    for (index, &(kind, turn)) in blocks.iter().enumerate() {
        if kind == 0 {
            continue;
        }
        let kind = ["cube", "step", "wall", "window", "overlap", "slab"][usize::from(kind - 1)];
        let x = i32::try_from(index % 3).unwrap();
        let y = i32::try_from((index / 3) % 3).unwrap();
        let z = i32::try_from(index / 9).unwrap();
        placed.push(Placed {
            cell: [30 + x, 30 + y, 30 + z],
            kind,
            turn: if kind == "cube" {
                QuarterTurn::R0
            } else {
                TURNS[turn]
            },
        });
    }
    let input = neighborhood(root(), &content, &placed);
    let mesh = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX).unwrap();
    prop_assert_eq!(expand(&mesh), oracle(&content, &placed));
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    // 随机形状朝向与邻格组合符合独立实体边界oracle。
    #[test]
    fn random_shapes_rotations_and_neighbor_combinations_match_the_independent_solid_boundary_oracle(
        blocks in prop::collection::vec((0_u8..7, 0_usize..4), 27),
    ) {
        check_random_shapes_rotations_and_neighbor_combinations_match_the_independent_solid_boundary_oracle(&blocks)?;
    }
}

// 独立cube接口跳过template且不把它当整格遮挡。
#[test]
fn standalone_cube_extraction_skips_templates_without_treating_them_as_full_cell_occluders() {
    let content = content();
    let placed = [Placed::new([8; 3], "cube"), Placed::new([9, 8, 8], "step")];
    let input = CubeNeighborhood::gather(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            data(&content, &placed, key.coords()),
        ))
    })
    .unwrap();
    let mesh = greedy_cubes(&input, &mut CubeScratch::default()).unwrap();
    assert_eq!(mesh.quads().len(), 6);
    assert!(mesh.quads().iter().all(|quad| quad.size() == [1; 2]));
}
