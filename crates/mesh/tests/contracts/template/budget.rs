use mesh::{BlockNeighborhood, BlockScratch, MeshError, block_mesh};
use voxel::{ChunkData, Lookup, VoxelSample};

use super::super::fixtures::{Placed, root};
use super::fixtures::{content, content_with_complex_contact_cover, neighborhood, snapshot};
use super::oracle::{expand, oracle};

// 输出预算包含完整共享载荷和来源且精确边界可交付。
#[test]
fn output_budgets_include_all_shared_payloads_and_sources_and_accept_exact_limits() {
    let content = content();
    let placed = [
        Placed::new([8; 3], "cube"),
        Placed::new([9, 8, 8], "window"),
    ];
    let input = neighborhood(root(), &content, &placed);
    let mut scratch = BlockScratch::default();
    let mesh = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    let required = mesh.memory_usage().total_bytes();
    assert!(required > std::mem::size_of_val(mesh.quads()));
    assert_eq!(
        block_mesh(&input, &mut scratch, required - 1, usize::MAX).unwrap_err(),
        MeshError::OutputBytes {
            required,
            limit: required - 1
        },
    );
    let exact = block_mesh(&input, &mut scratch, required, usize::MAX).unwrap();
    assert_eq!(exact.quads(), mesh.quads());
    assert_eq!(exact.memory_usage().total_bytes(), required);
    assert!(
        matches!(block_mesh(&input, &mut scratch, 0, usize::MAX), Err(MeshError::OutputBytes { required, limit: 0 }) if required > 0)
    );
    assert_eq!(expand(&mesh), oracle(&content, &placed));
}

// 空结果保留来源并且固定载荷同样受预算约束。
#[test]
fn empty_results_keep_sources_and_fixed_payloads_still_obey_output_budgets() {
    let content = content();
    let input = neighborhood(root(), &content, &[]);
    let mut scratch = BlockScratch::default();
    let mesh = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    assert!(mesh.quads().is_empty());
    assert_eq!(mesh.sources().len(), 7);
    let required = mesh.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&input, &mut scratch, required - 1, usize::MAX).unwrap_err(),
        MeshError::OutputBytes {
            required,
            limit: required - 1
        }
    );
    assert_eq!(
        block_mesh(&input, &mut scratch, required, usize::MAX)
            .unwrap()
            .memory_usage()
            .total_bytes(),
        required
    );
}

// 完全遮挡的实体零输出仍保留完整来源、精确输出费与独立工作预算。
#[test]
fn fully_occluded_cubes_keep_empty_payload_sources_and_budget_checks() {
    let content = content();
    let block = content.block_id("test:cube").unwrap();
    let input = BlockNeighborhood::gather_faces(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                block,
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    let mut scratch = BlockScratch::default();
    let mesh = block_mesh(&input, &mut scratch, usize::MAX, usize::MAX).unwrap();
    assert!(mesh.quads().is_empty());
    assert_eq!(mesh.sources().len(), 7);
    let required = mesh.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&input, &mut scratch, required - 1, usize::MAX).unwrap_err(),
        MeshError::OutputBytes {
            required,
            limit: required - 1
        }
    );
    let exact = block_mesh(&input, &mut scratch, required, usize::MAX).unwrap();
    assert_eq!(exact.quads(), mesh.quads());
    assert_eq!(exact.memory_usage().total_bytes(), required);
    let retained = scratch.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&input, &mut scratch, required, retained - 1).unwrap_err(),
        MeshError::ScratchBytes {
            required: retained,
            limit: retained - 1
        }
    );
}

// 工作预算在分配固定cube缓冲前检查。
#[test]
fn scratch_budgets_are_checked_before_allocating_fixed_cube_buffers() {
    let content = content();
    let input = neighborhood(root(), &content, &[]);
    let mut scratch = BlockScratch::default();
    let limit = scratch.memory_usage().total_bytes();
    let result = block_mesh(&input, &mut scratch, usize::MAX, limit);
    assert!(
        matches!(result, Err(MeshError::ScratchBytes { required, limit: actual })
        if required > limit && actual == limit)
    );
    assert_eq!(scratch.memory_usage().total_bytes(), limit);
}

// 零输出复杂接触覆盖不能绕过独立工作预算且可完整重试。
#[test]
fn zero_output_complex_contacts_obey_scratch_budgets_and_can_retry_completely() {
    let content = content_with_complex_contact_cover();
    let cube = content.block_id("test:cube").unwrap();
    let complex = content.block_id("test:complex").unwrap();
    assert!(content.block_shape(complex).unwrap().boxes().len() >= 8);
    let neighbor = root().checked_offset([1, 0, 0]).unwrap();
    let input = BlockNeighborhood::gather_faces(root(), |key| {
        let block = if key == neighbor { complex } else { cube };
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample {
                block,
                ..VoxelSample::AIR
            }),
        ))
    })
    .unwrap();
    let empty = BlockNeighborhood::gather_faces(root(), |key| {
        Lookup::Known(snapshot(
            key,
            &content,
            ChunkData::uniform(VoxelSample::AIR),
        ))
    })
    .unwrap();
    let mut baseline = BlockScratch::default();
    block_mesh(&empty, &mut baseline, usize::MAX, usize::MAX).unwrap();
    let output_limit = block_mesh(&input, &mut BlockScratch::default(), usize::MAX, usize::MAX)
        .unwrap()
        .memory_usage()
        .total_bytes();
    let scratch_limit = baseline.memory_usage().total_bytes() + 1024;
    let mut scratch = BlockScratch::default();
    let result = block_mesh(&input, &mut scratch, output_limit, scratch_limit);
    assert!(
        matches!(result, Err(MeshError::ScratchBytes { required, limit })
        if required > scratch_limit && limit == scratch_limit)
    );
    assert!(scratch.memory_usage().total_bytes() <= scratch_limit);

    // 32² 个相邻格反复使用同一复杂形状，接触平面完全覆盖，正确最终输出是空。
    let work_limit = 32 * 1024 * 1024;
    let complete = block_mesh(&input, &mut scratch, output_limit, work_limit).unwrap();
    assert!(complete.quads().is_empty());
    assert_eq!(complete.memory_usage().total_bytes(), output_limit);
    assert!(scratch.memory_usage().total_bytes() > scratch_limit);
    assert!(scratch.memory_usage().total_bytes() <= work_limit);
    assert_eq!(complete.sources().len(), 7);

    let retained = scratch.memory_usage().total_bytes();
    assert_eq!(
        block_mesh(&empty, &mut scratch, output_limit, retained - 1).unwrap_err(),
        MeshError::ScratchBytes {
            required: retained,
            limit: retained - 1
        },
    );
    assert_eq!(scratch.memory_usage().total_bytes(), retained);
}
