#![expect(
    clippy::float_cmp,
    reason = "接触与共面是编译坐标的精确关系，epsilon 会误删近边界但不接触的面"
)]

use content::{CompiledBlock, ShapeBox, ShapePatch};
use voxel::{BlockId, ChunkIndex};
use world_state::{SourceManifest, SourceReadSession};

use crate::{CubeFace, CubeNeighborhood, CubeQuad, MeshError, cube::visit_greedy_cubes};

use super::{
    BlockMesh, BlockNeighborhood, BlockQuad, BlockScratch,
    scratch::{DifferenceScratch, Rect, ScratchBudget},
};

/// 从冻结方块事实生成根 Chunk 的 Cube 与 Template 外露部分。
///
/// Cube 首先复用整数贪心核心，Template 使用已编译实体并集的外露 patch。
/// 只有位于单格边界的面才减去邻格实体在接触平面的实际二维覆盖。
/// 内部 patch 不受邻格存在影响，窗框开口及台阶、薄墙未覆盖的部分保留。
///
/// 覆盖差按 u 边界升序扫描，各条带的 v 区间排序归并后输出补集。
/// 先只计数，再在完整载荷不超预算时分配输出，不保留随碎片数增长的临时列表。
/// 原 Cube 读域的全部 Brick 可证明为空时跳过逐格扫描；证明失败时完整计数。
/// 计数为零时跳过第二遍填充；两种空路径均保留相同的实际来源与固定载荷计费。
/// `max_scratch_bytes` 独立限制 `BlockScratch::memory_usage()` 的完整容量，
/// 包含固定 Cube 缓冲与所有二维覆盖缓冲，不包含冻结输入或最终输出。
/// 每次扩容前共同核算全部实际容量，不因最终输出很小而无界复制遮挡矩形。
///
/// # Errors
///
/// 冻结输入或内容解释无效、几何非有限或退化时拒绝。
/// 输出面片、Arc 载荷与来源清单的总计费超过预算时返回 `OutputBytes`。
/// 工作缓冲超过独立预算时返回 `ScratchBytes`，包括复用缓冲已有容量超过新预算的情况。
/// 两种超限均不交付截断结果。
pub fn block_mesh(
    input: &BlockNeighborhood,
    scratch: &mut BlockScratch,
    max_output_bytes: usize,
    max_scratch_bytes: usize,
) -> Result<BlockMesh, MeshError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.blocks", key = ?input.key(), max_output_bytes, max_scratch_bytes).entered();
    let mut sources = input.new_sources();
    let empty_bytes = BlockMesh::required_bytes(&sources, 0).ok_or(MeshError::OutputBytes {
        required: usize::MAX,
        limit: max_output_bytes,
    })?;
    if empty_bytes > max_output_bytes {
        return Err(MeshError::OutputBytes {
            required: empty_bytes,
            limit: max_output_bytes,
        });
    }
    let work_budget = scratch.prepare(max_scratch_bytes)?;
    let cubes = input.cubes()?;
    let mut count = 0_usize;
    let air_proven = cubes.record_air_domain(&mut sources)?;
    if !air_proven {
        #[cfg(feature = "profiling")]
        let _count_span = tracing::info_span!(target: "verdantor::profiling", "mesh.blocks.count", key = ?input.key()).entered();
        visit_blocks(
            input,
            &cubes,
            scratch,
            work_budget,
            &mut sources,
            &mut |_| {
                count = count.checked_add(1).ok_or(MeshError::OutputBytes {
                    required: usize::MAX,
                    limit: max_output_bytes,
                })?;
                Ok(())
            },
        )?;
    }
    let required = BlockMesh::required_bytes(&sources, count).ok_or(MeshError::OutputBytes {
        required: usize::MAX,
        limit: max_output_bytes,
    })?;
    if required > max_output_bytes {
        return Err(MeshError::OutputBytes {
            required,
            limit: max_output_bytes,
        });
    }
    if count == 0 {
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", key = ?input.key(), quads = 0_usize, empty = true, fill_skipped = true, air_proven, "mesh.blocks.complete");
        return Ok(BlockMesh::new(input.key(), Vec::new(), sources));
    }
    #[cfg(feature = "profiling")]
    let _fill_span = tracing::info_span!(target: "verdantor::profiling", "mesh.blocks.fill", key = ?input.key(), quads = count).entered();
    let mut quads = Vec::with_capacity(count);
    visit_blocks(
        input,
        &cubes,
        scratch,
        work_budget,
        &mut sources,
        &mut |quad| {
            quads.push(quad);
            Ok(())
        },
    )?;
    #[cfg(feature = "profiling")]
    tracing::info!(target: "verdantor::profiling", key = ?input.key(), quads = quads.len(), empty = quads.is_empty(), fill_skipped = false, air_proven, "mesh.blocks.complete");
    Ok(BlockMesh::new(input.key(), quads, sources))
}

fn visit_blocks(
    input: &BlockNeighborhood,
    cubes: &CubeNeighborhood,
    scratch: &mut BlockScratch,
    budget: ScratchBudget,
    sources: &mut SourceManifest,
    visit: &mut impl FnMut(BlockQuad) -> Result<(), MeshError>,
) -> Result<(), MeshError> {
    let BlockScratch {
        cubes: cube_scratch,
        difference,
    } = scratch;
    let mut cube_sources = cubes.new_sources();
    let mut reads = sources.read_session();
    visit_greedy_cubes(cubes, cube_scratch, &mut cube_sources, |quad| {
        visit_cube(input, difference, budget, quad, &mut reads, visit)
    })?;
    for index in ChunkIndex::all() {
        let cell = index.coords().map(i32::from);
        let Some(block) = input
            .block_with(cell, &mut reads)?
            .filter(|block| block.0 != 0)
        else {
            continue;
        };
        let definition = input
            .content()
            .block(block)
            .ok_or(MeshError::UnsupportedBlock { block })?;
        let CompiledBlock::Template(template) = definition else {
            continue;
        };
        let shape = input
            .shape_with(cell, &mut reads)?
            .ok_or(MeshError::UnsupportedBlock { block })?;
        for patch in shape.surface_patches() {
            validate_patch(patch, block)?;
            let face = CubeFace::ALL[2 * patch.axis + usize::from(patch.positive)];
            let [u, v] = face.axes();
            let origin = std::array::from_fn(|axis| f64::from(cell[axis]) + patch.min[axis]);
            let max_u = f64::from(cell[u]) + patch.max[u];
            let max_v = f64::from(cell[v]) + patch.max[v];
            let quad = BlockQuad {
                origin,
                face,
                size: [max_u - origin[u], max_v - origin[v]],
                surface: template.faces()[face_slot(face)],
                period: template.period(),
            };
            quad.validate(block)?;
            difference.occluders.clear();
            let boundary = if patch.positive { 1.0 } else { 0.0 };
            if patch.min[patch.axis] == boundary {
                let normal = face.normal();
                let neighbor = std::array::from_fn(|axis| cell[axis] + normal[axis]);
                collect_occlusion(
                    input,
                    neighbor,
                    face,
                    rect(quad),
                    difference,
                    budget,
                    &mut reads,
                )?;
            }
            visit_difference(quad, block, difference, budget, visit)?;
        }
    }
    sources
        .merge(&cube_sources)
        .map_err(|error| MeshError::Source {
            key: input.key(),
            error,
        })?;
    Ok(())
}

fn visit_cube<'input>(
    input: &'input BlockNeighborhood,
    scratch: &mut DifferenceScratch,
    budget: ScratchBudget,
    cube: CubeQuad,
    sources: &mut SourceReadSession<'_, 'input>,
    visit: &mut impl FnMut(BlockQuad) -> Result<(), MeshError>,
) -> Result<(), MeshError> {
    let quad = BlockQuad {
        origin: cube.origin().map(f64::from),
        face: cube.face(),
        size: cube.size().map(f64::from),
        surface: cube.surface(),
        period: cube.period(),
    };
    let normal = quad.face.normal();
    let axis = face_slot(quad.face) / 2;
    let [u_axis, v_axis] = quad.axes();
    let mut cell = cube.origin().map(i32::from);
    cell[axis] -= i32::from(normal[axis] > 0);
    let block = input
        .block_with(cell, sources)?
        .ok_or(MeshError::OutsideStencil { index: cell })?;
    scratch.occluders.clear();
    let [width, height] = cube.size();
    for v in 0..height {
        for u in 0..width {
            let mut neighbor = std::array::from_fn(|axis| cell[axis] + normal[axis]);
            neighbor[u_axis] += i32::from(u);
            neighbor[v_axis] += i32::from(v);
            collect_occlusion(
                input,
                neighbor,
                quad.face,
                rect(quad),
                scratch,
                budget,
                sources,
            )?;
        }
    }
    visit_difference(quad, block, scratch, budget, visit)
}

fn collect_occlusion<'input>(
    input: &'input BlockNeighborhood,
    cell: [i32; 3],
    face: CubeFace,
    subject: Rect,
    scratch: &mut DifferenceScratch,
    budget: ScratchBudget,
    sources: &mut SourceReadSession<'_, 'input>,
) -> Result<(), MeshError> {
    let Some(block) = input
        .block_with(cell, sources)?
        .filter(|block| block.0 != 0)
    else {
        return Ok(());
    };
    let shape = input
        .content()
        .block_shape(block)
        .ok_or(MeshError::UnsupportedBlock { block })?;
    let axis = face_slot(face) / 2;
    let positive = face.normal()[axis] > 0;
    let [u, v] = face.axes();
    for part in shape.boxes() {
        validate_box(part, block)?;
        let touches = if positive {
            part.min[axis] == 0.0
        } else {
            part.max[axis] == 1.0
        };
        if !touches {
            continue;
        }
        let cover = Rect {
            min: [
                f64::from(cell[u]) + part.min[u],
                f64::from(cell[v]) + part.min[v],
            ],
            max: [
                f64::from(cell[u]) + part.max[u],
                f64::from(cell[v]) + part.max[v],
            ],
        };
        if (0..2).any(|axis| cover.min[axis] >= cover.max[axis]) {
            return Err(MeshError::InvalidBlockGeometry { block });
        }
        if let Some(cover) = subject.intersection(cover) {
            scratch.push_occluder(cover, budget)?;
        }
    }
    Ok(())
}

fn visit_difference(
    quad: BlockQuad,
    block: BlockId,
    scratch: &mut DifferenceScratch,
    budget: ScratchBudget,
    visit: &mut impl FnMut(BlockQuad) -> Result<(), MeshError>,
) -> Result<(), MeshError> {
    quad.validate(block)?;
    if scratch.occluders.is_empty() {
        return visit(quad);
    }
    let subject = rect(quad);
    scratch.cuts.clear();
    scratch.push_cut(subject.min[0], budget)?;
    scratch.push_cut(subject.max[0], budget)?;
    for index in 0..scratch.occluders.len() {
        let cover = scratch.occluders[index];
        scratch.push_cut(cover.min[0], budget)?;
        scratch.push_cut(cover.max[0], budget)?;
    }
    scratch.cuts.sort_unstable_by(f64::total_cmp);
    scratch.cuts.dedup();
    for index in 1..scratch.cuts.len() {
        let [u_min, u_max] = [scratch.cuts[index - 1], scratch.cuts[index]];
        scratch.intervals.clear();
        for index in 0..scratch.occluders.len() {
            let cover = scratch.occluders[index];
            if cover.min[0] < u_max && cover.max[0] > u_min {
                scratch.push_interval([cover.min[1], cover.max[1]], budget)?;
            }
        }
        scratch
            .intervals
            .sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
        let mut cursor = subject.min[1];
        for &[min, max] in &scratch.intervals {
            if cursor < min {
                emit_rect(quad, block, [u_min, cursor], [u_max, min], visit)?;
            }
            cursor = cursor.max(max);
        }
        if cursor < subject.max[1] {
            emit_rect(quad, block, [u_min, cursor], [u_max, subject.max[1]], visit)?;
        }
    }
    Ok(())
}

fn emit_rect(
    mut quad: BlockQuad,
    block: BlockId,
    min: [f64; 2],
    max: [f64; 2],
    visit: &mut impl FnMut(BlockQuad) -> Result<(), MeshError>,
) -> Result<(), MeshError> {
    let [u, v] = quad.axes();
    quad.origin[u] = min[0];
    quad.origin[v] = min[1];
    quad.size = [max[0] - min[0], max[1] - min[1]];
    quad.validate(block)?;
    visit(quad)
}

fn rect(quad: BlockQuad) -> Rect {
    let [u, v] = quad.axes();
    Rect {
        min: [quad.origin[u], quad.origin[v]],
        max: [quad.origin[u] + quad.size[0], quad.origin[v] + quad.size[1]],
    }
}

fn face_slot(face: CubeFace) -> usize {
    usize::from(face as u8)
}

fn validate_box(part: &ShapeBox, block: BlockId) -> Result<(), MeshError> {
    let valid = (0..3).all(|axis| {
        part.min[axis].is_finite()
            && part.max[axis].is_finite()
            && (0.0..=1.0).contains(&part.min[axis])
            && (0.0..=1.0).contains(&part.max[axis])
            && part.min[axis] < part.max[axis]
    });
    if valid {
        Ok(())
    } else {
        Err(MeshError::InvalidBlockGeometry { block })
    }
}

fn validate_patch(patch: &ShapePatch, block: BlockId) -> Result<(), MeshError> {
    let valid = patch.axis < 3
        && (0..3).all(|axis| {
            patch.min[axis].is_finite()
                && patch.max[axis].is_finite()
                && (0.0..=1.0).contains(&patch.min[axis])
                && (0.0..=1.0).contains(&patch.max[axis])
                && if axis == patch.axis {
                    patch.min[axis] == patch.max[axis]
                } else {
                    patch.min[axis] < patch.max[axis]
                }
        });
    if valid {
        Ok(())
    } else {
        Err(MeshError::InvalidBlockGeometry { block })
    }
}
