use voxel::NaturalSample;

use crate::{
    BlockNeighborhood, ChunkNeighborhood, LocalBounds, MeshError, NaturalMesh, NaturalVertex,
    geometry::MeshBuilder,
};

use super::{
    ContactScratch,
    clip::{Point, SolidBox, Triangle},
    scratch::{check_bytes, push_bounded},
};

/// 从当前 SN/MC 的真实三角面减去编译硬实体的闭盒并集，保留真实交线与原外向绕序。
///
/// 不改密度、不扩张 Template，也不制造硬表面或封口。共面正面积重叠由硬几何获胜，
/// 交线保留为剩余自然三角面的边界。结果仍是同一种 `NaturalMesh`，显示与碰撞可共用。
/// 无正面积裁剪时复用原几何和材料 Arc，但即使没有硬实体也合并 Block 列来源。
///
/// `max_output_bytes` 共同限制结果可达 Rust 载荷和 `scratch` 保留的动态工作缓冲，
/// 不计已冻结输入、共享内容表、分配器元数据和固定大小的半空间裁剪栈缓冲。
/// 候选盒、三角碎片和输出均在增长前核算，错误只给出当时已知的最低所需字节。
/// 入口已有历史缓存且首次超限时，释放该次私有输出与全部缓存后完整重试一次，
/// 不让可丢弃的历史容量改变同一输入在相同预算下能否完成。
///
/// # Errors
///
/// 输入归属、运行、内容、生成或自然列版本不一致，采样超出已冻结边带，
/// 输出索引不能表示或候选盒、碎片、输出超过字节预算时拒绝，不返回截断网格。
pub fn contact_surface(
    natural: &ChunkNeighborhood,
    blocks: &BlockNeighborhood,
    mesh: &NaturalMesh,
    scratch: &mut ContactScratch,
    max_output_bytes: usize,
) -> Result<NaturalMesh, MeshError> {
    scratch.reclaim_on_budget(|scratch| {
        contact_attempt(natural, blocks, mesh, scratch, max_output_bytes)
    })
}

fn contact_attempt(
    natural: &ChunkNeighborhood,
    blocks: &BlockNeighborhood,
    mesh: &NaturalMesh,
    scratch: &mut ContactScratch,
    max_output_bytes: usize,
) -> Result<NaturalMesh, MeshError> {
    let key = natural.key();
    for actual in [blocks.key(), mesh.geometry().key()] {
        if actual != key {
            return Err(MeshError::WrongChunk {
                expected: key,
                actual,
            });
        }
    }
    let mut sources = mesh.sources().clone();
    sources
        .merge(natural.natural_sources())
        .and_then(|()| sources.merge(blocks.sources()))
        .map_err(|error| MeshError::Source { key, error })?;
    let budget = Budget {
        fixed: NaturalMesh::fixed_bytes(&sources),
        limit: max_output_bytes,
    };
    scratch.reset(max_output_bytes.saturating_sub(budget.fixed));
    budget.check(scratch, &MeshBuilder::default(), 0)?;

    // 先证实存在正面积裁剪。只接触盒边或包围盒相交但实际三角形不相交时仍共享原几何。
    let mut changes = false;
    for indices in mesh.geometry().indices().chunks_exact(3) {
        let triangle = original_triangle(mesh, indices)?;
        collect_boxes(blocks, triangle, scratch, budget, &MeshBuilder::default())?;
        if scratch
            .boxes
            .iter()
            .any(|solid| solid.intersection(triangle).has_area())
        {
            changes = true;
            break;
        }
    }
    if !changes {
        let result = mesh.with_sources(sources);
        check_bytes(
            result
                .memory_usage()
                .total_bytes()
                .saturating_add(scratch.memory_usage().total_bytes()),
            max_output_bytes,
        )?;
        return Ok(result);
    }

    let mut output = MeshBuilder::default();
    let count = mesh.geometry().vertices().len();
    budget.check(
        scratch,
        &output,
        count.saturating_sub(scratch.vertices.capacity()) * size_of::<Option<u32>>(),
    )?;
    scratch.vertices.reserve_exact(count);
    scratch.vertices.resize(count, None);

    for indices in mesh.geometry().indices().chunks_exact(3) {
        let triangle = original_triangle(mesh, indices)?;
        collect_boxes(blocks, triangle, scratch, budget, &output)?;
        scratch.fragments.clear();
        scratch.next.clear();
        let used = budget.used(scratch, &output);
        push_bounded(&mut scratch.fragments, triangle, used, budget.limit)?;
        for box_index in 0..scratch.boxes.len() {
            let solid = scratch.boxes[box_index];
            scratch.next.clear();
            for index in 0..scratch.fragments.len() {
                solid.subtract(scratch.fragments[index], |fragment| {
                    let used = budget.used(scratch, &output);
                    push_bounded(&mut scratch.next, fragment, used, budget.limit)
                })?;
            }
            std::mem::swap(&mut scratch.fragments, &mut scratch.next);
            if scratch.fragments.is_empty() {
                break;
            }
        }
        for index in 0..scratch.fragments.len() {
            let fragment = scratch.fragments[index];
            emit_triangle(
                natural,
                mesh,
                triangle,
                fragment,
                scratch,
                budget,
                &mut output,
            )?;
        }
    }
    Ok(output.finish(key, mesh.method(), sources))
}

#[derive(Clone, Copy)]
struct Budget {
    fixed: usize,
    limit: usize,
}
impl Budget {
    fn used(self, scratch: &ContactScratch, output: &MeshBuilder) -> usize {
        self.fixed
            .saturating_add(scratch.memory_usage().total_bytes())
            .saturating_add(output.heap_bytes())
    }

    fn check(
        self,
        scratch: &ContactScratch,
        output: &MeshBuilder,
        additional: usize,
    ) -> Result<(), MeshError> {
        check_bytes(
            self.used(scratch, output).saturating_add(additional),
            self.limit,
        )
    }
}

fn original_triangle(mesh: &NaturalMesh, indices: &[u32]) -> Result<Triangle, MeshError> {
    let mut triangle = [Point {
        position: [0.0; 3],
        weights: [0.0; 3],
        original: None,
    }; 3];
    for corner in 0..3 {
        let index = usize::try_from(indices[corner]).map_err(|_| MeshError::VertexLimit)?;
        triangle[corner] = Point {
            position: mesh.geometry().vertices()[index].position(),
            weights: std::array::from_fn(|axis| f64::from(axis == corner)),
            original: Some(indices[corner]),
        };
    }
    Ok(triangle)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "原始自然三角形范围在固定的 [-0.5, 32.5] 局部边带内，floor/ceil 为有界整数"
)]
fn collect_boxes(
    blocks: &BlockNeighborhood,
    triangle: Triangle,
    scratch: &mut ContactScratch,
    budget: Budget,
    output: &MeshBuilder,
) -> Result<(), MeshError> {
    scratch.boxes.clear();
    let Some(bounds) = LocalBounds::from_positions(triangle.map(|point| point.position)) else {
        return Ok(());
    };
    // 闭盒相交包含整数坐标两侧的格，不能漏掉 min 恰在上一格盒的 max 上的共面片。
    let lower = bounds.min().map(|value| value.ceil() as i32 - 1);
    let upper = bounds.max().map(|value| value.floor() as i32);
    for z in lower[2]..=upper[2] {
        for y in lower[1]..=upper[1] {
            for x in lower[0]..=upper[0] {
                let index = [x, y, z];
                let Some(boxes) = blocks.shape_boxes(index)? else {
                    continue;
                };
                for shape in boxes {
                    let solid = SolidBox {
                        min: std::array::from_fn(|axis| f64::from(index[axis]) + shape.min[axis]),
                        max: std::array::from_fn(|axis| f64::from(index[axis]) + shape.max[axis]),
                    };
                    if solid.overlaps(bounds) {
                        if (0..3).any(|axis| solid.min[axis] >= solid.max[axis])
                            && let Some(block) = blocks.block(index)?
                        {
                            return Err(MeshError::InvalidBlockGeometry { block });
                        }
                        let used = budget.used(scratch, output);
                        push_bounded(&mut scratch.boxes, solid, used, budget.limit)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn emit_triangle(
    natural: &ChunkNeighborhood,
    mesh: &NaturalMesh,
    original: Triangle,
    fragment: Triangle,
    scratch: &mut ContactScratch,
    budget: Budget,
    output: &mut MeshBuilder,
) -> Result<(), MeshError> {
    let mut new_vertices = 0;
    for point in fragment {
        if let Some(index) = point.original {
            let index = usize::try_from(index).map_err(|_| MeshError::VertexLimit)?;
            new_vertices += usize::from(scratch.vertices[index].is_none());
        } else {
            new_vertices += 1;
        }
    }
    budget.check(scratch, output, output.additional_bytes(new_vertices, 3))?;
    output.reserve_exact(new_vertices, 3);
    budget.check(scratch, output, 0)?;
    let mut indices = [0; 3];
    for (target, point) in indices.iter_mut().zip(fragment) {
        *target = if let Some(index) = point.original {
            let index = usize::try_from(index).map_err(|_| MeshError::VertexLimit)?;
            if let Some(vertex) = scratch.vertices[index] {
                vertex
            } else {
                let vertex = output.vertex(
                    mesh.geometry().vertices()[index],
                    mesh.material_inputs()[index],
                )?;
                scratch.vertices[index] = Some(vertex);
                vertex
            }
        } else {
            let vertex = NaturalVertex::from_position(
                point.position,
                interpolated_normal(mesh, original, point)?,
            );
            let samples = cell_samples(natural, vertex.cell())?;
            output.vertex(vertex, samples)?
        };
    }
    output.triangle(indices)
}

fn cell_samples(
    natural: &ChunkNeighborhood,
    cell: [i32; 3],
) -> Result<[NaturalSample; 8], MeshError> {
    let mut samples = [NaturalSample::AIR; 8];
    for (corner, sample) in samples.iter_mut().enumerate() {
        let index = std::array::from_fn(|axis| cell[axis] + i32::from(corner & (1 << axis) != 0));
        *sample = natural.natural(index)?.sample;
    }
    Ok(samples)
}

fn interpolated_normal(
    mesh: &NaturalMesh,
    original: Triangle,
    point: Point,
) -> Result<Option<[f64; 3]>, MeshError> {
    let mut normal = [0.0; 3];
    for (corner, original) in original.into_iter().enumerate() {
        let weight = point.weights[corner];
        if weight == 0.0 {
            continue;
        }
        let Some(index) = original.original else {
            return Ok(None);
        };
        let index = usize::try_from(index).map_err(|_| MeshError::VertexLimit)?;
        let Some(direction) = mesh.geometry().vertices()[index].normal() else {
            return Ok(None);
        };
        for axis in 0..3 {
            normal[axis] += weight * direction[axis];
        }
    }
    let length_squared = normal.into_iter().map(|value| value * value).sum::<f64>();
    Ok((length_squared > 0.0).then(|| {
        let length = length_squared.sqrt();
        normal.map(|value| value / length)
    }))
}
