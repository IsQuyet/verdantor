use world_state::SourceReadSession;

use crate::{
    BlockNeighborhood, ChunkNeighborhood, LocalBounds, MeshError, NaturalMesh, NaturalVertex,
    geometry::{MeshBuilder, NaturalFaceSource},
};

use super::{
    ContactScratch,
    clip::{Point, SolidBox, Triangle},
    scratch::{check_bytes, push_bounded},
};

macro_rules! record_work {
    ($enabled:expr, $field:ident, $value:expr) => {
        #[cfg(test)]
        if $enabled {
            super::tests::measurement::record(|work| work.$field += $value);
        }
    };
}

/// 从当前 SN/MC 的真实三角面减去编译硬实体的闭盒并集，保留真实交线与原外向绕序。
///
/// 不改密度、不扩张 Template，也不制造硬表面或封口。共面正面积重叠由硬几何获胜，
/// 交线保留为剩余自然三角面的边界。结果仍是同一种 `NaturalMesh`，显示与碰撞可共用。
/// 候选闭盒触及的 Brick 全为空时，登记相同空气依赖并跳过逐格形状查询。
/// 无正面积裁剪时复用原几何 Arc，已查询为空气的候选 Brick 仍是依赖。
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
    contact_surface_with::<true, false>(natural, blocks, mesh, scratch, max_output_bytes)
}

pub(super) fn contact_surface_with<const AIR_PROOF: bool, const COUNT_WORK: bool>(
    natural: &ChunkNeighborhood,
    blocks: &BlockNeighborhood,
    mesh: &NaturalMesh,
    scratch: &mut ContactScratch,
    max_output_bytes: usize,
) -> Result<NaturalMesh, MeshError> {
    contact_with_faces::<AIR_PROOF, COUNT_WORK>(
        natural,
        blocks,
        mesh,
        None,
        scratch,
        max_output_bytes,
    )
    .map(|(mesh, _)| mesh)
}

pub(crate) fn contact_surface_with_faces(
    natural: &ChunkNeighborhood,
    blocks: &BlockNeighborhood,
    mesh: &NaturalMesh,
    faces: &[NaturalFaceSource],
    scratch: &mut ContactScratch,
    max_output_bytes: usize,
) -> Result<(NaturalMesh, Option<Vec<NaturalFaceSource>>), MeshError> {
    // 输入来源数组与原三角形索引一同生成。
    if faces.len() != mesh.geometry().indices().len() / 3 {
        return Err(MeshError::MissingFaceSource);
    }
    contact_with_faces::<true, false>(
        natural,
        blocks,
        mesh,
        Some(faces),
        scratch,
        max_output_bytes,
    )
}

fn contact_with_faces<const AIR_PROOF: bool, const COUNT_WORK: bool>(
    natural: &ChunkNeighborhood,
    blocks: &BlockNeighborhood,
    mesh: &NaturalMesh,
    faces: Option<&[NaturalFaceSource]>,
    scratch: &mut ContactScratch,
    max_output_bytes: usize,
) -> Result<(NaturalMesh, Option<Vec<NaturalFaceSource>>), MeshError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.contact", key = ?natural.key(), method = ?mesh.method(), max_output_bytes).entered();
    let result = scratch.reclaim_on_budget(|scratch| {
        contact_attempt::<AIR_PROOF, COUNT_WORK>(
            natural,
            blocks,
            mesh,
            faces,
            scratch,
            max_output_bytes,
        )
    });
    #[cfg(feature = "profiling")]
    match &result {
        Ok((mesh, _)) => {
            tracing::info!(target: "verdantor::profiling", key = ?natural.key(), empty = mesh.geometry().indices().is_empty(), "mesh.contact.complete");
        }
        Err(error) => {
            tracing::info!(target: "verdantor::profiling", key = ?natural.key(), error = ?error, "mesh.contact.failed");
        }
    }
    result
}

fn contact_attempt<const AIR_PROOF: bool, const COUNT_WORK: bool>(
    natural: &ChunkNeighborhood,
    blocks: &BlockNeighborhood,
    mesh: &NaturalMesh,
    faces: Option<&[NaturalFaceSource]>,
    scratch: &mut ContactScratch,
    max_output_bytes: usize,
) -> Result<(NaturalMesh, Option<Vec<NaturalFaceSource>>), MeshError> {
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
    natural.validate_sources(&sources)?;
    sources
        .merge(&blocks.new_sources())
        .map_err(|error| MeshError::Source { key, error })?;
    let input_count = if mesh.geometry().indices().is_empty() {
        0
    } else {
        blocks.snapshot_count()
    };
    let planned = SourceReadSession::reserved_memory_usage(input_count).total_bytes();
    let mut budget = Budget {
        fixed: NaturalMesh::fixed_bytes(&sources).saturating_add(planned),
        reads: planned,
        limit: max_output_bytes,
        #[cfg(feature = "profiling")]
        air_domains: 0,
        #[cfg(feature = "profiling")]
        shape_cells: 0,
    };
    scratch.reset(max_output_bytes.saturating_sub(budget.fixed));
    budget.check(scratch, &MeshBuilder::default(), 0)?;
    let mut reads = sources.read_session();
    reads.reserve_inputs(input_count);
    budget.reads = reads.memory_usage().total_bytes();
    budget.fixed = NaturalMesh::fixed_bytes(reads.manifest()).saturating_add(budget.reads);
    budget.check(scratch, &MeshBuilder::default(), 0)?;

    // 先完整读取候选形状并形成固定来源预算，再判断是否需要改变几何。
    if !scan_contacts::<AIR_PROOF, COUNT_WORK>(blocks, mesh, scratch, &mut budget, &mut reads)? {
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", key = ?key, "mesh.contact.unchanged");
        let result = mesh.with_sources(sources);
        check_bytes(
            result
                .memory_usage()
                .total_bytes()
                .saturating_add(scratch.memory_usage().total_bytes())
                .saturating_add(budget.reads),
            max_output_bytes,
        )?;
        return Ok((result, None));
    }

    #[cfg(feature = "profiling")]
    let _fill_span =
        tracing::info_span!(target: "verdantor::profiling", "mesh.contact.fill", key = ?key)
            .entered();
    let mut output = MeshBuilder::with_face_sources(faces.is_some());
    let count = mesh.geometry().vertices().len();
    budget.check(
        scratch,
        &output,
        count.saturating_sub(scratch.vertices.capacity()) * size_of::<Option<u32>>(),
    )?;
    scratch.vertices.reserve_exact(count);
    scratch.vertices.resize(count, None);

    for (ordinal, indices) in mesh.geometry().indices().chunks_exact(3).enumerate() {
        let triangle = original_triangle(mesh, indices)?;
        let face = faces.map(|faces| faces[ordinal]);
        collect_boxes::<AIR_PROOF, COUNT_WORK>(
            blocks,
            triangle,
            scratch,
            &mut budget,
            &output,
            &mut reads,
        )?;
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
            emit_triangle(mesh, triangle, fragment, face, scratch, budget, &mut output)?;
        }
    }
    Ok(output.finish_with_faces(key, mesh.method(), sources))
}

fn scan_contacts<'input, const AIR_PROOF: bool, const COUNT_WORK: bool>(
    blocks: &'input BlockNeighborhood,
    mesh: &NaturalMesh,
    scratch: &mut ContactScratch,
    budget: &mut Budget,
    reads: &mut SourceReadSession<'_, 'input>,
) -> Result<bool, MeshError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "mesh.contact.scan", key = ?blocks.key()).entered();
    let mut changes = false;
    for indices in mesh.geometry().indices().chunks_exact(3) {
        let triangle = original_triangle(mesh, indices)?;
        collect_boxes::<AIR_PROOF, COUNT_WORK>(
            blocks,
            triangle,
            scratch,
            budget,
            &MeshBuilder::default(),
            reads,
        )?;
        if scratch
            .boxes
            .iter()
            .any(|solid| solid.intersection(triangle).has_area())
        {
            changes = true;
        }
    }
    #[cfg(feature = "profiling")]
    tracing::info!(target: "verdantor::profiling", key = ?blocks.key(), triangles = mesh.geometry().indices().len() / 3, air_domains = budget.air_domains, shape_cells = budget.shape_cells, "mesh.contact.scan.complete");
    Ok(changes)
}

#[derive(Clone, Copy)]
struct Budget {
    fixed: usize,
    reads: usize,
    limit: usize,
    #[cfg(feature = "profiling")]
    air_domains: usize,
    #[cfg(feature = "profiling")]
    shape_cells: usize,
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
fn collect_boxes<'input, const AIR_PROOF: bool, const COUNT_WORK: bool>(
    blocks: &'input BlockNeighborhood,
    triangle: Triangle,
    scratch: &mut ContactScratch,
    budget: &mut Budget,
    output: &MeshBuilder,
    sources: &mut SourceReadSession<'_, 'input>,
) -> Result<(), MeshError> {
    scratch.boxes.clear();
    let Some(bounds) = LocalBounds::from_positions(triangle.map(|point| point.position)) else {
        return Ok(());
    };
    // 闭盒相交包含整数坐标两侧的格，不能漏掉 min 恰在上一格盒的 max 上的共面片。
    let lower = bounds.min().map(|value| value.ceil() as i32 - 1);
    let upper = bounds.max().map(|value| value.floor() as i32);
    record_work!(COUNT_WORK, collect_calls, 1);
    record_work!(
        COUNT_WORK,
        candidate_cells,
        (0..3)
            .map(|axis| usize::try_from(upper[axis] - lower[axis] + 1).unwrap())
            .product::<usize>()
    );
    // false 仅在单元测试实例化，用原逐格收集作为独立对照。
    if AIR_PROOF
        && blocks.proves_air_box(lower, upper, || {
            record_work!(COUNT_WORK, proof_bricks, 1);
        })
    {
        record_work!(COUNT_WORK, proven_domains, 1);
        #[cfg(feature = "profiling")]
        {
            budget.air_domains += 1;
        }
        for index in crate::block_air::brick_cells(lower, upper) {
            record_work!(COUNT_WORK, registration_attempts, 1);
            let recorded = sources.recorded_bricks();
            blocks.block_with(index, sources)?;
            if sources.recorded_bricks() != recorded {
                record_work!(COUNT_WORK, new_bricks, sources.recorded_bricks() - recorded);
                budget.fixed =
                    NaturalMesh::fixed_bytes(sources.manifest()).saturating_add(budget.reads);
                budget.check(scratch, output, 0)?;
            }
        }
        return Ok(());
    }
    for z in lower[2]..=upper[2] {
        for y in lower[1]..=upper[1] {
            for x in lower[0]..=upper[0] {
                let index = [x, y, z];
                record_work!(COUNT_WORK, registration_attempts, 1);
                record_work!(COUNT_WORK, shape_cells, 1);
                let recorded = sources.recorded_bricks();
                #[cfg(feature = "profiling")]
                {
                    budget.shape_cells += 1;
                }
                let boxes = blocks.shape_boxes_with(index, sources)?;
                // 只在首次读取冻结 Brick 后更新来源计费，重复格查询不遍历载荷。
                if sources.recorded_bricks() != recorded {
                    record_work!(COUNT_WORK, new_bricks, sources.recorded_bricks() - recorded);
                    budget.fixed =
                        NaturalMesh::fixed_bytes(sources.manifest()).saturating_add(budget.reads);
                    budget.check(scratch, output, 0)?;
                }
                let Some(boxes) = boxes else {
                    continue;
                };
                for shape in boxes {
                    let solid = SolidBox {
                        min: std::array::from_fn(|axis| f64::from(index[axis]) + shape.min[axis]),
                        max: std::array::from_fn(|axis| f64::from(index[axis]) + shape.max[axis]),
                    };
                    if solid.overlaps(bounds) {
                        if (0..3).any(|axis| solid.min[axis] >= solid.max[axis])
                            && let Some(block) = blocks.block_with(index, sources)?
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
    mesh: &NaturalMesh,
    original: Triangle,
    fragment: Triangle,
    face: Option<NaturalFaceSource>,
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
                let vertex = output.vertex(mesh.geometry().vertices()[index])?;
                scratch.vertices[index] = Some(vertex);
                vertex
            }
        } else {
            let vertex = NaturalVertex::from_position(
                point.position,
                interpolated_normal(mesh, original, point)?,
            );
            output.vertex(vertex)?
        };
    }
    output.triangle_from(indices, face)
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

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use content::{ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
    use space::{ChunkKey, SpaceId, WorldPos};
    use voxel::{BlockId, BrickIndex, BrickPosition, ChunkData, ChunkIndex, Lookup, VoxelSample};
    use world_state::{
        ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch,
        SourceManifest, SourceReadSession, WorldId, WorldRun,
    };

    use super::{Budget, collect_boxes};
    use crate::{
        BlockNeighborhood, ContactScratch, MeshError, NaturalMesh,
        contact::clip::{Point, Triangle},
        geometry::MeshBuilder,
    };

    struct Collected {
        sources: SourceManifest,
        boxes: Vec<([u64; 3], [u64; 3])>,
        used: usize,
    }

    fn snapshots(
        key: ChunkKey,
        uncompacted: bool,
        solid: bool,
    ) -> HashMap<ChunkKey, ChunkSnapshot> {
        let content = Arc::new(compile(&[PackSource::parse(
            &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#),
            r#"[
                {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[128,64,32,255]}}},
                {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
                {"operation":"define","id":"test:cube","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}}
            ]"#,
        ).unwrap()]).unwrap());
        let cube = content.block_id("test:cube").unwrap();
        let mut data = ChunkData::uniform(VoxelSample {
            block: if solid { cube } else { BlockId(0) },
            ..VoxelSample::AIR
        });
        if uncompacted {
            let mut edit = data.edit();
            for position in BrickPosition::all() {
                let index = ChunkIndex::from_brick(position, BrickIndex::all().next().unwrap());
                edit.set_block(index, cube);
                edit.set_block(index, BlockId(0));
            }
            data = edit.finish();
        }
        let mut snapshots = HashMap::new();
        BlockNeighborhood::gather(key, |requested| {
            let snapshot = ChunkSnapshot::baseline(
                WorldRun {
                    world: WorldId::new(uuid::Uuid::from_u128(100)),
                    epoch: RunEpoch::FIRST,
                },
                requested,
                GenerationId::from_hash(blake3::hash(b"contact-reference")),
                ContentChunk::new(Arc::clone(&content), data.clone()).unwrap(),
            );
            snapshots.insert(requested, snapshot.clone());
            Lookup::Known(snapshot)
        })
        .unwrap();
        snapshots
    }

    fn triangle(positions: [[f64; 3]; 3]) -> Triangle {
        positions.map(|position| Point {
            position,
            weights: [0.0; 3],
            original: None,
        })
    }

    fn collect<const AIR_PROOF: bool>(
        blocks: &BlockNeighborhood,
        triangle: Triangle,
        limit: usize,
    ) -> Result<Collected, MeshError> {
        let mut scratch = ContactScratch::default();
        let mut sources = blocks.new_sources();
        let planned =
            SourceReadSession::reserved_memory_usage(blocks.snapshot_count()).total_bytes();
        let mut budget = Budget {
            fixed: NaturalMesh::fixed_bytes(&sources).saturating_add(planned),
            reads: planned,
            limit,
            #[cfg(feature = "profiling")]
            air_domains: 0,
            #[cfg(feature = "profiling")]
            shape_cells: 0,
        };
        scratch.reset(limit.saturating_sub(budget.fixed));
        budget.check(&scratch, &MeshBuilder::default(), 0)?;
        let mut reads = sources.read_session();
        reads.reserve_inputs(blocks.snapshot_count());
        budget.reads = reads.memory_usage().total_bytes();
        budget.fixed = NaturalMesh::fixed_bytes(reads.manifest()).saturating_add(budget.reads);
        budget.check(&scratch, &MeshBuilder::default(), 0)?;
        collect_boxes::<AIR_PROOF, false>(
            blocks,
            triangle,
            &mut scratch,
            &mut budget,
            &MeshBuilder::default(),
            &mut reads,
        )?;
        let boxes = scratch
            .boxes
            .iter()
            .map(|solid| (solid.min.map(f64::to_bits), solid.max.map(f64::to_bits)))
            .collect();
        Ok(Collected {
            sources,
            boxes,
            used: budget.used(&scratch, &MeshBuilder::default()),
        })
    }

    // 空证明和原逐格收集具有同一盒、来源首次增长预算及逐 Brick 失效关系。
    #[test]
    fn air_candidates_match_original_collection_sources_and_exact_budgets() {
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        for uncompacted in [false, true] {
            let snapshots = snapshots(key, uncompacted, false);
            let blocks =
                BlockNeighborhood::gather(key, |key| Lookup::Known(snapshots[&key].clone()))
                    .unwrap();
            for positions in [
                [[7.5, 8.0, 7.5], [8.5, 8.0, 7.5], [7.5, 8.0, 8.5]],
                [[-0.5; 3], [32.5, -0.5, 32.5], [-0.5, 32.5, 32.5]],
                [[8.0; 3], [9.0, 8.0, 8.0], [8.0, 8.0, 9.0]],
            ] {
                let triangle = triangle(positions);
                let actual = collect::<true>(&blocks, triangle, usize::MAX).unwrap();
                let reference = collect::<false>(&blocks, triangle, usize::MAX).unwrap();
                assert_eq!(actual.boxes, reference.boxes);
                assert_eq!(actual.used, reference.used);
                assert_eq!(actual.sources.len(), reference.sources.len());
                for limit in [actual.used, actual.used - 1] {
                    let a = collect::<true>(&blocks, triangle, limit);
                    let b = collect::<false>(&blocks, triangle, limit);
                    match (a, b) {
                        (Ok(a), Ok(b)) => assert_eq!((a.boxes, a.used), (b.boxes, b.used)),
                        (Err(a), Err(b)) => assert_eq!(a, b),
                        _ => panic!("预算结果不一致: {limit}"),
                    }
                }
                for (&changed_key, baseline) in &snapshots {
                    for position in BrickPosition::all() {
                        let sequence = CommitSeq::new(1);
                        let changed = ChunkSnapshot::new(
                            changed_key,
                            baseline.generation(),
                            baseline.data().clone(),
                            [
                                ColumnVersion::BASELINE,
                                ColumnVersion::from_commit(sequence),
                                ColumnVersion::BASELINE,
                            ],
                            CommitPoint::new(baseline.changed_at().run(), sequence),
                            baseline
                                .brick_changes()
                                .advanced(sequence, [0, 1 << position.linear(), 0])
                                .unwrap(),
                        )
                        .unwrap();
                        let lookup = |key| {
                            Lookup::Known(if key == changed_key {
                                &changed
                            } else {
                                &snapshots[&key]
                            })
                        };
                        assert_eq!(
                            actual.sources.matches(lookup),
                            reference.sources.matches(lookup),
                            "{changed_key:?}/{position:?}"
                        );
                    }
                }
            }
        }
    }

    // 无法证明的实体、未绑定 corner、越界及开放世界端点均保留原收集与失败顺序。
    #[test]
    fn proof_fallback_preserves_solid_candidates_missing_corners_and_world_edges() {
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        for key in [
            root,
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3])),
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3])),
        ] {
            for solid in [false, true] {
                let snapshots = snapshots(key, false, solid);
                for faces in [false, true] {
                    let lookup = |key| Lookup::Known(snapshots[&key].clone());
                    let blocks = if faces {
                        BlockNeighborhood::gather_faces(key, lookup)
                    } else {
                        BlockNeighborhood::gather(key, lookup)
                    }
                    .unwrap();
                    for positions in [
                        [[-0.5; 3], [0.5, -0.5, -0.5], [-0.5, 0.5, -0.5]],
                        [[8.0; 3], [9.0, 8.0, 8.0], [8.0, 8.0, 9.0]],
                        [[32.0; 3], [32.5, 32.0, 32.0], [32.0, 32.0, 32.5]],
                        [[-1.5; 3], [-0.5, -1.5, -1.5], [-1.5, -0.5, -1.5]],
                    ] {
                        let triangle = triangle(positions);
                        let a = collect::<true>(&blocks, triangle, usize::MAX);
                        let b = collect::<false>(&blocks, triangle, usize::MAX);
                        match (a, b) {
                            (Ok(a), Ok(b)) => assert_eq!((a.boxes, a.used), (b.boxes, b.used)),
                            (Err(a), Err(b)) => assert_eq!(a, b),
                            _ => panic!("原收集与证明回退结果不一致"),
                        }
                    }
                }
            }
        }
    }
}
