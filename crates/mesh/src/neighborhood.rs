use std::sync::Arc;

use content::CompiledContent;
use space::{CHUNK_EDGE, CHUNK_EDGE_I32, CHUNK_EDGE_USIZE, ChunkKey, SpaceError, WorldPos};
use voxel::{
    BrickView, ChunkIndex, ColumnKind, ExtendedSample, Lookup, MissingSample, NaturalSample,
    sample_extended,
};
use world_state::{ChunkSnapshot, SourceManifest};

use crate::MeshError;

/// 自然单元及格心中心差分所需的两格边带，单位是 L0 采样间距。
pub const NATURAL_HALO: u8 = 2;
pub(crate) const NATURAL_SAMPLE_EDGE: usize = CHUNK_EDGE_USIZE + 2 * NATURAL_HALO as usize;
const OFFSETS: [i64; 3] = [-1, 0, 1];
const SOURCE_COUNT: usize = OFFSETS.len().pow(3);
const _: () = assert!(NATURAL_HALO > 0 && NATURAL_HALO as i64 <= CHUNK_EDGE);

#[derive(Clone, Copy)]
struct AxisSample {
    world: i64,
    chunk: usize,
}

/// 已从同一不可变输入组取得的基础 Chunk 及合法邻域，不持有运行时查询器。
///
/// 自然提取读取两格边带，因此完整内部区域最多依赖 27 个 Chunk。世界外没有
/// 伪造的邻居，采样仍经 voxel 的恒定法向延拓取得合法来源。合法但缺失的邻居会拒绝装配。
#[derive(Debug, Clone)]
pub struct ChunkNeighborhood {
    root: ChunkSnapshot,
    neighbors: [Option<ChunkSnapshot>; SOURCE_COUNT],
}

impl ChunkNeighborhood {
    /// 从调用方已绑定的不可变区域组收集输入，每个合法区域只取得一次。
    ///
    /// 运行层在借用权威状态或持有完整确认视图期间调用，不在闭包中切换到更新的状态。
    /// 构造成功后不再保留查询闭包，后台提取只能读取这里的事实。
    ///
    /// # Errors
    ///
    /// 必要合法邻居缺失、返回错误区域、运行或内容解释不一致时拒绝，不交出半个邻域。
    pub fn gather(
        key: ChunkKey,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        let root = read_snapshot(key, &mut lookup)?;
        let mut neighbors = std::array::from_fn(|_| None);
        for (z, &dz) in OFFSETS.iter().enumerate() {
            for (y, &dy) in OFFSETS.iter().enumerate() {
                for (x, &dx) in OFFSETS.iter().enumerate() {
                    if [dx, dy, dz] == [0; 3] {
                        continue;
                    }
                    let neighbor = match key.checked_offset([dx, dy, dz]) {
                        Ok(neighbor) => neighbor,
                        Err(SpaceError::RegionOutsideWorld) => continue,
                        Err(error) => return Err(MeshError::Space(error)),
                    };
                    let snapshot = read_snapshot(neighbor, &mut lookup)?;
                    check_snapshot_context(&root, &snapshot)?;
                    neighbors[slot([x, y, z])] = Some(snapshot);
                }
            }
        }
        Ok(Self { root, neighbors })
    }

    /// 本次提取的归属区域，输出顶点将使用其局部坐标。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.root.key()
    }

    /// 已绑定解释上下文的空清单，用作本次实际读取登记的起点。
    #[must_use]
    pub fn new_sources(&self) -> SourceManifest {
        SourceManifest::new(
            self.root.changed_at().run(),
            Arc::clone(self.root.data().content()),
        )
    }

    /// 本次冻结输入的唯一内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        self.root.data().content()
    }

    /// 取得相对 Chunk 的格心采样，保留延拓后的实际合法来源。
    ///
    /// # Errors
    ///
    /// 采样索引超出 [-2, 33] 的当前算法边带、实际依赖不在冻结输入中，
    /// 或读取清单与冻结来源不一致时拒绝。
    pub fn natural(
        &self,
        index: [i32; 3],
        sources: &mut SourceManifest,
    ) -> Result<ExtendedSample, MeshError> {
        let source = self.natural_source(index)?;
        let key = ChunkKey::containing(source);
        let snapshot = self
            .snapshot(key)
            .ok_or(MeshError::MissingSample(MissingSample { source }))?;
        let (position, local) = ChunkIndex::containing(source).split();
        sources
            .record_brick(snapshot, ColumnKind::Natural, position)
            .map_err(|error| MeshError::Source { key, error })?;
        let sample = match snapshot.data().data().natural_brick(position) {
            BrickView::Uniform(sample) => sample,
            BrickView::Mixed(brick) => brick.get(local),
        };
        Ok(ExtendedSample { sample, source })
    }

    fn natural_source(&self, index: [i32; 3]) -> Result<WorldPos, MeshError> {
        let min = -i32::from(NATURAL_HALO);
        let max = CHUNK_EDGE_I32 + i32::from(NATURAL_HALO) - 1;
        if index.into_iter().any(|value| !(min..=max).contains(&value)) {
            return Err(MeshError::OutsideStencil { index });
        }
        // 只复用统一延拓的寻址规则，寻址本身不读取体素或扩大实际读集。
        sample_extended(self.key(), index, |_| Lookup::Known(NaturalSample::AIR))
            .map(|extended| extended.source)
            .map_err(MeshError::MissingSample)
    }

    /// 为尚未开始读取的阻塞任务建立保守唤醒订阅，不作为成功结果的实际读集。
    ///
    /// # Errors
    ///
    /// 运行或内容解释冲突时拒绝。
    pub fn wake_sources(&self) -> Result<SourceManifest, MeshError> {
        let mut sources = self.new_sources();
        for snapshot in std::iter::once(&self.root).chain(self.neighbors.iter().flatten()) {
            sources
                .record(snapshot, ColumnKind::Natural)
                .map_err(|error| MeshError::Source {
                    key: snapshot.key(),
                    error,
                })?;
        }
        Ok(sources)
    }

    pub(crate) fn validate_sources(&self, sources: &SourceManifest) -> Result<(), MeshError> {
        let error = if sources.run_id() != self.root.changed_at().run() {
            Some(world_state::StateError::RunMismatch)
        } else if sources.content().id() != self.content().id() {
            Some(world_state::StateError::ContentMismatch)
        } else {
            None
        };
        if let Some(error) = error {
            return Err(MeshError::Source {
                key: self.key(),
                error,
            });
        }
        if sources.matches(|key| {
            self.snapshot(key)
                .map_or(Lookup::NotResident, Lookup::Known)
        }) {
            Ok(())
        } else {
            Err(MeshError::Source {
                key: self.key(),
                error: world_state::StateError::SourceConflict,
            })
        }
    }

    /// 保守统计本输入固定住的区域载荷，不扣除跨快照共享，不含内容表与本对象元数据。
    ///
    /// 返回 None 表示计费之和溢出，接纳方必须拒绝，不能把它当作零字节。
    #[must_use]
    pub fn payload_bytes(&self) -> Option<usize> {
        std::iter::once(&self.root)
            .chain(self.neighbors.iter().flatten())
            .try_fold(0_usize, |used, snapshot| {
                used.checked_add(snapshot.payload_bytes())
            })
    }

    /// 批量读取完整自然边带并登记实际 Brick，复用三轴延拓寻址。
    ///
    /// 返回边带是否同时包含阈值两侧，空结果仍完成全部读取登记。
    ///
    /// # Errors
    ///
    /// 边带输入缺失或读取清单与冻结来源不一致时拒绝。
    pub fn decode_natural(
        &self,
        output: &mut Vec<NaturalSample>,
        sources: &mut SourceManifest,
    ) -> Result<bool, MeshError> {
        let mut axes = [[AxisSample { world: 0, chunk: 0 }; NATURAL_SAMPLE_EDGE]; 3];
        let min = -i32::from(NATURAL_HALO);
        let max = CHUNK_EDGE_I32 + i32::from(NATURAL_HALO);
        // 边界扩展仍由同一取样规则决定，只把可分离的三轴寻址从逐格热路径移出。
        for (axis, samples) in axes.iter_mut().enumerate() {
            for (index, sample) in (min..max).zip(samples) {
                let mut at = [0; 3];
                at[axis] = index;
                let source_pos = self.natural_source(at)?;
                let chunk = ChunkKey::containing(source_pos);
                let offset = chunk.coords()[axis] - self.key().coords()[axis];
                let source = OFFSETS.iter().position(|&value| value == offset).ok_or(
                    MeshError::MissingSample(MissingSample { source: source_pos }),
                )?;
                *sample = AxisSample {
                    world: source_pos.coords[axis],
                    chunk: source,
                };
            }
        }
        output.clear();
        output.reserve(NATURAL_SAMPLE_EDGE.pow(3));
        let mut sides = [false; 2];
        let mut recorded = [0_u64; SOURCE_COUNT];
        for &z in &axes[2] {
            for &y in &axes[1] {
                let rows: [Option<&ChunkSnapshot>; OFFSETS.len()] =
                    std::array::from_fn(|x| self.source_slot([x, y.chunk, z.chunk]));
                for &x in &axes[0] {
                    let pos = WorldPos::new(self.key().space(), [x.world, y.world, z.world]);
                    let snapshot = rows[x.chunk]
                        .ok_or(MeshError::MissingSample(MissingSample { source: pos }))?;
                    let (position, index) = ChunkIndex::containing(pos).split();
                    let mask = 1 << position.linear();
                    let source_slot = slot([x.chunk, y.chunk, z.chunk]);
                    if recorded[source_slot] & mask == 0 {
                        sources
                            .record_brick(snapshot, ColumnKind::Natural, position)
                            .map_err(|error| MeshError::Source {
                                key: snapshot.key(),
                                error,
                            })?;
                        recorded[source_slot] |= mask;
                    }
                    let sample = match snapshot.data().data().natural_brick(position) {
                        BrickView::Uniform(sample) => sample,
                        BrickView::Mixed(brick) => brick.get(index),
                    };
                    sides[usize::from(sample.is_inside())] = true;
                    output.push(sample);
                }
            }
        }
        // 只在完整边带已知且整体同侧时省去连面扫描，不用所属格的材料占用代替几何覆盖。
        Ok(sides.into_iter().all(|seen| seen))
    }

    fn source_slot(&self, coords: [usize; 3]) -> Option<&ChunkSnapshot> {
        if coords == [1; 3] {
            Some(&self.root)
        } else {
            self.neighbors[slot(coords)].as_ref()
        }
    }

    fn snapshot(&self, key: ChunkKey) -> Option<&ChunkSnapshot> {
        if key == self.key() {
            return Some(&self.root);
        }
        if key.space() != self.key().space() {
            return None;
        }
        let offsets: [i64; 3] =
            std::array::from_fn(|axis| key.coords()[axis] - self.key().coords()[axis]);
        let mut coords = [0; 3];
        for axis in 0..3 {
            coords[axis] = OFFSETS.iter().position(|&offset| offset == offsets[axis])?;
        }
        self.neighbors[slot(coords)].as_ref()
    }
}

const fn slot([x, y, z]: [usize; 3]) -> usize {
    x + OFFSETS.len() * (y + OFFSETS.len() * z)
}

pub(crate) fn read_snapshot(
    key: ChunkKey,
    lookup: &mut impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
) -> Result<ChunkSnapshot, MeshError> {
    let Lookup::Known(snapshot) = lookup(key) else {
        return Err(MeshError::MissingChunk { key });
    };
    if snapshot.key() != key {
        return Err(MeshError::WrongChunk {
            expected: key,
            actual: snapshot.key(),
        });
    }
    Ok(snapshot)
}

pub(crate) fn check_snapshot_context(
    root: &ChunkSnapshot,
    snapshot: &ChunkSnapshot,
) -> Result<(), MeshError> {
    let error = if snapshot.changed_at().run() != root.changed_at().run() {
        world_state::StateError::RunMismatch
    } else if snapshot.data().content().id() != root.data().content().id() {
        world_state::StateError::ContentMismatch
    } else {
        return Ok(());
    };
    Err(MeshError::Source {
        key: snapshot.key(),
        error,
    })
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU16, sync::Arc};

    use content::{ContentChunk, PackSource, compile};
    use space::SpaceId;
    use voxel::{ChunkData, VoxelSample};
    use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};

    use super::*;

    // 批量自然边带逐点等于统一取样且覆盖世界两端和混合轴端点。
    #[test]
    fn bulk_natural_halo_matches_sampling_at_world_and_mixed_axis_boundaries() {
        let manifest = format!(
            r#"{{"format_version":{},"id":"test","dependencies":[]}}"#,
            content::SOURCE_FORMAT_VERSION,
        );
        let source = PackSource::parse(
            &manifest,
            r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        let content = Arc::new(compile(&[source]).unwrap());
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        for coords in [
            [0; 3],
            [i64::MIN; 3],
            [i64::MAX; 3],
            [i64::MIN, 0, i64::MAX],
        ] {
            let root = ChunkKey::containing(WorldPos::new(SpaceId(1), coords));
            let input = ChunkNeighborhood::gather(root, |key| {
                let data = ChunkData::from_fn(|index| {
                    let pos = key
                        .origin()
                        .checked_offset(index.coords().map(i64::from))
                        .unwrap();
                    let [x, y, z] = pos.coords.map(|coord| coord.to_le_bytes()[0]);
                    let density = x
                        .wrapping_mul(13)
                        .wrapping_add(y.wrapping_mul(37))
                        .wrapping_add(z.wrapping_mul(71));
                    VoxelSample {
                        natural: NaturalSample::from_density(density, NonZeroU16::MIN),
                        ..VoxelSample::AIR
                    }
                });
                Lookup::Known(ChunkSnapshot::baseline(
                    run,
                    key,
                    GenerationId::from_hash(blake3::hash(b"bulk-test")),
                    ContentChunk::new(Arc::clone(&content), data).unwrap(),
                ))
            })
            .unwrap();
            let mut actual = Vec::new();
            let mut sources = input.new_sources();
            let may_cross = input.decode_natural(&mut actual, &mut sources).unwrap();
            let mut expected = Vec::new();
            let min = -i32::from(NATURAL_HALO);
            let max = CHUNK_EDGE_I32 + i32::from(NATURAL_HALO);
            for z in min..max {
                for y in min..max {
                    for x in min..max {
                        expected.push(
                            input
                                .natural([x, y, z], &mut input.new_sources())
                                .unwrap()
                                .sample,
                        );
                    }
                }
            }
            assert_eq!(actual, expected);
            assert_eq!(
                may_cross,
                expected.iter().any(|sample| sample.is_inside())
                    && expected.iter().any(|sample| !sample.is_inside())
            );
        }
    }
}
