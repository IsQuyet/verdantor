//! 模拟规则层访问权威体素世界的极薄读写接口与 `WorldStreamer` 默认实现。

use std::{collections::HashSet, sync::Arc};

use voxel::{ChunkCoord, ChunkData, VoxelSample};
use world::{EditOutcome, VoxelWorld, WorldStreamer};

/// 模拟层读写权威体素数据的极薄契约（解耦视觉 LOD 切分、调度队列与持久化后端）。
pub trait SimulationWorld {
    /// 只读采样任意世界体素坐标（缺失或不可读返回 `None`）。
    fn sample_voxel(&self, world_voxel: [i64; 3]) -> Option<VoxelSample>;

    /// 带单块局部缓存的只读采样（默认直接转发至 [`Self::sample_voxel`]）。
    fn sample_voxel_cached(
        &self,
        world_voxel: [i64; 3],
        _cold_cache: &mut Option<(ChunkCoord, Option<Arc<ChunkData>>)>,
    ) -> Option<VoxelSample> {
        self.sample_voxel(world_voxel)
    }

    /// 读取或按需物化用于 COW 编辑的 32³ L0 区块（只读故障态返回 `None`）。
    fn resolve_chunk_for_edit(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>>;

    /// 查询当前权威世界是否处于只读保护/故障态。
    fn is_readonly(&self) -> bool;

    /// 原子提交一批修改后的 L0 区块及其受影响脏块集合与精确体素坐标。
    fn commit_chunk_batch(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_points: &[[i64; 3]],
    ) -> EditOutcome;
}

impl SimulationWorld for VoxelWorld {
    #[inline]
    fn sample_voxel(&self, world_voxel: [i64; 3]) -> Option<VoxelSample> {
        VoxelWorld::sample_voxel(self, world_voxel).ok()
    }

    #[inline]
    fn sample_voxel_cached(
        &self,
        world_voxel: [i64; 3],
        cold_cache: &mut Option<(ChunkCoord, Option<Arc<ChunkData>>)>,
    ) -> Option<VoxelSample> {
        let mut inner = cold_cache
            .take()
            .and_then(|(cc, chunk)| chunk.map(|data| (cc, data)));
        let res = VoxelWorld::sample_voxel_cached(self, world_voxel, &mut inner).ok();
        *cold_cache = inner.map(|(cc, data)| (cc, Some(data)));
        res
    }

    #[inline]
    fn resolve_chunk_for_edit(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        if self.is_readonly() {
            return None;
        }
        VoxelWorld::sample_chunk(self, coord).ok()
    }

    #[inline]
    fn is_readonly(&self) -> bool {
        VoxelWorld::is_readonly(self)
    }

    #[inline]
    fn commit_chunk_batch(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_points: &[[i64; 3]],
    ) -> EditOutcome {
        match VoxelWorld::commit_chunk_batch(
            self,
            modified_chunks,
            dirty_set,
            modified_voxels,
            edited_points,
        ) {
            Ok(report) => EditOutcome {
                modified_voxels: report.modified_voxels,
                dirty_chunks: report.dirty_chunks,
                updated_lights: Vec::new(),
            },
            Err(_) => EditOutcome::default(),
        }
    }
}

impl SimulationWorld for WorldStreamer {
    #[inline]
    fn sample_voxel(&self, world_voxel: [i64; 3]) -> Option<VoxelSample> {
        WorldStreamer::sample_voxel(self, world_voxel)
    }

    #[inline]
    fn sample_voxel_cached(
        &self,
        world_voxel: [i64; 3],
        cold_cache: &mut Option<(ChunkCoord, Option<Arc<ChunkData>>)>,
    ) -> Option<VoxelSample> {
        WorldStreamer::sample_voxel_with_cache(self, world_voxel, cold_cache)
    }

    #[inline]
    fn resolve_chunk_for_edit(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        WorldStreamer::resolve_chunk_for_edit(self, coord)
    }

    #[inline]
    fn is_readonly(&self) -> bool {
        self.is_storage_fatal()
    }

    #[inline]
    fn commit_chunk_batch(
        &mut self,
        modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
        dirty_set: HashSet<ChunkCoord>,
        modified_voxels: usize,
        edited_points: &[[i64; 3]],
    ) -> EditOutcome {
        WorldStreamer::commit_chunk_batch_points(
            self,
            modified_chunks,
            dirty_set,
            modified_voxels,
            edited_points,
        )
    }
}

#[cfg(test)]
pub(crate) mod test_world {
    use std::{
        collections::{HashMap, HashSet},
        sync::Arc,
    };

    use voxel::{ChunkCoord, ChunkData, LocalPos, VoxelSample};
    use world::EditOutcome;

    use super::SimulationWorld;

    /// 纯内存权威体素世界替身（供模拟层单测零线程毫秒级验证）。
    #[derive(Default)]
    pub(crate) struct MemoryWorld {
        chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
        readonly: bool,
        pub(crate) commit_count: usize,
        pub(crate) last_edited_points: Vec<[i64; 3]>,
        pub(crate) last_dirty_chunks: Vec<ChunkCoord>,
    }

    impl MemoryWorld {
        pub(crate) fn insert_chunk(&mut self, coord: ChunkCoord, chunk: ChunkData) {
            self.chunks.insert(coord, Arc::new(chunk));
        }

        pub(crate) fn set_readonly(&mut self, readonly: bool) {
            self.readonly = readonly;
        }

        pub(crate) fn chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
            self.chunks.get(&coord)
        }

        pub(crate) fn set_voxel(&mut self, world_voxel: [i64; 3], sample: VoxelSample) {
            let cc = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            let lp = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            let base = self
                .chunks
                .get(&cc)
                .map_or_else(|| ChunkData::uniform(VoxelSample::AIR), |c| (**c).clone());
            let mut editor = base.edit();
            editor.set_natural(lp.index(), sample.natural);
            editor.set_block(lp.index(), sample.block);
            self.chunks.insert(cc, Arc::new(editor.finish_compacted()));
        }
    }

    impl SimulationWorld for MemoryWorld {
        fn sample_voxel(&self, world_voxel: [i64; 3]) -> Option<VoxelSample> {
            let cc = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            let lp = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            Some(
                self.chunks
                    .get(&cc)
                    .map_or(VoxelSample::AIR, |chunk| chunk.get(lp.index())),
            )
        }

        fn resolve_chunk_for_edit(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
            if self.readonly {
                return None;
            }
            Some(Arc::clone(self.chunks.entry(coord).or_insert_with(|| {
                Arc::new(ChunkData::uniform(VoxelSample::AIR))
            })))
        }

        fn is_readonly(&self) -> bool {
            self.readonly
        }

        fn commit_chunk_batch(
            &mut self,
            modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
            dirty_set: HashSet<ChunkCoord>,
            modified_voxels: usize,
            edited_points: &[[i64; 3]],
        ) -> EditOutcome {
            if self.readonly || modified_voxels == 0 || modified_chunks.is_empty() {
                return EditOutcome::default();
            }
            for (coord, chunk) in modified_chunks {
                self.chunks.insert(coord, chunk);
            }
            self.commit_count += 1;
            self.last_edited_points = edited_points.to_vec();
            let mut dirty_chunks: Vec<ChunkCoord> = dirty_set.into_iter().collect();
            dirty_chunks.sort_unstable();
            self.last_dirty_chunks = dirty_chunks.clone();
            EditOutcome {
                modified_voxels,
                dirty_chunks,
                updated_lights: Vec::new(),
            }
        }
    }
}
