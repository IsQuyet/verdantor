use compute::ComputeTask;
use mesh::{
    ChunkNeighborhood, MarchingScratch, MeshError, NaturalMethod, RawNeighborhood, RawScratch,
    SurfaceScratch, marching_cubes, raw_natural_cubes, surface_nets,
};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ChunkSnapshot, SourceManifest};

use crate::{DisplayMesh, DisplayTicket, NaturalView};

#[derive(Debug, Clone, Copy)]
pub(crate) struct TaskKey {
    pub(crate) key: ChunkKey,
    pub(crate) ticket: DisplayTicket,
    pub(crate) mode: NaturalView,
}
pub(crate) enum MeshTask {
    Surface {
        input: Box<ChunkNeighborhood>,
        method: NaturalMethod,
    },
    RawCubes {
        input: Box<RawNeighborhood>,
    },
}
pub(crate) enum MeshCompletion {
    Built(Result<DisplayMesh, MeshError>),
    Cancelled,
}
impl MeshTask {
    pub(crate) fn gather(
        key: ChunkKey,
        mode: NaturalView,
        lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        match mode {
            NaturalView::Surface(method) => {
                ChunkNeighborhood::gather(key, lookup).map(|input| Self::Surface {
                    input: Box::new(input),
                    method,
                })
            }
            NaturalView::RawCubes => {
                RawNeighborhood::gather(key, lookup).map(|input| Self::RawCubes {
                    input: Box::new(input),
                })
            }
        }
    }

    pub(crate) const fn mode(&self) -> NaturalView {
        match self {
            Self::Surface { method, .. } => NaturalView::Surface(*method),
            Self::RawCubes { .. } => NaturalView::RawCubes,
        }
    }

    pub(crate) fn sources(&self) -> &SourceManifest {
        match self {
            Self::Surface { input, .. } => input.natural_sources(),
            Self::RawCubes { input } => input.sources(),
        }
    }

    pub(crate) fn input_bytes(&self) -> Option<usize> {
        let (payload, input_size) = match self {
            Self::Surface { input, .. } => (input.payload_bytes(), size_of_val(input.as_ref())),
            Self::RawCubes { input } => (input.payload_bytes(), size_of_val(input.as_ref())),
        };
        payload?
            .checked_add(input_size)?
            .checked_add(size_of::<Self>())?
            .checked_add(self.sources().memory_usage().heap_bytes)
    }
}

// 各固定 L0 缓冲分别复用，切换参考视图不反复分配，也不混用不同表示的私有缓存。
#[derive(Default)]
pub(crate) struct MeshScratch {
    surface_nets: SurfaceScratch,
    marching_cubes: MarchingScratch,
    raw_cubes: RawScratch,
}
impl ComputeTask for MeshTask {
    type Scratch = MeshScratch;
    type Output = MeshCompletion;

    fn execute(self, scratch: &mut MeshScratch) -> MeshCompletion {
        MeshCompletion::Built(match self {
            Self::Surface { input, method } => match method {
                NaturalMethod::SurfaceNets => surface_nets(&input, &mut scratch.surface_nets),
                NaturalMethod::MarchingCubes => marching_cubes(&input, &mut scratch.marching_cubes),
            }
            .map(DisplayMesh::Surface),
            Self::RawCubes { input } => {
                raw_natural_cubes(&input, &mut scratch.raw_cubes).map(DisplayMesh::RawCubes)
            }
        })
    }
    fn cancel(self) -> MeshCompletion {
        MeshCompletion::Cancelled
    }
}
