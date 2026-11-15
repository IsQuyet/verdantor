use compute::ComputeTask;
use mesh::{
    ChunkNeighborhood, MarchingScratch, MeshError, NaturalMesh, NaturalMethod, SurfaceScratch,
    marching_cubes, surface_nets,
};
use space::ChunkKey;

use crate::DisplayTicket;

#[derive(Debug, Clone, Copy)]
pub(crate) struct TaskKey {
    pub(crate) key: ChunkKey,
    pub(crate) ticket: DisplayTicket,
    pub(crate) method: NaturalMethod,
}
pub(crate) struct MeshTask {
    pub(crate) input: ChunkNeighborhood,
    pub(crate) method: NaturalMethod,
}
pub(crate) enum MeshCompletion {
    Built(Result<NaturalMesh, MeshError>),
    Cancelled,
}

// 两种固定 L0 缓冲分别复用，切换参考视图不反复分配，也不跨算法混用私有缓存。
#[derive(Default)]
pub(crate) struct MeshScratch {
    surface_nets: SurfaceScratch,
    marching_cubes: MarchingScratch,
}
impl ComputeTask for MeshTask {
    type Scratch = MeshScratch;
    type Output = MeshCompletion;

    fn execute(self, scratch: &mut MeshScratch) -> MeshCompletion {
        MeshCompletion::Built(match self.method {
            NaturalMethod::SurfaceNets => surface_nets(&self.input, &mut scratch.surface_nets),
            NaturalMethod::MarchingCubes => {
                marching_cubes(&self.input, &mut scratch.marching_cubes)
            }
        })
    }
    fn cancel(self) -> MeshCompletion {
        MeshCompletion::Cancelled
    }
}
