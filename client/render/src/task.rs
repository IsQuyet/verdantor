use compute::ComputeTask;
use mesh::{ChunkNeighborhood, MeshError, NaturalMesh, SurfaceScratch, surface_nets};
use space::ChunkKey;

use crate::DisplayTicket;

#[derive(Debug, Clone, Copy)]
pub(crate) struct TaskKey {
    pub(crate) key: ChunkKey,
    pub(crate) ticket: DisplayTicket,
}
pub(crate) struct MeshTask {
    pub(crate) input: ChunkNeighborhood,
}
pub(crate) enum MeshCompletion {
    Built(Result<NaturalMesh, MeshError>),
    Cancelled,
}
impl ComputeTask for MeshTask {
    type Scratch = SurfaceScratch;
    type Output = MeshCompletion;

    fn execute(self, scratch: &mut SurfaceScratch) -> MeshCompletion {
        MeshCompletion::Built(surface_nets(&self.input, scratch))
    }
    fn cancel(self) -> MeshCompletion {
        MeshCompletion::Cancelled
    }
}
