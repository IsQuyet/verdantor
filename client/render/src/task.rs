use compute::ComputeTask;
use mesh::{
    ChunkNeighborhood, CubeMesh, CubeNeighborhood, CubeScratch, MarchingScratch, MeshError,
    NaturalMethod, RawNeighborhood, RawScratch, SurfaceScratch, greedy_cubes, marching_cubes,
    raw_natural_cubes, surface_nets,
};
use space::ChunkKey;
use voxel::{Lookup, MemoryUsage};
use world_state::{ChunkSnapshot, SourceManifest};

use crate::{
    AppearanceError, DisplayError, DisplayMesh, DisplayRecord, DisplayTicket, MaterialMixtures,
    NaturalView,
    appearance::{AppearanceScratch, MixtureResult},
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct TaskKey {
    pub(crate) key: ChunkKey,
    pub(crate) ticket: DisplayTicket,
    pub(crate) mode: NaturalView,
}

enum NaturalTask {
    Surface {
        input: Box<ChunkNeighborhood>,
        method: NaturalMethod,
    },
    RawCubes(Box<RawNeighborhood>),
}

pub(crate) struct MeshTask {
    natural: NaturalTask,
    cubes: Box<CubeNeighborhood>,
    sources: SourceManifest,
    output_limit: usize,
}

pub(crate) struct DisplayBuild {
    pub(crate) mesh: DisplayMesh,
    pub(crate) materials: MaterialMixtures,
    pub(crate) cubes: CubeMesh,
    pub(crate) sources: SourceManifest,
    pub(crate) usage: MemoryUsage,
}

pub(crate) enum BuildFailure {
    Mesh(MeshError),
    Appearance(AppearanceError),
}

impl BuildFailure {
    pub(crate) fn at(self, key: ChunkKey) -> DisplayError {
        match self {
            Self::Mesh(error) => DisplayError::Build { key, error },
            Self::Appearance(error) => DisplayError::Appearance { key, error },
        }
    }
}

pub(crate) enum MeshCompletion {
    Built(Result<DisplayBuild, BuildFailure>),
    Oversize {
        sources: SourceManifest,
        required: usize,
    },
    Cancelled,
}

impl MeshTask {
    pub(crate) fn gather(
        key: ChunkKey,
        mode: NaturalView,
        output_limit: usize,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        let natural = match mode {
            NaturalView::Surface(method) => NaturalTask::Surface {
                input: Box::new(ChunkNeighborhood::gather(key, &mut lookup)?),
                method,
            },
            NaturalView::RawCubes => {
                NaturalTask::RawCubes(Box::new(RawNeighborhood::gather(key, &mut lookup)?))
            }
        };
        let cubes = Box::new(CubeNeighborhood::gather(key, lookup)?);
        let mut sources = match &natural {
            NaturalTask::Surface { input, .. } => input.natural_sources().clone(),
            NaturalTask::RawCubes(input) => input.sources().clone(),
        };
        sources
            .merge(cubes.sources())
            .map_err(|error| MeshError::Source { key, error })?;
        Ok(Self {
            natural,
            cubes,
            sources,
            output_limit,
        })
    }

    pub(crate) const fn mode(&self) -> NaturalView {
        match &self.natural {
            NaturalTask::Surface { method, .. } => NaturalView::Surface(*method),
            NaturalTask::RawCubes(_) => NaturalView::RawCubes,
        }
    }

    pub(crate) const fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    pub(crate) fn input_bytes(&self) -> Option<usize> {
        let (payload, input_size, sources) = match &self.natural {
            NaturalTask::Surface { input, .. } => (
                input.payload_bytes(),
                size_of_val(input.as_ref()),
                input.natural_sources(),
            ),
            NaturalTask::RawCubes(input) => (
                input.payload_bytes(),
                size_of_val(input.as_ref()),
                input.sources(),
            ),
        };
        // 两组邻域的快照可共享载荷，接纳计费仍保守逐组计入，不依赖 Arc 外部引用数。
        payload?
            .checked_add(input_size)?
            .checked_add(sources.memory_usage().heap_bytes)?
            .checked_add(self.cubes.payload_bytes()?)?
            .checked_add(size_of_val(self.cubes.as_ref()))?
            .checked_add(self.cubes.sources().memory_usage().heap_bytes)?
            .checked_add(size_of::<Self>())?
            .checked_add(self.sources.memory_usage().heap_bytes)
    }

    fn build(self, scratch: &mut MeshScratch) -> Result<MeshCompletion, BuildFailure> {
        let cubes = greedy_cubes(&self.cubes, &mut scratch.cubes).map_err(BuildFailure::Mesh)?;
        let cube_usage = cubes.memory_usage();
        let (mesh, materials) = match self.natural {
            NaturalTask::Surface { input, method } => {
                let mesh = match method {
                    NaturalMethod::SurfaceNets => surface_nets(&input, &mut scratch.surface_nets),
                    NaturalMethod::MarchingCubes => {
                        marching_cubes(&input, &mut scratch.marching_cubes)
                    }
                }
                .map_err(BuildFailure::Mesh)?;
                let budget = mixture_budget(
                    DisplayMesh::payload_usage(mesh.memory_usage()),
                    cube_usage,
                    &self.sources,
                    self.output_limit,
                )?;
                let materials = scratch
                    .appearance
                    .surface(&input, &mesh, budget)
                    .map_err(BuildFailure::Appearance)?;
                (DisplayMesh::Surface(mesh), materials)
            }
            NaturalTask::RawCubes(input) => {
                let mesh = raw_natural_cubes(&input, &mut scratch.raw_cubes)
                    .map_err(BuildFailure::Mesh)?;
                let budget = mixture_budget(
                    DisplayMesh::payload_usage(mesh.memory_usage()),
                    cube_usage,
                    &self.sources,
                    self.output_limit,
                )?;
                let materials =
                    AppearanceScratch::raw(&mesh, budget).map_err(BuildFailure::Appearance)?;
                (DisplayMesh::RawCubes(mesh), materials)
            }
        };
        let material_usage = match &materials {
            MixtureResult::Complete(materials) => materials.memory_usage(),
            MixtureResult::Oversize { usage } => *usage,
        };
        let usage = DisplayRecord::layout_usage(
            mesh.memory_usage(),
            material_usage,
            cube_usage,
            &self.sources,
        )
        .ok_or(BuildFailure::Appearance(AppearanceError::SizeOverflow))?;
        if usage.total_bytes() > self.output_limit {
            return Ok(MeshCompletion::Oversize {
                sources: self.sources,
                required: usage.total_bytes(),
            });
        }
        let MixtureResult::Complete(materials) = materials else {
            return Err(BuildFailure::Appearance(AppearanceError::SizeOverflow));
        };
        Ok(MeshCompletion::Built(Ok(DisplayBuild {
            mesh,
            materials,
            cubes,
            sources: self.sources,
            usage,
        })))
    }
}

fn mixture_budget(
    mesh: MemoryUsage,
    cubes: MemoryUsage,
    sources: &SourceManifest,
    output_limit: usize,
) -> Result<usize, BuildFailure> {
    let empty = MemoryUsage {
        inline_bytes: size_of::<MaterialMixtures>(),
        heap_bytes: 0,
    };
    let usage = DisplayRecord::layout_usage(mesh, empty, cubes, sources)
        .ok_or(BuildFailure::Appearance(AppearanceError::SizeOverflow))?;
    Ok(output_limit.saturating_sub(usage.total_bytes()))
}

// 各算法缓冲与材料场分别复用，不持有旧显示或可变世界状态。
#[derive(Default)]
pub(crate) struct MeshScratch {
    surface_nets: SurfaceScratch,
    marching_cubes: MarchingScratch,
    raw_cubes: RawScratch,
    cubes: CubeScratch,
    appearance: AppearanceScratch,
}

impl ComputeTask for MeshTask {
    type Scratch = MeshScratch;
    type Output = MeshCompletion;

    fn execute(self, scratch: &mut MeshScratch) -> MeshCompletion {
        self.build(scratch)
            .unwrap_or_else(|error| MeshCompletion::Built(Err(error)))
    }

    fn cancel(self) -> MeshCompletion {
        MeshCompletion::Cancelled
    }
}
