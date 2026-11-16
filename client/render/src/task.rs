use compute::ComputeTask;
use mesh::{
    ChunkNeighborhood, MarchingScratch, MeshError, NaturalMethod, RawNeighborhood, RawScratch,
    SurfaceScratch, marching_cubes, raw_natural_cubes, surface_nets,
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

pub(crate) enum MeshTask {
    Surface {
        input: Box<ChunkNeighborhood>,
        method: NaturalMethod,
        output_limit: usize,
    },
    RawCubes {
        input: Box<RawNeighborhood>,
        output_limit: usize,
    },
}

pub(crate) struct DisplayBuild {
    pub(crate) mesh: DisplayMesh,
    pub(crate) materials: MaterialMixtures,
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
        lookup: impl FnMut(ChunkKey) -> Lookup<ChunkSnapshot>,
    ) -> Result<Self, MeshError> {
        match mode {
            NaturalView::Surface(method) => {
                ChunkNeighborhood::gather(key, lookup).map(|input| Self::Surface {
                    input: Box::new(input),
                    method,
                    output_limit,
                })
            }
            NaturalView::RawCubes => {
                RawNeighborhood::gather(key, lookup).map(|input| Self::RawCubes {
                    input: Box::new(input),
                    output_limit,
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
            Self::RawCubes { input, .. } => input.sources(),
        }
    }

    pub(crate) fn input_bytes(&self) -> Option<usize> {
        let (payload, input_size) = match self {
            Self::Surface { input, .. } => (input.payload_bytes(), size_of_val(input.as_ref())),
            Self::RawCubes { input, .. } => (input.payload_bytes(), size_of_val(input.as_ref())),
        };
        payload?
            .checked_add(input_size)?
            .checked_add(size_of::<Self>())?
            .checked_add(self.sources().memory_usage().heap_bytes)
    }

    fn build(self, scratch: &mut MeshScratch) -> Result<MeshCompletion, BuildFailure> {
        let (mesh, materials, limit) = match self {
            Self::Surface {
                input,
                method,
                output_limit,
            } => {
                let mesh = match method {
                    NaturalMethod::SurfaceNets => surface_nets(&input, &mut scratch.surface_nets),
                    NaturalMethod::MarchingCubes => {
                        marching_cubes(&input, &mut scratch.marching_cubes)
                    }
                }
                .map_err(BuildFailure::Mesh)?;
                let budget = mixture_budget(
                    DisplayMesh::payload_usage(mesh.memory_usage()),
                    output_limit,
                )?;
                let materials = scratch
                    .appearance
                    .surface(&input, &mesh, budget)
                    .map_err(BuildFailure::Appearance)?;
                (DisplayMesh::Surface(mesh), materials, output_limit)
            }
            Self::RawCubes {
                input,
                output_limit,
            } => {
                let mesh = raw_natural_cubes(&input, &mut scratch.raw_cubes)
                    .map_err(BuildFailure::Mesh)?;
                let budget = mixture_budget(
                    DisplayMesh::payload_usage(mesh.memory_usage()),
                    output_limit,
                )?;
                let materials =
                    AppearanceScratch::raw(&mesh, budget).map_err(BuildFailure::Appearance)?;
                (DisplayMesh::RawCubes(mesh), materials, output_limit)
            }
        };
        let material_usage = match &materials {
            MixtureResult::Complete(materials) => materials.memory_usage(),
            MixtureResult::Oversize { usage } => *usage,
        };
        let usage = DisplayRecord::layout_usage(mesh.memory_usage(), material_usage)
            .ok_or(BuildFailure::Appearance(AppearanceError::SizeOverflow))?;
        if usage.total_bytes() > limit {
            return Ok(MeshCompletion::Oversize {
                sources: mesh.sources().clone(),
                required: usage.total_bytes(),
            });
        }
        let MixtureResult::Complete(materials) = materials else {
            return Err(BuildFailure::Appearance(AppearanceError::SizeOverflow));
        };
        Ok(MeshCompletion::Built(Ok(DisplayBuild {
            mesh,
            materials,
            usage,
        })))
    }
}

fn mixture_budget(mesh: MemoryUsage, output_limit: usize) -> Result<usize, BuildFailure> {
    let empty = MemoryUsage {
        inline_bytes: size_of::<MaterialMixtures>(),
        heap_bytes: 0,
    };
    let usage = DisplayRecord::layout_usage(mesh, empty)
        .ok_or(BuildFailure::Appearance(AppearanceError::SizeOverflow))?;
    Ok(output_limit.saturating_sub(usage.total_bytes()))
}

// 各算法缓冲与材料场分别复用，不持有旧显示或可变世界状态。
#[derive(Default)]
pub(crate) struct MeshScratch {
    surface_nets: SurfaceScratch,
    marching_cubes: MarchingScratch,
    raw_cubes: RawScratch,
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
