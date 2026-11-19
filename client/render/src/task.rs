use compute::ComputeTask;
use mesh::{
    BlockMesh, BlockNeighborhood, BlockScratch, ChunkNeighborhood, ContactScratch, MarchingScratch,
    MeshError, NaturalMethod, RawNeighborhood, RawScratch, SurfaceScratch, block_mesh,
    contact_surface, marching_cubes, raw_natural_cubes, surface_nets,
};
use space::ChunkKey;
use voxel::{Lookup, MemoryUsage};
use world_state::{ChunkSnapshot, SourceManifest};

use crate::{
    AppearanceError, DisplayError, DisplayMesh, DisplayRecord, DisplayTicket, MaterialMixtures,
    NaturalView,
    appearance::{AppearanceScratch, MixtureResult},
};

const BLOCK_SCRATCH_BYTES: usize = 32 * 1024 * 1024;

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
    blocks: Box<BlockNeighborhood>,
    wake_sources: SourceManifest,
    output_limit: usize,
}

pub(crate) struct DisplayBuild {
    pub(crate) mesh: DisplayMesh,
    pub(crate) materials: MaterialMixtures,
    pub(crate) blocks: BlockMesh,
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
        limit: usize,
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
        let blocks = Box::new(match mode {
            NaturalView::Surface(_) => BlockNeighborhood::gather(key, lookup)?,
            NaturalView::RawCubes => BlockNeighborhood::gather_faces(key, lookup)?,
        });
        let mut wake_sources = match &natural {
            NaturalTask::Surface { input, .. } => input.wake_sources()?,
            NaturalTask::RawCubes(input) => input.wake_sources()?,
        };
        wake_sources
            .merge(&blocks.wake_sources()?)
            .map_err(|error| MeshError::Source { key, error })?;
        Ok(Self {
            natural,
            blocks,
            wake_sources,
            output_limit,
        })
    }

    pub(crate) const fn mode(&self) -> NaturalView {
        match &self.natural {
            NaturalTask::Surface { method, .. } => NaturalView::Surface(*method),
            NaturalTask::RawCubes(_) => NaturalView::RawCubes,
        }
    }

    pub(crate) const fn wake_sources(&self) -> &SourceManifest {
        &self.wake_sources
    }

    pub(crate) fn input_bytes(&self) -> Option<usize> {
        let (payload, input_size) = match &self.natural {
            NaturalTask::Surface { input, .. } => {
                (input.payload_bytes(), size_of_val(input.as_ref()))
            }
            NaturalTask::RawCubes(input) => (input.payload_bytes(), size_of_val(input.as_ref())),
        };
        // 邻域与唤醒订阅分别强持有来源，保守逐项计入，不依赖外部 Arc 引用数。
        payload?
            .checked_add(input_size)?
            .checked_add(self.blocks.payload_bytes()?)?
            .checked_add(size_of_val(self.blocks.as_ref()))?
            .checked_add(size_of::<Self>())?
            .checked_add(self.wake_sources.memory_usage().heap_bytes)
    }

    fn build(self, scratch: &mut MeshScratch) -> Result<MeshCompletion, BuildFailure> {
        let blocks = match block_mesh(
            &self.blocks,
            &mut scratch.blocks,
            self.output_limit,
            BLOCK_SCRATCH_BYTES,
        ) {
            Ok(mesh) => mesh,
            Err(MeshError::OutputBytes { required, .. }) => {
                return Ok(MeshCompletion::Oversize {
                    sources: self.wake_sources,
                    required,
                    limit: self.output_limit,
                });
            }
            Err(error) => return Err(BuildFailure::Mesh(error)),
        };
        let block_usage = blocks.memory_usage();
        let mut sources = blocks.sources().clone();
        let (mesh, materials) = match self.natural {
            NaturalTask::Surface { input, method } => {
                let mesh = match method {
                    NaturalMethod::SurfaceNets => surface_nets(&input, &mut scratch.surface_nets),
                    NaturalMethod::MarchingCubes => {
                        marching_cubes(&input, &mut scratch.marching_cubes)
                    }
                }
                .map_err(BuildFailure::Mesh)?;
                let mesh = match contact_surface(
                    &input,
                    &self.blocks,
                    &mesh,
                    &mut scratch.contact,
                    self.output_limit.saturating_sub(block_usage.total_bytes()),
                ) {
                    Ok(mesh) => mesh,
                    Err(MeshError::OutputBytes { required, .. }) => {
                        return Ok(MeshCompletion::Oversize {
                            sources: self.wake_sources,
                            required: required.saturating_add(block_usage.total_bytes()),
                            limit: self.output_limit,
                        });
                    }
                    Err(error) => return Err(BuildFailure::Mesh(error)),
                };
                sources.merge(mesh.sources()).map_err(|error| {
                    BuildFailure::Mesh(MeshError::Source {
                        key: input.key(),
                        error,
                    })
                })?;
                scratch
                    .appearance
                    .prepare_surface(&input, &mesh, &mut sources)
                    .map_err(BuildFailure::Appearance)?;
                let budget = mixture_budget(
                    DisplayMesh::payload_usage(mesh.memory_usage()),
                    block_usage,
                    &sources,
                    self.output_limit,
                )?;
                let materials = scratch
                    .appearance
                    .surface(&mesh, budget)
                    .map_err(BuildFailure::Appearance)?;
                (DisplayMesh::Surface(mesh), materials)
            }
            NaturalTask::RawCubes(input) => {
                let mesh = raw_natural_cubes(&input, &mut scratch.raw_cubes)
                    .map_err(BuildFailure::Mesh)?;
                sources.merge(mesh.sources()).map_err(|error| {
                    BuildFailure::Mesh(MeshError::Source {
                        key: input.key(),
                        error,
                    })
                })?;
                let budget = mixture_budget(
                    DisplayMesh::payload_usage(mesh.memory_usage()),
                    block_usage,
                    &sources,
                    self.output_limit,
                )?;
                let materials =
                    AppearanceScratch::raw(&mesh, budget).map_err(BuildFailure::Appearance)?;
                (DisplayMesh::RawCubes(mesh), materials)
            }
        };
        finish_build(
            mesh,
            materials,
            blocks,
            sources,
            self.wake_sources,
            self.output_limit,
        )
    }
}

fn finish_build(
    mesh: DisplayMesh,
    materials: MixtureResult,
    blocks: BlockMesh,
    sources: SourceManifest,
    wake_sources: SourceManifest,
    output_limit: usize,
) -> Result<MeshCompletion, BuildFailure> {
    let material_usage = match &materials {
        MixtureResult::Complete(materials) => materials.memory_usage(),
        MixtureResult::Oversize { usage } => *usage,
    };
    let usage = DisplayRecord::layout_usage(
        mesh.memory_usage(),
        material_usage,
        blocks.memory_usage(),
        &sources,
    )
    .ok_or(BuildFailure::Appearance(AppearanceError::SizeOverflow))?;
    if usage.total_bytes() > output_limit {
        return Ok(MeshCompletion::Oversize {
            sources: wake_sources,
            required: usage.total_bytes(),
            limit: output_limit,
        });
    }
    let MixtureResult::Complete(materials) = materials else {
        return Err(BuildFailure::Appearance(AppearanceError::SizeOverflow));
    };
    Ok(MeshCompletion::Built(Ok(DisplayBuild {
        mesh,
        materials,
        blocks,
        sources,
        usage,
    })))
}

fn mixture_budget(
    mesh: MemoryUsage,
    blocks: MemoryUsage,
    sources: &SourceManifest,
    output_limit: usize,
) -> Result<usize, BuildFailure> {
    let empty = MemoryUsage {
        inline_bytes: size_of::<MaterialMixtures>(),
        heap_bytes: 0,
    };
    let usage = DisplayRecord::layout_usage(mesh, empty, blocks, sources)
        .ok_or(BuildFailure::Appearance(AppearanceError::SizeOverflow))?;
    Ok(output_limit.saturating_sub(usage.total_bytes()))
}

// 各算法缓冲与材料场分别复用，不持有旧显示或可变世界状态。
#[derive(Default)]
pub(crate) struct MeshScratch {
    surface_nets: SurfaceScratch,
    marching_cubes: MarchingScratch,
    raw_cubes: RawScratch,
    blocks: BlockScratch,
    contact: ContactScratch,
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
