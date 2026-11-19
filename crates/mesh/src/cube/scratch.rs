use content::CompiledBlock;
use voxel::{BlockId, ChunkIndex, MemoryUsage};
use world_state::SourceManifest;

use crate::MeshError;

use super::{
    CubeFace, CubeNeighborhood,
    conventions::{CHUNK, EDGE, PLANE},
};

const INTERIOR: u64 = ((1_u64 << CHUNK) - 1) << 1;
const BLOCK_COUNT: usize = EDGE.pow(3);
const OCCUPANCY_ROWS: usize = 3 * PLANE;
const FACE_ROWS: usize = CubeFace::ALL.len() * PLANE;

/// 单任务复用的根块解码、三轴位行和六向可见面缓冲。
///
/// 空间固定为 32³。位行各有两格哨兵，仅存面边带，不分配角邻域。
/// 缓冲不持有输出，复用不会修改已经交出的网格。
#[derive(Debug, Default)]
pub struct CubeScratch {
    blocks: Vec<BlockId>,
    occupancy: Vec<u64>,
    pub(super) faces: Vec<u64>,
}

impl CubeScratch {
    pub(super) fn prepare(
        &mut self,
        input: &CubeNeighborhood,
        sources: &mut SourceManifest,
    ) -> Result<(), MeshError> {
        self.reserve_storage();
        let mut sources = sources.read_session();
        input.decode_root(&mut self.blocks, &mut sources)?;
        self.occupancy.resize(OCCUPANCY_ROWS, 0);
        self.occupancy.fill(0);
        self.faces.resize(FACE_ROWS, 0);
        self.faces.fill(0);
        let content = input.content();
        for index in ChunkIndex::all() {
            let block = self.blocks[index.linear()];
            if !is_cube(content.block(block), block)? {
                continue;
            }
            let cell = index.coords();
            for axis in 0..3 {
                let b = usize::from(cell[(axis + 1) % 3]);
                let c = usize::from(cell[(axis + 2) % 3]);
                self.occupancy[axis * PLANE + b + EDGE * c] |= 1_u64 << (cell[axis] + 1);
            }
        }
        for face in CubeFace::ALL {
            let axis = face.axis();
            let b_axis = (axis + 1) % 3;
            let c_axis = (axis + 2) % 3;
            let bit = if face.positive() { CHUNK + 1 } else { 0 };
            for c in 0..CHUNK {
                for b in 0..CHUNK {
                    let mut index = [0; 3];
                    index[axis] = face.boundary_index();
                    index[b_axis] = i32::from(b);
                    index[c_axis] = i32::from(c);
                    if let Some(block) = input.block_with(index, &mut sources)?
                        && is_cube(content.block(block), block)?
                    {
                        self.occupancy[axis * PLANE + usize::from(b) + EDGE * usize::from(c)] |=
                            1_u64 << bit;
                    }
                }
            }
        }
        self.find_faces();
        Ok(())
    }

    fn find_faces(&mut self) {
        for face in CubeFace::ALL {
            let axis = face.axis();
            for c in 0..CHUNK {
                for b in 0..CHUNK {
                    let occupied =
                        self.occupancy[axis * PLANE + usize::from(b) + EDGE * usize::from(c)];
                    let neighbors = if face.positive() {
                        occupied >> 1
                    } else {
                        occupied << 1
                    };
                    let mut visible = occupied & !neighbors & INTERIOR;
                    while visible != 0 {
                        // INTERIOR 只留下位 1..=32，减一后的所属格坐标必在 0..32。
                        #[expect(clippy::cast_possible_truncation, reason = "面位已限制到 1..=32")]
                        let depth = (visible.trailing_zeros() - 1) as u8;
                        let mut cell = [0; 3];
                        cell[axis] = depth;
                        cell[(axis + 1) % 3] = b;
                        cell[(axis + 2) % 3] = c;
                        let [u_axis, v_axis] = face.axes();
                        self.faces[row_slot(face, depth, cell[v_axis])] |= 1_u64 << cell[u_axis];
                        visible &= visible - 1;
                    }
                }
            }
        }
    }

    pub(super) fn block(&self, [x, y, z]: [u8; 3]) -> BlockId {
        self.blocks[usize::from(x) + EDGE * (usize::from(y) + EDGE * usize::from(z))]
    }

    pub(crate) fn planned_heap_bytes(&self) -> usize {
        self.blocks.capacity().max(BLOCK_COUNT) * size_of::<BlockId>()
            + (self.occupancy.capacity().max(OCCUPANCY_ROWS) + self.faces.capacity().max(FACE_ROWS))
                * size_of::<u64>()
    }

    pub(crate) fn reserve_storage(&mut self) {
        reserve_minimum(&mut self.blocks, BLOCK_COUNT);
        reserve_minimum(&mut self.occupancy, OCCUPANCY_ROWS);
        reserve_minimum(&mut self.faces, FACE_ROWS);
    }

    /// 缓冲本身的 Rust 容量，不含输入、输出、内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.blocks.capacity() * size_of::<BlockId>()
                + (self.occupancy.capacity() + self.faces.capacity()) * size_of::<u64>(),
        }
    }
}

fn reserve_minimum<T>(buffer: &mut Vec<T>, count: usize) {
    if buffer.capacity() < count {
        buffer.reserve_exact(count - buffer.len());
    }
}

fn is_cube(definition: Option<&CompiledBlock>, block: BlockId) -> Result<bool, MeshError> {
    if block.0 == 0 {
        return Ok(false);
    }
    match definition {
        Some(CompiledBlock::Cube(_)) => Ok(true),
        Some(CompiledBlock::Template(_)) => Ok(false),
        None => Err(MeshError::UnsupportedBlock { block }),
    }
}

pub(super) fn row_slot(face: CubeFace, depth: u8, v: u8) -> usize {
    face.slot() * PLANE + usize::from(depth) * EDGE + usize::from(v)
}
