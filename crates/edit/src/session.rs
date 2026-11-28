use std::collections::{HashMap, hash_map::Entry};

use content::{ContentChunk, ContentId};
use space::{ChunkKey, WorldPos};
use voxel::{
    BlockId, BrickIndex, BrickPosition, ChunkEditor, ChunkIndex, ChunkPatch, ColumnKind, LiquidId,
    Lookup, NaturalSample, VoxelSample,
};

use crate::{ChunkSource, EditCandidate, EditError, OpId};

#[derive(Default)]
struct BrickEdits {
    natural: Vec<(BrickIndex, NaturalSample)>,
    block: Vec<(BrickIndex, BlockId)>,
    liquid: Vec<(BrickIndex, LiquidId)>,
}

struct ChunkInput {
    data: ContentChunk,
    reads: [u64; 3],
    edits: HashMap<BrickPosition, BrickEdits>,
}

pub(crate) struct CellRead<'a> {
    pub(crate) sample: VoxelSample,
    input: &'a mut ChunkInput,
    brick: BrickPosition,
    local: BrickIndex,
}

pub(crate) struct EditSession<'a, S> {
    content: ContentId,
    source: &'a S,
    inputs: HashMap<ChunkKey, ChunkInput>,
}

impl<'a, S: ChunkSource> EditSession<'a, S> {
    pub(crate) fn new(content: ContentId, source: &'a S) -> Self {
        Self {
            content,
            source,
            inputs: HashMap::new(),
        }
    }

    pub(crate) fn read(
        &mut self,
        pos: WorldPos,
        columns: &[ColumnKind],
    ) -> Result<CellRead<'_>, EditError> {
        let key = ChunkKey::containing(pos);
        let input = match self.inputs.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let Lookup::Known(data) = self.source.chunk(key) else {
                    return Err(EditError::NotResident(key));
                };
                let actual = data.content().id();
                if actual != self.content {
                    return Err(EditError::ContentMismatch {
                        expected: self.content,
                        actual,
                    });
                }
                entry.insert(ChunkInput {
                    data,
                    reads: [0; 3],
                    edits: HashMap::new(),
                })
            }
        };
        let index = ChunkIndex::containing(pos);
        let (brick, local) = index.split();
        let mask = 1 << brick.linear();
        for column in columns {
            input.reads[column.index()] |= mask;
        }
        Ok(CellRead {
            sample: input.data.data().get(index),
            input,
            brick,
            local,
        })
    }

    pub(crate) fn finish(self, op_id: OpId) -> EditCandidate {
        self.into_candidate(op_id, true)
    }

    pub(crate) fn finish_reads(self, op_id: OpId) -> EditCandidate {
        self.into_candidate(op_id, false)
    }

    fn into_candidate(self, op_id: OpId, accept_writes: bool) -> EditCandidate {
        let mut inputs = HashMap::with_capacity(self.inputs.len());
        let mut reads = HashMap::with_capacity(self.inputs.len());
        let mut writes = HashMap::new();
        for (key, input) in self.inputs {
            if accept_writes && !input.edits.is_empty() {
                let mut editor = input.data.data().edit();
                for (brick, edits) in input.edits {
                    edits.apply(brick, &mut editor);
                }
                let masks = editor.changed_bricks();
                writes.insert(key, ChunkPatch::from_chunk(&editor.finish(), masks));
            }
            inputs.insert(key, input.data);
            reads.insert(key, input.reads);
        }
        EditCandidate::new(op_id, self.content, inputs, reads, writes)
    }
}

impl CellRead<'_> {
    // 形状迭代器只访问每个格一次，放置引起的液体清除仍属于该格同次写入。
    pub(crate) fn stage(self, after: VoxelSample) {
        if self.sample == after {
            return;
        }
        let edits = self.input.edits.entry(self.brick).or_default();
        if self.sample.natural != after.natural {
            edits.natural.push((self.local, after.natural));
        }
        if self.sample.block != after.block {
            edits.block.push((self.local, after.block));
        }
        if self.sample.liquid != after.liquid {
            edits.liquid.push((self.local, after.liquid));
        }
    }
}

impl BrickEdits {
    fn apply(self, brick: BrickPosition, editor: &mut ChunkEditor) {
        editor.edit_natural_brick(brick, &self.natural);
        editor.edit_block_brick(brick, &self.block);
        editor.edit_liquid_brick(brick, &self.liquid);
    }
}
