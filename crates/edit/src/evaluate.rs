use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

use content::{CompiledContent, ContentChunk, ContentRuleError};
use space::{ChunkKey, WorldPos};
use voxel::{
    BlockId, ChunkEditor, ChunkIndex, ChunkPatch, ColumnKind, LiquidId, Lookup, NaturalSample,
    SampleRules, VoxelSample,
};

use crate::{
    EditCandidate, EditCommand, EditContent, EditError, EditMode, EditPreparation, EditShape,
    Precondition,
};

/// 供编辑候选计算与复核读取绑定内容区域快照的窄接口。
///
/// 服务端驻留目录与客户端确认副本均可实现该接口，不耦合 ECS 或网络层。
pub trait ChunkSource {
    /// 查询目标区域的当前不可变快照，未驻留时返回 [`Lookup::NotResident`]。
    fn chunk(&self, key: ChunkKey) -> Lookup<ContentChunk>;
}

/// 在给定内容快照与区域视图上计算一条编辑命令的候选结果。
///
/// 该函数只读世界快照并自动记录全部读集与写集，不直接修改权威状态。
///
/// # Errors
///
/// 当目标或前置区域未驻留、内容身份不匹配、编号非法、前置条件失配、
/// 放置目标已有内容或违反三列共存规则时返回 [`EditError`]。
pub fn evaluate_command(
    command: &EditCommand,
    content: &Arc<CompiledContent>,
    source: &impl ChunkSource,
) -> Result<EditPreparation, EditError> {
    command.condition_chunk()?;
    validate_command_content(command, content)?;

    let mut session = EditSession::new(content, source);
    if let Precondition::Expect {
        pos,
        content: expected,
    } = command.precondition
    {
        let actual = session.read_voxel_column(pos, expected.column())?;
        if !expected.matches_sample(actual) {
            return Err(EditError::PreconditionFailed { pos });
        }
    }

    match (command.shape, command.mode) {
        (EditShape::Voxel(pos), EditMode::Place(target)) => {
            apply_voxel_place(&mut session, content, pos, target)?;
        }
        (EditShape::Voxel(pos), EditMode::Remove(column)) => {
            apply_voxel_remove(&mut session, pos, column)?;
        }
    }

    Ok(session.finish(command.op_id))
}

fn validate_command_content(
    command: &EditCommand,
    content: &CompiledContent,
) -> Result<(), EditError> {
    if let Precondition::Expect {
        content: expected, ..
    } = command.precondition
    {
        validate_known_content(expected, content)?;
    }
    if let EditMode::Place(target) = command.mode {
        if target.is_empty() {
            return Err(EditError::EmptyPlacement(target.column()));
        }
        validate_known_content(target, content)?;
    }
    Ok(())
}

fn validate_known_content(value: EditContent, content: &CompiledContent) -> Result<(), EditError> {
    match value {
        EditContent::Natural(id) if id.0 != 0 && content.natural_name(id).is_none() => Err(
            EditError::InvalidContent(ContentRuleError::UnknownNatural(id)),
        ),
        EditContent::Block(id) if id.0 != 0 && content.block(id).is_none() => Err(
            EditError::InvalidContent(ContentRuleError::UnknownBlock(id)),
        ),
        EditContent::Liquid(id) if id.0 != 0 && content.liquid_state(id).is_none() => Err(
            EditError::InvalidContent(ContentRuleError::UnknownLiquid(id)),
        ),
        _ => Ok(()),
    }
}

fn apply_voxel_place(
    session: &mut EditSession<'_, impl ChunkSource>,
    content: &CompiledContent,
    pos: WorldPos,
    target: EditContent,
) -> Result<(), EditError> {
    let current = session.read_voxel_all(pos)?;
    let mut updated = current;
    match target {
        EditContent::Natural(id) => {
            if current.natural.is_inside() {
                return Err(EditError::TargetOccupied {
                    pos,
                    column: ColumnKind::Natural,
                });
            }
            updated.natural = NaturalSample::saturated(id);
        }
        EditContent::Block(id) => {
            if current.block.0 != 0 {
                return Err(EditError::TargetOccupied {
                    pos,
                    column: ColumnKind::Block,
                });
            }
            updated.block = id;
        }
        EditContent::Liquid(id) => {
            if current.liquid.0 != 0 {
                return Err(EditError::TargetOccupied {
                    pos,
                    column: ColumnKind::Liquid,
                });
            }
            updated.liquid = id;
        }
    }

    write_placement(session, content, pos, target.column(), current, updated)
}

fn write_placement(
    session: &mut EditSession<'_, impl ChunkSource>,
    content: &CompiledContent,
    pos: WorldPos,
    column: ColumnKind,
    current: VoxelSample,
    mut updated: VoxelSample,
) -> Result<(), EditError> {
    match content.validate(updated) {
        Ok(()) => {}
        Err(ContentRuleError::BlockWithLiquid | ContentRuleError::NaturalWithLiquid)
            if column != ColumnKind::Liquid =>
        {
            updated.liquid = LiquidId(0);
            content
                .validate(updated)
                .map_err(|reason| EditError::CoexistenceConflict { pos, reason })?;
        }
        Err(reason) => return Err(EditError::CoexistenceConflict { pos, reason }),
    }
    session.write_column(pos, column, updated)?;
    if column != ColumnKind::Liquid && updated.liquid != current.liquid {
        session.write_column(pos, ColumnKind::Liquid, updated)?;
    }
    Ok(())
}

fn apply_voxel_remove(
    session: &mut EditSession<'_, impl ChunkSource>,
    pos: WorldPos,
    column: ColumnKind,
) -> Result<(), EditError> {
    let current = session.read_voxel_column(pos, column)?;
    let mut updated = current;
    match column {
        ColumnKind::Natural => {
            if !current.natural.is_inside() {
                return Ok(());
            }
            updated.natural = NaturalSample::AIR;
        }
        ColumnKind::Block => {
            if current.block.0 == 0 {
                return Ok(());
            }
            updated.block = BlockId(0);
        }
        ColumnKind::Liquid => {
            if current.liquid.0 == 0 {
                return Ok(());
            }
            updated.liquid = LiquidId(0);
        }
    }
    session.write_column(pos, column, updated)?;
    Ok(())
}

struct EditSession<'a, S: ChunkSource> {
    content: &'a Arc<CompiledContent>,
    source: &'a S,
    inputs: HashMap<ChunkKey, ContentChunk>,
    read_bricks: HashMap<ChunkKey, [u64; 3]>,
    editors: HashMap<ChunkKey, ChunkEditor>,
}

impl<'a, S: ChunkSource> EditSession<'a, S> {
    fn new(content: &'a Arc<CompiledContent>, source: &'a S) -> Self {
        Self {
            content,
            source,
            inputs: HashMap::new(),
            read_bricks: HashMap::new(),
            editors: HashMap::new(),
        }
    }

    fn load_chunk(&mut self, key: ChunkKey) -> Result<(), EditError> {
        if let Entry::Vacant(entry) = self.inputs.entry(key) {
            let Lookup::Known(chunk) = self.source.chunk(key) else {
                return Err(EditError::NotResident(key));
            };
            if chunk.content().id() != self.content.id() {
                return Err(EditError::ContentMismatch {
                    expected: self.content.id(),
                    actual: chunk.content().id(),
                });
            }
            entry.insert(chunk);
        }
        Ok(())
    }

    fn record_read(&mut self, key: ChunkKey, column: ColumnKind, index: ChunkIndex) {
        let (brick, _) = index.split();
        let bit = 1_u64 << brick.linear();
        let already_written = self
            .editors
            .get(&key)
            .is_some_and(|editor| editor.changed_bricks()[column.index()] & bit != 0);
        if !already_written {
            self.read_bricks.entry(key).or_insert([0; 3])[column.index()] |= bit;
        }
    }

    fn current_sample(&self, key: ChunkKey, index: ChunkIndex) -> VoxelSample {
        if let Some(editor) = self.editors.get(&key) {
            editor.get(index)
        } else {
            self.inputs[&key].data().get(index)
        }
    }

    fn read_voxel_column(
        &mut self,
        pos: WorldPos,
        column: ColumnKind,
    ) -> Result<VoxelSample, EditError> {
        let key = ChunkKey::containing(pos);
        let index = ChunkIndex::containing(pos);
        self.load_chunk(key)?;
        self.record_read(key, column, index);
        Ok(self.current_sample(key, index))
    }

    fn read_voxel_all(&mut self, pos: WorldPos) -> Result<VoxelSample, EditError> {
        let key = ChunkKey::containing(pos);
        let index = ChunkIndex::containing(pos);
        self.load_chunk(key)?;
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            self.record_read(key, column, index);
        }
        Ok(self.current_sample(key, index))
    }

    fn write_column(
        &mut self,
        pos: WorldPos,
        column: ColumnKind,
        value: VoxelSample,
    ) -> Result<(), EditError> {
        let key = ChunkKey::containing(pos);
        let index = ChunkIndex::containing(pos);
        self.load_chunk(key)?;
        let editor = self
            .editors
            .entry(key)
            .or_insert_with(|| self.inputs[&key].data().edit());
        match column {
            ColumnKind::Natural => editor.set_natural(index, value.natural),
            ColumnKind::Block => editor.set_block(index, value.block),
            ColumnKind::Liquid => editor.set_liquid(index, value.liquid),
        }
        Ok(())
    }

    fn finish(self, op_id: crate::OpId) -> EditPreparation {
        let mut writes = HashMap::new();
        for (key, editor) in self.editors {
            let input = &self.inputs[&key];
            let edited = editor.finish();
            let diff = input.data().differing_bricks(&edited);
            if diff != [0; 3] {
                writes.insert(key, ChunkPatch::from_chunk(&edited, diff));
            }
        }
        if writes.is_empty() {
            return EditPreparation::NoChange;
        }
        EditPreparation::Candidate(EditCandidate::new(
            op_id,
            self.content.id(),
            self.inputs,
            self.read_bricks,
            writes,
        ))
    }
}
