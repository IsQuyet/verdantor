use std::num::NonZeroU16;

use content::{CompiledContent, ContentChunk, ContentRuleError};
use space::{ChunkKey, WorldPos};
use voxel::{
    BlockId, ColumnKind, LiquidId, Lookup, NaturalId, NaturalSample, SampleRules, VoxelSample,
};

use crate::{
    CheckedEdit, EditCandidate, EditCommand, EditContent, EditError, EditMode, EditPreparation,
    EditShape, Precondition, session::EditSession,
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
/// # Errors
///
/// 命令非法、依赖区域缺失、前置失配或单格放置冲突时拒绝整个命令。
pub fn evaluate_command(
    command: &EditCommand,
    content: &CompiledContent,
    source: &impl ChunkSource,
) -> Result<EditPreparation, EditError> {
    let candidate = prepare_command(command, content, source)?;
    if candidate.write_chunks().next().is_none() {
        Ok(EditPreparation::NoChange)
    } else {
        Ok(EditPreparation::Candidate(candidate))
    }
}

/// 计算并保留完整读写集；无净变化时也保留核实该结论所需的读取。
///
/// # Errors
///
/// 与 [`evaluate_command`] 的拒绝条件相同。
pub fn prepare_command(
    command: &EditCommand,
    content: &CompiledContent,
    source: &impl ChunkSource,
) -> Result<EditCandidate, EditError> {
    match prepare_checked_command(command, content, source)? {
        CheckedEdit::Candidate(candidate) => Ok(candidate),
        CheckedEdit::Rejected { reason, .. } => Err(reason),
    }
}

/// 计算候选，或保留前置失配、单格占用与共存拒绝所依赖的读集。
///
/// # Errors
///
/// 命令非法、输入未驻留或内容身份不符时返回错误，无可发布结论。
pub fn prepare_checked_command(
    command: &EditCommand,
    content: &CompiledContent,
    source: &impl ChunkSource,
) -> Result<CheckedEdit, EditError> {
    command.condition_chunk()?;
    let footprint = command.footprint()?;
    let mode = Mode::validate(command.mode, content)?;
    let mut session = EditSession::new(content.id(), source);
    if let Precondition::Expect {
        pos,
        content: expected,
    } = command.precondition
    {
        validate_known_content(expected, content)?;
        let actual = session.read(pos, &[expected.column()])?;
        if !expected.matches_sample(actual.sample) {
            return Ok(CheckedEdit::Rejected {
                reason: EditError::PreconditionFailed { pos },
                reads: session.finish_reads(command.op_id),
            });
        }
    }

    if let Some(footprint) = footprint {
        let region = !matches!(command.shape, EditShape::Voxel(_));
        for (pos, distance) in footprint.samples() {
            let Some(action) = mode.action(distance) else {
                continue;
            };
            let current = session.read(pos, action.dependencies())?;
            let updated = match action.apply(pos, current.sample, content) {
                Ok(updated) => updated,
                Err(
                    reason @ (EditError::TargetOccupied { .. }
                    | EditError::CoexistenceConflict { .. }),
                ) => {
                    if region {
                        continue;
                    }
                    // 拒绝整条命令；即使已暂存窄带写入也只保留读取证据。
                    return Ok(CheckedEdit::Rejected {
                        reason,
                        reads: session.finish_reads(command.op_id),
                    });
                }
                Err(error) => return Err(error),
            };
            current.stage(updated);
        }
    }
    Ok(CheckedEdit::Candidate(session.finish(command.op_id)))
}

fn validate_known_content(value: EditContent, content: &CompiledContent) -> Result<(), EditError> {
    let unknown = match value {
        EditContent::Natural(id) if id.0 != 0 && content.natural_name(id).is_none() => {
            Some(ContentRuleError::UnknownNatural(id))
        }
        EditContent::Block(id) if id.0 != 0 && content.block(id).is_none() => {
            Some(ContentRuleError::UnknownBlock(id))
        }
        EditContent::Liquid(id) if id.0 != 0 && content.liquid_state(id).is_none() => {
            Some(ContentRuleError::UnknownLiquid(id))
        }
        _ => None,
    };
    unknown.map_or(Ok(()), |reason| Err(EditError::InvalidContent(reason)))
}

#[derive(Clone, Copy)]
enum Mode {
    Place(EditContent),
    Remove(ColumnKind),
    Paint(NonZeroU16),
    Carve,
    Fill(NonZeroU16),
}

impl Mode {
    fn validate(mode: EditMode, content: &CompiledContent) -> Result<Self, EditError> {
        let natural_material = |id: NaturalId| {
            validate_known_content(EditContent::Natural(id), content)?;
            NonZeroU16::new(id.0).ok_or(EditError::EmptyPlacement(ColumnKind::Natural))
        };
        match mode {
            EditMode::Place(target) => {
                if target.is_empty() {
                    return Err(EditError::EmptyPlacement(target.column()));
                }
                validate_known_content(target, content)?;
                Ok(Self::Place(target))
            }
            EditMode::Remove(column) => Ok(Self::Remove(column)),
            EditMode::Paint(id) => Ok(Self::Paint(natural_material(id)?)),
            EditMode::CarveSmooth => Ok(Self::Carve),
            EditMode::FillSmooth(id) => Ok(Self::Fill(natural_material(id)?)),
        }
    }

    fn action(self, distance: f64) -> Option<Action> {
        match self {
            Self::Carve => {
                let density = NaturalSample::encode_distance(-distance);
                (density != 0).then_some(Action::Carve(density))
            }
            Self::Fill(material) => {
                brush_density(distance).map(|density| Action::Fill { density, material })
            }
            Self::Place(target) if distance < 0.0 => Some(Action::Place(target)),
            Self::Remove(column) if distance < 0.0 => Some(Action::Remove(column)),
            Self::Paint(material) if distance < 0.0 => Some(Action::Paint(material)),
            _ => None,
        }
    }
}

fn brush_density(distance: f64) -> Option<u8> {
    let brush = NaturalSample::encode_distance(distance);
    // 填充使用 min；正向饱和不改变已有密度。
    (brush < u8::MAX).then_some(brush)
}

#[derive(Clone, Copy)]
enum Action {
    Place(EditContent),
    Remove(ColumnKind),
    Paint(NonZeroU16),
    Carve(u8),
    Fill { density: u8, material: NonZeroU16 },
}

impl Action {
    fn dependencies(&self) -> &[ColumnKind] {
        match self {
            Self::Place(_) | Self::Fill { .. } => {
                &[ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
            }
            Self::Remove(column) => std::slice::from_ref(column),
            Self::Paint(_) | Self::Carve(_) => &[ColumnKind::Natural],
        }
    }

    fn apply(
        self,
        pos: WorldPos,
        current: VoxelSample,
        content: &CompiledContent,
    ) -> Result<VoxelSample, EditError> {
        let mut updated = current;
        match self {
            Self::Place(target) => {
                if !target.empty_at(current) {
                    return Err(EditError::TargetOccupied {
                        pos,
                        column: target.column(),
                    });
                }
                match target {
                    EditContent::Natural(id) => updated.natural = NaturalSample::saturated(id),
                    EditContent::Block(id) => updated.block = id,
                    EditContent::Liquid(id) => updated.liquid = id,
                }
                return placement(pos, target.column(), updated, content);
            }
            Self::Remove(ColumnKind::Natural) if current.natural.is_inside() => {
                updated.natural = NaturalSample::AIR;
            }
            Self::Remove(ColumnKind::Natural) => {}
            Self::Remove(ColumnKind::Block) => updated.block = BlockId(0),
            Self::Remove(ColumnKind::Liquid) => updated.liquid = LiquidId(0),
            Self::Paint(material) => {
                updated.natural = NaturalSample::from_density(current.natural.density(), material);
            }
            Self::Carve(density) => {
                let density = current.natural.density().max(density);
                // 已在外部的格只会变得更远，内部材料参数在外部不会被采用。
                let material =
                    NonZeroU16::new(current.natural.material().0).unwrap_or(NonZeroU16::MIN);
                updated.natural = NaturalSample::from_density(density, material);
            }
            Self::Fill { density, material } => {
                let material = NonZeroU16::new(current.natural.material().0).unwrap_or(material);
                updated.natural =
                    NaturalSample::from_density(current.natural.density().min(density), material);
                if updated.natural.is_inside() && !current.natural.is_inside() {
                    return placement(pos, ColumnKind::Natural, updated, content);
                }
            }
        }
        Ok(updated)
    }
}

fn placement(
    pos: WorldPos,
    column: ColumnKind,
    mut updated: VoxelSample,
    content: &CompiledContent,
) -> Result<VoxelSample, EditError> {
    let checked = match content.validate(updated) {
        Err(ContentRuleError::BlockWithLiquid | ContentRuleError::NaturalWithLiquid)
            if column != ColumnKind::Liquid =>
        {
            updated.liquid = LiquidId(0);
            content.validate(updated)
        }
        result => result,
    };
    checked
        .map(|()| updated)
        .map_err(|reason| EditError::CoexistenceConflict { pos, reason })
}
