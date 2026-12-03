use std::{collections::BTreeMap, num::NonZeroU64, sync::Arc};

use content::CompiledContent;
use rusqlite::{Connection, Transaction, TransactionBehavior, params};
use space::SpaceId;
use world_state::{
    CommitPoint, CommitSeq, GenerationId, RunEpoch, SavedWatermark, WorldId, WorldRun,
};

use crate::{
    BaselineProvider, GeneratorSpec, NewWorld, SavedSpace, StorageError,
    identity::{Source, generation_from_bytes, world_generation},
    limits::MAX_SPACES,
};

use super::{Numbers, connection::create_schema, numbering, region};

/// 当前世界存档格式版本；打开其他版本时直接拒绝。
pub const FORMAT_VERSION: i64 = 2;

fn format_fingerprint() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"Verdantor.WorldStore.Format\0");
    hash.update(&FORMAT_VERSION.to_le_bytes());
    hash.update(include_bytes!("schema.sql"));
    storage_codec::update_schema(&mut hash);
    region::update_schema(&mut hash);
    *hash.finalize().as_bytes()
}

struct Meta {
    point: CommitPoint,
    generator: GeneratorSpec,
    generation: GenerationId,
    content: [u8; 32],
}

type GenerationTable = BTreeMap<u32, GenerationId>;

pub(crate) fn initialize<P: BaselineProvider>(
    db: &mut Connection,
    fresh: bool,
    creation: Option<NewWorld>,
    content: Arc<CompiledContent>,
    bind: impl FnOnce(&GeneratorSpec, &[SavedSpace], &Arc<CompiledContent>) -> Result<P, StorageError>,
) -> Result<(SavedWatermark, Source, Numbers, P), StorageError> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let (world, epoch, seq, generator, spaces, previous) = if fresh {
        let NewWorld {
            id,
            generator,
            mut spaces,
        } = creation.ok_or(StorageError::MissingCreation)?;
        spaces.sort_by_key(|space| space.id.0);
        validate_spaces(&spaces)?;
        create_schema(&tx)?;
        (
            id,
            RunEpoch::FIRST,
            CommitSeq::BASELINE,
            generator,
            spaces,
            None,
        )
    } else {
        let (meta, spaces, old_generations) = read_metadata(&tx)?;
        let point = meta.point;
        if creation.is_some_and(|expected| expected.id != point.run().world) {
            return Err(StorageError::WorldMismatch);
        }
        (
            point.run().world,
            point.run().epoch.next()?,
            point.seq(),
            meta.generator,
            spaces,
            Some((meta.content, old_generations)),
        )
    };
    let provider = bind(&generator, &spaces, &content)?;
    let generations = spaces
        .iter()
        .map(|space| Ok((space.id.0, provider.generation(space.id)?)))
        .collect::<Result<GenerationTable, StorageError>>()?;
    let source = Source {
        generator,
        spaces,
        generations,
        content,
    };
    let numbers = numbering::reconcile(&tx, &source.content)?;
    let run = WorldRun { world, epoch };
    let point = CommitPoint::new(run, seq);
    if let Some((old_content, old_generations)) = previous {
        if old_content == source.content.id().bytes() {
            if old_generations != source.generations {
                return Err(StorageError::Invalid(
                    "同一生成规格和内容无法重建已登记生成身份",
                ));
            }
        } else {
            region::verify_existing(&tx, &source, &numbers, &provider, point)?;
        }
    }
    write_metadata(&tx, point, &source)?;
    tx.commit()?;
    Ok((
        SavedWatermark::from_confirmed(point),
        source,
        numbers,
        provider,
    ))
}

fn validate_spaces(spaces: &[SavedSpace]) -> Result<(), StorageError> {
    if spaces.is_empty()
        || spaces.len() > MAX_SPACES
        || spaces.windows(2).any(|pair| pair[0].id == pair[1].id)
    {
        return Err(StorageError::Invalid("空间清单为空、重复或超限"));
    }
    Ok(())
}

fn read_metadata(
    tx: &Transaction<'_>,
) -> Result<(Meta, Vec<SavedSpace>, GenerationTable), StorageError> {
    let found = tx.query_row(
        "SELECT format_version FROM meta WHERE singleton=1",
        [],
        |r| r.get(0),
    )?;
    if found != FORMAT_VERSION {
        return Err(StorageError::UnsupportedVersion { found });
    }
    let mut statement = tx.prepare("SELECT world_id, run_epoch, saved, generator_format, generator_spec, generation_id, content_id, format_fingerprint FROM meta WHERE singleton=1")?;
    let mut rows = statement.query([])?;
    let row = rows
        .next()?
        .ok_or(StorageError::Invalid("缺少世界元数据"))?;
    if row.get::<_, [u8; 32]>(7)? != format_fingerprint() {
        return Err(StorageError::Invalid("存档格式模式指纹不匹配"));
    }
    let meta = Meta {
        point: point_from_row(row)?,
        generator: GeneratorSpec::new(row.get::<_, String>(3)?, row.get::<_, Vec<u8>>(4)?)?,
        generation: generation_from_bytes(row.get(5)?),
        content: row.get(6)?,
    };
    let mut statement = tx.prepare("SELECT space_id, generator_format, generator_spec, generation_id FROM spaces ORDER BY space_id LIMIT ?1")?;
    let max = u32::try_from(MAX_SPACES + 1).map_err(|_| StorageError::Invalid("空间上限"))?;
    let mut rows = statement.query([max])?;
    let mut spaces = Vec::new();
    let mut generations = BTreeMap::new();
    while let Some(row) = rows.next()? {
        let id = row.get::<_, u32>(0)?;
        let spec = GeneratorSpec::new(row.get::<_, String>(1)?, row.get::<_, Vec<u8>>(2)?)?;
        spaces.push(SavedSpace {
            id: SpaceId(id),
            spec,
        });
        generations.insert(id, generation_from_bytes(row.get(3)?));
    }
    validate_spaces(&spaces)?;
    if world_generation(&spaces, &generations, &meta.generator)? != meta.generation {
        return Err(StorageError::Invalid("世界生成身份摘要不匹配"));
    }
    Ok((meta, spaces, generations))
}

fn write_metadata(
    tx: &Transaction<'_>,
    point: CommitPoint,
    source: &Source,
) -> Result<(), StorageError> {
    let run = point.run();
    let generation = world_generation(&source.spaces, &source.generations, &source.generator)?;
    tx.execute(
        "INSERT INTO meta (singleton,format_version,format_fingerprint,world_id,generator_format,generator_spec,generation_id,content_id,run_epoch,saved) VALUES (1,?1,?2,?3,?4,?5,?6,?7,?8,?9)
         ON CONFLICT(singleton) DO UPDATE SET generation_id=excluded.generation_id, content_id=excluded.content_id, run_epoch=excluded.run_epoch",
        params![FORMAT_VERSION, format_fingerprint(), run.world.uuid().as_bytes(), source.generator.format(), source.generator.bytes(), generation.bytes(), source.content.id().bytes(), run.epoch.value().to_le_bytes(), point.seq().value().to_le_bytes()],
    )?;
    let mut stmt = tx.prepare("INSERT INTO spaces VALUES (?1,?2,?3,?4) ON CONFLICT(space_id) DO UPDATE SET generation_id=excluded.generation_id")?;
    for space in &source.spaces {
        stmt.execute(params![
            space.id.0,
            space.spec.format(),
            space.spec.bytes(),
            source.generation(space.id)?.bytes()
        ])?;
    }
    Ok(())
}

pub(crate) fn read_point(tx: &Transaction<'_>) -> Result<CommitPoint, StorageError> {
    let mut statement =
        tx.prepare_cached("SELECT world_id,run_epoch,saved FROM meta WHERE singleton=1")?;
    let mut rows = statement.query([])?;
    point_from_row(
        rows.next()?
            .ok_or(StorageError::Invalid("缺少世界元数据"))?,
    )
}

fn point_from_row(row: &rusqlite::Row<'_>) -> Result<CommitPoint, StorageError> {
    let world = WorldId::new(uuid::Uuid::from_bytes(row.get(0)?));
    let epoch = NonZeroU64::new(u64::from_le_bytes(row.get(1)?))
        .ok_or(StorageError::Invalid("运行世代为零"))?;
    let seq = CommitSeq::new(u64::from_le_bytes(row.get(2)?));
    Ok(CommitPoint::new(
        WorldRun {
            world,
            epoch: RunEpoch::new(epoch),
        },
        seq,
    ))
}

pub(crate) fn set_saved(tx: &Transaction<'_>, point: CommitPoint) -> Result<(), StorageError> {
    // 重试时水位可能已因未知结果的提交而可读；实际变更一页，强制 FULL 提交履行刷新。
    let count = tx.execute("UPDATE meta SET saved=?1, sync_marker=1-sync_marker WHERE singleton=1 AND run_epoch=?2 AND world_id=?3",
        params![point.seq().value().to_le_bytes(), point.run().epoch.value().to_le_bytes(), point.run().world.uuid().as_bytes()])?;
    if count != 1 {
        return Err(StorageError::WorldMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // 数据库模式和按列编码的声明共同绑定到当前的格式指纹。
    #[test]
    fn schema_fingerprint_is_frozen() {
        assert_eq!(
            blake3::Hash::from_bytes(format_fingerprint())
                .to_hex()
                .as_str(),
            "2217ba8834d011ff1194ac94c64f32d7fe99a4f122c2ef3576fd040da1a37868"
        );
    }
}
