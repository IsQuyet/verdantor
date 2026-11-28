use std::{collections::HashMap, num::NonZeroU64};

use content::ContentChunk;
use rusqlite::{Connection, Transaction, TransactionBehavior, params};
use space::{ChunkKey, SpaceId};
use voxel::ChunkIndex;
use world_state::{
    BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch,
};

use crate::{
    BaselineProvider, StorageError,
    codec::{
        COLUMNS, Delta, Numbering, apply_columns, decode_history, encode_history, seal, unseal,
    },
    identity::Source,
};

use super::{Numbers, read_point, set_saved};

const ZSTD_LEVEL: i32 = 3;

struct RowState {
    versions: [u64; 3],
    changed: u64,
    baseline: [u8; 32],
    epoch: RunEpoch,
    history: BrickChanges,
    presence: u8,
}

const STATE_DOMAIN: &[u8] = b"Verdantor.WorldStorage.ChunkState.v2\0";

pub(super) fn update_schema(hash: &mut blake3::Hasher) {
    hash.update(STATE_DOMAIN);
}

fn presence_mask(present: [bool; 3]) -> u8 {
    u8::from(present[0]) | (u8::from(present[1]) << 1) | (u8::from(present[2]) << 2)
}

fn verify_presence(state: Option<&RowState>, actual: u8) -> Result<(), StorageError> {
    if actual != state.map_or(0, |row| row.presence) {
        return Err(StorageError::Invalid("差异列存在位图不匹配"));
    }
    Ok(())
}

pub(crate) fn load(
    tx: &Transaction<'_>,
    source: &Source,
    numbers: &Numbers,
    key: ChunkKey,
    generation: GenerationId,
    baseline: ContentChunk,
    observed: CommitPoint,
) -> Result<ChunkSnapshot, StorageError> {
    source.check(key, generation, &baseline)?;
    let state = state(tx, key)?;
    let mut columns = [None, None, None];
    let mut query = tx.prepare_cached("SELECT column_kind, record FROM chunk_delta WHERE space_id=?1 AND cx=?2 AND cy=?3 AND cz=?4 ORDER BY column_kind")?;
    let mut rows = query.query(key_params(key))?;
    while let Some(row) = rows.next()? {
        let index = usize::from(row.get::<_, u8>(0)?);
        let dest = columns
            .get_mut(index)
            .ok_or(StorageError::Invalid("未知差异列"))?;
        if dest.is_some() {
            return Err(StorageError::Invalid("重复差异列"));
        }
        let bytes = row.get_ref(1)?.as_blob().map_err(rusqlite::Error::from)?;
        *dest = Some(unseal(bytes)?);
    }
    let presence = presence_mask(columns.each_ref().map(Option::is_some));
    verify_presence(state.as_ref(), presence)?;
    let Some(state) = state else {
        return Ok(ChunkSnapshot::baseline(
            observed.run(),
            key,
            generation,
            baseline,
        ));
    };
    if state.changed > observed.seq().value() || state.epoch.value() > observed.run().epoch.value()
    {
        return Err(StorageError::Invalid("Chunk 状态越过水位"));
    }
    verify_baseline(numbers, key, &baseline, &state)?;
    let data = if presence == 0 {
        baseline
    } else {
        let data = apply_columns(
            baseline.data(),
            columns.each_ref().map(Option::as_deref),
            numbers,
        )?;
        ContentChunk::new(source.content.clone(), data)
            .map_err(|(index, source)| StorageError::Content { key, index, source })?
    };
    let seq = CommitSeq::new(state.changed);
    // 同世代恢复须保留逐槽位历史；冷启使用区域耐久切点作为新世代的共同锚点。
    let history = if state.epoch == observed.run().epoch {
        state.history
    } else {
        BrickChanges::uniform(seq)
    };
    Ok(ChunkSnapshot::new(
        key,
        generation,
        data,
        state
            .versions
            .map(|v| ColumnVersion::from_commit(CommitSeq::new(v))),
        CommitPoint::new(observed.run(), seq),
        history,
    )?)
}

pub(super) fn verify_existing(
    db: &Transaction<'_>,
    source: &Source,
    numbers: &Numbers,
    provider: &impl BaselineProvider,
    point: CommitPoint,
) -> Result<(), StorageError> {
    let mut stmt = db.prepare(
        "SELECT space_id,cx,cy,cz FROM chunk_state UNION SELECT space_id,cx,cy,cz FROM chunk_delta",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let id = SpaceId(row.get(0)?);
        let key = ChunkKey::new(id, [row.get(1)?, row.get(2)?, row.get(3)?])
            .map_err(|_| StorageError::Invalid("区域键越界"))?;
        load(
            db,
            source,
            numbers,
            key,
            source.generation(id)?,
            provider.baseline(key)?,
            point,
        )?;
    }
    Ok(())
}

fn key_params(key: ChunkKey) -> [i64; 4] {
    let [x, y, z] = key.coords();
    [i64::from(key.space().0), x, y, z]
}

fn state(db: &Connection, key: ChunkKey) -> Result<Option<RowState>, StorageError> {
    let mut stmt = db.prepare_cached("SELECT natural_version,block_version,liquid_version,changed,base_hash,history_epoch,brick_history,delta_presence,state_hash FROM chunk_state WHERE space_id=?1 AND cx=?2 AND cy=?3 AND cz=?4")?;
    let mut rows = stmt.query(key_params(key))?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let versions = [
        u64::from_le_bytes(row.get(0)?),
        u64::from_le_bytes(row.get(1)?),
        u64::from_le_bytes(row.get(2)?),
    ];
    let changed = u64::from_le_bytes(row.get(3)?);
    if changed == 0 || versions.iter().any(|&version| version > changed) {
        return Err(StorageError::Invalid("非法 Chunk 状态序号"));
    }
    let baseline = row.get(4)?;
    let epoch = NonZeroU64::new(u64::from_le_bytes(row.get(5)?))
        .map(RunEpoch::new)
        .ok_or(StorageError::Invalid("非法区块历史世代"))?;
    let history = row.get_ref(6)?.as_blob().map_err(rusqlite::Error::from)?;
    let presence = row.get::<_, u8>(7)?;
    if presence > 7
        || COLUMNS
            .into_iter()
            .any(|col| presence & (1 << col.index()) != 0 && versions[col.index()] == 0)
    {
        return Err(StorageError::Invalid("非法差异列存在位图或缺少发布版本"));
    }
    if row.get::<_, [u8; 32]>(8)?
        != state_hash(key, versions, changed, &baseline, epoch, presence, history)
    {
        return Err(StorageError::Invalid("Chunk 状态完整性摘要不匹配"));
    }
    Ok(Some(RowState {
        versions,
        changed,
        baseline,
        epoch,
        history: decode_history(history, changed)?,
        presence,
    }))
}

fn state_hash(
    key: ChunkKey,
    versions: [u64; 3],
    changed: u64,
    baseline: &[u8; 32],
    epoch: RunEpoch,
    presence: u8,
    history: &[u8],
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(STATE_DOMAIN);
    hash.update(&key.space().0.to_le_bytes());
    for coordinate in key.coords() {
        hash.update(&coordinate.to_le_bytes());
    }
    for version in versions {
        hash.update(&version.to_le_bytes());
    }
    hash.update(&changed.to_le_bytes());
    hash.update(baseline);
    hash.update(&epoch.value().to_le_bytes());
    hash.update(&[presence]);
    hash.update(history);
    *hash.finalize().as_bytes()
}

fn delta_presence(db: &Connection, key: ChunkKey) -> Result<u8, StorageError> {
    let mut stmt = db.prepare_cached(
        "SELECT column_kind FROM chunk_delta WHERE space_id=?1 AND cx=?2 AND cy=?3 AND cz=?4",
    )?;
    let mut rows = stmt.query(key_params(key))?;
    let mut presence = 0;
    while let Some(row) = rows.next()? {
        let column = row.get::<_, u8>(0)?;
        if column >= 3 {
            return Err(StorageError::Invalid("未知差异列"));
        }
        presence |= 1 << column;
    }
    Ok(presence)
}

fn baseline_hash(numbers: &Numbers, baseline: &ContentChunk) -> Result<[u8; 32], StorageError> {
    let mut hash = blake3::Hasher::new();
    hash.update(b"Verdantor.WorldStorage.ChunkBaseline.v1\0");
    let mut stream = [0_u8; 13 * voxel::BRICK_VOLUME];
    for (i, index) in ChunkIndex::all().enumerate() {
        let sample = baseline.data().get(index);
        let ids = [sample.natural.material().0, sample.block.0, sample.liquid.0];
        let offset = (i % voxel::BRICK_VOLUME) * 13;
        for (j, (column, id)) in COLUMNS.into_iter().zip(ids).enumerate() {
            let persistent = numbers
                .persistent(column, id)
                .ok_or(StorageError::Invalid("基线出现不可持久化编号"))?;
            stream[offset + 4 * j..offset + 4 * (j + 1)].copy_from_slice(&persistent.to_le_bytes());
        }
        stream[offset + 12] = sample.natural.density();
        if i % voxel::BRICK_VOLUME == voxel::BRICK_VOLUME - 1 {
            hash.update(&stream);
        }
    }
    Ok(*hash.finalize().as_bytes())
}

fn verify_baseline(
    numbers: &Numbers,
    key: ChunkKey,
    baseline: &ContentChunk,
    previous: &RowState,
) -> Result<(), StorageError> {
    if baseline_hash(numbers, baseline)? != previous.baseline {
        return Err(StorageError::SourceMismatch(key));
    }
    Ok(())
}

struct Prepared {
    key: ChunkKey,
    state: RowState,
    deltas: [DeltaWrite; 3],
}

enum DeltaWrite {
    Keep,
    Remove,
    Store(Vec<u8>),
}

#[derive(Clone, Copy)]
pub(crate) struct SaveCut {
    pub(crate) previous: CommitPoint,
    pub(crate) through: CommitPoint,
}

pub(crate) fn save_batch(
    db: &mut Connection,
    source: &Source,
    numbers: &Numbers,
    provider: &impl BaselineProvider,
    drafts: &HashMap<ChunkKey, &ChunkSnapshot>,
    cut: SaveCut,
    before_commit: impl FnOnce() -> Result<(), StorageError>,
) -> Result<(), StorageError> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let actual = read_point(&tx)?;
    if actual != cut.previous && actual != cut.through {
        return Err(StorageError::Invalid("保存切点与已知前缀不一致"));
    }
    for snapshot in drafts.values() {
        let row = prepare(&tx, source, numbers, provider, snapshot)?;
        write_row(&tx, row)?;
    }
    set_saved(&tx, cut.through)?;
    before_commit()?;
    tx.commit()?;
    Ok(())
}

fn prepare(
    db: &Connection,
    source: &Source,
    numbers: &Numbers,
    provider: &impl BaselineProvider,
    snapshot: &ChunkSnapshot,
) -> Result<Prepared, StorageError> {
    let key = snapshot.key();
    let baseline = provider.baseline(key)?;
    source.check(key, snapshot.generation(), &baseline)?;
    if snapshot.data().content().id() != source.content.id() {
        return Err(StorageError::SourceMismatch(key));
    }
    let previous = state(db, key)?;
    let previous_presence = delta_presence(db, key)?;
    verify_presence(previous.as_ref(), previous_presence)?;
    let fingerprint = baseline_hash(numbers, &baseline)?;
    if previous.as_ref().is_some_and(|prior| {
        prior.baseline != fingerprint
            || prior.changed > snapshot.changed_at().seq().value()
            || prior.epoch.value() > snapshot.changed_at().run().epoch.value()
    }) {
        return Err(StorageError::SourceMismatch(key));
    }
    let delta = Delta::between(baseline.data(), snapshot.data().data());
    let versions = snapshot.column_versions().map(ColumnVersion::value);
    let presence = presence_mask(delta.masks.map(|mask| mask != 0));
    let mut deltas = std::array::from_fn(|_| DeltaWrite::Keep);
    for column in COLUMNS {
        let i = column.index();
        let old = previous.as_ref().map_or(0, |s| s.versions[i]);
        let bit = 1 << i;
        if old == versions[i] && (previous_presence ^ presence) & bit != 0 {
            return Err(StorageError::Invalid("差异列存在状态变化但发布版本未变化"));
        }
        if presence & bit == 0 {
            // 覆盖行只保存载荷差异；列发布版本和历史在状态行原样保留。
            if previous_presence & bit != 0 {
                deltas[i] = DeltaWrite::Remove;
            }
        } else {
            if versions[i] == 0 {
                return Err(StorageError::Invalid("非基线列缺少发布版本"));
            }
            if old != versions[i] {
                let bytes = delta
                    .column(column, numbers)?
                    .ok_or(StorageError::Invalid("缺少覆盖列"))?;
                deltas[i] = DeltaWrite::Store(seal(&bytes, ZSTD_LEVEL)?);
            }
        }
    }
    Ok(Prepared {
        key,
        state: RowState {
            versions,
            changed: snapshot.changed_at().seq().value(),
            baseline: fingerprint,
            epoch: snapshot.changed_at().run().epoch,
            history: snapshot.brick_changes().clone(),
            presence,
        },
        deltas,
    })
}

fn write_row(tx: &Transaction<'_>, row: Prepared) -> Result<(), StorageError> {
    let [space, cx, cy, cz] = key_params(row.key);
    let state = row.state;
    let [natural, block, liquid] = state.versions.map(u64::to_le_bytes);
    let history = encode_history(&state.history);
    let digest = state_hash(
        row.key,
        state.versions,
        state.changed,
        &state.baseline,
        state.epoch,
        state.presence,
        &history,
    );
    tx.prepare_cached("INSERT INTO chunk_state (space_id,cx,cy,cz,natural_version,block_version,liquid_version,changed,base_hash,history_epoch,brick_history,delta_presence,state_hash) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
        ON CONFLICT(space_id,cx,cy,cz) DO UPDATE SET natural_version=excluded.natural_version,block_version=excluded.block_version,liquid_version=excluded.liquid_version,changed=excluded.changed,history_epoch=excluded.history_epoch,brick_history=excluded.brick_history,delta_presence=excluded.delta_presence,state_hash=excluded.state_hash")?
        .execute(params![space,cx,cy,cz,natural,block,liquid,state.changed.to_le_bytes(),state.baseline,state.epoch.value().to_le_bytes(),history,state.presence,digest])?;
    for (i, change) in (0_u8..).zip(row.deltas) {
        match change {
            DeltaWrite::Keep => {}
            DeltaWrite::Remove => {
                tx.prepare_cached("DELETE FROM chunk_delta WHERE space_id=?1 AND cx=?2 AND cy=?3 AND cz=?4 AND column_kind=?5")?.execute(params![space,cx,cy,cz,i])?;
            }
            DeltaWrite::Store(bytes) => {
                tx.prepare_cached("INSERT INTO chunk_delta VALUES (?1,?2,?3,?4,?5,?6) ON CONFLICT(space_id,cx,cy,cz,column_kind) DO UPDATE SET record=excluded.record")?.execute(params![space,cx,cy,cz,i,bytes])?;
            }
        }
    }
    Ok(())
}
