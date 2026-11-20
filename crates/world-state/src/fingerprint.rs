use content::{CompiledContent, ContentChunk};
use space::ChunkKey;
use space::{BRICK_LEVEL, CHUNK_LEVEL};
use std::mem::size_of;
use voxel::{
    BRICK_VOLUME, BrickIndex, BrickPosition, BrickView, ColumnId, ColumnKind, NaturalBrick,
    NaturalSample, PaletteBrick,
};

use crate::{
    BrickChanges, ChunkContentId, ChunkRevisionId, ColumnVersion, CommitPoint, GenerationId,
};

const DOMAIN: &[u8] = b"Verdantor.ChunkContentId\0";
// 规范字段、解释绑定或遍历规则变化时提升此版本，不受内存编码调整影响。
const VERSION: u32 = 1;
const NATURAL_BUFFER_BYTES: usize = 3 * BRICK_VOLUME;
const ID_BUFFER_BYTES: usize = 2 * BRICK_VOLUME;

pub(crate) fn planning_extra_bytes() -> usize {
    size_of::<blake3::Hasher>() + NATURAL_BUFFER_BYTES
}

pub(crate) fn validation_work_bytes() -> usize {
    planning_extra_bytes()
}

#[cfg(test)]
thread_local! {
    static CONTENT_FINGERPRINT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_content_fingerprint_calls() {
    CONTENT_FINGERPRINT_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub(crate) fn content_fingerprint_calls() -> usize {
    CONTENT_FINGERPRINT_CALLS.with(std::cell::Cell::get)
}

pub(crate) fn chunk_content_id(chunk: &ContentChunk) -> ChunkContentId {
    chunk_content_id_parts(chunk.content(), chunk.data())
}

pub(crate) fn chunk_content_id_parts(
    content: &CompiledContent,
    data: &voxel::ChunkData,
) -> ChunkContentId {
    #[cfg(test)]
    CONTENT_FINGERPRINT_CALLS.with(|calls| calls.set(calls.get() + 1));

    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN);
    hasher.update(&VERSION.to_le_bytes());
    hasher.update(&content.id().bytes());
    hasher.update(&[CHUNK_LEVEL, BRICK_LEVEL]);

    hasher.update(&[0]);
    for position in BrickPosition::all() {
        hash_natural(&mut hasher, &data.natural_brick(position));
    }
    hasher.update(&[1]);
    for position in BrickPosition::all() {
        hash_ids(&mut hasher, &data.block_brick(position));
    }
    hasher.update(&[2]);
    for position in BrickPosition::all() {
        hash_ids(&mut hasher, &data.liquid_brick(position));
    }
    ChunkContentId::from_hash(hasher.finalize())
}

const REVISION_DOMAIN: &[u8] = b"Verdantor.ChunkRevisionId\0";
// 元数据字段、历史遍历或内容身份绑定规则变化时提升此版本。
const REVISION_VERSION: u32 = 1;

pub(crate) fn chunk_revision_id(
    key: ChunkKey,
    generation: GenerationId,
    changed: CommitPoint,
    columns: [ColumnVersion; 3],
    bricks: &BrickChanges,
    content_id: ChunkContentId,
) -> ChunkRevisionId {
    let mut hasher = blake3::Hasher::new();
    hasher.update(REVISION_DOMAIN);
    hasher.update(&REVISION_VERSION.to_le_bytes());
    hasher.update(&key.space().0.to_le_bytes());
    for coordinate in key.coords() {
        hasher.update(&coordinate.to_le_bytes());
    }
    hasher.update(changed.run().world.uuid().as_bytes());
    hasher.update(&changed.run().epoch.value().to_le_bytes());
    hasher.update(&generation.bytes());
    hasher.update(&changed.seq().value().to_le_bytes());
    for column in columns {
        hasher.update(&column.value().to_le_bytes());
    }
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        for position in BrickPosition::all() {
            hasher.update(&bricks.at(column, position).value().to_le_bytes());
        }
    }
    hasher.update(&content_id.bytes());
    ChunkRevisionId::from_hash(hasher.finalize())
}

fn hash_natural(hasher: &mut blake3::Hasher, brick: &BrickView<'_, NaturalSample, NaturalBrick>) {
    let mut bytes = [0; NATURAL_BUFFER_BYTES];
    for (encoded, index) in bytes.chunks_exact_mut(3).zip(BrickIndex::all()) {
        let sample = match brick {
            BrickView::Uniform(value) => *value,
            BrickView::Mixed(brick) => brick.get(index),
        };
        encoded[..2].copy_from_slice(&sample.material().0.to_le_bytes());
        encoded[2] = sample.density();
    }
    hasher.update(&bytes);
}

fn hash_ids<Id: ColumnId>(
    hasher: &mut blake3::Hasher,
    brick: &BrickView<'_, Id, PaletteBrick<Id>>,
) {
    let mut bytes = [0; ID_BUFFER_BYTES];
    for (encoded, index) in bytes.chunks_exact_mut(2).zip(BrickIndex::all()) {
        let id = match brick {
            BrickView::Uniform(value) => *value,
            BrickView::Mixed(brick) => brick.get(index),
        };
        encoded.copy_from_slice(&id.raw().to_le_bytes());
    }
    hasher.update(&bytes);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use content::{ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
    use space::{BRICK_LEVEL, CHUNK_LEVEL};
    use voxel::{BlockId, ChunkData, LiquidId, NaturalId, NaturalSample, VoxelSample};

    use super::{DOMAIN, VERSION, chunk_content_id};
    use crate::{
        BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch,
        WorldId, WorldRun,
    };

    fn sample_at(coords: [u8; 3]) -> VoxelSample {
        let [x, y, z] = coords.map(u16::from);
        // 三轴分类与密度均不对称，轴顺序颠倒不能得到相同测试载荷。
        let density = u8::try_from((x + 2 * y + 3 * z) % 128).unwrap();
        match (x + 3 * y + 7 * z) % 5 {
            0 => VoxelSample {
                natural: NaturalSample::new(NaturalId(1), density).unwrap(),
                ..VoxelSample::AIR
            },
            1 => VoxelSample {
                block: BlockId(1),
                ..VoxelSample::AIR
            },
            2 => VoxelSample {
                liquid: LiquidId(1 + (x ^ y ^ z) % 3),
                ..VoxelSample::AIR
            },
            _ => VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 128 + density).unwrap(),
                ..VoxelSample::AIR
            },
        }
    }

    // 坐标 oracle 不复用生产索引遍历与分段编码，独立固定域、上下文和完整三列字节顺序。
    #[test]
    fn canonical_stream_matches_an_independent_coordinate_oracle() {
        let source = PackSource::parse(
            &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#),
            r#"[
                {"operation":"define","id":"test:rock","definition":{"kind":"natural"}},
                {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[1,2,3,255]}}},
                {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
                {"operation":"define","id":"test:cube","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}},
                {"operation":"define","id":"test:water","definition":{"kind":"liquid","max_level":2}}
            ]"#,
        )
        .unwrap();
        let chunk = ContentChunk::new(
            Arc::new(compile(&[source]).unwrap()),
            ChunkData::from_fn(|index| sample_at(index.coords())),
        )
        .unwrap();
        let mut stream = Vec::new();
        stream.extend_from_slice(DOMAIN);
        stream.extend_from_slice(&VERSION.to_le_bytes());
        stream.extend_from_slice(&chunk.content().id().bytes());
        stream.extend_from_slice(&[CHUNK_LEVEL, BRICK_LEVEL]);
        let brick_edge = 1_u8 << BRICK_LEVEL;
        let bricks_per_axis = 1_u8 << (CHUNK_LEVEL - BRICK_LEVEL);
        for column in 0_u8..3 {
            stream.push(column);
            for brick_z in 0..bricks_per_axis {
                for brick_y in 0..bricks_per_axis {
                    for brick_x in 0..bricks_per_axis {
                        for z in 0..brick_edge {
                            for y in 0..brick_edge {
                                for x in 0..brick_edge {
                                    let sample = sample_at([
                                        brick_x * brick_edge + x,
                                        brick_y * brick_edge + y,
                                        brick_z * brick_edge + z,
                                    ]);
                                    let id = match column {
                                        0 => sample.natural.material().0,
                                        1 => sample.block.0,
                                        2 => sample.liquid.0,
                                        _ => unreachable!("三列范围"),
                                    };
                                    stream.extend_from_slice(&id.to_le_bytes());
                                    if column == 0 {
                                        stream.push(sample.natural.density());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            chunk_content_id(&chunk).bytes(),
            *blake3::hash(&stream).as_bytes()
        );
    }

    // 独立字节流固定版本域、字段宽度与顺序，并用坐标公式验证完整历史遍历。
    #[test]
    fn revision_stream_matches_an_independent_metadata_and_coordinate_oracle() {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(0x1234_5678_90ab_cdef)),
            epoch: RunEpoch::new(std::num::NonZeroU64::new(0x0807_0605_0403_0201).unwrap()),
        };
        let key = space::ChunkKey::new(space::SpaceId(0x1234_5678), [-23, 41, -59]).unwrap();
        let generation = GenerationId::from_hash(blake3::hash(b"revision generator"));
        let columns = [3, 7, 11].map(|value| ColumnVersion::from_commit(CommitSeq::new(value)));
        let bricks = BrickChanges::BASELINE
            .advanced(CommitSeq::new(2), [1, 1 << 17, 1 << 63])
            .unwrap()
            .advanced(CommitSeq::new(5), [1 << 37, 1 << 17, 1 << 49])
            .unwrap();
        let snapshot = ChunkSnapshot::new(
            key,
            generation,
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
            columns,
            CommitPoint::new(run, CommitSeq::new(13)),
            bricks,
        )
        .unwrap();
        let mut stream = Vec::new();
        stream.extend_from_slice(b"Verdantor.ChunkRevisionId\0");
        stream.extend_from_slice(&1_u32.to_le_bytes());
        stream.extend_from_slice(&0x1234_5678_u32.to_le_bytes());
        for coordinate in [-23_i64, 41, -59] {
            stream.extend_from_slice(&coordinate.to_le_bytes());
        }
        stream.extend_from_slice(uuid::Uuid::from_u128(0x1234_5678_90ab_cdef).as_bytes());
        stream.extend_from_slice(&0x0807_0605_0403_0201_u64.to_le_bytes());
        stream.extend_from_slice(&generation.bytes());
        stream.extend_from_slice(&13_u64.to_le_bytes());
        for version in [3_u64, 7, 11] {
            stream.extend_from_slice(&version.to_le_bytes());
        }
        let edge = 1_u8 << (CHUNK_LEVEL - BRICK_LEVEL);
        for column in 0..3 {
            for z in 0..edge {
                for y in 0..edge {
                    for x in 0..edge {
                        let position = usize::from(x)
                            + usize::from(edge)
                                * (usize::from(y) + usize::from(edge) * usize::from(z));
                        let sequence: u64 = match (column, position) {
                            (0, 37) | (1, 17) | (2, 49) => 5,
                            (0, 0) | (2, 63) => 2,
                            _ => 0,
                        };
                        stream.extend_from_slice(&sequence.to_le_bytes());
                    }
                }
            }
        }
        stream.extend_from_slice(&snapshot.content_id().bytes());
        assert_eq!(
            snapshot.revision_id().bytes(),
            *blake3::hash(&stream).as_bytes()
        );
    }
}
