use content::ContentChunk;
use space::{BRICK_LEVEL, CHUNK_LEVEL};
use voxel::{
    BRICK_VOLUME, BrickIndex, BrickPosition, BrickView, ColumnId, NaturalBrick, NaturalSample,
    PaletteBrick,
};

use crate::ChunkContentId;

const DOMAIN: &[u8] = b"Verdantor.ChunkContentId\0";
// 规范字段、解释绑定或遍历规则变化时提升此版本，不受内存编码调整影响。
const VERSION: u32 = 1;

pub(crate) fn chunk_content_id(chunk: &ContentChunk) -> ChunkContentId {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DOMAIN);
    hasher.update(&VERSION.to_le_bytes());
    hasher.update(&chunk.content().id().bytes());
    hasher.update(&[CHUNK_LEVEL, BRICK_LEVEL]);

    let data = chunk.data();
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

fn hash_natural(hasher: &mut blake3::Hasher, brick: &BrickView<'_, NaturalSample, NaturalBrick>) {
    let mut bytes = [0; 3 * BRICK_VOLUME];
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
    let mut bytes = [0; 2 * BRICK_VOLUME];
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
}
