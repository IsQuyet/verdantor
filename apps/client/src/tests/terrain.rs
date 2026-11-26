//! 生命周期测试使用的固定阶面。生成任务交付预先校验的 Chunk，宿主仍按正常流程采用它们。

use std::{num::NonZeroU16, sync::Arc};

use content::{CompiledContent, ContentChunk, ContentRuleError};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, NaturalSample, VoxelSample};
use world_state::GenerationId;
use worldgen::{DensityBounds, Generator};

/// 阶面在 x=0 改变高度，两侧地表均穿过 y=0 的区块层。
pub(crate) struct StepTerrain {
    solid: ContentChunk,
    air: ContentChunk,
    surface: [ContentChunk; 2],
    rock: VoxelSample,
}

const LOW: i64 = 4;
const HIGH: i64 = 8;

fn height(x: i64) -> i64 {
    if x < 0 { LOW } else { HIGH }
}

fn sample(y: i64, height: i64, rock: VoxelSample) -> VoxelSample {
    if y < height { rock } else { VoxelSample::AIR }
}

impl StepTerrain {
    pub(crate) fn new(content: &Arc<CompiledContent>) -> Self {
        let material = content.natural_id("verdantor:rock").unwrap();
        let rock = VoxelSample {
            natural: NaturalSample::from_density(0, NonZeroU16::new(material.0).unwrap()),
            ..VoxelSample::AIR
        };
        let bind = |data| ContentChunk::new(Arc::clone(content), data).unwrap();
        Self {
            solid: bind(ChunkData::uniform(rock)),
            air: bind(ChunkData::uniform(VoxelSample::AIR)),
            surface: [LOW, HIGH].map(|level| {
                bind(ChunkData::from_fn(|index| {
                    sample(i64::from(index.coords()[1]), level, rock)
                }))
            }),
            rock,
        }
    }
}

impl Generator for StepTerrain {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        self.solid.content()
    }

    fn input_id(&self, space: SpaceId) -> GenerationId {
        let mut hash = blake3::Hasher::new();
        hash.update(b"verdantor.test.step-terrain\0");
        hash.update(&space.0.to_le_bytes());
        hash.update(&LOW.to_le_bytes());
        hash.update(&HIGH.to_le_bytes());
        hash.update(&self.content().id().bytes());
        GenerationId::from_hash(hash.finalize())
    }

    fn point(&self, pos: WorldPos) -> VoxelSample {
        sample(pos.coords[1], height(pos.coords[0]), self.rock)
    }

    fn bounds(&self, region: RegionId) -> DensityBounds {
        let [min_x, min_y, _] = region.min().coords;
        let [max_x, max_y, _] = region.max_inclusive().coords;
        DensityBounds {
            min: if min_y < height(max_x) { 0 } else { 255 },
            max: if max_y < height(min_x) { 0 } else { 255 },
        }
    }

    fn chunk(
        &self,
        key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        let [x, y, _] = key.coords();
        Ok(match y.cmp(&0) {
            std::cmp::Ordering::Less => &self.solid,
            std::cmp::Ordering::Equal => &self.surface[usize::from(height(x) == HIGH)],
            std::cmp::Ordering::Greater => &self.air,
        }
        .clone())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use space::CHUNK_EDGE_U8;

    use super::*;

    // 阶面两侧的边界、深层和高空都与 Chunk 交付及密度区间一致。
    #[test]
    fn step_samples_match_delivered_chunks_and_density_bounds() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base");
        let content =
            Arc::new(content_io::load_packs(&[path], content_io::LoadLimits::default()).unwrap());
        let terrain = StepTerrain::new(&content);
        for (x, y, solid) in [
            (-1, -1, true),
            (-1, LOW - 1, true),
            (-1, LOW, false),
            (0, HIGH - 1, true),
            (0, HIGH, false),
            (0, i64::from(CHUNK_EDGE_U8), false),
        ] {
            let point = WorldPos::new(SpaceId(1), [x, y, 0]);
            let key = ChunkKey::containing(point);
            let chunk = terrain.chunk(key, &mut ()).unwrap();
            let sample = terrain.point(point);
            let density = sample.natural.density();
            let bounds = terrain.bounds(key.into());
            assert_eq!(density, if solid { 0 } else { 255 });
            assert_eq!(sample, chunk.data().get(ChunkIndex::containing(point)));
            assert!((bounds.min..=bounds.max).contains(&density));
            assert!(Arc::ptr_eq(chunk.content(), &content));
        }
    }
}
