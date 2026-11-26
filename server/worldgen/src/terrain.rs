use std::{num::NonZeroU16, sync::Arc};

use content::{
    CompiledContent, ContentChunk, ContentRuleError, LiquidForm, LiquidState, StableName,
};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, LiquidId, NaturalSample, VoxelSample};

use world_state::GenerationId;

use crate::{DensityBounds, Generator, MissingContent, noise};

const GENERATOR_VERSION: u32 = 1;

const HEIGHT_DOMAIN: u64 = 0x4845_4947_4854;

const HEIGHT_DENOMINATOR: u16 = 16;

const CAVE_DOMAIN: u64 = 0x4341_5645;

const CAVE_LEVEL: u8 = 5;

#[derive(Clone, Copy)]
struct HeightLayer {
    level: u8,
    numerator: u16,
}

const HEIGHT_LAYERS: [HeightLayer; 3] = [
    HeightLayer {
        level: 9,
        numerator: 16,
    },
    HeightLayer {
        level: 7,
        numerator: 4,
    },
    HeightLayer {
        level: 5,
        numerator: 1,
    },
];

const _: () = {
    assert!(CAVE_LEVEL >= space::CHUNK_LEVEL && CAVE_LEVEL <= 63);
    let mut index = 0;
    while index < HEIGHT_LAYERS.len() {
        assert!(
            HEIGHT_LAYERS[index].level >= space::CHUNK_LEVEL && HEIGHT_LAYERS[index].level <= 63
        );
        index += 1;
    }
};

/// 基础地形参数，所有值都参与生成输入身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainParameters {
    /// 无状态噪声的世界种子。
    pub seed: u64,
    /// 地形基准面的精确格坐标，不先转为浮点。
    pub base_height: i64,
    /// 海面的物理格高度，最低角在此高度以下的外部格填入水源。
    pub sea_level: i64,
    /// 主高度层的振幅，单位为格。
    pub relief: u16,
    /// 是否在基准面下的有限地层生成洞穴。
    pub caves: bool,
}

impl Default for TerrainParameters {
    fn default() -> Self {
        Self {
            seed: 0,
            base_height: 0,
            sea_level: 0,
            relief: 32,
            caves: true,
        }
    }
}

/// 生成器使用的稳定内容绑定，不依赖内容表的当前编号位置。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerrainBindings {
    /// 深层岩石自然材料。
    pub rock: String,
    /// 表层土壤自然材料。
    pub soil: String,
    /// 海面附近的表层沙材料。
    pub sand: String,
    /// 水体类型，使用其中的无限源形态。
    pub water: String,
}

impl Default for TerrainBindings {
    fn default() -> Self {
        Self {
            rock: "verdantor:rock".into(),
            soil: "verdantor:soil".into(),
            sand: "verdantor:sand".into(),
            water: "verdantor:water".into(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HeightColumn {
    height: f64,
    normalizer: f64,
}

/// 可由生成任务复用的临时工作内存，不保存跨输入的权威结果。
#[derive(Debug, Default)]
pub struct Scratch {
    columns: Vec<HeightColumn>,
}

impl Scratch {
    /// 当前已分配的工作缓冲字节数，不包括返回的 Chunk。
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.columns.capacity() * size_of::<HeightColumn>()
    }
}

#[derive(Debug, Clone, Copy)]
struct Palette {
    rock: NonZeroU16,
    soil: NonZeroU16,
    sand: NonZeroU16,
    water: LiquidId,
}

/// 自有整数格点梯度噪声的基础生成器。
///
/// 高度场与有限地层中的洞穴共同定义自然场，表面附近按梯度归一化。
/// 海面以下的自然外部格填入无限源，暂不凭空生成河网或瀑布。
#[derive(Debug)]
pub struct TerrainGenerator {
    content: Arc<CompiledContent>,
    parameters: TerrainParameters,
    palette: Palette,
}

impl TerrainGenerator {
    /// 与生成输入身份绑定的算法规格版本，供持久化生成规格直接复用。
    pub const SPEC_VERSION: u32 = GENERATOR_VERSION;

    /// 解析稳定内容绑定，之后所有点与 Chunk 都使用这一份解释上下文。
    ///
    /// # Errors
    ///
    /// 绑定缺失、类别不匹配或水源状态不存在时返回稳定内容身份。
    pub fn new(
        content: Arc<CompiledContent>,
        parameters: TerrainParameters,
        bindings: &TerrainBindings,
    ) -> Result<Self, MissingContent> {
        let natural = |name: &String| {
            content
                .natural_id(name)
                .and_then(|id| NonZeroU16::new(id.0))
                .ok_or_else(|| MissingContent(name.clone()))
        };
        let kind = StableName::new(bindings.water.clone())
            .map_err(|_| MissingContent(bindings.water.clone()))?;
        let palette = Palette {
            rock: natural(&bindings.rock)?,
            soil: natural(&bindings.soil)?,
            sand: natural(&bindings.sand)?,
            water: content
                .liquid_id(&LiquidState {
                    kind,
                    form: LiquidForm::Source,
                })
                .ok_or_else(|| MissingContent(bindings.water.clone()))?,
        };
        Ok(Self {
            content,
            parameters,
            palette,
        })
    }

    fn height(&self, mut pos: WorldPos) -> HeightColumn {
        pos.coords[1] = 0;
        self.combine_height((0_u64..).zip(HEIGHT_LAYERS).map(|(layer, spec)| {
            noise::sample(self.parameters.seed, HEIGHT_DOMAIN + layer, spec.level, pos)
        }))
    }

    fn combine_height(
        &self,
        samples: impl IntoIterator<Item = noise::NoiseSample>,
    ) -> HeightColumn {
        let mut height = 0.0;
        let mut gradient = [0.0; 2];
        for (spec, sample) in HEIGHT_LAYERS.into_iter().zip(samples) {
            let amplitude = f64::from(self.parameters.relief) * f64::from(spec.numerator)
                / f64::from(HEIGHT_DENOMINATOR);
            height += sample.value * amplitude;
            gradient[0] += sample.gradient[0] * amplitude;
            gradient[1] += sample.gradient[2] * amplitude;
        }
        HeightColumn {
            height,
            normalizer: (1.0 + gradient[0] * gradient[0] + gradient[1] * gradient[1]).sqrt(),
        }
    }

    fn point_with_height(
        &self,
        pos: WorldPos,
        column: HeightColumn,
        sample_cave: impl FnOnce() -> noise::NoiseSample,
    ) -> VoxelSample {
        let relative =
            i128::from(pos.coords[1]) * 2 + 1 - i128::from(self.parameters.base_height) * 2;
        let terrain = (local_delta(relative) - column.height) / column.normalizer;
        let mut distance = terrain;
        if self.parameters.caves && (-260..=-12).contains(&relative) {
            let sample = sample_cave();
            let norm = sample
                .gradient
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt()
                .max(1.0 / 64.0);
            let carve = (0.08 - sample.value.abs()) / norm;
            let depth = local_delta(relative);
            distance = distance.max(carve.min(depth + 128.0).min(-8.0 - depth));
        }
        let density = encode(distance);
        let inside_material = if -terrain >= 3.0 {
            self.palette.rock
        } else if i128::from(pos.coords[1]) - i128::from(self.parameters.sea_level) < 2 {
            self.palette.sand
        } else {
            self.palette.soil
        };
        let natural = NaturalSample::from_density(density, inside_material);
        let liquid = if !natural.is_inside() && pos.coords[1] < self.parameters.sea_level {
            self.palette.water
        } else {
            LiquidId(0)
        };
        VoxelSample {
            natural,
            liquid,
            ..VoxelSample::AIR
        }
    }

    fn height_margin(&self) -> i128 {
        let numerator: i128 = HEIGHT_LAYERS
            .iter()
            .map(|spec| i128::from(spec.numerator))
            .sum();
        let denominator = i128::from(HEIGHT_DENOMINATOR);
        (i128::from(self.parameters.relief) * numerator + denominator - 1) / denominator
    }

    fn max_normalizer(&self) -> i128 {
        // 每个噪声轴导数 <= 4.25/S，按实际层声明求和后统一向外取整。
        let level = HEIGHT_LAYERS
            .iter()
            .map(|spec| spec.level)
            .max()
            .unwrap_or(0);
        let numerator: i128 = HEIGHT_LAYERS
            .iter()
            .map(|spec| i128::from(spec.numerator) << (level - spec.level))
            .sum();
        let (bound_numerator, bound_denominator) = noise::MAX_AXIS_DERIVATIVE;
        let denominator =
            i128::from(bound_denominator) * i128::from(HEIGHT_DENOMINATOR) * (1_i128 << level);
        let gradient =
            (i128::from(bound_numerator) * i128::from(self.parameters.relief) * numerator
                + denominator
                - 1)
                / denominator;
        1 + 2 * gradient
    }
}

impl Generator for TerrainGenerator {
    type Scratch = Scratch;

    fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    fn input_id(&self, space: SpaceId) -> GenerationId {
        let mut hash = blake3::Hasher::new();
        hash.update(b"verdantor.terrain\0");
        hash.update(&GENERATOR_VERSION.to_le_bytes());
        hash.update(&space.0.to_le_bytes());
        hash.update(&self.parameters.seed.to_le_bytes());
        hash.update(&self.parameters.base_height.to_le_bytes());
        hash.update(&self.parameters.sea_level.to_le_bytes());
        hash.update(&self.parameters.relief.to_le_bytes());
        hash.update(&[u8::from(self.parameters.caves)]);
        hash.update(&self.content.id().bytes());
        for id in [
            self.palette.rock.get(),
            self.palette.soil.get(),
            self.palette.sand.get(),
            self.palette.water.0,
        ] {
            hash.update(&id.to_le_bytes());
        }
        GenerationId::from_hash(hash.finalize())
    }

    fn point(&self, pos: WorldPos) -> VoxelSample {
        self.point_with_height(pos, self.height(pos), || {
            noise::sample(self.parameters.seed, CAVE_DOMAIN, CAVE_LEVEL, pos)
        })
    }

    fn bounds(&self, region: RegionId) -> DensityBounds {
        #[cfg(feature = "profiling")]
        let _span =
            tracing::info_span!(target: "verdantor::profiling", "worldgen.bounds").entered();

        let min_y = i128::from(region.min().coords[1]) - i128::from(self.parameters.base_height);
        let max_y =
            i128::from(region.max_inclusive().coords[1]) - i128::from(self.parameters.base_height);
        let lower = min_y * 2 + 1 - 2 * self.height_margin();
        let upper = max_y * 2 + 1 + 2 * self.height_margin();
        let norm = local_delta(self.max_normalizer() * 2);
        let min = encode(local_delta(lower) / if lower >= 0 { norm } else { 1.0 });
        let mut max_density = encode(local_delta(upper) / if upper <= 0 { norm } else { 1.0 });
        if self.parameters.caves && max_y >= -130 && min_y <= -7 {
            max_density = 255;
        }
        DensityBounds {
            min,
            max: max_density,
        }
    }

    fn chunk(
        &self,
        key: ChunkKey,
        scratch: &mut Scratch,
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "worldgen.chunk", space = key.space().0, coords = ?key.coords()).entered();

        let region = RegionId::from(key);
        let bounds = self.bounds(region);
        let min_y = region.min().coords[1];
        let max_y = region.max_inclusive().coords[1];
        let max_center = (i128::from(max_y) - i128::from(self.parameters.base_height)) * 2 + 1;
        #[cfg(feature = "profiling")]
        let uniform_span =
            tracing::info_span!(target: "verdantor::profiling", "worldgen.chunk.uniform").entered();
        let uniform = if bounds.min == 255 && max_y < self.parameters.sea_level {
            Some(VoxelSample {
                liquid: self.palette.water,
                ..VoxelSample::AIR
            })
        } else if bounds.min == 255 && min_y >= self.parameters.sea_level {
            Some(VoxelSample::AIR)
        } else if bounds.max == 0
            && max_center <= -2 * self.height_margin() - 8 * self.max_normalizer()
        {
            Some(VoxelSample {
                natural: NaturalSample::from_density(0, self.palette.rock),
                ..VoxelSample::AIR
            })
        } else {
            None
        };
        #[cfg(feature = "profiling")]
        drop(uniform_span);
        let data = if let Some(value) = uniform {
            ChunkData::uniform(value)
        } else {
            let origin = key.origin();
            let mut height_origin = origin;
            height_origin.coords[1] = 0;
            let height_windows: [_; HEIGHT_LAYERS.len()] = std::array::from_fn(|layer| {
                noise::NoiseWindow::new(
                    self.parameters.seed,
                    HEIGHT_DOMAIN + layer as u64,
                    HEIGHT_LAYERS[layer].level,
                    height_origin,
                )
            });
            let cave =
                noise::NoiseWindow::new(self.parameters.seed, CAVE_DOMAIN, CAVE_LEVEL, origin);
            scratch.columns.clear();
            #[cfg(feature = "profiling")]
            let height_columns_span =
                tracing::info_span!(target: "verdantor::profiling", "worldgen.height_columns")
                    .entered();
            for z in 0..space::CHUNK_EDGE_U8 {
                for x in 0..space::CHUNK_EDGE_U8 {
                    scratch.columns.push(
                        self.combine_height(
                            height_windows
                                .iter()
                                .map(|window| window.sample_offset([x, 0, z])),
                        ),
                    );
                }
            }
            #[cfg(feature = "profiling")]
            drop(height_columns_span);
            #[cfg(feature = "profiling")]
            let _sample_span =
                tracing::info_span!(target: "verdantor::profiling", "worldgen.chunk.sample")
                    .entered();
            ChunkData::from_fn(|index| {
                let local = index.coords();
                let coords =
                    std::array::from_fn(|axis| origin.coords[axis] + i64::from(local[axis]));
                self.point_with_height(
                    WorldPos::new(origin.space, coords),
                    scratch.columns
                        [usize::from(local[0]) + space::CHUNK_EDGE_USIZE * usize::from(local[2])],
                    || cave.sample_offset(local),
                )
            })
        };
        ContentChunk::new(Arc::clone(&self.content), data)
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "只把有界的局部高度差转成浮点，超出该范围必然已饱和"
)]
fn local_delta(doubled: i128) -> f64 {
    doubled.clamp(-2_000_000, 2_000_000) as f64 * 0.5
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "自然密度在显式四舍五入与 [0,255] 饱和后量化为 u8"
)]
fn encode(distance: f64) -> u8 {
    (128.0 + f64::from(NaturalSample::UNITS_PER_VOXEL) * distance)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[cfg(all(test, feature = "profiling"))]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use content::{PackSource, compile};
    use tracing_subscriber::{layer::Context, prelude::*, registry::LookupSpan};

    type SpanParent = (&'static str, Option<&'static str>);

    #[derive(Clone)]
    struct SpanParents(Arc<Mutex<Vec<SpanParent>>>);

    impl<S> tracing_subscriber::Layer<S> for SpanParents
    where
        S: tracing::Subscriber + for<'span> LookupSpan<'span>,
    {
        fn on_new_span(
            &self,
            _attributes: &tracing::span::Attributes<'_>,
            id: &tracing::span::Id,
            context: Context<'_, S>,
        ) {
            let span = context.span(id).expect("新建的 span 存在");
            let parent = span.parent().map(|parent| parent.name());
            self.0.lock().unwrap().push((span.name(), parent));
        }
    }

    // 均匀与混合地形使用各自阶段，并在生成过程中保留校验和编码层次。
    #[test]
    fn chunk_generation_spans_cover_uniform_and_mixed_paths() {
        let source = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let generator = TerrainGenerator::new(
            Arc::new(compile(&[source]).unwrap()),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap();
        let parents = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(SpanParents(Arc::clone(&parents)));

        tracing::subscriber::with_default(subscriber, || {
            for y in [1024, 0] {
                let key = ChunkKey::containing(WorldPos::new(SpaceId(1), [0, y, 0]));
                generator.chunk(key, &mut Scratch::default()).unwrap();
            }
        });

        let parents = parents.lock().unwrap();
        assert!(parents.contains(&("worldgen.chunk", None)));
        assert!(parents.contains(&("worldgen.bounds", Some("worldgen.chunk"))));
        assert!(parents.contains(&("worldgen.chunk.uniform", Some("worldgen.chunk"))));
        assert!(parents.contains(&("worldgen.height_columns", Some("worldgen.chunk"))));
        assert!(parents.contains(&("worldgen.chunk.sample", Some("worldgen.chunk"))));
        assert!(parents.contains(&("content.chunk.validate", Some("worldgen.chunk"))));
        #[cfg(feature = "profiling-detailed")]
        {
            assert!(parents.contains(&("voxel.chunk.build", Some("worldgen.chunk.sample"))));
            assert!(parents.contains(&("voxel.brick.sample", Some("voxel.chunk.build"))));
            assert!(parents.contains(&("voxel.brick.encode", Some("voxel.chunk.build"))));
        }
    }
}
