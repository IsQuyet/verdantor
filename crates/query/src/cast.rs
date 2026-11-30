use mesh::{InteractionGeometry, NaturalFaceSource};
use parry3d_f64::{math::Vector, shape::Capsule};
use space::{CHUNK_EDGE_I32, ChunkKey, Frame, LocalChunk, SpaceError, WorldPos};
use voxel::{BlockId, ChunkIndex};

use crate::{
    QueryError, TerrainChunk,
    bounds::{Bounds, Window},
};

/// 参与求交的表面。自然面身份表示几何归属，不直接指定编辑格。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    /// 裁剪后的自然曲面。
    Natural,
    /// 一个 Cube 或 Template 的实际编译形状。
    Block {
        /// 该格在归属 Chunk 内的索引。
        cell: ChunkIndex,
        /// 冻结来源中的方块状态。
        id: BlockId,
    },
}

/// 命中的接触信息。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Contact {
    /// 由求交确定的表面接触。
    Boundary {
        /// 地形上的接触点，单位是查询参考系内的 L0 格。
        point: [f64; 3],
        /// 射线命中的表面外法线；扫掠中从地形接触点朝胶囊的单位法线。
        normal: [f64; 3],
    },
    /// 起点已与形状相交；没有可用的进入法线。
    InitiallyIntersecting,
}

/// 一次有完整覆盖的查询所确定的最早命中。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// 被命中几何的归属身份。
    pub owner: ChunkKey,
    /// 位移的已用比例，位于 `0..=1`。
    pub fraction: f64,
    /// 几何类型和硬形状的格身份。
    pub surface: Surface,
    /// 接触信息或初始相交。
    pub contact: Contact,
    pub(crate) natural_face: Option<NaturalFaceSource>,
}

impl Hit {
    /// 返回自然面射线命中对应的格心采样，依次为自然内部、外部。
    ///
    /// 采样可分属两个 Chunk。硬形状命中或胶囊扫掠不提供自然采样边。
    #[must_use]
    pub fn natural_face_samples(self) -> Option<[WorldPos; 2]> {
        self.natural_face?.samples(self.owner)
    }
}

/// 地形查询结果。需要完整的保守覆盖才能确定最近命中或畅通。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QueryResult {
    /// 有效范围内没有命中。
    Clear,
    /// 找到最近的命中。
    Hit(Hit),
    /// 缺少可能影响结论的形状。
    NotReady {
        /// 首个缺少形状的合法 Chunk。
        key: ChunkKey,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Probe {
    Ray,
    Capsule(Capsule),
}

/// 在一个参考系中覆盖指定直线位移的只读查询。
///
/// 输入位置、位移和形状尺寸均用 L0 格。查询对接收的所有形状使用同一份冻结视图，
/// 运行层负责选择确认或预测视图与准备时机。
#[derive(Debug, Clone, Copy)]
pub struct Query {
    frame: Frame,
    origin: Vector,
    displacement: Vector,
    probe: Probe,
    bounds: Bounds,
    window: Window,
}

impl Query {
    /// 构造从 `origin` 沿 `displacement` 到达端点的射线段。
    ///
    /// # Errors
    ///
    /// 坐标不可表示、输入不有限、位移为零或保守覆盖超过单次预算时返回错误。
    pub fn ray(frame: Frame, origin: [f64; 3], displacement: [f64; 3]) -> Result<Self, QueryError> {
        Self::new(
            frame,
            origin.into(),
            displacement.into(),
            Probe::Ray,
            Vector::ZERO,
        )
    }

    /// 构造沿 +Y 定向的胶囊平移查询；`half_segment` 不包含两端的半球半径。
    ///
    /// # Errors
    ///
    /// 除射线段的坐标和覆盖限制外，半线段要求非负，半径要求为正，且两者均须有限。
    pub fn sweep_capsule(
        frame: Frame,
        center: [f64; 3],
        displacement: [f64; 3],
        half_segment: f64,
        radius: f64,
    ) -> Result<Self, QueryError> {
        if !half_segment.is_finite() || !radius.is_finite() || half_segment < 0.0 || radius <= 0.0 {
            return Err(QueryError::InvalidInput);
        }
        Self::new(
            frame,
            center.into(),
            displacement.into(),
            Probe::Capsule(Capsule::new_y(half_segment, radius)),
            Vector::new(radius, half_segment + radius, radius),
        )
    }

    fn new(
        frame: Frame,
        origin: Vector,
        displacement: Vector,
        probe: Probe,
        extent: Vector,
    ) -> Result<Self, QueryError> {
        if !origin.is_finite()
            || !displacement.is_finite()
            || !extent.is_finite()
            || !(origin + displacement).is_finite()
            || displacement.length_squared() == 0.0
        {
            return Err(QueryError::InvalidInput);
        }
        let bounds = Bounds::swept(origin, displacement, extent);
        let window = bounds.root_window(frame, InteractionGeometry::MAX_OVERHANG)?;
        Ok(Self {
            frame,
            origin,
            displacement,
            probe,
            bounds,
            window,
        })
    }

    /// 保守覆盖所需的合法归属 Chunk，按固定的 Z、Y、X 循环顺序返回。
    pub fn required_chunks(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.roots().map(|(key, _)| key)
    }

    /// 在完整覆盖中查找最早命中。等时命中采用固定的归属、硬格和形状遍历顺序。
    ///
    /// # Errors
    ///
    /// 查询来源返回另一区块，或求交不能产生可靠结果时返回错误。
    pub fn execute<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<QueryResult, QueryError> {
        let mut closest = None;
        for (key, offset) in self.roots() {
            let Some(chunk) = lookup(key) else {
                return Ok(QueryResult::NotReady { key });
            };
            if chunk.key() != key {
                return Err(QueryError::WrongChunk {
                    expected: key,
                    actual: chunk.key(),
                });
            }
            let result = chunk.cast(
                self.probe,
                self.origin - offset,
                self.displacement,
                self.bounds.relative_to(offset),
            )?;
            if let Some(mut hit) = result {
                if let Contact::Boundary { point, .. } = &mut hit.contact {
                    *point = (Vector::from(*point) + offset).to_array();
                }
                keep_closer(&mut closest, hit);
            }
        }
        Ok(closest.map_or(QueryResult::Clear, QueryResult::Hit))
    }

    fn roots(&self) -> impl Iterator<Item = (ChunkKey, Vector)> + '_ {
        let edge = f64::from(CHUNK_EDGE_I32);
        self.window.iter().filter_map(move |local| {
            // 构造时已核对实际路径的角点。越界的候选只会来自归属边带。
            match self.frame.to_world_chunk(LocalChunk(local)) {
                Ok(key) => Some((key, Vector::from(local.map(f64::from)) * edge)),
                Err(SpaceError::RegionOutsideWorld) => None,
                Err(_) => unreachable!("局部 Chunk 偏移只可能因超出世界而失败"),
            }
        })
    }
}

pub(crate) fn keep_closer(closest: &mut Option<Hit>, hit: Hit) {
    if closest
        .as_ref()
        .is_none_or(|previous| hit.fraction < previous.fraction)
    {
        *closest = Some(hit);
    }
}
