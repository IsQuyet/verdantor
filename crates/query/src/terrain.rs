use std::sync::Arc;

use mesh::InteractionGeometry;
use parry3d_f64::{
    math::{Pose, Vector},
    query::{Ray, ShapeCastOptions, ShapeCastStatus, cast_shapes},
    shape::{Cuboid, Shape, TriMesh},
};
use space::{CHUNK_EDGE_I32, ChunkKey};
use voxel::{ChunkIndex, ColumnKind, Lookup};
use world_state::ChunkSnapshot;

use crate::{
    Contact, Hit, QueryError, Surface,
    bounds::Bounds,
    cast::{Probe, keep_closer},
};

struct Natural {
    shape: TriMesh,
    bounds: Bounds,
}

/// 一个归属 Chunk 的可复用查询几何，与原交互快照绑定。
///
/// 只为自然三角形创建碰撞索引。硬形状从同一版冻结方块列与编译内容中按需读取，
/// 不把每个方块展开存入碰撞索引。
pub struct TerrainChunk {
    source: Arc<InteractionGeometry>,
    natural: Option<Natural>,
}

impl TerrainChunk {
    /// 准备自然曲面的求交索引，保留源几何的所有权和版本绑定。
    ///
    /// # Errors
    ///
    /// 曲面超出保守覆盖范围，或碰撞库拒绝构建网格时返回错误。
    pub fn build(source: Arc<InteractionGeometry>) -> Result<Self, QueryError> {
        let geometry = source.natural().geometry();
        let natural = if let Some(bounds) = geometry.bounds() {
            let key = geometry.key();
            let min = Vector::from(bounds.min());
            let max = Vector::from(bounds.max());
            let padding = InteractionGeometry::MAX_OVERHANG;
            if min.min_element() < -padding
                || max.max_element() > f64::from(CHUNK_EDGE_I32) + padding
            {
                return Err(QueryError::SurfaceOutsideEnvelope { key });
            }
            let vertices = geometry
                .vertices()
                .iter()
                .map(|vertex| vertex.position().into())
                .collect();
            let indices = geometry.indices().as_chunks::<3>().0.to_vec();
            // 默认构造不删改或重排索引；射线的 subshape 仍是交互三角面里的序号。
            let shape =
                TriMesh::new(vertices, indices).map_err(|error| QueryError::InvalidSurface {
                    key,
                    error: error.to_string(),
                })?;
            Some(Natural {
                shape,
                bounds: Bounds { min, max },
            })
        } else {
            None
        };
        Ok(Self { source, natural })
    }

    /// 这份几何的归属身份。
    #[must_use]
    pub fn key(&self) -> ChunkKey {
        self.source.hard_source().key()
    }

    /// 在冻结视图中证明几何形状等价后，绑定新来源并保留自然曲面的求交索引。
    ///
    /// `lookup` 提供同一视图内的来源快照。成功后硬形状查询读取新方块状态，
    /// 自然三角面及其采样边身份保持不变。缺少来源或无法证明等价时返回 `false`，
    /// 并保留当前绑定。
    #[must_use]
    pub fn rebind_equivalent_shape<'a>(
        &mut self,
        lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> bool {
        let Some(source) = self.source.reuse_shape(lookup) else {
            return false;
        };
        debug_assert!(Arc::ptr_eq(
            self.source.natural().geometry(),
            source.natural().geometry()
        ));
        self.source = Arc::new(source);
        true
    }

    /// 检查求交索引是否仍绑定到指定的那份不可变交互几何。
    ///
    /// 即使归属和形状相同，重新绑定过快照的几何也会返回 `false`。
    #[must_use]
    pub fn is_prepared_from(&self, source: &InteractionGeometry) -> bool {
        std::ptr::eq(self.source.as_ref(), source)
    }

    /// 核对本索引依赖的完整方块列和曲面实际读取，使用同一运行中已确认的快照版本。
    ///
    /// 调用方须提供权威或已确认版本，不能给预测编辑后的私有快照套用正式版本号。
    #[must_use]
    pub fn matches_confirmed<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> bool {
        self.matches_hard(&mut lookup, |current, hard| {
            let column = ColumnKind::Block.index();
            current.column_versions()[column] == hard.column_versions()[column]
        }) && self.source.natural().sources().matches(lookup)
    }

    /// 检查完整硬列与自然曲面实读载荷。预测快照的工作序号可能复用，因此以共享
    /// Brick 核对实际体素数据，不以形式上的提交号代替载荷身份。
    #[must_use]
    pub fn matches_payload<'a>(
        &self,
        mut lookup: impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
    ) -> bool {
        self.matches_hard(&mut lookup, |current, hard| {
            let mut masks = [0; 3];
            masks[ColumnKind::Block.index()] = u64::MAX;
            current
                .data()
                .data()
                .first_unshared_brick(hard.data().data(), masks)
                .is_none()
        }) && self.source.natural().sources().matches_payload(lookup)
    }

    fn matches_hard<'a>(
        &self,
        lookup: &mut impl FnMut(ChunkKey) -> Lookup<&'a ChunkSnapshot>,
        same_block: impl FnOnce(&ChunkSnapshot, &ChunkSnapshot) -> bool,
    ) -> bool {
        let hard = self.source.hard_source();
        let Lookup::Known(current) = lookup(hard.key()) else {
            return false;
        };
        current.key() == hard.key()
            && current.changed_at().run() == hard.changed_at().run()
            && current.generation() == hard.generation()
            && current.data().content().id() == hard.data().content().id()
            && same_block(current, hard)
    }

    pub(crate) fn cast(
        &self,
        probe: Probe,
        origin: Vector,
        displacement: Vector,
        bounds: Bounds,
    ) -> Result<Option<Hit>, QueryError> {
        let mut closest = None;
        let cast = Cast {
            terrain: self,
            probe,
            origin,
            displacement,
        };
        if let Some(window) = bounds.hard_window() {
            for coords in window.iter() {
                // 硬形状窗口已被裁到 Chunk 内的合法格索引。
                let [x, y, z] = coords.map(u8::try_from);
                let (Ok(x), Ok(y), Ok(z)) = (x, y, z) else {
                    unreachable!("硬形状窗口始终位于区块内部");
                };
                let cell = ChunkIndex::from_coords([x, y, z]);
                let Ok(cell) = cell else {
                    unreachable!("硬形状窗口的格必须可寻址");
                };
                let Some(compiled) = self.source.hard_shape(cell) else {
                    continue;
                };
                let offset = Vector::from(coords.map(f64::from));
                let surface = Surface::Block {
                    cell,
                    id: self.source.block(cell),
                };
                for shape in compiled.boxes() {
                    let min = offset + Vector::from(shape.min);
                    let max = offset + Vector::from(shape.max);
                    if !bounds.overlaps(Bounds { min, max }) {
                        continue;
                    }
                    let pose = Pose::from_translation(min.midpoint(max));
                    let cuboid =
                        Cuboid::new(0.5 * (Vector::from(shape.max) - Vector::from(shape.min)));
                    if let Some(hit) = cast.hit(&pose, &cuboid, surface, None)? {
                        keep_closer(&mut closest, hit);
                    }
                }
            }
        }
        if let Some(natural) = &self.natural
            && bounds.overlaps(natural.bounds)
            && let Some(hit) = cast.hit(
                &Pose::IDENTITY,
                &natural.shape,
                Surface::Natural,
                Some(&natural.shape),
            )?
        {
            keep_closer(&mut closest, hit);
        }
        Ok(closest)
    }
}

struct Cast<'a> {
    terrain: &'a TerrainChunk,
    probe: Probe,
    origin: Vector,
    displacement: Vector,
}

impl Cast<'_> {
    fn hit(
        &self,
        pose: &Pose,
        shape: &dyn Shape,
        surface: Surface,
        natural: Option<&TriMesh>,
    ) -> Result<Option<Hit>, QueryError> {
        let key = self.terrain.key();
        let error = || QueryError::UnreliableCast { key };
        let (fraction, contact, natural_face) = match self.probe {
            Probe::Ray => {
                let ray = Ray::new(self.origin, self.displacement);
                let Some(hit) = shape.cast_ray_and_get_normal(pose, &ray, 1.0, natural.is_none())
                else {
                    return Ok(None);
                };
                let (normal, natural_face) = if let Some(natural) = natural {
                    let face = self
                        .terrain
                        .source
                        .natural_face(hit.subshape)
                        .ok_or_else(error)?;
                    (
                        natural.triangle_normal(hit.subshape).ok_or_else(error)?,
                        Some(face),
                    )
                } else {
                    (hit.normal, None)
                };
                let contact = if normal == Vector::ZERO && hit.time_of_impact == 0.0 {
                    Contact::InitiallyIntersecting
                } else {
                    self.boundary(ray.point_at(hit.time_of_impact), normal)?
                };
                (hit.time_of_impact, contact, natural_face)
            }
            Probe::Capsule(capsule) => {
                let start = Pose::from_translation(self.origin);
                let options = ShapeCastOptions::with_max_time_of_impact(1.0);
                let Some(hit) = cast_shapes(
                    pose,
                    Vector::ZERO,
                    shape,
                    &start,
                    self.displacement,
                    &capsule,
                    options,
                )
                .map_err(|_| error())?
                else {
                    return Ok(None);
                };
                let contact = match hit.status {
                    ShapeCastStatus::Converged => {
                        self.boundary(*pose * hit.witness1, pose.rotation * hit.normal1)?
                    }
                    ShapeCastStatus::PenetratingOrWithinTargetDist => {
                        Contact::InitiallyIntersecting
                    }
                    ShapeCastStatus::OutOfIterations | ShapeCastStatus::Failed => {
                        return Err(error());
                    }
                };
                (hit.time_of_impact, contact, None)
            }
        };
        if !(0.0..=1.0).contains(&fraction) {
            return Err(error());
        }
        Ok(Some(Hit {
            owner: key,
            fraction,
            surface,
            contact,
            natural_face,
        }))
    }

    fn boundary(&self, point: Vector, normal: Vector) -> Result<Contact, QueryError> {
        let Some(normal) = normal.try_normalize().filter(|_| point.is_finite()) else {
            return Err(QueryError::UnreliableCast {
                key: self.terrain.key(),
            });
        };
        Ok(Contact::Boundary {
            point: point.to_array(),
            normal: normal.to_array(),
        })
    }
}
