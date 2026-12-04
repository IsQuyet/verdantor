use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use bevy_camera::{primitives::Aabb, visibility::Visibility};
use bevy_ecs::{
    hierarchy::ChildOf,
    prelude::{Commands, Component, Entity, Resource},
};
use bevy_mesh::Mesh3d;
use bevy_pbr::MeshMaterial3d;
use bevy_transform::components::Transform;
use space::{ChunkKey, Frame};
use world_state::SourceManifest;

use crate::chunk_translation;
use crate::terrain::{PreparedTerrainMesh, ShadingMode, TerrainResources};
use terrain_display::DisplayOwner;
use terrain_display::{DisplayRecord, DisplayTicket, NaturalDisplay, NaturalView};

use super::{
    SceneAssets, SceneError, SceneLimits, SceneProgress, SceneRetirement, SceneStats,
    assets::AssetGroup,
    packing::{PackSource, PackedJob, PackingQueue},
};

/// 自然显示实体的精确世界归属，不把实体身份写回世界数据。
#[derive(Debug, Clone, Copy, Component)]
pub struct NaturalChunk(pub ChunkKey);

pub(super) struct Rendered {
    pub(super) entity: Entity,
    pub(super) group: AssetGroup,
}

pub(super) struct Entry {
    pub(super) ticket: DisplayTicket,
    pub(super) mode: NaturalView,
    pub(super) sources: Arc<SourceManifest>,
    pub(super) speculative: bool,
    pub(super) rendered: Option<Rendered>,
}

pub(super) struct Pending {
    pub(super) job: PackedJob,
    pub(super) replacing: bool,
}
pub(super) struct Blocked {
    pub(super) ticket: DisplayTicket,
    pub(super) bytes: usize,
}

/// 将冻结显示结果按不可变组提交到标准 Bevy 材质管线，不持有权威世界。
///
/// 换参考系只修改 Transform。旧资源组仍占预算时，可以撤下同 key 的旧表现，
/// 等回收预算推进后再安装新组，不要求永久保留双份容量。
#[derive(Resource)]
pub struct NaturalScene {
    pub(super) owner: DisplayOwner,
    pub(super) shading: ShadingMode,
    pub(super) limits: SceneLimits,
    pub(super) packing: PackingQueue,
    frame: Option<Frame>,
    root: Option<Entity>,
    pub(super) entries: HashMap<ChunkKey, Entry>,
    retired: VecDeque<AssetGroup>,
    pub(super) pending: Option<Pending>,
    pub(super) blocked: HashMap<ChunkKey, Blocked>,
}

impl NaturalScene {
    /// 绑定显示所有者、显式着色方式和独占资源预算。
    #[must_use]
    pub fn new(display: &NaturalDisplay, shading: ShadingMode, limits: SceneLimits) -> Self {
        let output = limits.max_prepared_bytes.min(limits.max_asset_bytes);
        Self {
            owner: display.owner(),
            shading,
            limits,
            packing: PackingQueue::new(
                display.downstream_work(),
                limits.max_prepared_bytes,
                output,
            ),
            frame: None,
            root: None,
            entries: HashMap::new(),
            retired: VecDeque::new(),
            pending: None,
            blocked: HashMap::new(),
        }
    }

    /// 来访已安装的场景条目所持有的来源，包含已采用的空几何结果。
    ///
    /// 打包任务、未安装成品和退役批次分别持有资源，不在本目录内。
    #[cfg(feature = "memory-inventory")]
    pub fn visit_installed_sources<'a>(&'a self, mut visit: impl FnMut(&'a SourceManifest)) {
        for entry in self.entries.values() {
            visit(&entry.sources);
        }
    }

    /// 在渲染提取前隐藏旧地形，将此场景及剩余资产的清理责任交给退役流程。
    pub fn begin_retirement(mut self, commands: &mut Commands<'_, '_>) -> SceneRetirement {
        if let Some(root) = self.root {
            commands.entity(root).insert(Visibility::Hidden);
        }
        self.packing.stop();
        SceneRetirement::new(
            self.root,
            self.entries.into_values(),
            self.retired,
            self.packing,
        )
    }

    pub(super) fn install_empty(
        &mut self,
        record: &DisplayRecord,
        commands: &mut Commands<'_, '_>,
    ) {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.install_empty", key = ?record.mesh().key(), ticket = record.ticket().value(), mode = ?record.mesh().mode()).entered();
        let key = record.mesh().key();
        if let Some(entry) = self.entries.remove(&key)
            && let Some(old) = entry.rendered
        {
            self.retire(old, commands);
        }
        self.blocked.remove(&key);
        self.entries.insert(
            key,
            Entry {
                ticket: record.ticket(),
                mode: record.mesh().mode(),
                sources: record.shared_sources(),
                speculative: record.is_speculative(),
                rendered: None,
            },
        );
        #[cfg(feature = "profiling")]
        profile_result(record, "installed_empty");
    }

    /// 当前表现目录与独占不可变资源组的逻辑统计。
    #[must_use]
    pub fn stats(&self) -> SceneStats {
        let (meshes, asset_bytes) = self.usage();
        let (packing, prepared, bytes) = self.packing.used();
        SceneStats {
            visible_meshes: self
                .entries
                .values()
                .filter(|entry| entry.rendered.is_some())
                .count(),
            meshes,
            asset_bytes,
            retired: self.retired.len(),
            pending: self.pending.is_some(),
            packing,
            packing_reports: self.packing.queued_results(),
            prepared: prepared + usize::from(self.pending.is_some()),
            preparation_bytes: bytes
                + self
                    .pending
                    .as_ref()
                    .map_or(0, |pending| pending.job.mesh.asset_bytes()),
            blocked: self.blocked.len(),
        }
    }

    pub(super) fn reclaim(
        &mut self,
        assets: &mut SceneAssets<'_>,
        resources: &TerrainResources,
        removals: &mut usize,
        progress: &mut SceneProgress,
    ) {
        while *removals > 0 {
            let Some(group) = self.retired.pop_front() else {
                break;
            };
            group.remove(assets, resources.gpu_releases());
            *removals -= 1;
            progress.removed += 1;
        }
    }

    pub(super) fn rebase(
        &mut self,
        frame: Frame,
        commands: &mut Commands<'_, '_>,
    ) -> Result<(), SceneError> {
        if self.frame != Some(frame) {
            let transforms = self
                .entries
                .iter()
                .filter_map(|(&key, entry)| {
                    entry.rendered.as_ref().map(|rendered| {
                        chunk_translation(frame, key).map(|translation| {
                            (rendered.entity, Transform::from_translation(translation))
                        })
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            for (entity, transform) in transforms {
                commands.entity(entity).insert(transform);
            }
            self.frame = Some(frame);
        }
        Ok(())
    }

    pub(super) fn fits_now(&self, bytes: usize, upload_bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let (count, used) = self.usage();
        count < self.limits.max_meshes.get()
            && bytes <= self.limits.max_asset_bytes.get() - used
            && bytes <= upload_bytes
    }

    pub(super) fn fits_without_old(
        &self,
        key: ChunkKey,
        bytes: usize,
        upload_bytes: usize,
    ) -> bool {
        if bytes == 0 {
            return true;
        }
        let (count, used) = self.usage();
        let old = self
            .entries
            .get(&key)
            .and_then(|entry| entry.rendered.as_ref());
        count - usize::from(old.is_some()) < self.limits.max_meshes.get()
            && bytes
                <= self.limits.max_asset_bytes.get() - (used - old.map_or(0, |old| old.group.bytes))
            && bytes <= upload_bytes
    }

    fn usage(&self) -> (usize, usize) {
        self.entries
            .values()
            .filter_map(|entry| entry.rendered.as_ref())
            .map(|rendered| rendered.group.bytes)
            .chain(self.retired.iter().map(|group| group.bytes))
            .fold((0, 0), |(count, bytes), size| (count + 1, bytes + size))
    }

    pub(super) fn retire(&mut self, rendered: Rendered, commands: &mut Commands<'_, '_>) {
        commands.entity(rendered.entity).despawn();
        self.retired.push_back(rendered.group);
    }

    pub(super) fn install(
        &mut self,
        source: PackSource,
        mut asset: PreparedTerrainMesh,
        frame: Frame,
        assets: &mut SceneAssets<'_>,
        commands: &mut Commands<'_, '_>,
    ) -> Result<(), SceneError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.install", key = ?asset.key(), ticket = source.tag.ticket.value(), mode = ?source.tag.mode).entered();
        let key = asset.key();
        let transform = Transform::from_translation(chunk_translation(frame, key)?);
        let bytes = asset.asset_bytes();
        let old = self
            .entries
            .get_mut(&key)
            .and_then(|entry| entry.rendered.take());
        let rendered = if bytes == 0 {
            if let Some(old) = old {
                self.retire(old, commands);
            }
            None
        } else {
            let content = Arc::clone(&asset.content);
            let buffer = assets.buffers.add(asset.take_buffer());
            let (mesh, material) = asset.into_assets(buffer.clone());
            let mesh = assets.meshes.add(mesh);
            let material = assets.materials.add(material);
            let entity = if let Some(old) = old {
                commands
                    .entity(old.entity)
                    .insert((
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        transform,
                    ))
                    .remove::<Aabb>();
                self.retired.push_back(old.group);
                old.entity
            } else {
                let root = *self.root.get_or_insert_with(|| {
                    commands
                        .spawn((Transform::IDENTITY, Visibility::Inherited))
                        .id()
                });
                commands
                    .spawn((
                        NaturalChunk(key),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        transform,
                        Visibility::Inherited,
                        ChildOf(root),
                    ))
                    .id()
            };
            Some(Rendered {
                entity,
                group: AssetGroup {
                    mesh,
                    material,
                    buffer,
                    content,
                    bytes,
                    #[cfg(feature = "profiling")]
                    profiling_tag: super::packing::PackKey {
                        key,
                        ticket: source.tag.ticket,
                        mode: source.tag.mode,
                    },
                },
            })
        };
        self.blocked.remove(&key);
        self.entries.insert(
            key,
            Entry {
                ticket: source.tag.ticket,
                mode: source.tag.mode,
                sources: source.sources,
                speculative: source.speculative,
                rendered,
            },
        );
        #[cfg(feature = "profiling")]
        profile_packing(source.tag, "installed");
        Ok(())
    }
}

#[cfg(feature = "profiling")]
pub(super) fn profile_packing(tag: super::packing::PackKey, result: &'static str) {
    tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, result, "render.scene.result");
}

#[cfg(feature = "profiling")]
pub(super) fn profile_result(record: &DisplayRecord, result: &'static str) {
    tracing::info!(target: "verdantor::profiling", key = ?record.mesh().key(), ticket = record.ticket().value(), mode = ?record.mesh().mode(), result, "render.scene.result");
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use bevy_asset::Assets;
    use bevy_ecs::{prelude::World, world::CommandQueue};
    use bevy_render::render_resource::WgpuLimits;

    use crate::ContentGpuLimits;

    use super::*;

    // 场景所有权交给退役流程时先隐藏场景根，空场景无需等待移除预算。
    #[test]
    fn retirement_hides_and_removes_an_empty_scene_root() {
        let mut world = World::new();
        let root = world.spawn(Visibility::Inherited).id();
        let display = NaturalDisplay::new(
            world_state::WorldRun {
                world: world_state::WorldId::new(uuid::Uuid::nil()),
                epoch: world_state::RunEpoch::FIRST,
            },
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            ),
            terrain_display::DisplayLimits {
                max_targets: NonZeroUsize::MIN,
                max_in_flight: NonZeroUsize::MIN,
                max_input_bytes: NonZeroUsize::MIN,
                max_meshes: NonZeroUsize::MIN,
                max_mesh_bytes: NonZeroUsize::MIN,
                max_build_bytes: NonZeroUsize::MIN,
            },
        );
        let mut scene = NaturalScene::new(
            &display,
            ShadingMode::Geometry,
            SceneLimits {
                max_meshes: NonZeroUsize::MIN,
                max_asset_bytes: NonZeroUsize::MIN,
                max_prepared_bytes: NonZeroUsize::MIN,
            },
        );
        scene.root = Some(root);
        let mut queue = CommandQueue::default();
        let mut retirement = scene.begin_retirement(&mut Commands::new(&mut queue, &world));
        queue.apply(&mut world);
        assert_eq!(world.get::<Visibility>(root), Some(&Visibility::Hidden));

        let mut resources = TerrainResources::new(
            ContentGpuLimits::new(NonZeroUsize::MIN, NonZeroUsize::MIN, &WgpuLimits::default())
                .unwrap(),
        );
        let mut assets = SceneAssets {
            meshes: &mut Assets::default(),
            materials: &mut Assets::default(),
            buffers: &mut Assets::default(),
            images: &mut Assets::default(),
        };
        assert!(
            retirement
                .advance(
                    &mut assets,
                    &mut resources,
                    &mut Commands::new(&mut queue, &world),
                    0,
                )
                .unwrap()
        );
        queue.apply(&mut world);
        assert!(world.get_entity(root).is_err());
    }
}
