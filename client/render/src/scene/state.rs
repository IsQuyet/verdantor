use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Weak},
};

use bevy_asset::{Assets, Handle};
use bevy_camera::primitives::Aabb;
use bevy_ecs::prelude::{Commands, Component, Entity, Resource};
use bevy_image::Image;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::MeshMaterial3d;
use bevy_render::storage::ShaderBuffer;
use bevy_transform::components::Transform;
use space::{ChunkKey, Frame};
use voxel::Lookup;
use world_state::{ContextStatus, SourceManifest};

use crate::terrain::{
    ContentGpuAssets, PreparedTerrainMesh, ShadingMode, TerrainError, TerrainMaterial,
    TerrainResources, prepare_terrain_mesh,
};
use crate::{DisplayRecord, DisplayTicket, NaturalDisplay, NaturalView, chunk_translation};

use super::{SceneBudget, SceneError, SceneLimits, SceneProgress, SceneStats};

/// 安装自然材质资产组实际需要的四类资源，不持有世界或通用上下文。
pub struct SceneAssets<'a> {
    /// Chunk-local 标准网格。
    pub meshes: &'a mut Assets<Mesh>,
    /// 标准 PBR 自然材质。
    pub materials: &'a mut Assets<TerrainMaterial>,
    /// 共享内容表与独占权重缓冲。
    pub buffers: &'a mut Assets<ShaderBuffer>,
    /// 冻结内容的共享颜色纹理数组。
    pub images: &'a mut Assets<Image>,
}

/// 自然显示实体的精确世界归属，不把实体身份写回世界数据。
#[derive(Debug, Clone, Copy, Component)]
pub struct NaturalChunk(pub ChunkKey);

struct AssetGroup {
    mesh: Handle<Mesh>,
    material: Handle<TerrainMaterial>,
    buffer: Handle<ShaderBuffer>,
    _content: Arc<ContentGpuAssets>,
    bytes: usize,
    #[cfg(feature = "profiling")]
    profiling_tag: crate::task::TaskKey,
}

impl AssetGroup {
    fn remove(self, assets: &mut SceneAssets<'_>) {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.reclaim", key = ?self.profiling_tag.key, ticket = self.profiling_tag.ticket.value(), mode = ?self.profiling_tag.mode, bytes = self.bytes).entered();
        assets.meshes.remove(self.mesh.id());
        assets.materials.remove(self.material.id());
        assets.buffers.remove(self.buffer.id());
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", key = ?self.profiling_tag.key, ticket = self.profiling_tag.ticket.value(), mode = ?self.profiling_tag.mode, bytes = self.bytes, "render.scene.reclaimed");
    }
}

struct Rendered {
    entity: Entity,
    group: AssetGroup,
}
struct Entry {
    ticket: DisplayTicket,
    mode: NaturalView,
    sources: Arc<SourceManifest>,
    rendered: Option<Rendered>,
}
struct Pending {
    record: DisplayRecord,
    asset: PreparedTerrainMesh,
    replacing: bool,
}
struct Blocked {
    ticket: DisplayTicket,
    bytes: usize,
}

/// 将冻结显示结果按不可变组提交到标准 Bevy 材质管线，不持有权威世界。
///
/// 换参考系只修改 Transform。旧资源组仍占预算时，可以撤下同 key 的旧表现，
/// 等回收预算推进后再安装新组，不要求永久保留双份容量。
#[derive(Resource)]
pub struct NaturalScene {
    owner: Weak<()>,
    shading: ShadingMode,
    limits: SceneLimits,
    frame: Option<Frame>,
    entries: HashMap<ChunkKey, Entry>,
    retired: VecDeque<AssetGroup>,
    pending: Option<Pending>,
    blocked: HashMap<ChunkKey, Blocked>,
}

impl NaturalScene {
    /// 绑定显示所有者、显式着色方式和独占资源预算。
    #[must_use]
    pub fn new(display: &NaturalDisplay, shading: ShadingMode, limits: SceneLimits) -> Self {
        Self {
            owner: Arc::downgrade(display.identity()),
            shading,
            limits,
            frame: None,
            entries: HashMap::new(),
            retired: VecDeque::new(),
            pending: None,
            blocked: HashMap::new(),
        }
    }

    /// 撤下失效表现、原子重定位、回收旧组，再准备与安装受限新组。
    ///
    /// 应在客户端显示推进之后调用，Commands 必须在渲染提取前应用。
    /// 同上下文的较早票号可以先采用，再追上最新 CPU 结果。
    ///
    /// # Errors
    ///
    /// 显示所有者不符、材质语义或设备能力不满足，或参考系不能放置时返回诊断。
    #[expect(
        clippy::too_many_lines,
        reason = "同一次有界推进需按顺序协调回收、容量让位、pending 与原子安装"
    )]
    pub fn advance(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        assets: &mut SceneAssets<'_>,
        resources: &mut TerrainResources,
        commands: &mut Commands<'_, '_>,
        budget: SceneBudget,
    ) -> Result<SceneProgress, SceneError> {
        if !Weak::ptr_eq(&self.owner, &Arc::downgrade(display.identity())) {
            return Err(SceneError::WrongDisplay);
        }
        self.prune(display, commands);
        self.rebase(frame, commands)?;
        resources.retain_pending(|content, mode| {
            mode == self.shading && display.scene_keys().any(|key| {
                matches!(display.displayed(key), Lookup::Known(record)
                    if Arc::ptr_eq(record.sources().content(), content)
                        && display.source_status(key, record.sources()) == Some(ContextStatus::Compatible))
            })
        });
        let mut progress = SceneProgress::default();
        let mut removals = budget.removals;
        self.reclaim(assets, &mut removals, &mut progress);
        let candidates = self.candidate_keys(display);
        for _ in 0..budget.updates {
            let mut pending = if let Some(pending) = self.pending.take() {
                pending
            } else {
                let Some(record) = self.candidate(display, &candidates, budget.upload_bytes) else {
                    break;
                };
                if record.is_empty() {
                    self.install_empty(&record, commands);
                    progress.prepared += 1;
                    progress.installed += 1;
                    continue;
                }
                let key = record.mesh().key();
                let content = resources
                    .ensure(
                        record.sources().content(),
                        self.shading,
                        assets.images,
                        assets.buffers,
                    )
                    .map_err(|error| SceneError::Terrain { key, error })?;
                let Some(content) = content else {
                    #[cfg(feature = "profiling")]
                    profile_result(&record, "waiting_content");
                    break;
                };
                progress.prepared += 1;
                let limit = self.limits.max_asset_bytes.get().min(budget.upload_bytes);
                let asset = match prepare_terrain_mesh(&record, content, limit) {
                    Ok(asset) => asset,
                    Err(TerrainError::Budget { required, .. }) => {
                        #[cfg(feature = "profiling")]
                        tracing::info!(target: "verdantor::profiling", key = ?key, ticket = record.ticket().value(), mode = ?record.mesh().mode(), required, limit, "render.scene.oversize");
                        self.blocked.insert(
                            key,
                            Blocked {
                                ticket: record.ticket(),
                                bytes: required,
                            },
                        );
                        continue;
                    }
                    Err(error) => {
                        #[cfg(feature = "profiling")]
                        profile_result(&record, "pack_fault");
                        return Err(SceneError::Terrain { key, error });
                    }
                };
                resources
                    .check_mesh_buffer(asset.buffer_bytes())
                    .map_err(|error| SceneError::Terrain { key, error })?;
                Pending {
                    record,
                    asset,
                    replacing: false,
                }
            };
            let key = pending.asset.key();
            let bytes = pending.asset.asset_bytes();
            if !self.fits_now(bytes, budget.upload_bytes) {
                if self.fits_without_old(key, bytes, budget.upload_bytes)
                    && let Some(old) = self
                        .entries
                        .get_mut(&key)
                        .and_then(|entry| entry.rendered.take())
                {
                    self.retire(old, commands);
                    pending.replacing = true;
                    self.reclaim(assets, &mut removals, &mut progress);
                }
                if !self.fits_now(bytes, budget.upload_bytes) {
                    if pending.replacing {
                        #[cfg(feature = "profiling")]
                        profile_result(&pending.record, "waiting_reclaim");
                        self.pending = Some(pending);
                        break;
                    }
                    #[cfg(feature = "profiling")]
                    profile_result(&pending.record, "blocked_capacity");
                    self.blocked.insert(
                        key,
                        Blocked {
                            ticket: pending.record.ticket(),
                            bytes,
                        },
                    );
                    continue;
                }
            }
            if bytes > budget.upload_bytes - progress.uploaded_bytes {
                #[cfg(feature = "profiling")]
                profile_result(&pending.record, "waiting_upload");
                self.pending = Some(pending);
                break;
            }
            progress.uploaded_bytes += bytes;
            self.install(pending, frame, assets, commands)?;
            progress.installed += 1;
        }
        // 未被任何有效、退役或 pending 组持有的内容版本才可回收。
        resources.collect_unused(assets.images, assets.buffers);
        Ok(progress)
    }

    fn install_empty(&mut self, record: &DisplayRecord, commands: &mut Commands<'_, '_>) {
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
            blocked: self.blocked.len(),
        }
    }

    fn reclaim(
        &mut self,
        assets: &mut SceneAssets<'_>,
        removals: &mut usize,
        progress: &mut SceneProgress,
    ) {
        while *removals > 0 {
            let Some(group) = self.retired.pop_front() else {
                break;
            };
            group.remove(assets);
            *removals -= 1;
            progress.removed += 1;
        }
    }

    fn prune(&mut self, display: &NaturalDisplay, commands: &mut Commands<'_, '_>) {
        let stale: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&key, entry)| {
                (entry.mode != display.mode()
                    || matches!(
                        display.source_status(key, &entry.sources),
                        None | Some(ContextStatus::Changed)
                    ))
                .then_some(key)
            })
            .collect();
        for key in stale {
            if let Some(entry) = self.entries.remove(&key) {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?key, ticket = entry.ticket.value(), mode = ?entry.mode, "render.scene.stale");
                if let Some(rendered) = entry.rendered {
                    self.retire(rendered, commands);
                }
            }
        }
        self.blocked.retain(|key, blocked| matches!(display.displayed(*key), Lookup::Known(record) if record.ticket() == blocked.ticket));
        if self.pending.as_ref().is_some_and(|pending| {
            let key = pending.asset.key();
            pending.record.mesh().mode() != display.mode()
                || display.source_status(key, pending.record.sources())
                    != Some(ContextStatus::Compatible)
                || self
                    .entries
                    .get(&key)
                    .is_some_and(|entry| entry.ticket.value() >= pending.record.ticket().value())
        }) {
            #[cfg(feature = "profiling")]
            if let Some(pending) = &self.pending {
                profile_result(&pending.record, "stale_pending");
            }
            self.pending = None;
        }
    }

    fn rebase(&mut self, frame: Frame, commands: &mut Commands<'_, '_>) -> Result<(), SceneError> {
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

    fn candidate_keys(&self, display: &NaturalDisplay) -> Vec<ChunkKey> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.candidates")
            .entered();
        // 同次 advance 独占场景、只读 display，候选优先级不会变化。
        // 先排除已安装票号，再只计算一次距离并排序，不能每安装一个结果就重排全范围。
        let mut keys: Vec<_> = display
            .scene_keys()
            .filter_map(|key| {
                let Lookup::Known(record) = display.displayed(key) else {
                    return None;
                };
                if self
                    .entries
                    .get(&key)
                    .is_some_and(|entry| entry.ticket.value() >= record.ticket().value())
                {
                    return None;
                }
                Some((display.priority(key), key))
            })
            .collect();
        keys.sort_unstable_by_key(|&(priority, _)| priority);
        keys.into_iter().map(|(_, key)| key).collect()
    }

    fn candidate(
        &self,
        display: &NaturalDisplay,
        keys: &[ChunkKey],
        upload_bytes: usize,
    ) -> Option<DisplayRecord> {
        keys.iter().copied().find_map(|key| {
            let Lookup::Known(record) = display.displayed(key) else {
                return None;
            };
            if self
                .entries
                .get(&key)
                .is_some_and(|entry| entry.ticket.value() >= record.ticket().value())
                || {
                    #[cfg(feature = "profiling")]
                    let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.validate", key = ?key, ticket = record.ticket().value(), mode = ?record.mesh().mode()).entered();
                    display.source_status(key, record.sources()) != Some(ContextStatus::Compatible)
                }
                || self.blocked.get(&key).is_some_and(|blocked| {
                    blocked.ticket == record.ticket()
                        && !self.fits_without_old(key, blocked.bytes, upload_bytes)
                })
            {
                return None;
            }
            Some(record.clone())
        })
    }

    fn fits_now(&self, bytes: usize, upload_bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let (count, used) = self.usage();
        count < self.limits.max_meshes.get()
            && bytes <= self.limits.max_asset_bytes.get() - used
            && bytes <= upload_bytes
    }

    fn fits_without_old(&self, key: ChunkKey, bytes: usize, upload_bytes: usize) -> bool {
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

    fn retire(&mut self, rendered: Rendered, commands: &mut Commands<'_, '_>) {
        commands.entity(rendered.entity).despawn();
        self.retired.push_back(rendered.group);
    }

    fn install(
        &mut self,
        mut pending: Pending,
        frame: Frame,
        assets: &mut SceneAssets<'_>,
        commands: &mut Commands<'_, '_>,
    ) -> Result<(), SceneError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.install", key = ?pending.asset.key(), ticket = pending.record.ticket().value(), mode = ?pending.record.mesh().mode()).entered();
        let key = pending.asset.key();
        let transform = Transform::from_translation(chunk_translation(frame, key)?);
        let bytes = pending.asset.asset_bytes();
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
            let content = Arc::clone(&pending.asset.content);
            let buffer = assets.buffers.add(pending.asset.take_buffer());
            let (mesh, material) = pending.asset.into_assets(buffer.clone());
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
                commands
                    .spawn((
                        NaturalChunk(key),
                        Mesh3d(mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        transform,
                    ))
                    .id()
            };
            Some(Rendered {
                entity,
                group: AssetGroup {
                    mesh,
                    material,
                    buffer,
                    _content: content,
                    bytes,
                    #[cfg(feature = "profiling")]
                    profiling_tag: crate::task::TaskKey {
                        key,
                        ticket: pending.record.ticket(),
                        mode: pending.record.mesh().mode(),
                    },
                },
            })
        };
        self.blocked.remove(&key);
        self.entries.insert(
            key,
            Entry {
                ticket: pending.record.ticket(),
                mode: pending.record.mesh().mode(),
                sources: pending.record.shared_sources(),
                rendered,
            },
        );
        #[cfg(feature = "profiling")]
        profile_result(&pending.record, "installed");
        Ok(())
    }
}

#[cfg(feature = "profiling")]
fn profile_result(record: &DisplayRecord, result: &'static str) {
    tracing::info!(target: "verdantor::profiling", key = ?record.mesh().key(), ticket = record.ticket().value(), mode = ?record.mesh().mode(), result, "render.scene.result");
}
