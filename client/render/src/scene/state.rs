use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Weak},
};

use bevy_asset::{Assets, Handle};
use bevy_camera::primitives::Aabb;
use bevy_ecs::prelude::{Commands, Component, Entity, Resource};
use bevy_mesh::{Mesh, Mesh3d};
use bevy_pbr::{Material, MeshMaterial3d};
use bevy_transform::components::Transform;
use mesh::NaturalMethod;
use space::{ChunkKey, Frame};
use voxel::Lookup;
use world_state::{ContextStatus, SourceManifest};

use crate::{
    DisplayRecord, DisplayTicket, NaturalDisplay, NaturalMeshAsset, chunk_translation,
    prepare_natural_mesh,
};

use super::{SceneBudget, SceneError, SceneLimits, SceneProgress, SceneStats};

/// 自然显示实体的精确世界归属，不把实体身份写回世界数据。
#[derive(Debug, Clone, Copy, Component)]
pub struct NaturalChunk(pub ChunkKey);

struct Rendered {
    entity: Entity,
    handle: Handle<Mesh>,
    bytes: usize,
}
struct Entry {
    ticket: DisplayTicket,
    method: NaturalMethod,
    sources: SourceManifest,
    rendered: Option<Rendered>,
}
struct Pending {
    record: DisplayRecord,
    asset: NaturalMeshAsset,
    bytes: usize,
}
struct Blocked {
    ticket: DisplayTicket,
    bytes: usize,
}
struct Retired {
    handle: Handle<Mesh>,
    bytes: usize,
}

/// 将一个显示实例的结果提交到标准 Bevy 资源和实体，不持有权威世界。
///
/// 材质由应用或内容资源层提供。网格保持 Chunk-local，参考系变化只更新 Transform。
/// 来源失效或目标撤销时立即撤下实体，资源释放另按预算推进。资源预算包含待释放载荷，
/// 另外最多保留一个有界 L0 已准备结果，不把驱动的在途帧开销当成已测量显存。
#[derive(Resource)]
pub struct NaturalScene<M: Material> {
    owner: Weak<()>,
    material: Handle<M>,
    limits: SceneLimits,
    frame: Option<Frame>,
    entries: HashMap<ChunkKey, Entry>,
    retired: VecDeque<Retired>,
    pending: Option<Pending>,
    blocked: HashMap<ChunkKey, Blocked>,
}
impl<M: Material> NaturalScene<M> {
    /// 绑定显示所有者和实际使用的材质，其他显示实例不能复用这组票号。
    #[must_use]
    pub fn new(display: &NaturalDisplay, material: Handle<M>, limits: SceneLimits) -> Self {
        Self {
            owner: Arc::downgrade(display.identity()),
            material,
            limits,
            frame: None,
            entries: HashMap::new(),
            retired: VecDeque::new(),
            pending: None,
            blocked: HashMap::new(),
        }
    }

    /// 撤下失效显示、重定位、回收资源，再按预算准备并提交新网格。
    ///
    /// 应在客户端显示推进之后调用，Commands 必须在渲染提取前应用。
    /// 同作用域的新票号允许先采用，再追上最新 CPU 结果，不要求在途结果始终最新。
    ///
    /// # Errors
    ///
    /// 显示实例不符、网格适配失败、参考系不能表达放置位置或资源身份冲突时返回诊断。
    pub fn advance(
        &mut self,
        display: &NaturalDisplay,
        frame: Frame,
        assets: &mut Assets<Mesh>,
        commands: &mut Commands<'_, '_>,
        budget: SceneBudget,
    ) -> Result<SceneProgress, SceneError> {
        if !Weak::ptr_eq(&self.owner, &Arc::downgrade(display.identity())) {
            return Err(SceneError::WrongDisplay);
        }
        self.prune(display, commands);
        self.rebase(frame, commands)?;
        let mut progress = SceneProgress::default();
        for _ in 0..budget.removals {
            let Some(retired) = self.retired.pop_front() else {
                break;
            };
            assets.remove(retired.handle.id());
            progress.removed += 1;
        }
        for _ in 0..budget.updates {
            let pending = if let Some(pending) = self.pending.take() {
                pending
            } else {
                let Some(record) = self.candidate(display, budget.upload_bytes) else {
                    break;
                };
                let key = record.mesh().geometry().key();
                let asset = prepare_natural_mesh(record.mesh().geometry())
                    .map_err(|error| SceneError::Build { key, error })?;
                let bytes = asset
                    .mesh()
                    .get_vertex_buffer_size()
                    .checked_add(asset.mesh().get_index_buffer_bytes().map_or(0, <[u8]>::len))
                    .ok_or(SceneError::SizeOverflow)?;
                progress.prepared += 1;
                Pending {
                    record,
                    asset,
                    bytes,
                }
            };
            let key = pending.asset.key();
            if !self.fits(key, pending.bytes, budget.upload_bytes) {
                self.blocked.insert(
                    key,
                    Blocked {
                        ticket: pending.record.ticket(),
                        bytes: pending.bytes,
                    },
                );
                continue;
            }
            if pending.bytes > budget.upload_bytes - progress.uploaded_bytes {
                self.pending = Some(pending);
                break;
            }
            progress.uploaded_bytes += pending.bytes;
            self.install(pending, frame, assets, commands)?;
            progress.installed += 1;
        }
        Ok(progress)
    }

    /// 当前由场景所有者持有的目录和逻辑载荷。
    #[must_use]
    pub fn stats(&self) -> SceneStats {
        let (meshes, mesh_bytes) = self.usage();
        SceneStats {
            visible_meshes: self
                .entries
                .values()
                .filter(|entry| entry.rendered.is_some())
                .count(),
            meshes,
            mesh_bytes,
            retired: self.retired.len(),
            pending: self.pending.is_some(),
            blocked: self.blocked.len(),
        }
    }

    fn prune(&mut self, display: &NaturalDisplay, commands: &mut Commands<'_, '_>) {
        let stale: Vec<_> = self
            .entries
            .iter()
            .filter_map(|(&key, entry)| {
                (entry.method != display.method()
                    || matches!(
                        display.source_status(key, &entry.sources),
                        None | Some(ContextStatus::Changed)
                    ))
                .then_some(key)
            })
            .collect();
        for key in stale {
            if let Some(entry) = self.entries.remove(&key)
                && let Some(rendered) = entry.rendered
            {
                self.retire(rendered, commands);
            }
        }
        self.blocked.retain(|key, blocked| {
            matches!(display.displayed(*key), Lookup::Known(record) if record.ticket() == blocked.ticket)
        });
        if self.pending.as_ref().is_some_and(|pending| {
            let key = pending.asset.key();
            pending.record.mesh().method() != display.method()
                || display.source_status(key, pending.record.mesh().sources())
                    != Some(ContextStatus::Compatible)
                || self
                    .entries
                    .get(&key)
                    .is_some_and(|entry| entry.ticket.value() >= pending.record.ticket().value())
        }) {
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

    fn candidate(&self, display: &NaturalDisplay, upload_bytes: usize) -> Option<DisplayRecord> {
        let mut keys: Vec<_> = display.scene_keys().collect();
        keys.sort_unstable_by_key(|key| display.priority(*key));
        keys.into_iter().find_map(|key| {
            let Lookup::Known(record) = display.displayed(key) else {
                return None;
            };
            if self
                .entries
                .get(&key)
                .is_some_and(|entry| entry.ticket.value() >= record.ticket().value())
                || display.source_status(key, record.mesh().sources())
                    != Some(ContextStatus::Compatible)
                || self.blocked.get(&key).is_some_and(|blocked| {
                    blocked.ticket == record.ticket()
                        && !self.fits(key, blocked.bytes, upload_bytes)
                })
            {
                return None;
            }
            Some(record.clone())
        })
    }

    fn fits(&self, key: ChunkKey, bytes: usize, upload_bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let (count, used) = self.usage();
        let old = self
            .entries
            .get(&key)
            .and_then(|entry| entry.rendered.as_ref());
        (old.is_some() || count < self.limits.max_meshes.get())
            && bytes <= self.limits.max_mesh_bytes.get() - (used - old.map_or(0, |old| old.bytes))
            && bytes <= upload_bytes
    }

    fn usage(&self) -> (usize, usize) {
        let active = self
            .entries
            .values()
            .filter_map(|entry| entry.rendered.as_ref());
        active
            .map(|rendered| rendered.bytes)
            .chain(self.retired.iter().map(|retired| retired.bytes))
            .fold((0, 0), |(count, bytes), size| (count + 1, bytes + size))
    }

    fn retire(&mut self, rendered: Rendered, commands: &mut Commands<'_, '_>) {
        commands.entity(rendered.entity).despawn();
        self.retired.push_back(Retired {
            handle: rendered.handle,
            bytes: rendered.bytes,
        });
    }

    fn install(
        &mut self,
        pending: Pending,
        frame: Frame,
        assets: &mut Assets<Mesh>,
        commands: &mut Commands<'_, '_>,
    ) -> Result<(), SceneError> {
        let key = pending.asset.key();
        let transform = Transform::from_translation(chunk_translation(frame, key)?);
        let (mesh, _) = pending.asset.into_parts();
        let rendered = if pending.bytes == 0 {
            if let Some(entry) = self.entries.remove(&key)
                && let Some(old) = entry.rendered
            {
                self.retire(old, commands);
            }
            None
        } else if let Some(old) = self
            .entries
            .get_mut(&key)
            .and_then(|entry| entry.rendered.as_mut())
        {
            assets
                .insert(old.handle.id(), mesh)
                .map_err(|_| SceneError::AssetConflict { key })?;
            commands
                .entity(old.entity)
                .insert(transform)
                .remove::<Aabb>();
            Some(Rendered {
                entity: old.entity,
                handle: old.handle.clone(),
                bytes: pending.bytes,
            })
        } else {
            let handle = assets.add(mesh);
            let entity = commands
                .spawn((
                    NaturalChunk(key),
                    Mesh3d(handle.clone()),
                    MeshMaterial3d(self.material.clone()),
                    transform,
                ))
                .id();
            Some(Rendered {
                entity,
                handle,
                bytes: pending.bytes,
            })
        };
        self.blocked.remove(&key);
        self.entries.insert(
            key,
            Entry {
                ticket: pending.record.ticket(),
                method: pending.record.mesh().method(),
                sources: pending.record.mesh().sources().clone(),
                rendered,
            },
        );
        Ok(())
    }
}
