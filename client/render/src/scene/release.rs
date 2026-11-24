use std::{
    collections::HashSet,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use bevy_app::App;
use bevy_asset::{Asset, AssetEvent, UntypedAssetId};
use bevy_ecs::{
    message::MessageReader,
    prelude::{Commands, Local, Res, Resource},
    schedule::IntoScheduleConfigs,
};
use bevy_image::Image;
use bevy_mesh::Mesh;
use bevy_render::{
    Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
    renderer::RenderQueue, storage::ShaderBuffer,
};

use crate::terrain::{TerrainMaterial, TerrainResources};

use super::{SceneError, limits::MAX_PENDING_GPU_RELEASES};

#[derive(Default)]
enum Tracking {
    #[default]
    Detached,
    Attached,
    Failed(SceneError),
}

#[derive(Default)]
struct Releases {
    tracking: Tracking,
    pending: HashSet<UntypedAssetId>,
    waiter: Weak<AtomicBool>,
    issued: bool,
}

impl Releases {
    fn record(&mut self, ids: impl IntoIterator<Item = UntypedAssetId>, limit: usize) {
        if !matches!(self.tracking, Tracking::Attached) {
            return;
        }
        for id in ids {
            if self.pending.len() == limit && !self.pending.contains(&id) {
                self.tracking = Tracking::Failed(SceneError::GpuReleaseCapacity);
                self.pending.clear();
                return;
            }
            self.pending.insert(id);
        }
    }

    fn observe<A: Asset>(&mut self, events: impl Iterator<Item = AssetEvent<A>>) {
        for event in events {
            // Removed 只表示主世界存储已移除。最后一个强句柄释放才触发渲染卸载。
            if let AssetEvent::Unused { id } = event {
                self.pending.remove(&id.untyped());
            }
        }
    }

    fn check(&self) -> Result<(), SceneError> {
        match &self.tracking {
            Tracking::Detached | Tracking::Attached => Ok(()),
            Tracking::Failed(error) => Err(error.clone()),
        }
    }

    fn take_ready(&mut self) -> Option<Arc<AtomicBool>> {
        if self.issued || !self.pending.is_empty() || self.check().is_err() {
            return None;
        }
        let ready = self.waiter.upgrade()?;
        self.issued = true;
        Some(ready)
    }
}

/// 记录主世界已经移除、但渲染可能仍持有的资产。应用与渲染各自只在调度边界访问。
#[derive(Clone, Default)]
pub(crate) struct GpuReleases(Arc<Mutex<Releases>>);

impl GpuReleases {
    pub(crate) fn record(&self, ids: impl IntoIterator<Item = UntypedAssetId>) {
        if let Ok(mut state) = self.0.lock() {
            state.record(ids, MAX_PENDING_GPU_RELEASES);
        }
    }

    pub(super) fn fence(&self) -> Result<ReleaseFence, SceneError> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| SceneError::GpuReleaseUnavailable)?;
        state.check()?;
        if state
            .waiter
            .upgrade()
            .is_some_and(|ready| !ready.load(Ordering::Acquire))
        {
            return Err(SceneError::GpuReleaseBusy);
        }
        let submitted = if matches!(state.tracking, Tracking::Attached) {
            let ready = Arc::new(AtomicBool::new(false));
            state.issued = false;
            state.waiter = Arc::downgrade(&ready);
            Some(ready)
        } else {
            None
        };
        Ok(ReleaseFence {
            releases: self.clone(),
            submitted,
        })
    }
}

pub(super) struct ReleaseFence {
    releases: GpuReleases,
    submitted: Option<Arc<AtomicBool>>,
}

impl ReleaseFence {
    pub(super) fn completed(&self) -> Result<bool, SceneError> {
        self.releases
            .0
            .lock()
            .map_err(|_| SceneError::GpuReleaseUnavailable)?
            .check()?;
        Ok(self
            .submitted
            .as_ref()
            .is_none_or(|ready| ready.load(Ordering::Acquire)))
    }
}

#[derive(Resource)]
struct FrameRelease(GpuReleases);

pub(crate) fn install(app: &mut App) {
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .add_systems(ExtractSchedule, extract)
            .add_systems(RenderStartup, invalidate_previous_device)
            .add_systems(Render, submit_fence.in_set(RenderSystems::PostCleanup));
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 的 Extract 系统参数按值接收，提取期间只读主世界资源"
)]
fn extract(
    mut commands: Commands<'_, '_>,
    current: Option<Res<'_, FrameRelease>>,
    resources: Extract<Option<Res<'_, TerrainResources>>>,
    mut meshes: Extract<MessageReader<AssetEvent<Mesh>>>,
    mut materials: Extract<MessageReader<AssetEvent<TerrainMaterial>>>,
    mut buffers: Extract<MessageReader<AssetEvent<ShaderBuffer>>>,
    mut images: Extract<MessageReader<AssetEvent<Image>>>,
) {
    let Some(resources) = resources.as_ref() else {
        return;
    };
    let releases = resources.gpu_releases();
    let Ok(mut state) = releases.0.lock() else {
        return;
    };
    if matches!(state.tracking, Tracking::Detached) {
        state.tracking = Tracking::Attached;
    }
    state.observe(meshes.read().copied());
    state.observe(materials.read().copied());
    state.observe(buffers.read().copied());
    state.observe(images.read().copied());
    drop(state);
    if current.is_none_or(|current| !Arc::ptr_eq(&current.0.0, &releases.0)) {
        commands.insert_resource(FrameRelease(releases.clone()));
    }
}

fn invalidate_previous_device(mut started: Local<'_, bool>, frame: Option<Res<'_, FrameRelease>>) {
    if std::mem::replace(&mut *started, true)
        && let Some(frame) = frame
        && let Ok(mut state) = frame.0.0.lock()
    {
        state.tracking = Tracking::Failed(SceneError::GpuReleaseUnavailable);
    }
}

fn submit_fence(frame: Option<Res<'_, FrameRelease>>, queue: Res<'_, RenderQueue>) {
    let ready = frame.and_then(|frame| frame.0.0.lock().ok()?.take_ready());
    if let Some(ready) = ready {
        // 此帧的资产卸载、绘制提交和清理已按 Render 调度完成。
        queue
            .into_inner()
            .on_submitted_work_done(move || ready.store(true, Ordering::Release));
    }
}

#[cfg(test)]
mod tests {
    use bevy_asset::AssetId;

    use super::*;

    // 主世界的 Removed 不解除等待；所有 Unused 被观察后仍需等待 GPU 回报。
    #[test]
    fn scene_fence_waits_for_handle_release_then_queue_completion() {
        let releases = GpuReleases::default();
        releases.0.lock().unwrap().tracking = Tracking::Attached;
        let mesh = AssetId::<Mesh>::default();
        let buffer = AssetId::<ShaderBuffer>::default();
        releases.record([mesh.untyped(), buffer.untyped()]);
        let fence = releases.fence().unwrap();
        let ready = {
            let mut state = releases.0.lock().unwrap();
            state.observe([AssetEvent::Removed { id: mesh }].into_iter());
            state.observe([AssetEvent::Unused { id: buffer }].into_iter());
            assert!(state.take_ready().is_none());
            state.observe([AssetEvent::Unused { id: mesh }].into_iter());
            state.take_ready().unwrap()
        };
        assert!(!fence.completed().unwrap());
        ready.store(true, Ordering::Release);
        assert!(fence.completed().unwrap());
    }

    // 跟踪超限后无法证明完整释放，后续空集合也不会通过退役门槛。
    #[test]
    fn release_tracking_overflow_cannot_masquerade_as_an_empty_queue() {
        let mut state = Releases {
            tracking: Tracking::Attached,
            ..Releases::default()
        };
        let mesh = AssetId::<Mesh>::default().untyped();
        let buffer = AssetId::<ShaderBuffer>::default().untyped();
        state.record([mesh, mesh], 1);
        assert_eq!(state.check(), Ok(()));
        state.record([buffer], 1);
        assert_eq!(state.check(), Err(SceneError::GpuReleaseCapacity));
        assert!(state.take_ready().is_none());
    }
}
