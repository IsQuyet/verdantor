use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use bevy::prelude::*;
use character::{Pose, WalkIntent};
use mesh::{InteractionGeometry, InteractionScratch, MeshError};
use net::{MotionRejection, SessionId};
use query::TerrainChunk;
use replica::{
    ClientSession, ConfirmedView, ConnectionStatus, MotionQueueError, MotionReplay, SyncState,
};
use space::ChunkKey;
use voxel::Lookup;

use crate::{
    camera::{CameraFrame, FlyCamera},
    input::GameInputPolicy,
    walk,
};

use super::state::{ClientRuntime, GROUP};

const INDEX_LIMIT: usize = 16;
const BUILD_BYTES: usize = 4 * 1024 * 1024;

pub(super) struct Walking {
    pub(super) spawn: Pose,
    session: Option<SessionId>,
    elapsed: Duration,
    terrain: HashMap<ChunkKey, TerrainChunk>,
    rejection: Option<MotionRejection>,
    bootstrap_queued: bool,
}

impl Walking {
    pub(super) fn new(spawn: Pose) -> Self {
        Self {
            spawn,
            session: None,
            elapsed: Duration::ZERO,
            terrain: HashMap::new(),
            rejection: None,
            bootstrap_queued: false,
        }
    }

    fn update(
        &mut self,
        session: &mut ClientSession,
        delta: Duration,
        input: WalkIntent,
    ) -> Result<Pose, String> {
        if self.session != Some(session.id()) {
            *self = Self::new(self.spawn);
            self.session = Some(session.id());
        }
        if session.status() != ConnectionStatus::Online {
            self.elapsed = Duration::ZERO;
            return Ok(session.motion_prediction().unwrap_or(self.spawn));
        }
        if let Some(reason) = session.take_motion_rejection() {
            if reason == MotionRejection::NoSafeSpawn {
                return Err("出生点附近没有可安全站立的位置".to_owned());
            }
            if self.rejection != Some(reason) {
                warn!("宿主暂未采用角色输入：{reason:?}");
            }
            self.rejection = Some(reason);
            self.bootstrap_queued = false;
        }
        let Some(view) = session.replica(GROUP).and_then(|replica| {
            let view = replica.confirmed();
            (replica.state() == SyncState::Following
                && replica.subscription() == view.subscription())
            .then(|| Arc::clone(view))
        }) else {
            self.elapsed = Duration::ZERO;
            return Ok(session.motion_prediction().unwrap_or(self.spawn));
        };
        // 首次用静止步取得可信出生。先在对应确认视图采用这个姿势，再允许排队普通输入，
        // 以免未准备的预测几何让相机继续停在搜索参考点。
        if session.motion_prediction().is_none() {
            self.elapsed = Duration::ZERO;
            if session.motion_authority().is_none() && !self.bootstrap_queued {
                self.bootstrap_queued = queue(session, WalkIntent::IDLE)?;
            }
        } else {
            // 每个固定步推进重力，窗口满时丢弃积压时间。
            self.elapsed = self.elapsed.saturating_add(delta.min(walk::STEP * 2));
            while self.elapsed >= walk::STEP {
                self.elapsed -= walk::STEP;
                if !queue(session, input)? {
                    self.elapsed = Duration::ZERO;
                    break;
                }
            }
        }
        let mut read = HashSet::new();
        let outcome = session
            .replay_motion(GROUP, |key| {
                read.insert(key);
                self.terrain.get(&key)
            })
            .map_err(|error| format!("角色预测失败：{error}"))?;
        if let MotionReplay::NotReady(key) = outcome {
            self.prepare(&view, key, &read)?;
        }
        Ok(session.motion_prediction().unwrap_or(self.spawn))
    }

    fn prepare(
        &mut self,
        view: &ConfirmedView,
        key: ChunkKey,
        read: &HashSet<ChunkKey>,
    ) -> Result<(), String> {
        if self.terrain.len() >= INDEX_LIMIT && !self.terrain.contains_key(&key) {
            // 只淘汰完整回放尚未读取的索引，避免把本次所需的前缀逐帧淘汰。
            self.terrain.retain(|used, _| read.contains(used));
            if self.terrain.len() >= INDEX_LIMIT {
                return Err("角色预测所需区块超过索引容量".to_owned());
            }
        }
        let result = {
            #[cfg(feature = "profiling")]
            let _geometry =
                tracing::info_span!(target: "verdantor::profiling", "app.motion.geometry",
                root = ?key, terrain_at = ?view.at())
                .entered();
            InteractionGeometry::build(
                key,
                |source| match view.snapshot(source) {
                    Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                    Lookup::NotResident => Lookup::NotResident,
                },
                &mut InteractionScratch::default(),
                BUILD_BYTES,
            )
        };
        let source = match result {
            Ok(source) => source,
            Err(MeshError::MissingChunk { key }) => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", missing = ?key, "app.motion.wait_terrain");
                #[cfg(not(feature = "profiling"))]
                let _ = key;
                return Ok(());
            }
            Err(error) => return Err(format!("角色碰撞几何准备失败：{error}")),
        };
        let terrain = {
            #[cfg(feature = "profiling")]
            let _index = tracing::info_span!(target: "verdantor::profiling", "app.motion.index",
                root = ?key, source_bytes = source.retained_bytes())
            .entered();
            TerrainChunk::build(Arc::new(source))
                .map_err(|error| format!("角色碰撞索引准备失败：{error}"))?
        };
        self.terrain.insert(key, terrain);
        Ok(())
    }
}

fn queue(session: &mut ClientSession, intent: WalkIntent) -> Result<bool, String> {
    match session.queue_motion(intent) {
        Ok(()) => Ok(true),
        Err(MotionQueueError::Full) => Ok(false),
        Err(error) => Err(format!("角色输入提交失败：{error}")),
    }
}

fn intent(keys: &ButtonInput<KeyCode>, rotation: Quat) -> Result<WalkIntent, character::MoveError> {
    let (yaw, _, _) = rotation.to_euler(EulerRot::YXZ);
    let forward =
        f32::from(i8::from(keys.pressed(KeyCode::KeyW)) - i8::from(keys.pressed(KeyCode::KeyS)));
    let right =
        f32::from(i8::from(keys.pressed(KeyCode::KeyD)) - i8::from(keys.pressed(KeyCode::KeyA)));
    let axes = Vec2::new(right, -forward)
        .normalize_or_zero()
        .rotate(Vec2::from_angle(-yaw));
    WalkIntent::new(
        axes.clamp(Vec2::NEG_ONE, Vec2::ONE)
            .to_array()
            .map(f64::from),
    )
}

pub(super) fn enabled(runtime: Res<'_, ClientRuntime>) -> bool {
    runtime.into_inner().walking.is_some()
}

pub(super) fn drive(
    mut runtime: ResMut<'_, ClientRuntime>,
    mut session: ResMut<'_, ClientSession>,
    time: Res<'_, Time>,
    keys: Res<'_, ButtonInput<KeyCode>>,
    policy: Res<'_, GameInputPolicy>,
    mut frame: ResMut<'_, CameraFrame>,
    mut camera: Single<'_, '_, &mut Transform, With<FlyCamera>>,
) {
    if runtime.has_fault() {
        return;
    }
    let Some(walking) = &mut runtime.walking else {
        return;
    };
    let input = if policy.into_inner().movement {
        match intent(keys.into_inner(), camera.rotation) {
            Ok(input) => input,
            Err(error) => {
                runtime.fail(format!("角色输入无效：{error}"));
                return;
            }
        }
    } else {
        WalkIntent::IDLE
    };
    #[cfg(feature = "profiling")]
    let _walk = tracing::info_span!(target: "verdantor::profiling", "app.motion.update",
        session = ?session.id(), cached_indexes = walking.terrain.len())
    .entered();
    match walking.update(&mut session, time.into_inner().delta(), input) {
        Ok(pose) => {
            frame.0 = pose.frame();
            camera.translation = walk::eye(pose);
        }
        Err(error) => runtime.fail(error),
    }
}
