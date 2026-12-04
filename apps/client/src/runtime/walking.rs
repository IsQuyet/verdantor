use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use bevy::prelude::*;
use character::{Pose, WalkIntent};
use mesh::{InteractionGeometry, InteractionScratch, MeshError};
use net::{MotionRejection, MovementSwitchOutcome, SessionId};
use player_controls::{Action, Bindings};
use query::TerrainChunk;
use replica::{ClientSession, ConfirmedView, ConnectionStatus, MotionReplay, SyncState};
use space::ChunkKey;
use voxel::Lookup;

use crate::{
    camera::{CameraFrame, FlyCamera},
    controls::Controls,
    input::GameInputPolicy,
    walk,
    world_switch::{self, WorldSwitch},
};

use super::{
    state::{ClientRuntime, GROUP},
    walk_input::{InputSteps, Sample},
};

const INDEX_LIMIT: usize = 16;
const BUILD_BYTES: usize = 4 * 1024 * 1024;
// 即使松键，也在权威水位前方保留少量纯本地预测，连续推进下落。
const IDLE_PREDICTION_TICKS: u64 = 2;

pub(super) struct Walking {
    pub(super) spawn: Pose,
    session: Option<SessionId>,
    switched: bool,
    input_steps: InputSteps,
    terrain: HashMap<ChunkKey, TerrainChunk>,
    rejection: Option<MotionRejection>,
}

impl Walking {
    pub(super) fn new(spawn: Pose) -> Self {
        Self {
            spawn,
            session: None,
            switched: false,
            input_steps: InputSteps::default(),
            terrain: HashMap::new(),
            rejection: None,
        }
    }

    fn update(
        &mut self,
        session: &mut ClientSession,
        delta: Duration,
        input: Option<Sample>,
    ) -> Result<Pose, String> {
        if self.session != Some(session.id()) {
            *self = Self::new(self.spawn);
            self.session = Some(session.id());
        }
        if session.status() != ConnectionStatus::Online {
            self.input_steps.skip_sampling();
            return Ok(session.motion_prediction().unwrap_or(self.spawn));
        }
        if let Some(reason) = session.take_motion_rejection() {
            if reason == MotionRejection::NoSafeSpawn {
                return Err("出生点附近没有可安全站立的位置".to_owned());
            }
            if self.rejection != Some(reason) {
                warn!("宿主暂未采用角色出生：{reason:?}");
            }
            self.rejection = Some(reason);
        }
        let Some(view) = session.replica(GROUP).and_then(|replica| {
            let view = replica.confirmed();
            (replica.state() == SyncState::Following
                && replica.subscription() == view.subscription())
            .then(|| Arc::clone(view))
        }) else {
            self.input_steps.skip_sampling();
            return Ok(session.motion_prediction().unwrap_or(self.spawn));
        };
        session
            .request_motion_spawn()
            .map_err(|error| format!("角色出生请求失败：{error}"))?;
        // 先采用对应确认视图上的出生姿势，再从当前连接的开放槽开始采样。
        if let (Some(input), Some(progress), Some(window), Some(_)) = (
            input,
            session.motion_stream_progress(),
            session.motion_stream_window(),
            session.motion_prediction(),
        ) {
            self.input_steps
                .queue(
                    progress.through_tick(),
                    window,
                    delta,
                    input,
                    |tick, intent| session.queue_motion_at(tick, intent),
                )
                .map_err(|error| format!("角色输入提交失败：{error}"))?;
        } else {
            self.input_steps.skip_sampling();
        }
        let mut read = HashSet::new();
        let outcome = session
            .replay_motion_stream(GROUP, IDLE_PREDICTION_TICKS, |key| {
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

fn intent(
    mut active: impl FnMut(Action) -> bool,
    yaw: f32,
) -> Result<Option<WalkIntent>, character::MoveError> {
    let forward = f32::from(i8::from(active(Action::Forward)) - i8::from(active(Action::Backward)));
    let right =
        f32::from(i8::from(active(Action::StrafeRight)) - i8::from(active(Action::StrafeLeft)));
    let axes = Vec2::new(right, -forward);
    if axes == Vec2::ZERO {
        return Ok(None);
    }
    WalkIntent::new(
        axes.normalize()
            .rotate(Vec2::from_angle(-yaw))
            .clamp(Vec2::NEG_ONE, Vec2::ONE)
            .to_array()
            .map(f64::from),
    )
    .map(Some)
}

fn sample(
    bindings: &Bindings,
    keys: &ButtonInput<KeyCode>,
    rotation: Quat,
) -> Result<Sample, character::MoveError> {
    let (yaw, _, _) = rotation.to_euler(EulerRot::YXZ);
    let is_held = |action| bindings.any_key(action, |key| keys.pressed(key));
    let held = intent(is_held, yaw)?;
    // 同帧松开的短按可以加入方向；同一动作已有任一键按住时无需再排短按。
    let mut has_tap = false;
    let tap = intent(
        |action| {
            if is_held(action) {
                return true;
            }
            let tapped = bindings.any_key(action, |key| {
                keys.just_pressed(key) && keys.just_released(key)
            });
            has_tap |= tapped;
            tapped
        },
        yaw,
    )?;
    Ok(Sample {
        held,
        tap: tap.filter(|_| has_tap),
        jump: bindings.just_pressed(Action::Jump, Some(keys), None),
    })
}

#[cfg(test)]
impl ClientRuntime {
    pub(crate) fn latest_walk_input_target(&self) -> Option<std::num::NonZeroU64> {
        self.world.walking.as_ref()?.input_steps.latest_target()
    }
}

pub(super) fn session_replaced(runtime: &mut ClientRuntime) {
    runtime.set_movement_rejection(None);
    if runtime
        .world
        .walking
        .as_ref()
        .is_some_and(|walking| walking.switched)
    {
        // 手动落脚只对原会话成立。新会话从飞行接管当前相机，可重新请求落脚。
        runtime.world.walking = None;
    }
}

pub(super) fn apply_switch(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Option<ResMut<'_, CameraFrame>>,
    camera: Option<Single<'_, '_, &mut Transform, With<FlyCamera>>>,
) {
    // 只在相机可接管时消费回执；无相机的局部运行可继续处理连接和地形。
    let (Some(mut frame), Some(mut camera)) = (frame, camera) else {
        return;
    };
    match session.take_movement_switch_outcome() {
        Some(MovementSwitchOutcome::Flying) => {
            runtime.world.walking = None;
            runtime.set_movement_rejection(None);
        }
        Some(MovementSwitchOutcome::Walking { sampled, .. }) => {
            let mut walking = Walking::new(sampled.pose);
            walking.session = Some(session.id());
            walking.switched = true;
            runtime.world.walking = Some(walking);
            runtime.set_movement_rejection(None);
            frame.0 = sampled.pose.frame();
            camera.translation = walk::eye(sampled.pose);
        }
        Some(MovementSwitchOutcome::WalkRejected(reason)) => {
            runtime.set_movement_rejection(Some(reason));
        }
        None => {}
    }
}

pub(super) fn enabled(runtime: Res<'_, ClientRuntime>) -> bool {
    runtime.into_inner().world.walking.is_some()
}

pub(super) fn drive(
    mut runtime: ResMut<'_, ClientRuntime>,
    mut session: ResMut<'_, ClientSession>,
    time: Res<'_, Time>,
    keys: Res<'_, ButtonInput<KeyCode>>,
    (policy, phase, controls): (
        Res<'_, GameInputPolicy>,
        Option<Res<'_, WorldSwitch>>,
        Res<'_, Controls>,
    ),
    mut frame: ResMut<'_, CameraFrame>,
    mut camera: Single<'_, '_, &mut Transform, With<FlyCamera>>,
) {
    if runtime.has_fault() {
        return;
    }
    let Some(walking) = &mut runtime.world.walking else {
        return;
    };
    if session.movement_switch_pending() || !world_switch::allows_world_controls(phase.as_deref()) {
        walking.input_steps.skip_sampling();
        return;
    }
    let input = if policy.into_inner().movement {
        match sample(&controls.into_inner().0, keys.into_inner(), camera.rotation) {
            Ok(input) => Some(input),
            Err(error) => {
                runtime.fail(format!("角色输入无效：{error}"));
                return;
            }
        }
    } else {
        None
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

#[cfg(test)]
mod tests {
    use std::{convert::Infallible, num::NonZeroU64};

    use bevy::{
        ecs::schedule::{Schedules, SingleThreadedExecutor},
        input::{
            ButtonState, InputPlugin,
            keyboard::{Key, KeyboardInput},
        },
    };

    use super::*;

    // 同方向的备用键短按保持现有持续移动，不额外排步，也不依赖绑定顺序。
    #[test]
    fn tapping_an_alternate_key_does_not_repeat_a_held_direction() {
        use player_controls::Trigger::Key;

        let mut keys = ButtonInput::default();
        keys.press(KeyCode::KeyW);
        keys.press(KeyCode::KeyE);
        keys.release(KeyCode::KeyE);
        for pair in [
            [KeyCode::KeyE, KeyCode::KeyW],
            [KeyCode::KeyW, KeyCode::KeyE],
        ] {
            let bindings = Bindings::default()
                .replacing(Action::Forward, &pair.map(Key))
                .unwrap();
            let input = sample(&bindings, &keys, Quat::IDENTITY).unwrap();
            assert!(input.held.is_some());
            assert!(input.tap.is_none());
        }
    }

    // Bevy 同帧投影的移动和跳跃短按合成一个未来槽，后续空输入不重发。
    #[test]
    fn keyboard_edges_in_one_frame_queue_one_walk_intent() {
        let mut app = App::new();
        app.add_plugins(InputPlugin);
        // 这组键沿只需要串行投影，让正式运行夹具负责初始化全局线程池。
        for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
            schedule.set_executor(SingleThreadedExecutor::new());
        }
        let world = app.world_mut();
        let window = world.spawn_empty().id();
        for (key_code, logical_key) in [
            (KeyCode::KeyD, Key::Character("d".into())),
            (KeyCode::Space, Key::Space),
        ] {
            for state in [ButtonState::Pressed, ButtonState::Released] {
                world.write_message(KeyboardInput {
                    key_code,
                    logical_key: logical_key.clone(),
                    state,
                    text: None,
                    repeat: false,
                    window,
                });
            }
        }
        let mut steps = InputSteps::default();
        let mut sent = Vec::new();
        let through = NonZeroU64::new(10).unwrap();
        let window = NonZeroU64::new(8).unwrap();
        for (through, delta) in [
            (through, walk::STEP / 2),
            (through.saturating_add(1), walk::STEP * 2),
        ] {
            app.update();
            let input = sample(
                &Bindings::default(),
                app.world().resource::<ButtonInput<KeyCode>>(),
                Quat::IDENTITY,
            )
            .unwrap();
            steps
                .queue(through, window, delta, input, |tick, intent| {
                    sent.push((tick.get(), intent));
                    Ok::<_, Infallible>(())
                })
                .unwrap();
        }
        assert_eq!(
            sent,
            [(13, WalkIntent::new([1.0, 0.0]).unwrap().with_jump())]
        );
    }

    // 按住空格时只有下沿请求起跳，连发按压消息不产生第二个下沿。
    #[test]
    fn holding_space_only_requests_jump_on_the_press_edge() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::Space);
        assert!(
            sample(&Bindings::default(), &keys, Quat::IDENTITY)
                .unwrap()
                .jump
        );
        keys.clear_just_pressed(KeyCode::Space);
        keys.press(KeyCode::Space);
        assert!(keys.pressed(KeyCode::Space));
        assert!(
            !sample(&Bindings::default(), &keys, Quat::IDENTITY)
                .unwrap()
                .jump
        );
    }
}
