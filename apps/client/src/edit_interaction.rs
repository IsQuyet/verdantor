//! M6 阶段客户端体素拾取、单格放置/移除输入路由与确认状态展示。
//!
//! 本模块的网格步进拾取仅服务于 M6 闭环验证，待 M7 `query` 落地后替换。

use bevy::{ecs::system::SystemParam, prelude::*};
use edit::{EditContent, EditMode, EditShape, Precondition};
use net::{EditOutcome, EditRejectReason};
use replica::{ClientSession, ConfirmedView, ConnectionStatus};
use space::{CELL_EDGE_METERS, ChunkKey, Frame, LocalVoxel, WorldPos};
use voxel::{BlockId, ChunkIndex, ColumnKind, Lookup};
use world_state::{CommitPoint, SavedWatermark, WorldRun};

use crate::{
    camera::{CameraFrame, FlyCamera},
    input::GameInputPolicy,
    runtime::{ClientRuntime, ClientWork, GROUP},
    world_owner::WorldOwner,
    world_switch::{WorldSwitch, allows_world_controls},
};

/// 单格编辑视线拾取的最大距离（米）。
const PICK_REACH_METERS: f64 = 12.0;

/// M6A 放置方块使用的基础内容稳定名。
const PLACE_BLOCK_NAME: &str = "verdantor:stone_cube";

/// 视线命中结果，包含命中实心格及放置所用的前一个相邻空格。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VoxelHit {
    pub(crate) hit: WorldPos,
    pub(crate) place: Option<WorldPos>,
    pub(crate) has_block: bool,
    pub(crate) has_natural: bool,
}

/// 客户端窗口栏展示的编辑生效、保存故障与保存水位状态。
#[derive(Debug, Default, Resource)]
pub(crate) struct EditInteractionState {
    run: Option<WorldRun>,
    last_applied: Option<CommitPoint>,
    last_status: Option<String>,
    saved_watermark: Option<SavedWatermark>,
    save_fault: Option<String>,
    exit_abandon_armed: bool,
}

impl EditInteractionState {
    #[cfg(test)]
    pub(crate) const fn last_applied(&self) -> Option<CommitPoint> {
        self.last_applied
    }

    pub(crate) fn reset_for_world(&mut self, run: WorldRun) {
        self.run = Some(run);
        self.last_applied = None;
        self.last_status = None;
        self.saved_watermark = None;
        self.save_fault = None;
        self.exit_abandon_armed = false;
    }

    pub(crate) fn set_status(&mut self, status: String) {
        self.last_status = Some(status);
    }

    pub(crate) fn record_save_fault(&mut self, fault: String, arm_exit_abandon: bool) {
        self.save_fault = Some(fault);
        if arm_exit_abandon {
            self.exit_abandon_armed = true;
        }
    }

    /// 存在保存故障时首次 Esc 或关闭窗口仅武装确认并返回 `false`，二次确认放弃并返回 `true`。
    pub(crate) fn confirm_exit_on_save_fault(&mut self) -> bool {
        if self.save_fault.is_none() {
            return true;
        }
        if self.exit_abandon_armed {
            true
        } else {
            self.exit_abandon_armed = true;
            false
        }
    }

    pub(crate) fn title_suffix(&self, persistent: bool) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(fault) = &self.save_fault {
            if self.exit_abandon_armed {
                parts.push(format!(
                    "保存故障（F9 重试 / 再次 Esc 或关闭窗口强制放弃退出）：{fault}"
                ));
            } else {
                parts.push(format!("保存故障（F9 重试）：{fault}"));
            }
        }
        if let Some(at) = self.last_applied {
            let label = if !persistent {
                "已生效（临时世界）"
            } else if self
                .saved_watermark
                .is_some_and(|watermark| watermark.covers(at).unwrap_or(false))
            {
                "已保存"
            } else {
                "已生效未落盘"
            };
            parts.push(format!("提交 #{}（{label}）", at.seq().value()));
        }
        if let Some(status) = &self.last_status {
            parts.push(status.clone());
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" · "))
        }
    }
}

pub(crate) fn install(app: &mut App) {
    app.init_resource::<EditInteractionState>().add_systems(
        Update,
        (handle_edit_input, poll_edit_outcomes)
            .chain()
            .in_set(ClientWork::Demand),
    );
}

#[derive(SystemParam)]
struct EditInput<'w> {
    keys: Option<Res<'w, ButtonInput<KeyCode>>>,
    buttons: Option<Res<'w, ButtonInput<MouseButton>>>,
    policy: Res<'w, GameInputPolicy>,
    phase: Option<Res<'w, WorldSwitch>>,
}

fn handle_edit_input(
    input: EditInput<'_>,
    camera: Single<'_, '_, &Transform, With<FlyCamera>>,
    frame: Res<'_, CameraFrame>,
    runtime: Res<'_, ClientRuntime>,
    mut session: ResMut<'_, ClientSession>,
    mut state: ResMut<'_, EditInteractionState>,
) {
    let runtime = runtime.into_inner();
    if runtime.smoke_active()
        || runtime.has_fault()
        || !allows_world_controls(input.phase.map(Res::into_inner))
        || session.status() != ConnectionStatus::Online
    {
        return;
    }
    let policy = input.policy.into_inner();
    let remove_pressed = policy.look
        && input
            .buttons
            .as_deref()
            .is_some_and(|buttons| buttons.just_pressed(MouseButton::Left));
    let place_pressed = (policy.shortcuts
        && input
            .keys
            .as_deref()
            .is_some_and(|keys| keys.just_pressed(KeyCode::KeyF)))
        || (policy.look
            && input
                .buttons
                .as_deref()
                .is_some_and(|buttons| buttons.just_pressed(MouseButton::Middle)));
    if !remove_pressed && !place_pressed {
        return;
    }
    let Some(view) = session
        .replica(GROUP)
        .map(|replica| std::sync::Arc::clone(replica.confirmed()))
    else {
        return;
    };
    let camera = camera.into_inner();
    let Some(hit) = pick_voxel(
        frame.into_inner().0,
        camera.translation,
        camera.forward(),
        view.as_ref(),
        PICK_REACH_METERS,
    ) else {
        return;
    };
    let request = if remove_pressed {
        let column = if hit.has_block {
            ColumnKind::Block
        } else {
            ColumnKind::Natural
        };
        Some((
            EditShape::Voxel(hit.hit),
            EditMode::Remove(column),
            Precondition::None,
        ))
    } else {
        let Some(place_pos) = hit.place else {
            return;
        };
        let Some(block_id) = view
            .chunks()
            .next()
            .and_then(|snapshot| snapshot.data().content().block_id(PLACE_BLOCK_NAME))
        else {
            state.last_status = Some("当前内容包缺少基础石块".to_owned());
            return;
        };
        Some((
            EditShape::Voxel(place_pos),
            EditMode::Place(EditContent::Block(block_id)),
            Precondition::Expect {
                pos: place_pos,
                content: EditContent::Block(BlockId(0)),
            },
        ))
    };
    let Some((shape, mode, precondition)) = request else {
        return;
    };
    match session.submit_edit(shape, mode, precondition) {
        Ok(op_id) => info!(
            "提交编辑 op={} shape={shape:?} mode={mode:?}",
            op_id.value()
        ),
        Err(error) => {
            warn!("提交编辑失败：{error}");
            state.last_status = Some(format!("提交失败：{error}"));
        }
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 系统按值注入 Option<NonSend> 参数"
)]
fn poll_edit_outcomes(
    mut session: ResMut<'_, ClientSession>,
    mut state: ResMut<'_, EditInteractionState>,
    keys: Option<Res<'_, ButtonInput<KeyCode>>>,
    policy: Res<'_, GameInputPolicy>,
    owner: Option<NonSend<'_, WorldOwner>>,
) {
    let keys = keys.map(Res::into_inner);
    let run = session.run();
    if state.run != Some(run) {
        state.reset_for_world(run);
    }
    // 同运行重连前保留已知水位，不以新会话尚未到达初值时的 None 倒退展示。
    if let Some(watermark) = session.saved_watermark() {
        state.saved_watermark = Some(watermark);
    }
    if let Some(owner) = owner.as_deref() {
        if let Some(fault) = owner.storage_status().and_then(|status| status.fault) {
            state.save_fault = Some(fault.to_string());
            if policy.into_inner().shortcuts
                && keys.is_some_and(|keys| keys.just_pressed(KeyCode::F9))
                && owner.retry_save()
            {
                state.last_status = Some("已发起原批重试保存".to_owned());
                state.exit_abandon_armed = false;
            }
        } else {
            state.save_fault = None;
            state.exit_abandon_armed = false;
        }
    }
    for (op_id, outcome) in session.drain_edit_outcomes() {
        match outcome {
            EditOutcome::Applied { at } => {
                info!(
                    "编辑已权威生效 op={} commit={}",
                    op_id.value(),
                    at.seq().value()
                );
                state.last_applied = Some(at);
                state.last_status = None;
            }
            EditOutcome::NoChange => {
                state.last_status = Some("编辑无变化".to_owned());
            }
            EditOutcome::Rejected(reason) => {
                let text = reject_label(reason);
                warn!("编辑被拒绝 op={} reason={reason:?}", op_id.value());
                state.last_status = Some(format!("拒绝：{text}"));
            }
        }
    }
}

const fn reject_label(reason: EditRejectReason) -> &'static str {
    match reason {
        EditRejectReason::NotResident(_) => "目标区域未加载",
        EditRejectReason::InvalidContent => "内容非法",
        EditRejectReason::TargetOccupied => "目标格已占用",
        EditRejectReason::CoexistenceConflict => "共存规则冲突",
        EditRejectReason::PreconditionFailed => "前置状态已变",
        EditRejectReason::Conflict => "并发修改冲突",
        EditRejectReason::Capacity => "驻留预算不足",
        EditRejectReason::Backpressure => "保存队列背压",
        EditRejectReason::SaveFault => "保存故障停写",
        EditRejectReason::ContentMismatch => "内容版本不符",
    }
}

/// 沿相机视线在已确认视图上做三维网格步进（DDA），遇未驻留区域立即停止。
pub(crate) fn pick_voxel(
    frame: Frame,
    origin: Vec3,
    direction: Dir3,
    view: &ConfirmedView,
    max_meters: f64,
) -> Option<VoxelHit> {
    let dir = direction.as_dvec3();
    let max_cells = max_meters / CELL_EDGE_METERS;
    if !max_cells.is_finite() || max_cells <= 0.0 || !origin.is_finite() {
        return None;
    }
    let start = origin.as_dvec3() / CELL_EDGE_METERS;
    let floored = start.floor();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "相机局部坐标经 rebase 限制在 1000m 内，格坐标远在 i32 范围内"
    )]
    let mut cell = [floored.x as i32, floored.y as i32, floored.z as i32];
    let step = [
        if dir.x >= 0.0 { 1_i32 } else { -1_i32 },
        if dir.y >= 0.0 { 1_i32 } else { -1_i32 },
        if dir.z >= 0.0 { 1_i32 } else { -1_i32 },
    ];
    let delta = [axis_delta(dir.x), axis_delta(dir.y), axis_delta(dir.z)];
    let mut t_max = [
        axis_initial_t(start.x, floored.x, dir.x),
        axis_initial_t(start.y, floored.y, dir.y),
        axis_initial_t(start.z, floored.z, dir.z),
    ];

    let mut previous_air = None;
    let max_steps = 256_usize;
    for _ in 0..max_steps {
        let pos = frame.to_world_voxel(LocalVoxel(cell)).ok()?;
        let Lookup::Known(snapshot) = view.snapshot(ChunkKey::containing(pos)) else {
            return None;
        };
        let sample = snapshot.data().data().get(ChunkIndex::containing(pos));
        let has_block = sample.block.0 != 0;
        let has_natural = sample.natural.is_inside();
        if has_block || has_natural {
            return Some(VoxelHit {
                hit: pos,
                place: previous_air,
                has_block,
                has_natural,
            });
        }
        previous_air = Some(pos);

        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        if t_max[axis] > max_cells {
            break;
        }
        cell[axis] = cell[axis].checked_add(step[axis])?;
        t_max[axis] += delta[axis];
    }
    None
}

fn axis_delta(component: f64) -> f64 {
    if component.abs() < 1e-12 {
        f64::INFINITY
    } else {
        (1.0 / component).abs()
    }
}

fn axis_initial_t(coord: f64, cell_floor: f64, component: f64) -> f64 {
    if component > 1e-12 {
        (cell_floor + 1.0 - coord) / component
    } else if component < -1e-12 {
        (coord - cell_floor) / -component
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use world_state::{CommitSeq, RunEpoch, WorldId};

    fn run(epoch: u64) -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::new(std::num::NonZeroU64::new(epoch).unwrap()),
        }
    }

    // 切换世界运行会清理旧提交与故障展示，保存故障下退出需二次确认且旧提交不遮挡新拒绝。
    #[test]
    fn edit_state_resets_across_runs_and_guards_exit_on_save_fault() {
        let r1 = run(1);
        let r2 = run(2);
        let at1 = CommitPoint::new(r1, CommitSeq::new(1));
        let mut state = EditInteractionState::default();
        state.reset_for_world(r1);
        state.last_applied = Some(at1);
        state.saved_watermark = Some(SavedWatermark::from_confirmed(at1));
        state.set_status("拒绝：目标格已占用".to_owned());
        let suffix = state.title_suffix(true).unwrap();
        assert!(suffix.contains("提交 #1（已保存）"));
        assert!(suffix.contains("拒绝：目标格已占用"));
        assert!(
            state
                .title_suffix(false)
                .unwrap()
                .contains("提交 #1（已生效（临时世界））")
        );

        state.save_fault = Some("磁盘满".to_owned());
        assert!(!state.confirm_exit_on_save_fault());
        assert!(
            state
                .title_suffix(true)
                .unwrap()
                .contains("再次 Esc 或关闭窗口强制放弃退出")
        );
        assert!(state.confirm_exit_on_save_fault());

        state.reset_for_world(r2);
        assert_eq!(state.last_applied(), None);
        assert_eq!(state.title_suffix(true), None);
        assert!(state.confirm_exit_on_save_fault());
    }
}
