use std::collections::HashSet;

use bevy::prelude::*;
use net::InterestApproval;
use replica::{ClientError, ClientSession, ConnectionStatus, PresentationView, ViewChangeScope};
use space::{ChunkKey, ChunkRange};

use crate::{
    camera::CameraFrame,
    camera::FlyCamera,
    config::{DEFAULT_RETENTION_EXTRA, required_input_halo_chunks},
    error::DemandError,
};

use super::state::{ClientRuntime, DISPLAY_GROUP, GROUP};

#[derive(Debug)]
pub(super) struct PendingView {
    pub(super) view: PresentationView,
    pub(super) scope: ViewChangeScope,
}

pub(super) fn demand(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    camera: Single<'_, '_, &Transform, With<FlyCamera>>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let result = if session.status() == ConnectionStatus::Online {
        update_targets(
            &mut session,
            &mut runtime,
            frame.into_inner().0,
            camera.into_inner().translation,
        )
    } else {
        capture_view_changes(&mut session, &mut runtime);
        apply_approved_targets(&mut session, &mut runtime)
    };
    if let Err(error) = result {
        runtime.fail(error.to_string());
    }
}

pub(super) fn update_targets(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
    frame: space::Frame,
    translation: Vec3,
) -> Result<(), DemandError> {
    let center = crate::camera::world_chunk(frame, translation)?;
    request_interest(session, runtime, center)?;
    capture_view_changes(session, runtime);
    apply_approved_targets(session, runtime)
}

fn request_interest(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
    center: ChunkKey,
) -> Result<(), DemandError> {
    if runtime.world.last_center == Some(center) && !runtime.world.interest_retry_pending {
        return Ok(());
    }
    let display_radius =
        u32::try_from(runtime.view_distance.radius()).map_err(DemandError::Capacity)?;
    match session.request(
        GROUP,
        center,
        display_radius,
        u32::from(required_input_halo_chunks()),
        DEFAULT_RETENTION_EXTRA,
        0,
    ) {
        Ok(subscription) => {
            runtime.world.interest_retry_pending = false;
            runtime.world.last_center = Some(center);
            if runtime.console_diagnostics() {
                info!(
                    "M5_TRACE interest_requested subscription_serial={} center={:?}",
                    subscription.serial().get(),
                    center.coords(),
                );
            }
        }
        Err(ClientError::AuditRetiring) => runtime.world.interest_retry_pending = true,
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

pub(super) fn capture_view_changes(session: &mut ClientSession, runtime: &mut ClientRuntime) {
    if let Some(changes) = session.take_presentation_changes(GROUP) {
        let (view, mut scope) = changes.into_parts();
        if let Some(pending) = runtime.world.pending_view.take() {
            scope = merge_scopes(pending.scope, scope, runtime.view_distance.input_chunks());
        }
        runtime.world.interaction.capture_view_change(&view);
        runtime.world.pending_view = Some(PendingView { view, scope });
        runtime.world.ready_nonempty = None;
    }
}

fn merge_scopes(previous: ViewChangeScope, next: ViewChangeScope, limit: usize) -> ViewChangeScope {
    let (ViewChangeScope::Keys(mut previous), ViewChangeScope::Keys(next)) = (previous, next)
    else {
        return ViewChangeScope::Reset;
    };
    for key in next {
        previous.insert(key);
        if previous.len() > limit {
            return ViewChangeScope::Reset;
        }
    }
    ViewChangeScope::Keys(previous)
}

pub(super) fn apply_approved_targets(
    session: &mut ClientSession,
    runtime: &mut ClientRuntime,
) -> Result<(), DemandError> {
    let Some(approval) = session.interest_approval(GROUP) else {
        if runtime
            .world
            .applied_approval
            .is_some_and(|previous| previous.subscription().session() == session.id())
        {
            let Some(display) = runtime.world.display.as_mut() else {
                return Ok(());
            };
            display.remove_group(DISPLAY_GROUP)?;
            runtime.world.applied_approval = None;
            runtime.world.ready_nonempty = None;
        }
        return Ok(());
    };
    let switching_session = runtime
        .world
        .applied_approval
        .is_some_and(|previous| previous.subscription().session() != session.id());
    let view = runtime
        .world
        .pending_view
        .as_ref()
        .map(|pending| pending.view.clone())
        .or_else(|| session.presentation(GROUP));
    let Some(view) = view else {
        return Ok(());
    };
    // 新会话的初始空 Reset 尚无采用切点，旧表现继续消费自己绑定的确认输入。
    let confirmed = view.confirmed();
    if switching_session
        && (confirmed.subscription().session() != session.id() || confirmed.at().is_none())
    {
        return Ok(());
    }
    let target_changed = runtime
        .world
        .applied_approval
        .is_none_or(|previous| !same_display_range(previous, approval));
    let Some(display) = runtime.world.display.as_mut() else {
        return Ok(());
    };
    if target_changed {
        let targets = collect_range_targets(
            &approved_range(approval),
            runtime.view_distance.display_chunks(),
        )?;
        let unchanged = ViewChangeScope::Keys(HashSet::new());
        let scope = if switching_session || runtime.world.applied_approval.is_none() {
            &ViewChangeScope::Reset
        } else {
            // 已绑定同会话视图时，只有尚未交接的来源变化需要复查；批准可单独到达。
            runtime
                .world
                .pending_view
                .as_ref()
                .map_or(&unchanged, |pending| &pending.scope)
        };
        display.set_presentation_targets_with_changes(
            DISPLAY_GROUP,
            approval.center(),
            &targets,
            view,
            scope,
        )?;
        runtime.world.ready_nonempty = None;
    } else if switching_session {
        display.apply_presentation_changes(DISPLAY_GROUP, &view, &ViewChangeScope::Reset)?;
        runtime.world.ready_nonempty = None;
    } else if let Some(pending) = &runtime.world.pending_view {
        display.apply_presentation_changes(DISPLAY_GROUP, &pending.view, &pending.scope)?;
        runtime.world.ready_nonempty = None;
    }
    runtime.world.applied_approval = Some(approval);
    runtime.world.pending_view = None;
    Ok(())
}

fn same_display_range(left: InterestApproval, right: InterestApproval) -> bool {
    left.center() == right.center() && left.display_radius() == right.display_radius()
}

pub(super) fn approved_range(approval: InterestApproval) -> ChunkRange {
    ChunkRange::around(approval.center(), u64::from(approval.display_radius()))
}

fn collect_range_targets(range: &ChunkRange, limit: usize) -> Result<Vec<ChunkKey>, DemandError> {
    let Some(target_count) = range.bounded_len(limit) else {
        return Err(DemandError::TargetRangeExceedsLimit { limit });
    };
    let targets: Vec<_> = range.keys().collect();
    debug_assert_eq!(targets.len(), target_count);
    Ok(targets)
}

pub(super) fn range_matches_count(range: &ChunkRange, observed: usize) -> bool {
    range.bounded_len(observed) == Some(observed)
}

#[cfg(test)]
fn chunk_range(center: ChunkKey, radius: usize) -> Result<ChunkRange, space::SpaceError> {
    let radius = u64::try_from(radius).map_err(|_| space::SpaceError::CoordinateOverflow)?;
    Ok(ChunkRange::around(center, radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ViewDistance;
    use space::{SpaceId, WorldPos};

    // 表现与输入范围共用 ChunkRange，输入扩展只来自网格算法边带常量。
    #[test]
    fn display_and_input_ranges_share_chunk_geometry_and_derived_halo() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let halo = usize::from(required_input_halo_chunks());
        for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
            assert_eq!(
                chunk_range(center, distance.radius())
                    .unwrap()
                    .keys()
                    .count(),
                distance.display_chunks()
            );
            assert_eq!(
                chunk_range(center, distance.radius() + halo)
                    .unwrap()
                    .keys()
                    .count(),
                distance.input_chunks()
            );
        }
    }

    // 世界两端范围由同一 ChunkRange 裁剪，只包含合法 Chunk 身份。
    #[test]
    fn world_edge_ranges_contain_only_addressable_chunks() {
        for endpoint in [i64::MIN, i64::MAX] {
            for distance in [ViewDistance::new(32.0).unwrap(), ViewDistance::default()] {
                let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
                let range = chunk_range(center, distance.radius()).unwrap();
                assert!(range.contains(center));
                assert_eq!(range.keys().count(), (distance.radius() + 1).pow(3));
            }
        }
    }

    // 已观察成员数必须与整个Chunk范围精确相等，少于或多于范围都未就绪。
    #[test]
    fn range_readiness_requires_the_exact_observed_count() {
        let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let range = ChunkRange::around(center, 1);

        assert!(range_matches_count(&range, 27));
        assert!(!range_matches_count(&range, 26));
        assert!(!range_matches_count(&range, 28));
    }

    // 世界端点裁剪后的成员数仍按实际几何范围精确匹配。
    #[test]
    fn range_readiness_uses_the_clipped_world_edge_count() {
        for endpoint in [i64::MIN, i64::MAX] {
            let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
            let range = ChunkRange::around(center, 1);

            assert!(range_matches_count(&range, 8));
            assert!(!range_matches_count(&range, 27));
        }
    }

    // 资源护栏按世界裁边后的实际目标数放行，不因名义半径裁小集合。
    #[test]
    fn target_collection_accepts_a_world_clipped_range_within_the_limit() {
        for endpoint in [i64::MIN, i64::MAX] {
            let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [endpoint; 3]));
            let range = ChunkRange::around(center, 2);
            let targets = collect_range_targets(&range, 27).unwrap();

            assert_eq!(targets.len(), 27);
        }
    }
}
