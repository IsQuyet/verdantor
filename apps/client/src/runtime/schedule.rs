use std::time::Instant;

use bevy::{
    ecs::schedule::common_conditions::resource_exists, prelude::*,
    render::view::screenshot::Screenshot, window::PrimaryWindow,
};
use player_controls::Action;
use render::NaturalScene;
use replica::{ClientSession, ClientSet, ConnectionStatus};
use terrain_display::NaturalDisplay;

use crate::{
    config::window_title, controls::Controls, recovery::ConnectionLifecycle, smoke::SmokeRun,
};

use super::{
    demand::{apply_approved_targets, capture_view_changes, demand},
    pipeline::{
        adopt, geometry, prepare_edit_predictions, retire_faulted_predictions, select_mesher,
        upload,
    },
    smoke_gate::{scripted_navigation, smoke_ready, verify_capture},
    state::{ClientRuntime, ClientWork, GROUP},
    walking,
};

pub(crate) fn install(app: &mut App) {
    crate::input::install(app);
    crate::edit_interaction::install(app);
    let console = app
        .world()
        .resource::<ClientRuntime>()
        .console_diagnostics();
    devtools::install_core::<ClientRuntime>(app, console);
    #[cfg(feature = "profiling")]
    crate::profiling::install_progress(app);
    app.add_systems(
        First,
        begin_frame.after(devtools::DiagnosticsSet::BeginFrame),
    );
    app.add_systems(Last, end_frame.in_set(devtools::DiagnosticsSet::EndFrame));
    // 即使持久世界因保存故障继续留在前台，提取前也撤下运行故障后的预测。
    app.add_systems(
        Last,
        retire_faulted_predictions
            .after(devtools::DiagnosticsSet::EndFrame)
            .run_if(resource_exists::<NaturalScene>),
    );
    app.add_systems(Update, scripted_navigation.in_set(ClientWork::Navigate));
    app.add_systems(
        Update,
        recover_connection
            .in_set(ClientWork::InWorld)
            .after(ClientWork::Navigate)
            .before(ClientSet::Receive),
    );
    app.add_systems(
        Update,
        finish_recovery
            .in_set(ClientWork::InWorld)
            .after(ClientWork::Demand)
            .before(ClientSet::Send),
    );
    app.add_systems(
        Update,
        begin_receive
            .in_set(ClientWork::InWorld)
            .after(ClientWork::Navigate)
            .before(ClientSet::Receive),
    );
    app.add_systems(
        Update,
        end_receive
            .in_set(ClientWork::InWorld)
            .after(ClientSet::Receive)
            .before(ClientSet::Adopt),
    );
    app.configure_sets(
        Update,
        (
            (
                ClientWork::Navigate,
                ClientSet::Receive,
                ClientSet::Adopt,
                ClientWork::Edit,
                ClientWork::Demand,
                // 固定步输入和本帧请求已经排队，先交给传输，再准备显示资源。
                ClientSet::Send,
                ClientWork::Geometry,
                ClientWork::Upload,
            )
                .chain()
                .in_set(ClientWork::InWorld),
            ClientWork::Navigate.run_if(crate::world_switch::world_controls),
            ClientWork::InWorld
                .run_if(resource_exists::<ClientSession>)
                .before(ClientWork::Exit),
        ),
    );
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.add_systems(
        Update,
        (
            walking::apply_switch,
            walking::drive.run_if(walking::enabled),
        )
            .chain()
            .in_set(ClientWork::InWorld)
            .after(ClientSet::Adopt)
            .before(ClientWork::Edit),
    );
    app.add_systems(
        Update,
        (select_mesher, demand).chain().in_set(ClientWork::Demand),
    );
    app.add_systems(
        Update,
        (prepare_edit_predictions, geometry)
            .chain()
            .in_set(ClientWork::Geometry),
    );
    app.add_systems(Update, upload.in_set(ClientWork::Upload));
    app.add_systems(
        Update,
        (monitor, update_window_title)
            .chain()
            .in_set(ClientWork::Exit),
    );
}

fn begin_frame(mut runtime: ResMut<'_, ClientRuntime>) {
    if let Some(diagnostics) = &mut runtime.diagnostics {
        diagnostics.begin_frame();
    }
}

fn end_frame(mut runtime: ResMut<'_, ClientRuntime>) {
    let changed = runtime
        .smoke
        .as_mut()
        .is_some_and(SmokeRun::take_phase_changed);
    if let Some(diagnostics) = &mut runtime.diagnostics
        && let Err(error) = diagnostics.end_frame(changed)
    {
        runtime.fail(format!("运行诊断输出失败：{error}"));
    }
}

fn recover_connection(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let now = Instant::now();
    let status = session.status();
    // 在会话可能被替换前交付旧会话的预测撤销，过渡期只显示旧确认状态。
    if status != ConnectionStatus::Online {
        capture_view_changes(&mut session, &mut runtime);
        if let Err(error) = apply_approved_targets(&mut session, &mut runtime) {
            runtime.fail(error.to_string());
            return;
        }
    }
    if let Err(error) = runtime.observe_connection(status, now) {
        runtime.fail(error.to_string());
        return;
    }
    let Some(connection) = &mut runtime.world.connection else {
        return;
    };
    match connection.advance(status, now) {
        Ok(Some(next)) => {
            *session = next;
            walking::session_replaced(&mut runtime);
            runtime.world.last_center = None;
            runtime.world.interest_retry_pending = false;
            runtime.world.pending_view = None;
            runtime.world.ready_nonempty = None;
        }
        Ok(_) => {}
        Err(error) => runtime.fail(error.to_string()),
    }
}

fn finish_recovery(session: Res<'_, ClientSession>, mut runtime: ResMut<'_, ClientRuntime>) {
    let session = session.into_inner();
    if runtime.fault.is_some()
        || session.status() != ConnectionStatus::Online
        || runtime.world.pending_view.is_some()
        || runtime.world.display.is_none()
    {
        return;
    }
    let applied = runtime
        .world
        .applied_approval
        .is_some_and(|approval| approval.subscription().session() == session.id());
    let confirmed = session.replica(GROUP).is_some_and(|replica| {
        let view = replica.confirmed();
        view.subscription().session() == session.id() && view.at().is_some()
    });
    if applied
        && confirmed
        && let Some(connection) = &mut runtime.world.connection
        && let Err(error) = connection.complete(Instant::now())
    {
        runtime.fail(error.to_string());
    }
}

fn begin_receive(mut runtime: ResMut<'_, ClientRuntime>) {
    if let Some(diagnostics) = &mut runtime.diagnostics {
        diagnostics.begin_receive();
    }
}

fn end_receive(session: Res<'_, ClientSession>, mut runtime: ResMut<'_, ClientRuntime>) {
    if let Some(diagnostics) = &mut runtime.diagnostics {
        diagnostics.end_receive();
        if let Some(replica) = session.into_inner().replica(GROUP) {
            diagnostics.replica_stats(replica.stats());
        }
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct MonitorInput<'w> {
    controls: Res<'w, Controls>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    policy: Res<'w, crate::input::GameInputPolicy>,
    phase: Option<Res<'w, crate::world_switch::WorldSwitch>>,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 系统按值注入 Option<NonSend> 参数"
)]
pub(super) fn monitor(
    mut commands: Commands<'_, '_>,
    input: MonitorInput<'_>,
    session: Option<Res<'_, ClientSession>>,
    owner: Option<NonSend<'_, crate::world_owner::WorldOwner>>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut edit_state: Option<ResMut<'_, crate::edit_interaction::EditInteractionState>>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    let phase = input.phase.map(Res::into_inner);
    let loading = matches!(
        phase,
        Some(crate::world_switch::WorldSwitch::Loading { .. })
    );
    // 持久化世界在位期间，客户端运行故障同样由 persistent_close 排空或二次确认，保留最终错误退出码。
    let persistent_guarded = matches!(
        phase,
        Some(
            crate::world_switch::WorldSwitch::Active
                | crate::world_switch::WorldSwitch::Confirming
                | crate::world_switch::WorldSwitch::Flushing(_)
        )
    ) && owner
        .as_deref()
        .is_some_and(crate::world_owner::WorldOwner::is_persistent);
    let policy = input.policy.into_inner();
    if policy.allows_menu_key()
        && input.controls.into_inner().0.just_pressed(
            Action::Menu,
            Some(input.keys.into_inner()),
            None,
        )
    {
        let allow_exit = edit_state
            .as_deref_mut()
            .is_none_or(crate::edit_interaction::EditInteractionState::confirm_exit_on_save_fault);
        if allow_exit {
            exit.write(AppExit::Success);
        }
        return;
    }
    let Some(session) = session.map(Res::into_inner) else {
        if runtime.fault.is_some() && !persistent_guarded {
            exit.write(AppExit::error());
        }
        return;
    };
    if runtime.fault.is_none()
        && let Err(error) = runtime.observe_connection(session.status(), Instant::now())
    {
        runtime.fail(error.to_string());
    }
    if runtime.smoke.is_some() && runtime.fault.is_none() {
        let ready = match smoke_ready(&mut runtime, session) {
            Ok(ready) => ready,
            Err(error) => {
                runtime.fail(error.to_string());
                false
            }
        };
        let result = runtime
            .smoke
            .as_mut()
            .map(|smoke| smoke.advance(ready, Instant::now()));
        match result {
            Some(Ok(true)) => {
                println!(
                    "M5_SMOKE full_range_ready=true requested_meters={} display_chunks={} input_chunks={} scene={:?}",
                    runtime.view_distance.meters(),
                    runtime.view_distance.display_chunks(),
                    runtime.view_distance.input_chunks(),
                    runtime.world.stats,
                );
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(verify_capture);
            }
            Some(Err(error)) => {
                let display = runtime.world.display.as_ref().map(NaturalDisplay::stats);
                let message = format!(
                    "{error}，display={display:?}，scene={:?}",
                    runtime.world.stats
                );
                runtime.fail(message);
            }
            _ => {}
        }
    }
    // 重开加载期间由切换所有者接手故障，持久化在位期间由关闭排空状态机接管，避免绕过保存保护。
    if runtime.fault.is_some() && !loading && !persistent_guarded {
        exit.write(AppExit::error());
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 系统按值注入 Option<NonSend> 参数"
)]
fn update_window_title(
    controls: Res<Controls>,
    runtime: Res<ClientRuntime>,
    mut edit_state: Option<ResMut<crate::edit_interaction::EditInteractionState>>,
    phase: Option<Res<crate::world_switch::WorldSwitch>>,
    owner: Option<NonSend<crate::world_owner::WorldOwner>>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
) {
    let runtime = runtime.into_inner();
    let phase = phase.map(Res::into_inner);
    let persistent = owner
        .as_deref()
        .is_some_and(crate::world_owner::WorldOwner::is_persistent);
    let bindings = &controls.into_inner().0;
    let notice = phase.and_then(|phase| phase.notice(persistent, bindings));
    let shows_edit_status = notice.is_none();
    let title = if let Some(notice) = notice {
        format!("Verdantor — {notice}")
    } else if let Some(display) = runtime.display() {
        let mut title = window_title(display.mode());
        if runtime
            .world
            .connection
            .as_ref()
            .is_some_and(ConnectionLifecycle::is_recovering)
        {
            title.push_str(" — 正在重新连接");
        }
        if let Some(suffix) = edit_state
            .as_deref()
            .and_then(|state| state.title_suffix(persistent, bindings))
        {
            title.push_str(" — ");
            title.push_str(&suffix);
        }
        if phase.is_some() && !runtime.smoke_active() {
            use std::fmt::Write as _;

            let restart = bindings.hint(Action::Restart, true);
            let action = if persistent {
                "重开存档"
            } else {
                "重开临时世界"
            };
            let _ = write!(title, " — {restart} {action}");
        }
        title
    } else {
        return;
    };
    let mut published = false;
    for mut window in &mut windows {
        if window.title != title {
            window.title.clone_from(&title);
            published = true;
        }
    }
    if published
        && shows_edit_status
        && let Some(state) = &mut edit_state
    {
        state.note_feedback();
    }
}
