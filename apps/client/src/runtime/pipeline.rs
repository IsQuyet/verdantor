use std::time::Instant;

use bevy::{ecs::system::SystemParam, prelude::*, render::storage::ShaderBuffer};
use render::{NaturalScene, SceneAssets, SceneBudget, TerrainMaterial, TerrainResources};
use replica::{AdoptOutcome, ClientSession, ConnectionStatus, SyncState};
use terrain_display::{DisplayBudget, NaturalDisplay};

use crate::{
    camera::CameraFrame, config::UPLOAD_BYTES, diagnostics::CpuStage,
    edit_interaction::EditInteractionState, smoke::SmokeRun,
};

use super::{
    demand::capture_view_changes,
    state::{ClientRuntime, GROUP},
};

pub(super) fn adopt(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut edit_state: Option<ResMut<'_, EditInteractionState>>,
) {
    if runtime.fault.is_some() || session.status() != ConnectionStatus::Online {
        return;
    }
    #[cfg(feature = "profiling")]
    let _adopt = tracing::info_span!(target: "verdantor::profiling", "app.adopt").entered();
    let started = runtime.diagnostic_clock();
    let mut adopted = 0_usize;
    let now = Instant::now();
    loop {
        let result = session.prepare(GROUP, now).and_then(|candidate| {
            let Some(candidate) = candidate else {
                return Ok(None);
            };
            let at = candidate.view().at();
            let interaction = runtime
                .world
                .interaction
                .prepare_confirmation(candidate.view());
            let result = session.adopt(GROUP, candidate, Instant::now())?;
            if matches!(result, AdoptOutcome::Applied(_)) {
                runtime.world.interaction.install_confirmation(interaction);
                if let Some(state) = &mut edit_state {
                    state.note_adoption(at);
                }
            }
            Ok(Some(result))
        });
        match result {
            Ok(Some(AdoptOutcome::Applied(batch))) => {
                adopted = adopted.saturating_add(1);
                if runtime.console_diagnostics() {
                    info!(
                        "M5_TRACE confirmed_adopt subscription_serial={}",
                        batch.subscription().serial().get()
                    );
                }
            }
            Ok(Some(AdoptOutcome::Stale)) => {}
            Ok(None) => break,
            Err(error) => {
                // 连接层已经按故障性质重新同步或结束连接，终态由 monitor 统一处理。
                warn!("本次确认采用未完成：{error}");
                break;
            }
        }
    }
    capture_view_changes(&mut session, &mut runtime);
    runtime.record_cpu(CpuStage::Adopt, started);
    if let Some(diagnostics) = &mut runtime.diagnostics {
        let bytes = if adopted > 0 && diagnostics.console_enabled() {
            session.replica(GROUP).map(|replica| {
                replica
                    .confirmed()
                    .chunks()
                    .fold(0_usize, |total, snapshot| {
                        total.saturating_add(snapshot.data().data().memory_usage().total_bytes())
                    })
            })
        } else {
            None
        };
        diagnostics.adopted(adopted, bytes);
    }
}

pub(super) fn select_mesher(
    mut selection: Option<ResMut<'_, devtools::MeshSelection>>,
    mut runtime: ResMut<'_, ClientRuntime>,
    phase: Option<Res<'_, crate::world_switch::WorldSwitch>>,
) {
    let Some(current) = runtime.display().map(NaturalDisplay::mode) else {
        return;
    };
    if runtime.fault.is_some()
        || !crate::world_switch::allows_world_controls(phase.map(Res::into_inner))
    {
        if let Some(selection) = &mut selection {
            selection.publish(Some(current));
        }
        return;
    }
    let mode = if let Some(smoke) = runtime.smoke.as_ref() {
        Some(SmokeRun::mode(smoke))
    } else {
        selection.as_mut().and_then(|selection| {
            selection.publish(Some(current));
            selection.take_request()
        })
    };
    let Some(mode) = mode else {
        return;
    };
    let Some(display) = runtime.world.display.as_mut() else {
        return;
    };
    let changed = display.mode() != mode;
    if let Err(error) = display.set_mode(mode) {
        runtime.fail(error.to_string());
        return;
    }
    if let Some(selection) = &mut selection {
        selection.publish(Some(mode));
    }
    if changed {
        runtime.world.ready_nonempty = None;
        info!("自然显示模式切换为 {mode:?}");
    }
}

pub(super) fn prepare_edit_predictions(
    mut session: ResMut<'_, ClientSession>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut edit_state: ResMut<'_, EditInteractionState>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let confirmed = session
        .replica(GROUP)
        .filter(|replica| {
            session.status() == ConnectionStatus::Online
                && replica.state() == SyncState::Following
                && replica.subscription() == replica.confirmed().subscription()
        })
        .and_then(|replica| {
            replica
                .confirmed()
                .at()
                .map(|at| (replica.subscription(), at))
        });
    let replays = session.take_replayed_predictions(GROUP);
    let replayed = !replays.is_empty();
    for (op, proof) in replays {
        edit_state.prepare_prediction(op, &proof, &mut runtime);
    }
    let changed = runtime.world.interaction.take_view_changed();
    let view = if confirmed.is_some() && (changed || replayed) {
        session.presentation(GROUP)
    } else {
        None
    };
    // 冻结凭证可能早于本帧最新采用；重试只使用当前订阅下的最新输入。
    if replayed && let Some(view) = &view {
        let confirmed = runtime
            .world
            .interaction
            .prepare_confirmation(view.confirmed());
        runtime.world.interaction.install_confirmation(confirmed);
        runtime.world.interaction.refresh_prediction(view);
    }
    edit_state.retry_predictions(confirmed, |op| {
        let Some(view) = &view else {
            return false;
        };
        session
            .active_prediction_roots(GROUP, op)
            .is_some_and(|roots| runtime.world.interaction.retry_prediction(roots, view))
    });
}

pub(super) fn geometry(mut runtime: ResMut<'_, ClientRuntime>) {
    if runtime.fault.is_some() {
        return;
    }
    #[cfg(feature = "profiling")]
    let _advance =
        tracing::info_span!(target: "verdantor::profiling", "app.mesh.advance").entered();
    let started = runtime.diagnostic_clock();
    let result = runtime.world.display.as_mut().map(|display| {
        display.advance(DisplayBudget {
            results: 8,
            requests: 4,
        })
    });
    runtime.record_cpu(CpuStage::MeshAdvance, started);
    match result {
        Some(Ok(progress)) => {
            let stats = runtime
                .console_diagnostics()
                .then(|| runtime.world.display.as_ref().map(NaturalDisplay::stats))
                .flatten();
            if let Some(diagnostics) = &mut runtime.diagnostics {
                diagnostics.mesh_progress(progress, stats);
            }
        }
        Some(Err(error)) => {
            if runtime.console_diagnostics() {
                println!("M5_DIAG failed_mesh_advance_partial_progress=unavailable");
            }
            runtime.fail(error.to_string());
        }
        None => {}
    }
}

#[derive(SystemParam)]
pub(crate) struct SceneAssetResources<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<TerrainMaterial>>,
    buffers: ResMut<'w, Assets<ShaderBuffer>>,
    images: ResMut<'w, Assets<Image>>,
}

impl SceneAssetResources<'_> {
    pub(crate) fn assets(&mut self) -> SceneAssets<'_> {
        SceneAssets {
            meshes: &mut self.meshes,
            materials: &mut self.materials,
            buffers: &mut self.buffers,
            images: &mut self.images,
        }
    }
}

pub(super) fn retire_faulted_predictions(
    mut commands: Commands<'_, '_>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut scene: ResMut<'_, NaturalScene>,
    resources: Option<ResMut<'_, TerrainResources>>,
    mut assets: SceneAssetResources<'_>,
) {
    if runtime.fault.is_none() {
        return;
    }
    let mut assets = assets.assets();
    scene.retire_predictions(
        &mut commands,
        resources.map(|resources| (&mut assets, resources.into_inner())),
        8,
    );
    runtime.world.stats = Some(scene.stats());
}

pub(super) fn upload(
    mut commands: Commands<'_, '_>,
    mut runtime: ResMut<'_, ClientRuntime>,
    frame: Res<'_, CameraFrame>,
    mut scene: ResMut<'_, NaturalScene>,
    resources: Option<ResMut<'_, TerrainResources>>,
    mut assets: SceneAssetResources<'_>,
) {
    if runtime.fault.is_some() {
        return;
    }
    let Some(mut resources) = resources else {
        runtime.fail("内容 GPU 资源没有完成初始化".to_owned());
        return;
    };
    #[cfg(feature = "profiling")]
    let _advance =
        tracing::info_span!(target: "verdantor::profiling", "app.scene.advance").entered();
    let started = runtime.diagnostic_clock();
    let result = runtime.world.display.as_mut().map(|display| {
        scene
            .advance(
                display,
                frame.into_inner().0,
                &mut assets.assets(),
                &mut resources,
                &mut commands,
                SceneBudget {
                    updates: 4,
                    upload_bytes: UPLOAD_BYTES,
                    removals: 8,
                },
            )
            .map(|advance| advance.apply(display))
    });
    runtime.record_cpu(CpuStage::SceneAdvance, started);
    let stats = scene.stats();
    runtime.world.stats = Some(stats);
    match result {
        Some(Ok(progress)) => {
            runtime.world.scene_installed |= progress.installed != 0;
            if let Some(diagnostics) = &mut runtime.diagnostics {
                diagnostics.scene_progress(progress, stats, resources.asset_bytes());
            }
        }
        Some(Err(error)) => {
            if runtime.console_diagnostics() {
                println!("M5_DIAG failed_scene_advance_partial_progress=unavailable");
            }
            runtime.fail(error.to_string());
        }
        None => {}
    }
}
