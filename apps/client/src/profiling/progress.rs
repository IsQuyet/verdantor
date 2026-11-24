use std::time::{Duration, Instant};

use bevy::prelude::*;
use render::NaturalScene;
use replica::ClientSession;
use tracing_tracy::client::{Client, PlotName, plot_name};

use crate::{developer_tools::DiagnosticsSet, runtime::ClientRuntime};

use super::contract::TARGET;

const OBSERVATION_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Resource)]
struct ProgressClock {
    observed: Option<Instant>,
    cpu_frame_marks: bool,
}

pub(crate) fn install(app: &mut App) {
    let cpu_frame_marks = app.get_sub_app(bevy::render::RenderApp).is_none();
    app.insert_resource(ProgressClock {
        observed: None,
        cpu_frame_marks,
    });
    app.add_systems(Last, sample.after(DiagnosticsSet::Publish));
}

fn sample(
    runtime: Res<'_, ClientRuntime>,
    session: Option<Res<'_, ClientSession>>,
    scene: Option<Res<'_, NaturalScene>>,
    mut clock: ResMut<'_, ProgressClock>,
) {
    let Some(client) = Client::running() else {
        return;
    };
    if clock.cpu_frame_marks {
        client.frame_mark();
    }
    let now = Instant::now();
    if clock
        .observed
        .is_some_and(|previous| now.duration_since(previous) < OBSERVATION_INTERVAL)
    {
        return;
    }
    clock.observed = Some(now);
    let runtime = runtime.into_inner();
    let Some(session) = session.map(Res::into_inner) else {
        return;
    };
    let Some(flow) = runtime.flow_snapshot(session, scene.as_deref()) else {
        return;
    };
    plot_count(
        &client,
        plot_name!("world.confirmed_chunks"),
        flow.confirmed_chunks,
    );
    plot_count(&client, plot_name!("mesh.current_records"), flow.cpu_meshes);
    plot_count(&client, plot_name!("mesh.in_flight"), flow.in_flight);
    plot_count(&client, plot_name!("mesh.waiting"), flow.waiting);
    plot_count(&client, plot_name!("mesh.blocked"), flow.blocked);
    plot_count(
        &client,
        plot_name!("scene.nonempty_groups"),
        flow.scene_nonempty_groups,
    );
    if let Some(display) = runtime.display() {
        let bytes = display.stats().mesh_bytes;
        plot_count(&client, plot_name!("display.logical_kib"), bytes / 1024);
        tracing::info!(target: TARGET, message = "profiling.progress", confirmed_chunks = flow.confirmed_chunks,
            mesh_records = flow.cpu_meshes, in_flight = flow.in_flight, waiting = flow.waiting,
            blocked = flow.blocked, scene_nonempty = flow.scene_nonempty_groups, display_logical_bytes = bytes);
    }
    if let Some(scene) = scene {
        plot_count(
            &client,
            plot_name!("scene.logical_kib"),
            scene.stats().asset_bytes / 1024,
        );
    }
}

fn plot_count(client: &Client, name: PlotName, value: usize) {
    if let Ok(value) = u32::try_from(value) {
        client.plot(name, f64::from(value));
    } else {
        tracing::warn!(target: TARGET, message = "profiling.plot.unrepresentable", value);
    }
}
