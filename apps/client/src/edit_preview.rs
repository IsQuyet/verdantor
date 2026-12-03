//! 将视线命中格绘制为单一轮廓。

use bevy::{
    asset::RenderAssetUsages, light::NotShadowCaster, math::DVec3, mesh::PrimitiveTopology,
    prelude::*,
};
use replica::ClientSession;
use space::CELL_EDGE_METERS;

use crate::{edit_interaction::handle_edit_input, edit_pick::EditPick};

#[derive(Component)]
struct Outline;

pub(crate) fn install(app: &mut App) {
    app.add_systems(Startup, setup)
        .add_systems(Update, sync.after(handle_edit_input));
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Outline,
        Mesh3d(meshes.add(lines(box_edges()))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.75, 0.2),
            unlit: true,
            ..default()
        })),
        Transform::default(),
        Visibility::Hidden,
        NotShadowCaster,
    ));
}

fn sync(
    pick: Res<EditPick>,
    session: Option<Res<ClientSession>>,
    outline: Single<(&mut Transform, &mut Visibility), With<Outline>>,
) {
    let (mut transform, mut visibility) = outline.into_inner();
    let center = session.and(pick.into_inner().preview).and_then(|preview| {
        let local = preview.frame.to_local_voxel(preview.pick.target).ok()?;
        let center = local
            .0
            .map(|value| (f64::from(value) + 0.5) * CELL_EDGE_METERS);
        Some(DVec3::from_array(center).as_vec3())
    });
    if let Some(center) = center {
        transform.translation = center;
        *visibility = Visibility::Visible;
    } else {
        *visibility = Visibility::Hidden;
    }
}

fn lines(vertices: Vec<[f32; 3]>) -> Mesh {
    let normals = vec![[0.0, 1.0, 0.0]; vertices.len()];
    Mesh::new(PrimitiveTopology::LineList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vertices)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "基础格边长是可精确表示的短距离"
)]
fn box_edges() -> Vec<[f32; 3]> {
    // 略微向外偏移，避免与 Cube 的面重叠闪烁。
    let half = 0.502 * CELL_EDGE_METERS as f32;
    (0..3)
        .flat_map(|axis| {
            (0..8)
                .filter(move |corner| corner & (1 << axis) == 0)
                .flat_map(move |corner| {
                    [corner, corner | (1 << axis)].map(|corner| {
                        std::array::from_fn(|component| {
                            if corner & (1 << component) == 0 {
                                -half
                            } else {
                                half
                            }
                        })
                    })
                })
        })
        .collect()
}
