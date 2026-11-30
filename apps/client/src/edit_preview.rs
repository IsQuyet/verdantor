//! 将选取结果的编辑锚点绘制为单格轮廓或平滑笔刷预览。

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages, light::NotShadowCaster, math::DVec3, mesh::PrimitiveTopology,
    prelude::*,
};
use interaction::SMOOTH_RADIUS;
use replica::ClientSession;
use space::CELL_EDGE_METERS;

use crate::{edit_interaction::handle_edit_input, edit_pick::EditPick};

#[derive(Component)]
struct Outline {
    action: usize,
    smooth: bool,
}

pub(crate) fn install(app: &mut App) {
    app.add_systems(Startup, setup)
        .add_systems(Update, sync.after(handle_edit_input));
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let outlines = [
        meshes.add(lines(box_edges())),
        meshes.add(lines(sphere_edges())),
    ];
    for (action, color) in [Color::srgb(1.0, 0.75, 0.2), Color::srgb(0.2, 0.95, 0.8)]
        .into_iter()
        .enumerate()
    {
        let material = materials.add(StandardMaterial {
            base_color: color,
            unlit: true,
            ..default()
        });
        for (shape, mesh) in outlines.iter().enumerate() {
            commands.spawn((
                Outline {
                    action,
                    smooth: shape == 1,
                },
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                Transform::default(),
                Visibility::Hidden,
                NotShadowCaster,
            ));
        }
    }
}

fn sync(
    pick: Res<EditPick>,
    session: Option<Res<ClientSession>>,
    mut outlines: Query<(&Outline, &mut Transform, &mut Visibility)>,
) {
    let preview = session.and(pick.into_inner().preview);
    for (outline, mut transform, mut visibility) in &mut outlines {
        let center = preview
            .filter(|preview| preview.smooth == outline.smooth)
            .and_then(|preview| {
                let local = preview
                    .frame
                    .to_local_voxel(preview.anchors[outline.action]?)
                    .ok()?;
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

#[expect(clippy::cast_possible_truncation, reason = "笔刷使用可表示的短距离")]
fn sphere_edges() -> Vec<[f32; 3]> {
    const SEGMENTS: u16 = 48;
    let radius = SMOOTH_RADIUS * CELL_EDGE_METERS as f32;
    (0..3)
        .flat_map(|axis| {
            (0..SEGMENTS).flat_map(move |segment| {
                [segment, segment + 1].map(|index| {
                    let (sin, cos) = (f32::from(index) * TAU / f32::from(SEGMENTS)).sin_cos();
                    let mut position = [0.0; 3];
                    position[(axis + 1) % 3] = cos * radius;
                    position[(axis + 2) % 3] = sin * radius;
                    position
                })
            })
        })
        .collect()
}
