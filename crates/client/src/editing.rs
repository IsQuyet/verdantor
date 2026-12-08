use std::sync::Arc;
use std::time::Instant;

use bevy::input::mouse::MouseWheel;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use voxel::{BlockId, CHUNK_EDGE, ChunkCoord, NaturalId};
use world::{
    BLOCK_AIR, CHARACTER_RADIUS, CharacterState, ContentRegistry, MaterialDef, TerrainPalette,
    VOXEL_SIZE_METERS,
};

use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::material::SharedTerrainMaterial;
use crate::menu::PauseMenuState;
use crate::player::{MoveMode, PlayerState};
use crate::world_sync::{StreamerHost, WorldSyncState};

const MAX_REACH_METERS: f32 = 12.0;
const SCULPT_RADIUS_M: f32 = 1.5;
const SCULPT_DELTA_DENSITY: i16 = 255;

const NUMBER_KEYS: [KeyCode; 9] = [
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
    KeyCode::Digit8,
    KeyCode::Digit9,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditTool {
    Block,
    Sculpt,
}

#[derive(Resource)]
pub struct EditState {
    pub tool: EditTool,
    pub block_index: usize,
    pub last_edit_ms: Option<f64>,
    pub last_edit_voxels: usize,
    registry: Arc<ContentRegistry>,
    sculpt_fill_material: NaturalId,
}

impl EditState {
    #[must_use]
    pub fn from_registry(registry: Arc<ContentRegistry>) -> Self {
        let sculpt_fill_material = TerrainPalette::from_registry(&registry)
            .map(|p| p.rock)
            .unwrap_or_else(|_| {
                registry
                    .materials()
                    .iter()
                    .find_map(|d| d.natural_id)
                    .unwrap_or(NaturalId(0))
            });
        Self {
            tool: EditTool::Block,
            block_index: 0,
            last_edit_ms: None,
            last_edit_voxels: 0,
            registry,
            sculpt_fill_material,
        }
    }

    #[must_use]
    pub fn placeable_blocks(&self) -> &[MaterialDef] {
        self.registry.placeable_blocks()
    }

    #[must_use]
    pub fn selected_block(&self) -> Option<(BlockId, &str)> {
        let blocks = self.registry.placeable_blocks();
        if blocks.is_empty() {
            return None;
        }
        let def = &blocks[self.block_index % blocks.len()];
        let id = def.block_id?;
        Some((id, def.display_name.as_str()))
    }

    #[must_use]
    pub fn sculpt_radius_m(&self) -> f32 {
        SCULPT_RADIUS_M
    }
}

impl Default for EditState {
    fn default() -> Self {
        Self::from_registry(Arc::new(ContentRegistry::builtin_core().clone()))
    }
}

#[derive(Component)]
pub(crate) struct CrosshairRoot;

pub struct EditingPlugin;

impl Plugin for EditingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<EditState>()
            .add_systems(Startup, spawn_crosshair)
            .add_systems(Update, handle_editing.in_set(ClientStep::Edit));
    }
}

fn spawn_crosshair(mut commands: Commands, cam_state: Res<CameraState>) {
    if !cam_state.interactive {
        return;
    }
    commands
        .spawn((
            CrosshairRoot,
            if cam_state.cursor_locked {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
        ))
        .with_children(|parent| {
            parent
                .spawn(Node {
                    width: Val::Px(16.0),
                    height: Val::Px(16.0),
                    ..default()
                })
                .with_children(|cross| {
                    cross.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(1.0),
                            top: Val::Px(7.0),
                            width: Val::Px(14.0),
                            height: Val::Px(2.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.85)),
                    ));
                    cross.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(7.0),
                            top: Val::Px(1.0),
                            width: Val::Px(2.0),
                            height: Val::Px(14.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.85)),
                    ));
                });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bevy 系统直接声明编辑所需只读输入与独占状态参数"
)]
fn handle_editing(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut wheel: MessageReader<MouseWheel>,
    cam_state: Res<CameraState>,
    menu: Option<Res<PauseMenuState>>,
    player: Res<PlayerState>,
    camera: Single<&Transform, With<FlyCamera>>,
    shared_mat: Res<SharedTerrainMaterial>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
    mut edit_state: ResMut<EditState>,
    primary: Query<&Window, With<PrimaryWindow>>,
    mut crosshair: Query<&mut Visibility, With<CrosshairRoot>>,
    mut gizmos: Gizmos,
) {
    let playing = menu.as_deref().is_none_or(PauseMenuState::is_playing);
    let window_focused = primary.single().is_ok_and(|w| w.focused);
    let active = cam_state.interactive && playing && window_focused && cam_state.cursor_locked;
    if let Ok(mut vis) = crosshair.single_mut() {
        let next = if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != next {
            *vis = next;
        }
    }
    if !active {
        wheel.clear();
        return;
    }

    if keys.just_pressed(KeyCode::Tab) {
        edit_state.tool = match edit_state.tool {
            EditTool::Block => EditTool::Sculpt,
            EditTool::Sculpt => EditTool::Block,
        };
    }

    let palette_len = edit_state.placeable_blocks().len();
    if palette_len > 0 {
        for (idx, &key) in NUMBER_KEYS.iter().enumerate() {
            if idx < palette_len && keys.just_pressed(key) {
                edit_state.block_index = idx;
                edit_state.tool = EditTool::Block;
                break;
            }
        }
        if keys.just_pressed(KeyCode::KeyQ) {
            edit_state.block_index = (edit_state.block_index + palette_len - 1) % palette_len;
        }
        if keys.just_pressed(KeyCode::KeyE) {
            edit_state.block_index = (edit_state.block_index + 1) % palette_len;
        }
        for ev in wheel.read() {
            if ev.y > 0.0 {
                edit_state.block_index = (edit_state.block_index + 1) % palette_len;
            } else if ev.y < 0.0 {
                edit_state.block_index = (edit_state.block_index + palette_len - 1) % palette_len;
            }
        }
    } else {
        wheel.clear();
    }

    let origin_m = cam_state.world_meters_f32(camera.translation);
    let forward = *camera.forward();
    let Some(hit) = streamer_host.streamer.collider().raycast(
        origin_m,
        [forward.x, forward.y, forward.z],
        MAX_REACH_METERS,
    ) else {
        return;
    };

    let blocked_by_player =
        player.mode == MoveMode::Walk && voxel_overlaps_capsule(hit.place_voxel, &player.character);

    match edit_state.tool {
        EditTool::Block => {
            if hit.is_block {
                let hit_center = voxel_local_center(cam_state.anchor, hit.hit_voxel);
                gizmos.cube(
                    Transform::from_translation(hit_center)
                        .with_scale(Vec3::splat(VOXEL_SIZE_METERS + 0.008)),
                    Color::srgba(1.0, 0.85, 0.25, 0.95),
                );
            }
            let place_center = voxel_local_center(cam_state.anchor, hit.place_voxel);
            let place_color = if blocked_by_player {
                Color::srgba(0.95, 0.22, 0.20, 0.90)
            } else {
                Color::srgba(0.25, 0.95, 0.45, 0.90)
            };
            gizmos.cube(
                Transform::from_translation(place_center)
                    .with_scale(Vec3::splat(VOXEL_SIZE_METERS + 0.004)),
                place_color,
            );
        }
        EditTool::Sculpt => {
            let local_pt = cam_state.local_from_world(hit.point_m);
            gizmos
                .sphere(
                    Isometry3d::from_translation(local_pt),
                    SCULPT_RADIUS_M,
                    Color::srgba(0.25, 0.85, 1.0, 0.85),
                )
                .resolution(24);
        }
    }

    if cam_state.just_locked_this_frame {
        return;
    }

    let lmb = mouse_buttons.just_pressed(MouseButton::Left);
    let rmb = mouse_buttons.just_pressed(MouseButton::Right);
    if !lmb && !rmb {
        return;
    }

    let start = Instant::now();
    let outcome = match (edit_state.tool, lmb, rmb) {
        (EditTool::Block, true, _) => {
            if !hit.is_block {
                return;
            }
            streamer_host.streamer.edit_block(hit.hit_voxel, BLOCK_AIR)
        }
        (EditTool::Block, false, true) => {
            if blocked_by_player {
                return;
            }
            let Some((block, _)) = edit_state.selected_block() else {
                return;
            };
            streamer_host.streamer.edit_block(hit.place_voxel, block)
        }
        // NaturalSample 密度 convention: 255 = AIR (carve > 0), 0 = SOLID (fill < 0).
        (EditTool::Sculpt, true, _) => streamer_host.streamer.edit_natural_sphere(
            hit.point_m,
            SCULPT_RADIUS_M,
            SCULPT_DELTA_DENSITY,
            NaturalId(0),
        ),
        (EditTool::Sculpt, false, true) => streamer_host.streamer.edit_natural_sphere(
            hit.point_m,
            SCULPT_RADIUS_M,
            -SCULPT_DELTA_DENSITY,
            edit_state.sculpt_fill_material,
        ),
        _ => return,
    };

    if outcome.modified_voxels > 0 {
        sync.apply_edit_meshes_immediately(
            &mut streamer_host.streamer,
            &outcome.updated_meshes,
            &mut commands,
            &mut meshes,
            &shared_mat,
            cam_state.anchor,
        );
        edit_state.last_edit_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        edit_state.last_edit_voxels = outcome.modified_voxels;
    }
}

#[inline]
fn voxel_local_center(anchor: ChunkCoord, voxel: [i64; 3]) -> Vec3 {
    let edge = i64::from(CHUNK_EDGE);
    Vec3::new(
        ((voxel[0] - anchor.x * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
        ((voxel[1] - anchor.y * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
        ((voxel[2] - anchor.z * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
    )
}

fn voxel_overlaps_capsule(voxel: [i64; 3], character: &CharacterState) -> bool {
    let bmin = [
        voxel[0] as f32 * VOXEL_SIZE_METERS,
        voxel[1] as f32 * VOXEL_SIZE_METERS,
        voxel[2] as f32 * VOXEL_SIZE_METERS,
    ];
    let bmax = [
        bmin[0] + VOXEL_SIZE_METERS,
        bmin[1] + VOXEL_SIZE_METERS,
        bmin[2] + VOXEL_SIZE_METERS,
    ];
    let (seg_a, seg_b) = character.capsule_segment();
    let x = seg_a[0];
    let z = seg_a[2];
    let cx = x.clamp(bmin[0], bmax[0]);
    let cz = z.clamp(bmin[2], bmax[2]);
    let dy = if seg_b[1] < bmin[1] {
        bmin[1] - seg_b[1]
    } else if seg_a[1] > bmax[1] {
        seg_a[1] - bmax[1]
    } else {
        0.0
    };
    let dx = x - cx;
    let dz = z - cz;
    dx * dx + dy * dy + dz * dz < CHARACTER_RADIUS * CHARACTER_RADIUS - 1e-4
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
    use bevy::gizmos::gizmos::GizmoStorage;
    use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
    use bevy::input::touch::TouchPhase;
    use bevy::window::{CursorOptions, WindowResolution};
    use mesher::decode_block_material;
    use world::{StreamerConfig, TerrainConfig, TerrainGenerator, WorldStreamer};

    use super::*;
    use crate::camera::{CameraPlugin, CameraState, ViewConfig};
    use crate::material::{TerrainExtension, TerrainMaterial};
    use crate::player::{PlayerPlugin, PlayerState};

    struct TempPackDir(PathBuf);

    impl TempPackDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_edit_ext_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempPackDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn placement_guard_blocks_body_overlap_but_allows_floor_below_feet() {
        let character = CharacterState::new([8.25, 2.0, 8.25]);
        // 脚底下方紧贴的一格 [16, 3, 16] (y ∈ [1.5, 2.0]) 应允许垫脚放置。
        assert!(!voxel_overlaps_capsule([16, 3, 16], &character));
        // 脚踝/躯干内部 [16, 4, 16] (y ∈ [2.0, 2.5]) 与 [16, 6, 16] (y ∈ [3.0, 3.5]) 必须禁止自卡。
        assert!(voxel_overlaps_capsule([16, 4, 16], &character));
        assert!(voxel_overlaps_capsule([16, 6, 16], &character));
        // 距离胶囊外侧远处的格允许放置。
        assert!(!voxel_overlaps_capsule([18, 4, 16], &character));
    }

    #[test]
    fn fifth_block_added_in_materials_toml_flows_end_to_end_without_rust_changes() {
        let pack_dir = TempPackDir::new("copper");
        fs::write(
            pack_dir.0.join("pack.toml"),
            include_str!("../../../packs/core/pack.toml"),
        )
        .unwrap();
        let materials_with_copper = format!(
            "{}\n[[materials]]\nid = \"core:copper\"\ndisplay_name = \"Copper\"\nforms = [\"block\"]\nhardness = 2.5\nbase_color = [0.76, 0.42, 0.22]\nroughness = 0.45\nuv_scale = 1.0\n",
            include_str!("../../../packs/core/materials.toml")
        );
        fs::write(pack_dir.0.join("materials.toml"), materials_with_copper).unwrap();

        let registry =
            Arc::new(ContentRegistry::load_from_dir(&pack_dir.0).expect("加载含 copper 内容包"));
        let copper_id = registry
            .block_id_by_name("core:copper")
            .expect("core:copper");
        assert_eq!(copper_id, BlockId(4));
        assert_eq!(registry.placeable_blocks().len(), 5);

        // 1. 验证统一 GPU 材质表已按数据填充 core:copper 参数并正确映射 BlockId。
        let gpu_ext = TerrainExtension::from_registry(&registry);
        let copper_slot = gpu_ext.slot_map.block_slot(copper_id) as usize;
        assert_eq!(
            copper_slot,
            usize::from(registry.block(copper_id).unwrap().slot)
        );
        let gpu_copper = gpu_ext.materials.entries[copper_slot];
        assert_eq!(
            gpu_copper.base_color_roughness,
            Vec4::new(0.76, 0.42, 0.22, 0.45)
        );
        assert_eq!(gpu_copper.uv_scale, 1.0);

        // 2. 验证 Bevy 交互编辑链路通过数字键 [4] 选块、放置与网格材质编码全链路生效。
        let mut app = App::new();
        let mut gizmo_store = GizmoConfigStore::default();
        gizmo_store.insert(GizmoConfig::default(), DefaultGizmoConfigGroup);
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .insert_resource(gizmo_store)
            .init_resource::<GizmoStorage<DefaultGizmoConfigGroup, ()>>()
            .insert_resource(SharedTerrainMaterial(Handle::default()))
            .add_message::<MouseWheel>()
            .insert_resource(ViewConfig {
                radius_chunks: 1,
                lod_max: 0,
            });
        let mut cam_state = CameraState::new(true);
        cam_state.cursor_locked = true;
        app.insert_resource(cam_state)
            .insert_resource(PlayerState::default())
            .insert_resource(EditState::from_registry(Arc::clone(&registry)));

        let generator =
            TerrainGenerator::from_registry(TerrainConfig::default(), &registry).unwrap();
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 0,
                ..StreamerConfig::default()
            },
        );
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        app.insert_non_send(StreamerHost::from_streamer(streamer));
        app.insert_resource(WorldSyncState::new(false));
        let win_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                Window {
                    focused: true,
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                },
                CursorOptions::default(),
            ))
            .id();
        app.add_plugins((CameraPlugin, PlayerPlugin, EditingPlugin));
        app.update();

        // 先探明地表精确高度，再将相机置于地表上方 4m 垂直向下对准（使用 NEG_Z 避免与 -Y 共线）。
        let ground_hit = {
            let host = app.world().non_send::<StreamerHost>();
            host.streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .expect("初始地表必须存在")
        };
        {
            let world = app.world_mut();
            let mut q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = q.single_mut(world).unwrap();
            tf.translation = Vec3::new(8.25, ground_hit.point_m[1] + 4.0, 8.25);
            tf.look_at(Vec3::new(8.25, ground_hit.point_m[1], 8.25), Vec3::NEG_Z);
        }

        // 倒数第二位（Digit4）选中新增方块 "Copper"，最后一位（Digit5）为双形态 "Rock"。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit4);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            app.world().resource::<EditState>().selected_block(),
            Some((copper_id, "Copper"))
        );

        // 右键放置该方块并验证 SurfaceGeometry 材质编号为 copper_id。
        let target_voxel = ground_hit.place_voxel;
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();

        let host = app.world().non_send::<StreamerHost>();
        let cc = ChunkCoord::from_world_voxel(target_voxel[0], target_voxel[1], target_voxel[2]);
        let lp =
            voxel::LocalPos::from_world_voxel(target_voxel[0], target_voxel[1], target_voxel[2]);
        assert_eq!(
            host.streamer.chunk(cc).unwrap().get(lp.index()).block,
            copper_id
        );
        let geom = host.streamer.collider().get(cc).unwrap().geometry();
        assert!(
            geom.vertices
                .iter()
                .any(|v| decode_block_material(v.materials[0]) == Some(copper_id)),
            "构网顶点必须编码新增方块 copper 的材质 ID"
        );

        // 切换到第 5 种方块 "Rock" 后再验证滚轮在 5 种方块间循环。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Digit5);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        assert_eq!(
            app.world()
                .resource::<EditState>()
                .selected_block()
                .map(|(_, name)| name),
            Some("Rock")
        );

        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: win_entity,
            phase: TouchPhase::Moved,
        });
        app.update();
        assert_eq!(
            app.world()
                .resource::<EditState>()
                .selected_block()
                .map(|(id, _)| id),
            Some(BlockId(1))
        );
    }
}
