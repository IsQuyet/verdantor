//! 直接驱动正式 UI 与 GPU 合成，不创建 OS 窗口、不请求前台，也不从图片读取性能数值。

use bevy::{prelude::*, window::Window};
use bevy_egui::{EguiContext, PrimaryEguiContext, egui};

use super::super::{
    clock::FrameClock,
    contract::UiInputRouting,
    model::{ContextFact, UiState},
    observation::FrameObservations,
    state::{ToolTab, WorkspaceState},
};
use super::fixture::{InputStep, ProjectedGameInput, WorkspaceFixture, pixel};

fn assert_source_presentation(fixture: &WorkspaceFixture, expected_ui: UiState) {
    let world = fixture.app.world();
    let stamp = world.resource::<FrameClock>().current().unwrap();
    let observation = world
        .resource::<FrameObservations>()
        .current(stamp)
        .unwrap();
    assert_eq!(observation.source.context.ui, expected_ui);
    assert!(
        observation.ui_work.is_some(),
        "工作区正常与提前返回都必须记录实际工作"
    );
    let ContextFact::Value(window_context) = observation.source.context.window else {
        panic!("测试主窗口没有被正式采集器观测");
    };
    let window = world.get::<Window>(fixture.window).unwrap();
    assert_eq!(
        window_context.physical_size,
        [window.physical_width(), window.physical_height()]
    );
    assert_eq!(
        window_context.scale_factor.to_bits(),
        window.scale_factor().to_bits()
    );
    assert_eq!(window_context.focused, window.focused);
    let ContextFact::Value(camera_context) = observation.source.context.game_camera else {
        panic!("Game 相机没有被正式采集器观测");
    };
    let camera = world.get::<Camera>(fixture.game).unwrap();
    assert_eq!(camera_context.is_active, camera.is_active);
    assert_eq!(
        camera_context
            .viewport
            .map(|viewport| (viewport.physical_position, viewport.physical_size)),
        camera.viewport.as_ref().map(|viewport| (
            viewport.physical_position.to_array(),
            viewport.physical_size.to_array()
        ))
    );
}

fn assert_open_composition(fixture: &WorkspaceFixture, image: &Image) {
    assert_source_presentation(fixture, UiState::Open);
    let camera = fixture.app.world().get::<Camera>(fixture.game).unwrap();
    let viewport = camera.viewport.as_ref().unwrap();
    let game_pixel = pixel(image, viewport.physical_position + UVec2::splat(12));
    assert!(
        game_pixel[2] > 100 && game_pixel[0] < 80,
        "UI 不能覆盖 Game 的蓝色渲染输出：{game_pixel:?}"
    );
    let menu_pixel = pixel(image, UVec2::new(image.width() - 12, 8));
    assert!(
        menu_pixel[..3].iter().all(|channel| *channel < 80),
        "UI 菜单必须实际绘制到共享输出：{menu_pixel:?}"
    );
}

fn verify_input_routing(fixture: &mut WorkspaceFixture) {
    verify_pointer_and_focus_routing(fixture);
    verify_menu_escape_routing(fixture);
}

fn verify_pointer_and_focus_routing(fixture: &mut WorkspaceFixture) {
    let game = fixture
        .app
        .world()
        .resource::<WorkspaceState>()
        .game_rect
        .unwrap()
        .center();
    let tools = fixture.label("Performance").center();
    fixture.pointer(game, None);
    let capture = fixture.app.world().resource::<UiInputRouting>().0.unwrap();
    assert!(capture.game_view_visible && !capture.keyboard_captured);
    assert!(
        fixture
            .app
            .world()
            .resource::<ProjectedGameInput>()
            .movement
    );
    fixture.pointer(tools, None);
    assert!(
        fixture
            .app
            .world()
            .resource::<ProjectedGameInput>()
            .movement,
        "普通悬停不夺取键盘"
    );
    fixture.look(game, true);
    fixture.pointer(tools, None);
    assert!(
        fixture
            .app
            .world()
            .resource::<UiInputRouting>()
            .0
            .unwrap()
            .look_allowed
    );
    assert!(
        fixture.app.world().resource::<ProjectedGameInput>().look,
        "Game 起始的右键手势应越界延续"
    );
    fixture.look(tools, false);
    assert!(!fixture.app.world().resource::<ProjectedGameInput>().look);
    fixture.look(tools, true);
    fixture.pointer(game, None);
    assert!(
        !fixture
            .app
            .world()
            .resource::<UiInputRouting>()
            .0
            .unwrap()
            .look_allowed
    );
    assert!(
        !fixture.app.world().resource::<ProjectedGameInput>().look,
        "工具区起始的右键不能漏给 Game"
    );
    fixture.look(game, false);
    fixture
        .app
        .world_mut()
        .get_mut::<Window>(fixture.window)
        .unwrap()
        .focused = false;
    fixture.step();
    let policy = fixture.app.world().resource::<ProjectedGameInput>();
    assert!(!policy.window_focused() && !policy.movement && !policy.look && !policy.shortcuts);
    fixture
        .app
        .world_mut()
        .get_mut::<Window>(fixture.window)
        .unwrap()
        .focused = true;
    fixture.step();
    assert!(
        fixture
            .app
            .world()
            .resource::<ProjectedGameInput>()
            .movement
    );
}

fn verify_menu_escape_routing(fixture: &mut WorkspaceFixture) {
    fixture.click_label("Panels");
    assert!(
        fixture
            .app
            .world()
            .resource::<UiInputRouting>()
            .0
            .unwrap()
            .keyboard_captured
    );
    assert!(
        !fixture
            .app
            .world()
            .resource::<ProjectedGameInput>()
            .shortcuts
    );
    fixture.key(KeyCode::Escape, egui::Key::Escape);
    assert!(
        fixture.app.world().resource::<WorkspaceState>().open,
        "Esc 应先关闭菜单而不是工作区"
    );
    let mut contexts = fixture
        .app
        .world_mut()
        .query_filtered::<&mut EguiContext, With<PrimaryEguiContext>>();
    assert!(!egui::Popup::is_any_open(
        contexts
            .single_mut(fixture.app.world_mut())
            .unwrap()
            .get_mut()
    ));
    fixture.click_label("Panels");
    fixture.click_label("Performance");
}

fn verify_unavailable_ui_restores_game_and_does_not_consume_exit(fixture: &mut WorkspaceFixture) {
    fixture.key(KeyCode::F3, egui::Key::F3);
    assert!(
        fixture
            .app
            .world()
            .get::<Camera>(fixture.game)
            .unwrap()
            .viewport
            .is_some()
    );
    let ui = fixture
        .app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryEguiContext>>()
        .single(fixture.app.world())
        .unwrap();
    fixture.app.world_mut().despawn(ui);
    fixture.step();
    assert_source_presentation(fixture, UiState::Unavailable);
    assert!(
        fixture
            .app
            .world()
            .get::<Camera>(fixture.game)
            .unwrap()
            .viewport
            .is_none()
    );
    assert!(fixture.app.world().resource::<UiInputRouting>().0.is_none());
    assert!(
        fixture
            .app
            .world()
            .resource::<ProjectedGameInput>()
            .movement
    );
    fixture
        .app
        .world_mut()
        .resource_mut::<InputStep>()
        .keys
        .push((KeyCode::Escape, true));
    fixture.step();
    assert!(
        fixture
            .app
            .world()
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::Escape)
    );
    assert!(
        fixture
            .app
            .world()
            .resource::<ProjectedGameInput>()
            .window_focused()
    );
}

fn verify_tabs_and_docking(fixture: &mut WorkspaceFixture) {
    fixture.click_label("CPU Memory");
    fixture.label("Process memory");
    let tab = fixture.label("CPU Memory");
    fixture.click(egui::pos2(tab.max.x + 12.0, tab.center().y));
    assert!(
        fixture
            .app
            .world()
            .resource::<WorkspaceState>()
            .dock
            .find_tab(&ToolTab::CpuMemory)
            .is_none()
    );
    fixture.click_label("Panels");
    fixture.click_label("CPU Memory");
    assert!(
        fixture
            .app
            .world()
            .resource::<WorkspaceState>()
            .dock
            .find_tab(&ToolTab::CpuMemory)
            .is_some()
    );
    let original = fixture
        .app
        .world()
        .resource::<WorkspaceState>()
        .dock
        .find_tab(&ToolTab::CpuMemory)
        .unwrap();
    let source = fixture.label("CPU Memory").center();
    let game_rect = fixture
        .app
        .world()
        .resource::<WorkspaceState>()
        .game_rect
        .unwrap();
    let overlay = {
        let mut query = fixture
            .app
            .world_mut()
            .query_filtered::<&mut EguiContext, With<PrimaryEguiContext>>();
        let mut context = query.single_mut(fixture.app.world_mut()).unwrap();
        egui_dock::Style::from_egui(&context.get_mut().global_style()).overlay
    };
    // 默认停靠交互使用中央方向按钮，不把鼠标落在分区边缘误当作完成停靠。
    let destination =
        game_rect.center() + egui::vec2(0.0, overlay.max_button_size + overlay.button_spacing);
    fixture.pointer(source, None);
    fixture.pointer(source, Some(true));
    for step in 1..=12_u16 {
        fixture.pointer(source.lerp(destination, f32::from(step) / 12.0), None);
    }
    fixture.pointer(destination, None);
    fixture.pointer(destination, None);
    fixture.pointer(destination, Some(false));
    fixture.settle();
    let state = fixture.app.world().resource::<WorkspaceState>();
    let game = state.dock.find_tab(&ToolTab::Game).unwrap();
    let memory = state.dock.find_tab(&ToolTab::CpuMemory).unwrap();
    assert_ne!(original.node, memory.node, "标签必须实际离开原停靠分区");
    assert!(
        state.game_rect.unwrap().height() < game_rect.height(),
        "下方停靠必须重新划分 Game 的区域"
    );
    assert_ne!(game, memory);
    assert_ne!(
        game.node, memory.node,
        "拖动应创建另一个停靠分区，不只是激活标签"
    );
}

// 真实离屏工作区验证输入路由、停靠、缩放与透明合成，并在关闭时恢复游戏输出。
#[test]
#[ignore = "真实 GPU 的调试工作区交互与离屏合成，不创建 OS 窗口或置前，不作为性能基准"]
fn offscreen_workspace_input_resize_and_composition() {
    let evidence = tempfile::Builder::new()
        .prefix("devtools-ui-offscreen-")
        .tempdir()
        .unwrap()
        .keep();
    let mut fixture = WorkspaceFixture::new();
    let image = fixture.capture(&evidence.join("open.png"));
    assert_open_composition(&fixture, &image);
    verify_input_routing(&mut fixture);
    verify_tabs_and_docking(&mut fixture);
    fixture.capture(&evidence.join("docked.png"));
    fixture.click_label("Workspace");
    fixture.click_label("Reset layout");
    assert_eq!(
        fixture
            .app
            .world()
            .resource::<WorkspaceState>()
            .dock
            .iter_all_tabs()
            .count(),
        ToolTab::ALL.len()
    );
    fixture.key(KeyCode::F3, egui::Key::F3);
    assert!(!fixture.app.world().resource::<WorkspaceState>().open);
    assert!(
        fixture
            .app
            .world()
            .get::<Camera>(fixture.game)
            .unwrap()
            .viewport
            .is_none()
    );
    let image = fixture.capture(&evidence.join("closed.png"));
    assert_source_presentation(&fixture, UiState::Closed);
    assert!(
        pixel(&image, UVec2::new(image.width() - 12, 8))[2] > 100,
        "关闭 UI 后应恢复整张 Game 输出"
    );
    fixture.key(KeyCode::F3, egui::Key::F3);
    assert!(fixture.app.world().resource::<WorkspaceState>().open);
    fixture.resize(UVec2::new(1000, 700), 1.5);
    let viewport = fixture
        .app
        .world()
        .get::<Camera>(fixture.game)
        .unwrap()
        .viewport
        .as_ref()
        .unwrap();
    assert!(viewport.physical_position.x + viewport.physical_size.x <= 1000);
    assert!(viewport.physical_position.y + viewport.physical_size.y <= 700);
    assert!(viewport.physical_size.x > 100 && viewport.physical_size.y > 100);
    let image = fixture.capture(&evidence.join("resize-150-percent.png"));
    assert_open_composition(&fixture, &image);
    fixture.resize(UVec2::new(1440, 900), 2.0);
    let image = fixture.capture(&evidence.join("resize-200-percent.png"));
    assert_open_composition(&fixture, &image);
    fixture.key(KeyCode::Escape, egui::Key::Escape);
    assert!(!fixture.app.world().resource::<WorkspaceState>().open);
    verify_unavailable_ui_restores_game_and_does_not_consume_exit(&mut fixture);
    println!(
        "DEVTOOLS_UI_RESULT PASS os_windows=0 foreground_requests=0 evidence={}",
        evidence.display()
    );
}
