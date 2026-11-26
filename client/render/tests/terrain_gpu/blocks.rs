use bevy::{
    camera::{OrthographicProjection, Projection, ScalingMode},
    math::Vec3,
};
use content::{BlockState, QuarterTurn, StableName};
use space::ChunkKey;

use super::{
    content::{cube_checker_content, cube_face_content, template_content},
    harness::{CpuImage, GpuHarness, Pixel, find_pixel},
    natural::{
        run_blend_acceptance, run_checker_reference_acceptance, run_face_orientation_acceptance,
    },
    view::{InsideMaterials, Plane, confirmed_view, key},
};

fn cube_pixel_matches(pixel: [u8; 4], expected: [u8; 3]) -> bool {
    pixel[..3]
        .iter()
        .zip(expected)
        .all(|(&actual, expected)| actual.abs_diff(expected) <= 8)
}

fn assert_cube_face_pixels(
    harness: &mut GpuHarness,
    face: &str,
    camera: Vec3,
    target: Vec3,
    sample: Vec3,
    up: Vec3,
    expected: [u8; 3],
) {
    harness.set_camera_with_up(camera, target, up);
    harness.render_updates(2);
    let pixel = harness.projected_pixel(sample);
    let image = harness.capture_when(face, |image| {
        find_pixel(image, pixel, 1, |actual| {
            cube_pixel_matches(actual, expected)
        })
        .is_some()
    });
    let actual = find_pixel(&image, pixel, 1, |actual| {
        cube_pixel_matches(actual, expected)
    })
    .unwrap_or_else(|| panic!("{face} Cube 面没有使用预期逐面 Surface，期望 {expected:?}"));
    assert!(cube_pixel_matches(actual, expected));
}

fn run_cube_face_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let (content, cube) = cube_face_content();
    let natural = content.natural_id("test:rock").unwrap();
    let cell = [8, 12, 8];
    let view = confirmed_view(
        root,
        &content,
        8,
        8,
        Plane::PositiveY,
        InsideMaterials::One(natural),
        &[(cell, cube)],
    );
    harness.install_view(root, &view);
    let center = Vec3::new(4.25, 6.25, 4.25);
    assert_cube_face_pixels(
        harness,
        "Cube 正Y面",
        Vec3::new(4.25, 12.0, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::Z,
        [32, 64, 240],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 正X面",
        Vec3::new(10.0, center.y, center.z),
        Vec3::new(4.5, center.y, center.z),
        Vec3::new(4.5, center.y, center.z),
        Vec3::Z,
        [240, 20, 20],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 负X面",
        Vec3::new(-1.0, center.y, center.z),
        Vec3::new(4.0, center.y, center.z),
        Vec3::new(4.0, center.y, center.z),
        Vec3::Z,
        [210, 32, 180],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 负Z面",
        Vec3::new(center.x, center.y, -1.0),
        Vec3::new(center.x, center.y, 4.0),
        Vec3::new(center.x, center.y, 4.0),
        Vec3::Y,
        [24, 210, 72],
    );
    assert_cube_face_pixels(
        harness,
        "Cube 正Z面",
        Vec3::new(center.x, center.y, 10.0),
        Vec3::new(center.x, center.y, 4.5),
        Vec3::new(center.x, center.y, 4.5),
        Vec3::Y,
        [24, 190, 210],
    );

    let cell = [8, 4, 8];
    let underside = confirmed_view(
        root,
        &content,
        9,
        9,
        Plane::NegativeY,
        InsideMaterials::One(natural),
        &[(cell, cube)],
    );
    harness.install_view(root, &underside);
    assert_cube_face_pixels(
        harness,
        "Cube 负Y面",
        Vec3::new(4.25, -1.0, 4.25),
        Vec3::new(4.25, 2.0, 4.25),
        Vec3::new(4.25, 2.0, 4.25),
        Vec3::Z,
        [240, 180, 24],
    );
}

fn cube_checker_pixels(harness: &mut GpuHarness, frame_offset: f32) -> [Pixel; 2] {
    [
        harness.projected_pixel(Vec3::new(4.125 + frame_offset, 6.5, 4.125)),
        harness.projected_pixel(Vec3::new(4.375 + frame_offset, 6.5, 4.125)),
    ]
}

fn cube_checker_is_nonuniform(image: &CpuImage, pixels: [Pixel; 2]) -> bool {
    let first = image.pixel(pixels[0].x, pixels[0].y);
    let second = image.pixel(pixels[1].x, pixels[1].y);
    (0..3)
        .map(|channel| first[channel].abs_diff(second[channel]))
        .max()
        .unwrap_or(0)
        > 60
}

fn run_cube_period_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let (content, cube) = cube_checker_content();
    let natural = content.natural_id("test:rock").unwrap();
    let cells = [
        ([8, 12, 8], cube),
        ([9, 12, 8], cube),
        ([8, 12, 9], cube),
        ([9, 12, 9], cube),
    ];
    let origin = confirmed_view(
        root,
        &content,
        10,
        10,
        Plane::PositiveY,
        InsideMaterials::One(natural),
        &cells,
    );
    harness.install_view(root, &origin);
    harness.set_camera_with_up(
        Vec3::new(4.25, 12.0, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::Z,
    );
    harness.render_updates(2);
    let origin_pixels = cube_checker_pixels(harness, 0.0);
    let origin_image = harness.capture_when("Cube 合并矩形 checker 周期", |image| {
        cube_checker_is_nonuniform(image, origin_pixels)
    });
    assert!(
        cube_checker_is_nonuniform(&origin_image, origin_pixels),
        "Cube 面的完整纹理周期必须在合并矩形上重复显示"
    );

    // 远 root 的全局原点偏移是 32*7*2^50 格，严格为 period=2 的整数倍。
    let far_root = key([7 * (1_i64 << 50), 0, 0]);
    let far = confirmed_view(
        far_root,
        &content,
        11,
        11,
        Plane::PositiveY,
        InsideMaterials::One(natural),
        &cells,
    );
    harness.install_view(far_root, &far);
    harness.set_camera_with_up(
        Vec3::new(4.25, 12.0, 4.25),
        Vec3::new(4.25, 6.5, 4.25),
        Vec3::Z,
    );
    harness.render_updates(2);
    let far_pixels = cube_checker_pixels(harness, 0.0);
    let far_image = harness.capture_when("远坐标 Cube checker 周期", |image| {
        cube_checker_is_nonuniform(image, far_pixels) && image.pixels == origin_image.pixels
    });
    assert_eq!(far_image.pixels, origin_image.pixels);
    assert!(cube_checker_is_nonuniform(&far_image, far_pixels));
}

fn run_template_opening_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let content = template_content();
    let natural = content.natural_id("test:rock").unwrap();
    harness
        .app
        .world_mut()
        .entity_mut(harness.camera)
        .insert(Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::Fixed {
                width: 4.0,
                height: 4.0,
            },
            ..OrthographicProjection::default_3d()
        }));
    for (serial, rotation, camera, target, beam) in [
        (
            12,
            QuarterTurn::R0,
            Vec3::new(4.25, 6.25, 10.0),
            Vec3::new(4.25, 6.25, 4.25),
            Vec3::new(4.46875, 6.25, 4.28125),
        ),
        (
            13,
            QuarterTurn::R90,
            Vec3::new(10.0, 6.25, 4.25),
            Vec3::new(4.25, 6.25, 4.25),
            Vec3::new(4.28125, 6.25, 4.46875),
        ),
    ] {
        let block = content
            .block_state_id(&BlockState {
                kind: StableName::new("test:frame").unwrap(),
                rotation,
            })
            .unwrap();
        let view = confirmed_view(
            root,
            &content,
            u8::try_from(serial).unwrap(),
            serial,
            Plane::PositiveY,
            InsideMaterials::One(natural),
            &[([8, 12, 8], block)],
        );
        harness.install_view(root, &view);
        harness.set_camera_with_up(camera, target, Vec3::Y);
        harness.render_updates(2);
        let beam_pixel = harness.projected_pixel(beam);
        let opening_pixel = harness.projected_pixel(target);
        let image = harness.capture_when("Template 窗框旋转后的实体与开口", |image| {
            cube_pixel_matches(image.pixel(beam_pixel.x, beam_pixel.y), [240, 20, 20])
                && image.pixel(opening_pixel.x, opening_pixel.y)[..3] == [0; 3]
        });
        assert!(cube_pixel_matches(
            image.pixel(beam_pixel.x, beam_pixel.y),
            [240, 20, 20]
        ));
        assert_eq!(image.pixel(opening_pixel.x, opening_pixel.y)[..3], [0; 3]);
    }
}

// 生产材质的离屏像素满足混合、面朝向、棋盘参照、Cube 面与周期以及旋转 Template 开口的验收条件。
#[test]
#[ignore = "需要实际 GPU，显式执行材质验收"]
fn production_voxel_materials_render_expected_pixels_offscreen() {
    let mut harness = GpuHarness::new();
    let root = key([0, 0, 0]);
    run_blend_acceptance(&mut harness, root);
    run_face_orientation_acceptance(&mut harness, root);
    run_checker_reference_acceptance(&mut harness, root);
    run_cube_face_acceptance(&mut harness, root);
    run_cube_period_acceptance(&mut harness, root);
    run_template_opening_acceptance(&mut harness, root);
}
