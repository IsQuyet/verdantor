use std::sync::Arc;

use bevy::{
    asset::{Assets, Handle},
    ecs::entity::Entity,
    math::Vec3,
    mesh::Mesh,
};
use content::CompiledContent;
use render::{NaturalScene, TerrainMaterial, chunk_translation};
use space::{ChunkKey, Frame};
use terrain_display::DisplayTicket;
use voxel::NaturalId;

use super::{
    content::{
        assert_tri_texture_mappings, checker_content, face_material_content, tri_material_content,
        tri_materials,
    },
    harness::{CpuImage, GpuHarness, Pixel, find_pixel},
    view::{
        InsideMaterials, Plane, active_assets, advance_scene, confirmed_view, display_record, key,
        scene_budget,
    },
};

pub(super) fn run_blend_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let smooth_content = tri_material_content(false);
    assert_tri_texture_mappings(&smooth_content);
    let smooth_view = confirmed_view(
        root,
        &smooth_content,
        1,
        1,
        Plane::PositiveY,
        InsideMaterials::ByWorldX(tri_materials(&smooth_content)),
        &[],
    );
    harness.install_view(root, &smooth_view);
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let blend_point = harness.projected_pixel(Vec3::new(1.0, 4.0, 8.0));
    let smooth = harness.capture_when("Smooth 三材料像素混合", |image| {
        find_pixel(image, blend_point, 2, |[red, green, blue, _]| {
            red > 24 && green > 24 && blue > 24
        })
        .is_some()
    });
    let smooth_rgb = find_pixel(&smooth, blend_point, 2, |[red, green, blue, _]| {
        red > 24 && green > 24 && blue > 24
    })
    .expect("Smooth 像素必须同时包含 A/B/C 三个正颜色分量");
    assert!(
        smooth_rgb[0] > 24 && smooth_rgb[1] > 24 && smooth_rgb[2] > 24,
        "Smooth 混合必须在同一实际像素包含红绿蓝正权重：{smooth_rgb:?}"
    );

    let hard_content = tri_material_content(true);
    assert_tri_texture_mappings(&hard_content);
    let hard_view = confirmed_view(
        root,
        &hard_content,
        2,
        2,
        Plane::PositiveY,
        InsideMaterials::ByWorldX(tri_materials(&hard_content)),
        &[],
    );
    harness.install_view(root, &hard_view);
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let hard_point = harness.projected_pixel(Vec3::new(1.0, 4.0, 8.0));
    let hard = harness.capture_when("Hard(A,B) 独立竞争像素", |image| {
        find_pixel(image, hard_point, 2, |[red, green, blue, _]| {
            red <= 8 && green > 24 && blue > 24
        })
        .is_some()
    });
    let hard_rgb = find_pixel(&hard, hard_point, 2, |[red, green, blue, _]| {
        red <= 8 && green > 24 && blue > 24
    })
    .expect("Hard(A,B) 必须消除红色 A，同时保留绿色 B 与蓝色 C");
    assert!(
        hard_rgb[0] <= 8 && hard_rgb[1] > 24 && hard_rgb[2] > 24,
        "Hard(A,B) 竞争结果不符合实际像素预期：{hard_rgb:?}"
    );
}

pub(super) fn run_face_orientation_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let content = face_material_content();
    let material = content.natural_id("test:a").unwrap();
    for (generation, sequence, plane, camera, point, channel) in [
        (
            3,
            3,
            Plane::PositiveY,
            (Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0)),
            Vec3::new(8.0, 4.0, 8.0),
            1,
        ),
        (
            4,
            4,
            Plane::PositiveX,
            (Vec3::new(10.0, 8.0, 8.0), Vec3::new(4.0, 8.0, 8.0)),
            Vec3::new(4.0, 8.0, 8.0),
            0,
        ),
        (
            5,
            5,
            Plane::NegativeY,
            (Vec3::new(8.0, -2.25, 8.0), Vec3::new(8.0, 3.75, 8.0)),
            Vec3::new(8.0, 3.75, 8.0),
            2,
        ),
    ] {
        let view = confirmed_view(
            root,
            &content,
            generation,
            sequence,
            plane,
            InsideMaterials::One(material),
            &[],
        );
        harness.install_view(root, &view);
        harness.set_camera(camera.0, camera.1);
        harness.render_updates(2);
        let pixel = harness.projected_pixel(point);
        let image = harness.capture_when("自然表面朝向贴图", |image| {
            find_pixel(image, pixel, 1, |rgba| {
                rgba[channel] > 180
                    && (0..3)
                        .filter(|&component| component != channel)
                        .all(|component| rgba[component] < 64)
            })
            .is_some()
        });
        let rgba = find_pixel(&image, pixel, 1, |rgba| {
            rgba[channel] > 180
                && (0..3)
                    .filter(|&component| component != channel)
                    .all(|component| rgba[component] < 64)
        })
        .expect("自然材质像素应由 +Y top、侧面 sides、-Y bottom 选择");
        assert!(
            rgba[channel] > 180,
            "表面朝向选择了错误颜色：channel={channel}, rgba={rgba:?}"
        );
    }
}

fn projected_roi(harness: &mut GpuHarness, offset_x: f32) -> (u32, u32, u32, u32) {
    let corners = [
        Vec3::new(3.0 + offset_x, 4.0, 3.0),
        Vec3::new(3.0 + offset_x, 4.0, 13.0),
        Vec3::new(13.0 + offset_x, 4.0, 3.0),
        Vec3::new(13.0 + offset_x, 4.0, 13.0),
    ]
    .map(|position| harness.projected_pixel(position));
    let min_x = corners.iter().map(|pixel| pixel.x).min().unwrap() + 1;
    let max_x = corners.iter().map(|pixel| pixel.x).max().unwrap() - 1;
    let min_y = corners.iter().map(|pixel| pixel.y).min().unwrap() + 1;
    let max_y = corners.iter().map(|pixel| pixel.y).max().unwrap() - 1;
    (min_x, min_y, max_x, max_y)
}

fn images_match_roi(a: &CpuImage, b: &CpuImage, roi: (u32, u32, u32, u32), tolerance: u8) -> bool {
    if (a.width, a.height) != (b.width, b.height) {
        return false;
    }
    let (min_x, min_y, max_x, max_y) = roi;
    (min_y..=max_y).all(|y| {
        (min_x..=max_x).all(|x| {
            let left = a.pixel(x, y);
            let right = b.pixel(x, y);
            (0..3).all(|channel| left[channel].abs_diff(right[channel]) <= tolerance)
        })
    })
}

fn checker_pixels(harness: &mut GpuHarness, x_offset: f32) -> [Pixel; 2] {
    let first = harness.projected_pixel(Vec3::new(2.125 + x_offset, 4.0, 8.125));
    let second = harness.projected_pixel(Vec3::new(2.625 + x_offset, 4.0, 8.125));
    [first, second]
}

fn checker_is_nonuniform(image: &CpuImage, samples: [Pixel; 2]) -> bool {
    let a = image.pixel(samples[0].x, samples[0].y);
    let b = image.pixel(samples[1].x, samples[1].y);
    (0..3)
        .map(|channel| a[channel].abs_diff(b[channel]))
        .max()
        .unwrap_or(0)
        > 60
}

struct CheckerReference {
    image: CpuImage,
    roi: (u32, u32, u32, u32),
    ticket: DisplayTicket,
    entity: Entity,
    mesh: Handle<Mesh>,
    material: Handle<TerrainMaterial>,
}

pub(super) fn run_checker_reference_acceptance(harness: &mut GpuHarness, root: ChunkKey) {
    let content = checker_content();
    let material = content.natural_id("test:rock").unwrap();
    let origin_view = confirmed_view(
        root,
        &content,
        6,
        6,
        Plane::PositiveY,
        InsideMaterials::One(material),
        &[],
    );
    harness.install_view(root, &origin_view);
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let origin_pixels = checker_pixels(harness, 0.0);
    let image = harness.capture_when("原点 checker 参考图案", |image| {
        checker_is_nonuniform(image, origin_pixels)
    });
    assert!(
        checker_is_nonuniform(&image, origin_pixels),
        "周期 7 的 Checker 必须在原点图像中保留非均匀像素"
    );
    let (entity, mesh, material_handle) = active_assets(&mut harness.app, root);
    let reference = CheckerReference {
        image,
        roi: projected_roi(harness, 0.0),
        ticket: display_record(&harness.app, root).ticket(),
        entity,
        mesh,
        material: material_handle,
    };
    assert_checker_reanchor(harness, root, &reference);
    assert_far_checker(harness, &content, material, &reference);
}

fn assert_checker_reanchor(harness: &mut GpuHarness, root: ChunkKey, reference: &CheckerReference) {
    let adjacent = root.checked_offset([1, 0, 0]).unwrap();
    let progress = advance_scene(&mut harness.app, Frame::from(adjacent), scene_budget());
    assert_eq!(progress.installed, 0, "仅换锚点不能重新安装 CPU 网格");
    assert_eq!(
        display_record(&harness.app, root).ticket(),
        reference.ticket,
        "重锚到相邻 Chunk 不得重新生成 CPU 票号"
    );
    let (entity, mesh, material) = active_assets(&mut harness.app, root);
    assert_eq!(entity, reference.entity);
    assert_eq!(mesh, reference.mesh);
    assert_eq!(material, reference.material);
    let position = chunk_translation(Frame::from(adjacent), root).unwrap();
    assert_eq!(position, Vec3::new(-16.0, 0.0, 0.0));
    harness.set_camera(Vec3::new(-8.0, 10.0, 8.0), Vec3::new(-8.0, 4.0, 8.0));
    harness.render_updates(2);
    let pixels = checker_pixels(harness, -16.0);
    let image = harness.capture_when("相邻 Chunk 锚点 checker 图案", |image| {
        images_match_roi(&reference.image, image, reference.roi, 2)
            && checker_is_nonuniform(image, pixels)
    });
    assert!(
        images_match_roi(&reference.image, &image, reference.roi, 2),
        "相机与 Frame 同量移动后内部 Checker 像素应保持，允许每通道至多 2/255"
    );
}

fn assert_far_checker(
    harness: &mut GpuHarness,
    content: &Arc<CompiledContent>,
    material: NaturalId,
    reference: &CheckerReference,
) {
    let far_root = key([7 * (1_i64 << 50), 0, 0]);
    let far_view = confirmed_view(
        far_root,
        content,
        7,
        7,
        Plane::PositiveY,
        InsideMaterials::One(material),
        &[],
    );
    harness.install_view(far_root, &far_view);
    assert!(
        harness.app.world().get_entity(reference.entity).is_err(),
        "切换远处 root 必须撤销旧 NaturalChunk 实体"
    );
    assert!(
        harness
            .app
            .world()
            .resource::<Assets<Mesh>>()
            .get(&reference.mesh)
            .is_none(),
        "切换远处 root 后旧 Mesh 资产必须由场景预算实际回收"
    );
    assert!(
        harness
            .app
            .world()
            .resource::<Assets<TerrainMaterial>>()
            .get(&reference.material)
            .is_none(),
        "切换远处 root 后旧材质资产必须由场景预算实际回收"
    );
    assert_eq!(
        harness
            .app
            .world()
            .resource::<NaturalScene>()
            .stats()
            .retired,
        0,
        "远处新组安装后旧组必须已回收，不依赖全局当前注册表解释"
    );
    harness.set_camera(Vec3::new(8.0, 10.0, 8.0), Vec3::new(8.0, 4.0, 8.0));
    harness.render_updates(2);
    let pixels = checker_pixels(harness, 0.0);
    let image = harness.capture_when("远坐标 checker 参考图案", |image| {
        images_match_roi(&reference.image, image, reference.roi, 2)
            && checker_is_nonuniform(image, pixels)
    });
    assert!(
        images_match_roi(&reference.image, &image, reference.roi, 2),
        "root.x=7*(1<<50) 时内部 Checker 必须保持原点图案，允许每通道至多 2/255"
    );
    assert!(
        checker_is_nonuniform(&image, pixels),
        "远坐标的周期 7 Checker 不得塌成常色"
    );
}
