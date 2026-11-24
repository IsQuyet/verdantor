use content::{
    Coexistence, CompiledContent, DefinitionBody, DefinitionChange, Manifest, PackSource,
    QuarterTurn, SOURCE_FORMAT_VERSION, ShapePatch, compile,
};
use proptest::prelude::*;

use super::fixtures::{
    TURNS, area, contains, exclusive, shape_box, template_at, template_source, unit_box,
};

// 重叠、相接、隐藏组件与负零归一为相同真实几何和来源稳定产物。
#[test]
fn equivalent_box_unions_and_negative_zero_share_canonical_artifacts() {
    let canonical = compile(&[template_source(
        vec![unit_box()],
        TURNS.to_vec(),
        exclusive(),
    )])
    .unwrap();
    for boxes in [
        vec![
            shape_box([0.0; 3], [0.75, 1.0, 1.0]),
            shape_box([0.25, 0.0, 0.0], [1.0; 3]),
        ],
        vec![
            shape_box([0.0; 3], [0.5, 1.0, 1.0]),
            shape_box([0.5, 0.0, 0.0], [1.0; 3]),
        ],
        vec![unit_box(), shape_box([0.125; 3], [0.875; 3]), unit_box()],
        vec![shape_box([-0.0; 3], [1.0; 3])],
    ] {
        let content = compile(&[template_source(boxes, TURNS.to_vec(), exclusive())]).unwrap();
        assert_eq!(content.id(), canonical.id());
        assert_eq!(
            content.artifact_json().unwrap(),
            canonical.artifact_json().unwrap()
        );
        assert_eq!(
            template_at(&content, QuarterTurn::R0).shape(),
            template_at(&canonical, QuarterTurn::R0).shape()
        );
    }
    let base = template_source(vec![unit_box()], TURNS.to_vec(), exclusive());
    let replacement = PackSource {
        manifest: Manifest {
            format_version: SOURCE_FORMAT_VERSION,
            id: "override".to_owned(),
            dependencies: vec!["base".to_owned()],
        },
        definitions: vec![DefinitionChange::Replace {
            id: "base:shape".to_owned(),
            after: "base".to_owned(),
            definition: DefinitionBody::Shape {
                boxes: vec![unit_box(), shape_box([0.25; 3], [0.75; 3])],
            },
        }],
    };
    assert_eq!(
        compile(&[replacement, base])
            .unwrap()
            .artifact_json()
            .unwrap(),
        canonical.artifact_json().unwrap()
    );
}

// 重叠盒仅暴露并集边界，表面面积、台阶位置和总体积保持精确。
#[test]
#[expect(
    clippy::float_cmp,
    reason = "坐标、面积与体积均为精确二进制有理数，必须严格检验并集边界而非容差接近"
)]
fn overlapping_boxes_expose_only_union_boundary_patches() {
    let content = compile(&[template_source(
        vec![
            shape_box([0.0; 3], [0.75, 0.5, 1.0]),
            shape_box([0.25, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ],
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    let shape = content
        .block_shape(content.block_id("base:template").unwrap())
        .unwrap();
    assert_eq!(shape.surface_patches().iter().map(area).sum::<f64>(), 5.75);
    assert!(
        !shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 0 && patch.min[0] == 0.75)
    );
    let step = shape
        .surface_patches()
        .iter()
        .find(|patch| patch.axis == 0 && !patch.positive && patch.min[0] == 0.25)
        .unwrap();
    assert_eq!(step.min, [0.25, 0.5, 0.0]);
    assert_eq!(step.max, [0.25, 1.0, 1.0]);
    let volume = shape
        .boxes()
        .iter()
        .map(|value| {
            (0..3)
                .map(|axis| value.max[axis] - value.min[axis])
                .product::<f64>()
        })
        .sum::<f64>();
    assert_eq!(volume, 0.875);
}

// 门框开口保留内壁与空洞，前后表面均保持开口边界。
#[test]
#[expect(
    clippy::float_cmp,
    reason = "门框端点与面积均可精确表示，严格比较才能发现错误填孔或内壁位置变化"
)]
fn doorway_openings_preserve_inner_walls_and_uncovered_holes() {
    let content = compile(&[template_source(
        vec![
            shape_box([0.0, 0.0, 0.0], [0.25, 1.0, 0.25]),
            shape_box([0.75, 0.0, 0.0], [1.0, 1.0, 0.25]),
            shape_box([0.0, 0.75, 0.0], [1.0, 1.0, 0.25]),
        ],
        TURNS.to_vec(),
        Coexistence {
            natural: true,
            liquid: true,
        },
    )])
    .unwrap();
    let shape = content
        .block_shape(content.block_id("base:template").unwrap())
        .unwrap();
    let center = [0.5, 0.5, 0.125];
    assert!(!contains(shape.boxes(), center));
    for positive in [false, true] {
        let front = shape
            .surface_patches()
            .iter()
            .filter(|patch| patch.axis == 2 && patch.positive == positive);
        assert_eq!(front.clone().map(area).sum::<f64>(), 0.625);
        assert!(front.into_iter().all(|patch| !(patch.min[0] < 0.5
            && patch.max[0] > 0.5
            && patch.min[1] < 0.5
            && patch.max[1] > 0.5)));
    }
    assert!(
        shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 0 && patch.positive && patch.min[0] == 0.25)
    );
    assert!(
        shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 0 && !patch.positive && patch.min[0] == 0.75)
    );
    assert!(
        shape
            .surface_patches()
            .iter()
            .any(|patch| patch.axis == 1 && !patch.positive && patch.min[1] == 0.75)
    );
}

#[expect(
    clippy::float_cmp,
    reason = "这里检查离散参考面与编译 patch 是否位于同一精确坐标平面，不是近似数值计算"
)]
fn covers(patch: &ShapePatch, axis: usize, positive: bool, point: [f64; 3]) -> bool {
    patch.axis == axis
        && patch.positive == positive
        && patch.min[axis] == point[axis]
        && (0..3)
            .filter(|&i| i != axis)
            .all(|i| patch.min[i] < point[i] && point[i] < patch.max[i])
}

fn assert_discrete_collision_and_patches(
    boxes: &[content::ShapeBox],
    shape: &content::CompiledShape,
) -> Result<(), TestCaseError> {
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                let point = [x, y, z].map(|i| (f64::from(i) + 0.5) / 4.0);
                prop_assert_eq!(contains(boxes, point), contains(shape.boxes(), point));
            }
        }
    }
    for axis in 0..3 {
        let tangents = match axis {
            0 => [1, 2],
            1 => [0, 2],
            _ => [0, 1],
        };
        for plane in 0..=4 {
            for u in 0..4 {
                for v in 0..4 {
                    let mut point = [0.0; 3];
                    point[axis] = f64::from(plane) / 4.0;
                    point[tangents[0]] = (f64::from(u) + 0.5) / 4.0;
                    point[tangents[1]] = (f64::from(v) + 0.5) / 4.0;
                    let mut low = point;
                    let mut high = point;
                    low[axis] -= 0.125;
                    high[axis] += 0.125;
                    let low = contains(boxes, low);
                    let high = contains(boxes, high);
                    for positive in [false, true] {
                        let expected = if positive { low && !high } else { high && !low };
                        let actual = shape
                            .surface_patches()
                            .iter()
                            .filter(|patch| covers(patch, axis, positive, point))
                            .count();
                        prop_assert_eq!(actual, usize::from(expected));
                    }
                }
            }
        }
    }
    for (i, a) in shape.boxes().iter().enumerate() {
        for b in &shape.boxes()[i + 1..] {
            prop_assert!(
                !(0..3).all(|axis| a.min[axis] < b.max[axis] && b.min[axis] < a.max[axis])
            );
        }
    }
    Ok(())
}

fn check_box_union_matches_discrete_reference(
    raw: Vec<([u8; 3], [u8; 3])>,
) -> Result<(), TestCaseError> {
    let boxes = raw
        .into_iter()
        .map(|(a, b)| {
            shape_box(
                std::array::from_fn(|axis| f64::from(a[axis].min(b[axis] - 1)) / 4.0),
                std::array::from_fn(|axis| f64::from((a[axis] + 1).max(b[axis])) / 4.0),
            )
        })
        .collect::<Vec<_>>();
    let content = compile(&[template_source(
        boxes.clone(),
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    let shape = content
        .block_shape(content.block_id("base:template").unwrap())
        .unwrap();
    assert_discrete_collision_and_patches(&boxes, shape)?;
    let mut subdivided = Vec::new();
    for value in &boxes {
        let midpoint = f64::midpoint(value.min[0], value.max[0]);
        let mut low = value.clone();
        let mut high = value.clone();
        low.max[0] = midpoint;
        high.min[0] = midpoint;
        subdivided.extend([low, high]);
    }
    let subdivided = compile(&[template_source(
        subdivided,
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    prop_assert_eq!(content.id(), subdivided.id());
    let rotated = compile(&[template_source(boxes.clone(), TURNS.to_vec(), exclusive())]).unwrap();
    for rotation in TURNS {
        let geometry = rotated
            .shape(template_at(&rotated, rotation).shape())
            .unwrap();
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    let point = [x, y, z].map(|i| (f64::from(i) + 0.5) / 4.0);
                    let [x, y, z] = point;
                    let inverse = match rotation {
                        QuarterTurn::R0 => [x, y, z],
                        QuarterTurn::R90 => [1.0 - z, y, x],
                        QuarterTurn::R180 => [1.0 - x, y, 1.0 - z],
                        QuarterTurn::R270 => [z, y, 1.0 - x],
                    };
                    prop_assert_eq!(contains(&boxes, inverse), contains(geometry.boxes(), point));
                }
            }
        }
    }
    let mut reversed = boxes.clone();
    reversed.reverse();
    reversed.extend(boxes);
    let equivalent = compile(&[template_source(
        reversed,
        vec![QuarterTurn::R0],
        exclusive(),
    )])
    .unwrap();
    prop_assert_eq!(content.id(), equivalent.id());
    let loaded = CompiledContent::from_artifact_json(&content.artifact_json().unwrap()).unwrap();
    prop_assert_eq!(
        content.block_shape(content.block_id("base:template").unwrap()),
        loaded.block_shape(loaded.block_id("base:template").unwrap())
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]
    // 盒并集碰撞体和外露 patch 精确匹配独立离散参考模型，等价细分、旋转、重排与产物往返保持结果。
    #[test]
    fn box_union_collision_and_boundary_patches_match_discrete_reference(
        raw in prop::collection::vec(([0_u8..4, 0_u8..4, 0_u8..4], [1_u8..5, 1_u8..5, 1_u8..5]), 1..9)
    ) {
        check_box_union_matches_discrete_reference(raw)?;
    }
}
