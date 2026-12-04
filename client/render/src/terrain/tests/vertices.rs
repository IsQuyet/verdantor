use std::{
    collections::BTreeMap,
    mem::size_of,
    num::{NonZeroU16, NonZeroU32},
};

use content::TexturePeriod;
use voxel::NaturalId;

use crate::terrain::{
    TerrainError, TerrainInfluence,
    distributions::SourceDistributions,
    packing::{
        Barycentric, IndexFormat, PackingBudget, TerrainVertex, TerrainVertices,
        material_parameter_bytes, texture_phase,
    },
    tests::reference::{constant_distribution, same_distribution, triangle_union},
};

// 规范源三路归并与原并集逐材料逐系数位模式一致，覆盖重复项、正负零及全材料集合。
#[test]
fn canonical_triangle_matches_reference_with_ordered_duplicate_accumulation() {
    let half_ulp = 2.0_f32.powi(-25);
    let mut mixtures = vec![vec![
        (NaturalId(1), 0.5),
        (NaturalId(1), half_ulp),
        (NaturalId(1), half_ulp),
        (NaturalId(1), 0.5 - 2.0 * half_ulp),
        (NaturalId(2), -0.0),
        (NaturalId(3), 0.0),
    ]];
    for source in 0..63_u16 {
        let values: Vec<_> = (0..21_u16)
            .map(|index| (source * 13 + index * 7) % 23 + 1)
            .collect();
        let total: f32 = values.iter().map(|&value| f32::from(value)).sum();
        mixtures.push(
            values
                .iter()
                .enumerate()
                .map(|(i, &value)| {
                    (
                        NaturalId(u16::try_from(i % 7).unwrap() + 1),
                        f32::from(value) / total,
                    )
                })
                .collect(),
        );
    }
    for source in 0..3_u16 {
        mixtures.push(
            (0..7_u16)
                .map(|i| (NaturalId(source * 7 + i + 1), 1.0 / 7.0))
                .collect(),
        );
    }
    let mut pool = SourceDistributions::default();
    let ids: Vec<_> = mixtures
        .iter()
        .enumerate()
        .map(|(source, items)| {
            pool.intern(u32::try_from(source).unwrap(), || {
                Some(items.iter().copied())
            })
            .unwrap()
        })
        .collect();
    let triangles = (0..64_u32)
        .map(|i| [i, (i + 1) % 64, (i + 17) % 64])
        .chain([[0; 3], [64, 65, 66], [1, 1, 2], [1, 2, 1]]);
    for sources in triangles {
        let reference = triangle_union(sources, |source| {
            Some(mixtures[usize::try_from(source).unwrap()].iter().copied())
        })
        .unwrap();
        let actual: BTreeMap<_, _> = pool
            .union(sources.map(|source| ids[usize::try_from(source).unwrap()]))
            .unwrap()
            .collect();
        assert!(same_distribution(&actual, &reference));
    }
    let constant: Vec<_> = pool.union([ids[0]; 3]).unwrap().collect();
    assert_eq!(
        constant[0].1.map(f32::to_bits),
        [1.0_f32.next_down().to_bits(); 3]
    );
    assert_eq!(pool.union([ids[64], ids[65], ids[66]]).unwrap().count(), 21);
}

fn vertex() -> TerrainVertex {
    TerrainVertex {
        position: [0.0; 3],
        normal: [0.0, 1.0, 0.0],
        span: [0, 1],
        barycentric: Barycentric::CORNERS[0],
        uv: [0.0; 2],
    }
}

// 以索引数上界选择唯一位宽，覆盖 16 位可表示顶点数的临界值。
#[test]
fn selects_index_format_from_maximum_index_count() {
    assert_eq!(IndexFormat::for_index_count(65_536), IndexFormat::U16);
    assert_eq!(IndexFormat::for_index_count(65_537), IndexFormat::U32);
}

// 窄索引写入拒绝超出 u16 可表示范围的真实顶点编号。
#[test]
fn rejects_index_outside_u16_range() {
    let mut indices = TerrainVertices::with_index_capacity(1, IndexFormat::U16);
    assert_eq!(
        indices.push_index(65_536),
        Err(TerrainError::InvalidMesh("u16 索引超出可表示范围"))
    );
}

// 超过 u16 索引域时实际打包保留 65,536 号顶点并输出 u32。
#[test]
fn writes_large_vertex_index_as_u32() {
    let count = 65_537;
    let budget = PackingBudget::new(count, usize::MAX).unwrap();
    assert_eq!(budget.index_format, IndexFormat::U32);
    let mut output = TerrainVertices::with_index_capacity(count, budget.index_format);
    let identity = NonZeroU32::new(1);
    for index in 0..count {
        let mut point = vertex();
        if index == 65_536 {
            point.position[2] = 1.0;
        } else {
            point.position[0] = f32::from(u16::try_from(index).unwrap());
        }
        output.push(point, identity, budget, 1).unwrap();
    }

    let mesh = output.finish();
    let indices = mesh.indices().unwrap();
    assert!(matches!(indices, bevy_mesh::Indices::U32(_)));
    assert_eq!(indices.iter().last(), Some(65_536));
}

// 顶点只在完整属性位模式和材料语义都相同时共享，保留所有 seam。
#[test]
fn shares_vertices_only_when_all_attributes_and_semantic_seams_match() {
    let original = vertex();
    let mut variants = [original; 5];
    variants[0].position[0] = f32::from_bits(1);
    variants[1].normal[1] = -1.0;
    variants[2].span[0] = 1;
    variants[3].barycentric = Barycentric::CORNERS[1];
    variants[4].uv[0] = -0.0;
    let mut output = TerrainVertices::default();
    let budget = PackingBudget::new(9, usize::MAX).unwrap();
    let identity = NonZeroU32::new(1);
    for point in [original, original].into_iter().chain(variants) {
        output.push(point, identity, budget, 1).unwrap();
    }
    output
        .push(original, NonZeroU32::new(2), budget, 1)
        .unwrap();
    output.push(original, None, budget, 1).unwrap();
    assert_eq!(output.positions.len(), 8);
    assert_eq!(
        output
            .finish()
            .indices()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        [0, 0, 1, 2, 3, 4, 5, 6, 7]
    );
}

// 哈希碰撞必须继续核对全部属性，不能把指纹当作身份。
#[test]
fn checks_vertex_hash_collisions_against_complete_attributes() {
    let original = vertex();
    let mut changed = original;
    changed.uv[0] = 0.25;
    let mut output = TerrainVertices::default();
    let budget = PackingBudget::new(3, usize::MAX).unwrap();
    output.push(original, None, budget, 1).unwrap();
    output
        .buckets
        .insert(changed.fingerprint(None), NonZeroU32::new(1).unwrap());
    output.push(changed, None, budget, 1).unwrap();
    output.push(changed, None, budget, 1).unwrap();
    assert_eq!(output.positions.len(), 2);
    assert_eq!(
        output
            .finish()
            .indices()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        [0, 1, 1]
    );
}

// 按实际唯一顶点和完整索引收费，差一个字节时在新增前拒绝。
#[test]
fn charges_unique_vertices_and_all_indices_before_growing() {
    assert_eq!(size_of::<TerrainVertex>(), 44);
    let mut triangle = [vertex(); 3];
    triangle[1].position[0] = 1.0;
    triangle[2].position[2] = 1.0;
    let parameters = material_parameter_bytes().unwrap();
    let required = parameters
        + 6 * size_of::<u16>()
        + 3 * size_of::<TerrainVertex>()
        + size_of::<TerrainInfluence>();
    let budget = PackingBudget::new(6, required).unwrap();
    let mut output = TerrainVertices::with_index_capacity(6, budget.index_format);
    for point in triangle.into_iter().cycle().take(6) {
        output.push(point, None, budget, 1).unwrap();
    }
    let mesh = output.finish();
    assert!(matches!(mesh.indices(), Some(bevy_mesh::Indices::U16(_))));
    assert_eq!(
        mesh.indices().unwrap().iter().collect::<Vec<_>>(),
        [0, 1, 2, 0, 1, 2]
    );
    assert_eq!(
        mesh.get_vertex_buffer_size(),
        3 * size_of::<TerrainVertex>()
    );
    assert_eq!(
        mesh.get_index_buffer_bytes().unwrap().len(),
        6 * size_of::<u16>()
    );
    let mut limited = TerrainVertices::with_index_capacity(6, budget.index_format);
    let budget = PackingBudget::new(6, required - 1).unwrap();
    limited.push(triangle[0], None, budget, 1).unwrap();
    limited.push(triangle[1], None, budget, 1).unwrap();
    assert_eq!(
        limited.push(triangle[2], None, budget, 1),
        Err(TerrainError::Budget {
            required,
            limit: required - 1
        })
    );
    assert_eq!(limited.positions.len(), 2);
    assert_eq!(limited.index_count(), 2);
}

// 常量场要求完整分布的三个角逐位相同，不吞掉一位系数变化。
#[test]
fn recognizes_constant_fields_without_ignoring_coefficient_bits() {
    let uniform = BTreeMap::from([(NaturalId(1), [0.25; 3]), (NaturalId(2), [0.75; 3])]);
    assert!(constant_distribution(&uniform));
    let mut varying = uniform.clone();
    varying.get_mut(&NaturalId(2)).unwrap()[1] = 0.75_f32.next_up();
    assert!(!constant_distribution(&varying));
    assert!(!same_distribution(&uniform, &varying));
    assert!(!same_distribution(
        &uniform,
        &BTreeMap::from([(NaturalId(3), [0.25; 3]), (NaturalId(2), [0.75; 3])])
    ));
}

// 三角形材料并集保留不同顶点集合与完整身份而不截取四项。
#[test]
fn triangle_union_preserves_all_material_ids_and_vertex_weights() {
    let union = triangle_union([0, 1, 2], |vertex| {
        Some(
            (0..7)
                .map(|index| {
                    (
                        NaturalId(u16::try_from(vertex * 7 + index + 1).unwrap()),
                        1.0 / 7.0,
                    )
                })
                .collect::<Vec<_>>(),
        )
    })
    .unwrap();
    assert_eq!(union.len(), 21);
    for (&id, weights) in &union {
        let corner = usize::from((id.0 - 1) / 7);
        for (index, &weight) in weights.iter().enumerate() {
            let expected = if index == corner { 1.0_f32 / 7.0 } else { 0.0 };
            assert_eq!(weight.to_bits(), expected.to_bits());
        }
    }
}

// 同一材料的槽位顺序不影响跨顶点权重归属。
#[test]
fn material_slot_order_preserves_cross_vertex_weight_ownership() {
    let union = triangle_union([0, 1, 2], |vertex| {
        Some(if vertex == 1 {
            vec![(NaturalId(2), 0.75), (NaturalId(1), 0.25)]
        } else {
            vec![(NaturalId(1), 0.75), (NaturalId(2), 0.25)]
        })
    })
    .unwrap();
    assert_eq!(
        union[&NaturalId(1)].map(f32::to_bits),
        [0.75_f32, 0.25, 0.75].map(f32::to_bits)
    );
    assert_eq!(
        union[&NaturalId(2)].map(f32::to_bits),
        [0.25_f32, 0.75, 0.25].map(f32::to_bits)
    );
}

// 原始格盒单材料保留真实编号及三个角上的单位权重。
#[test]
fn single_raw_material_preserves_its_id_and_unit_corner_weights() {
    let union = triangle_union([2, 3, 4], |_| Some(vec![(NaturalId(65535), 1.0)])).unwrap();
    assert_eq!(
        union.into_iter().collect::<Vec<_>>(),
        [(NaturalId(65535), [1.0; 3])]
    );
}

// 非法或未归一化材料分布明确拒绝。
#[test]
fn rejects_invalid_or_unnormalized_material_distributions() {
    for weight in [f32::NAN, f32::INFINITY, -1.0, 0.0, 0.5] {
        assert!(triangle_union([0, 1, 2], |_| Some(vec![(NaturalId(1), weight)])).is_err());
    }
    assert!(triangle_union([0, 1, 2], |_| Some(vec![(NaturalId(0), 1.0)])).is_err());
}

// 周期七在负坐标与i64两端使用整数余数而不依赖相机锚点。
#[test]
fn period_seven_phase_uses_integer_residues_at_negative_and_extreme_origins() {
    let period = TexturePeriod {
        cells: NonZeroU32::new(7).unwrap(),
        repeats: NonZeroU16::new(3).unwrap(),
    };
    for origin in [i64::MIN + 256, -32, 0, 32, i64::MAX - 256] {
        let phase = texture_phase([origin; 3], period);
        let expected =
            f64::from(u32::try_from((i128::from(origin) * 3).rem_euclid(7)).unwrap()) / 7.0;
        assert!(
            phase
                .into_iter()
                .all(|value| (f64::from(value) - expected).abs() < 0.000_000_1)
        );
        let next = texture_phase([origin + 32; 3], period);
        let before = (f64::from(phase[0]) + 32.0 * 3.0 / 7.0).rem_euclid(1.0);
        let difference = (before - f64::from(next[0])).abs();
        assert!(difference.min((1.0 - difference).abs()) < 0.000_001);
    }
}
