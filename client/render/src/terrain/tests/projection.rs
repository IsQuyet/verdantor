use std::{hint::black_box, mem::size_of, sync::Arc, time::Instant};

use bevy_mesh::{Mesh, VertexAttributeValues};
use space::{ChunkKey, SpaceId};

use terrain_display::{DisplayRecord, NaturalView};

use crate::{
    prepare_display_mesh,
    terrain::{
        ContentGpuAssets, PreparedTerrainMesh, ShadingMode, TerrainError, TerrainInfluence,
        TerrainLayout,
        distributions::{DistributionId, SourceDistributions},
        mesh::{
            ATTRIBUTE_BARYCENTRIC, ATTRIBUTE_MATERIAL_SPAN, pack_terrain_mesh, packing_reservation,
            prepare_terrain_mesh,
        },
        packing::{
            MaterialSpan, MaterialSpans, PackingBudget, material_parameter_bytes,
            source_distributions,
        },
        tests::{
            fixtures::{
                await_projection, display_record, packing_gpu, projection_display,
                projection_fixture,
            },
            reference::{
                ReferenceSpans, assert_projection_bits, record_union, reference_projection,
                same_distribution,
            },
        },
    },
};

// 仅用冻结显示记录和内容布局完成网格打包，不创建 GPU 内容资源、渲染设备或场景。
#[test]
fn packs_complete_mesh_and_influences_without_gpu_assets() {
    for mixed in [false, true] {
        let (display, content) = projection_display(mixed);
        let (other_display, other_content) = projection_display(mixed);
        let record = display_record(&display);
        for mode in [ShadingMode::Content, ShadingMode::Geometry] {
            let foreign_layout = Arc::new(TerrainLayout::new(other_content.clone(), mode).unwrap());
            assert_eq!(
                pack_terrain_mesh(record, foreign_layout, usize::MAX).err(),
                Some(TerrainError::InvalidContent("显示结果与打包布局来源不同"))
            );
            let layout = Arc::new(TerrainLayout::new(Arc::clone(&content), mode).unwrap());
            let packed = pack_terrain_mesh(record, Arc::clone(&layout), usize::MAX).unwrap();
            assert!(Arc::ptr_eq(packed.layout(), &layout));
            assert_eq!(packed.key(), record.key());
            assert!(!packed.mesh().indices().unwrap().is_empty());
            assert_eq!(
                packed.asset_bytes(),
                packed.mesh().get_vertex_buffer_size()
                    + packed.mesh().get_index_buffer_bytes().unwrap().len()
                    + std::mem::size_of_val(packed.influences())
                    + material_parameter_bytes().unwrap()
            );
            let required = packed.asset_bytes();
            let exact = pack_terrain_mesh(record, layout.clone(), required).unwrap();
            assert_eq!(exact.asset_bytes(), required);
            assert_eq!(exact.mesh().indices(), packed.mesh().indices());
            assert_eq!(
                exact.mesh().attribute(ATTRIBUTE_MATERIAL_SPAN),
                packed.mesh().attribute(ATTRIBUTE_MATERIAL_SPAN)
            );
            assert_eq!(exact.influences(), packed.influences());
            assert_eq!(
                pack_terrain_mesh(record, layout, required - 1).err(),
                Some(TerrainError::Budget {
                    required,
                    limit: required - 1
                })
            );
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
        assert!(other_display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 保守预留覆盖实际打包字节，并受剩余额度上限约束。
#[test]
fn packing_reservation_covers_legal_mesh_and_respects_ceiling() {
    let (display, content) = projection_fixture(true);
    let record = display_record(&display);
    for mode in [ShadingMode::Content, ShadingMode::Geometry] {
        let layout = TerrainLayout::new(Arc::clone(content.content()), mode).unwrap();
        let prepared = prepare_terrain_mesh(
            record,
            packing_gpu(Arc::clone(content.content()), mode),
            usize::MAX,
        )
        .unwrap();
        let exact_ceiling = prepared.asset_bytes();
        assert_eq!(
            packing_reservation(record, &layout, exact_ceiling),
            exact_ceiling
        );
        assert!(packing_reservation(record, &layout, usize::MAX) >= exact_ceiling);
        assert_eq!(packing_reservation(record, &layout, 1), 1);
    }
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

// 三种自然表示、常量与混合场、两种着色模式的全部输出位模式均保持原投影。
#[test]
fn canonical_projection_matches_reference_for_all_display_and_shading_modes() {
    for mixed in [false, true] {
        let (mut display, gpu) = projection_fixture(mixed);
        for mode in [
            NaturalView::default(),
            NaturalView::RawCubes,
            NaturalView::Surface(mesh::NaturalMethod::MarchingCubes),
        ] {
            display.set_mode(mode).unwrap();
            await_projection(&mut display, ChunkKey::new(SpaceId(1), [0; 3]).unwrap());
            for shading in [ShadingMode::Content, ShadingMode::Geometry] {
                let content = packing_gpu(Arc::clone(gpu.content()), shading);
                let record = display_record(&display);
                let actual =
                    prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
                let expected = reference_projection(record, content);
                assert_projection_bits(&actual, &expected);
            }
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

fn assert_projected_distribution(record: &DisplayRecord, prepared: &PreparedTerrainMesh) {
    let original = prepare_display_mesh(record.payload().unwrap().mesh()).unwrap();
    let positions = original
        .mesh()
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap();
    let original_indices: Vec<_> = original.mesh().indices().unwrap().iter().collect();
    let indices: Vec<_> = prepared.mesh.indices().unwrap().iter().collect();
    let actual_positions = prepared
        .mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap();
    let VertexAttributeValues::Uint32x2(spans) =
        prepared.mesh.attribute(ATTRIBUTE_MATERIAL_SPAN).unwrap()
    else {
        panic!("区间属性")
    };
    let VertexAttributeValues::Float32x3(barycentrics) =
        prepared.mesh.attribute(ATTRIBUTE_BARYCENTRIC).unwrap()
    else {
        panic!("重心属性")
    };
    assert_eq!(indices.len(), original_indices.len());
    for (source_triangle, triangle) in original_indices
        .chunks_exact(3)
        .zip(indices.chunks_exact(3))
    {
        let sources =
            std::array::from_fn(|corner| original.source_vertices()[source_triangle[corner]]);
        let union = record_union(record, sources).unwrap();
        let [begin, count] = spans[triangle[0]];
        let begin = usize::try_from(begin).unwrap();
        let count = usize::try_from(count).unwrap();
        assert_eq!(count, union.len());
        for corner in 0..3 {
            assert_eq!(
                actual_positions[triangle[corner]].map(f32::to_bits),
                positions[source_triangle[corner]].map(f32::to_bits)
            );
            assert_eq!(spans[triangle[corner]], spans[triangle[0]]);
        }
        for ((&id, weights), influence) in
            union.iter().zip(&prepared.influences[begin..begin + count])
        {
            assert_eq!(
                influence.material.x,
                prepared.content.layout().material_row(id).unwrap()
            );
            for point in [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.25, 0.5, 0.25],
                [0.5, 0.25, 0.25],
            ] {
                let mut basis = [0.0; 3];
                for corner in 0..3 {
                    for (axis, value) in basis.iter_mut().enumerate() {
                        *value += point[corner] * f64::from(barycentrics[triangle[corner]][axis]);
                    }
                }
                let actual = basis
                    .into_iter()
                    .zip(influence.weights.to_array())
                    .map(|(weight, value)| weight * f64::from(value))
                    .sum::<f64>();
                let expected = point
                    .into_iter()
                    .zip(weights)
                    .map(|(weight, &value)| weight * f64::from(value))
                    .sum::<f64>();
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

// 用真实单材质和变化混合场核对完整插值、两模式同构及压缩后的精确预算。
#[test]
fn preserves_real_mixture_interpolation_and_exact_packed_budget() {
    for mixed in [false, true] {
        let (display, content) = projection_fixture(mixed);
        let record = display_record(&display);
        let prepared = prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
        assert_projected_distribution(record, &prepared);
        let geometry = prepare_terrain_mesh(
            record,
            packing_gpu(Arc::clone(content.content()), ShadingMode::Geometry),
            usize::MAX,
        )
        .unwrap();
        for attribute in [
            Mesh::ATTRIBUTE_POSITION,
            Mesh::ATTRIBUTE_NORMAL,
            Mesh::ATTRIBUTE_UV_0,
            ATTRIBUTE_BARYCENTRIC,
        ] {
            assert_eq!(
                prepared.mesh.attribute(attribute),
                geometry.mesh.attribute(attribute)
            );
        }
        assert_eq!(prepared.mesh.indices(), geometry.mesh.indices());
        assert_eq!(geometry.influences.len(), 1);
        let count = prepared.mesh.indices().unwrap().len();
        assert!(prepared.mesh.count_vertices() < count);
        if !mixed {
            assert_eq!(prepared.influences.len(), 1);
            assert!(prepared.mesh.count_vertices() * 4 < count);
        }
        let required = prepared.asset_bytes();
        assert_eq!(
            required,
            prepared.mesh.get_vertex_buffer_size()
                + prepared.mesh.get_index_buffer_bytes().unwrap().len()
                + prepared.influences.len() * size_of::<TerrainInfluence>()
                + material_parameter_bytes().unwrap()
        );
        let exact = prepare_terrain_mesh(record, Arc::clone(&content), required).unwrap();
        assert_eq!(exact.asset_bytes(), required);
        assert_eq!(
            bytemuck::cast_slice::<TerrainInfluence, u8>(&exact.influences),
            bytemuck::cast_slice::<TerrainInfluence, u8>(&prepared.influences)
        );
        assert_eq!(
            prepare_terrain_mesh(record, content, required - 1).err(),
            Some(TerrainError::Budget {
                required,
                limit: required - 1
            })
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}

// 三身份区间区分完整有序材料场，重复准备不受哈希表布局影响。
#[test]
fn verifies_canonical_spans_and_keeps_packing_deterministic() {
    let (display, content) = projection_fixture(true);
    let record = display_record(&display);
    let geometry = record
        .payload()
        .unwrap()
        .mesh()
        .surface()
        .unwrap()
        .geometry();
    let first: [u32; 3] = geometry.indices()[..3].try_into().unwrap();
    let first_union = record_union(record, first).unwrap();
    let second: [u32; 3] = geometry
        .indices()
        .chunks_exact(3)
        .map(|triangle| triangle.try_into().unwrap())
        .find(|&triangle| {
            !same_distribution(&first_union, &record_union(record, triangle).unwrap())
        })
        .unwrap();
    let second_union = record_union(record, second).unwrap();
    let budget = PackingBudget::new(6, usize::MAX).unwrap();
    let mut cache = MaterialSpans::default();
    let mut distributions = SourceDistributions::default();
    let first = source_distributions(record.payload().unwrap(), first, &mut distributions).unwrap();
    let second =
        source_distributions(record.payload().unwrap(), second, &mut distributions).unwrap();
    let original = cache
        .intern(
            first,
            &distributions,
            record.key(),
            content.layout(),
            0,
            budget,
        )
        .unwrap();
    let different = cache
        .intern(
            second,
            &distributions,
            record.key(),
            content.layout(),
            0,
            budget,
        )
        .unwrap();
    assert_ne!(different.identity, original.identity);
    assert_eq!(
        cache
            .intern(
                second,
                &distributions,
                record.key(),
                content.layout(),
                0,
                budget
            )
            .unwrap()
            .identity,
        different.identity
    );
    assert_eq!(
        cache.influences.len(),
        first_union.len() + second_union.len()
    );
    let first = prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
    let second = prepare_terrain_mesh(record, content, usize::MAX).unwrap();
    for attribute in [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_NORMAL,
        Mesh::ATTRIBUTE_UV_0,
        ATTRIBUTE_MATERIAL_SPAN,
        ATTRIBUTE_BARYCENTRIC,
    ] {
        assert_eq!(
            first.mesh.attribute(attribute),
            second.mesh.attribute(attribute)
        );
    }
    assert_eq!(first.mesh.indices(), second.mesh.indices());
    assert_eq!(
        bytemuck::cast_slice::<TerrainInfluence, u8>(&first.influences),
        bytemuck::cast_slice::<TerrainInfluence, u8>(&second.influences)
    );
    assert!(display.shutdown().wait().unwrap().fault.is_none());
}

fn projection_workload(record: &DisplayRecord, content: &ContentGpuAssets) -> String {
    let original = prepare_display_mesh(record.payload().unwrap().mesh()).unwrap();
    let indices: Vec<_> = original.mesh().indices().unwrap().iter().collect();
    let budget = PackingBudget::new(indices.len(), usize::MAX).unwrap();
    let mut pool = SourceDistributions::default();
    let mut spans = MaterialSpans::default();
    let mut reference = ReferenceSpans::default();
    for triangle in indices.chunks_exact(3) {
        let sources = std::array::from_fn(|corner| original.source_vertices()[triangle[corner]]);
        let ids = source_distributions(record.payload().unwrap(), sources, &mut pool).unwrap();
        let actual = spans
            .intern(ids, &pool, record.key(), content.layout(), 0, budget)
            .unwrap();
        let expected = reference.intern(sources, record, content.layout(), 0, budget);
        assert_eq!(actual.identity, expected.identity);
        assert_eq!(actual.shader, expected.shader);
        assert_eq!(actual.constant, expected.constant);
    }
    assert_eq!(
        bytemuck::cast_slice::<TerrainInfluence, u8>(&spans.influences),
        bytemuck::cast_slice::<TerrainInfluence, u8>(&reference.influences)
    );
    format!(
        "triangles={} source_visits={} source_counts={:?} source_capacities={:?} spans={} span_capacity={} span_item_bytes={} old_union_builds={}",
        indices.len() / 3,
        indices.len(),
        pool.counts(),
        pool.capacities(),
        spans.entries.len(),
        spans.entries.capacity(),
        size_of::<([DistributionId; 3], MaterialSpan)>(),
        reference.union_builds
    )
}

// 冻结输入构造放在计时外，以原完整并集算法比较一次 prepare 的工作量和重复样本。
#[test]
#[ignore = "使用优化构建单独采集材料打包成本"]
fn canonical_material_projection_local_measurement() {
    for mixed in [false, true] {
        let (display, content) = projection_fixture(mixed);
        let record = display_record(&display);
        let actual = prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
        let expected = reference_projection(record, Arc::clone(&content));
        assert_projection_bits(&actual, &expected);
        eprintln!(
            "materials mixed={mixed} {}",
            projection_workload(record, &content)
        );
        for sample in 0..7 {
            let start = Instant::now();
            for _ in 0..10 {
                black_box(
                    prepare_terrain_mesh(black_box(record), Arc::clone(&content), usize::MAX)
                        .unwrap(),
                );
            }
            let canonical = start.elapsed().as_secs_f64() * 100.0;
            let start = Instant::now();
            for _ in 0..10 {
                black_box(reference_projection(
                    black_box(record),
                    Arc::clone(&content),
                ));
            }
            let reference = start.elapsed().as_secs_f64() * 100.0;
            eprintln!(
                "materials mixed={mixed} sample={sample} canonical_pack_ms={canonical:.4} reference_pack_ms={reference:.4} asset_bytes={}",
                actual.asset_bytes()
            );
        }
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }
}
