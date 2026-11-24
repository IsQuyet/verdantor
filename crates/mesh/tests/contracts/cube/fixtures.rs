use std::{
    collections::{BTreeSet, HashMap},
    num::{NonZeroU16, NonZeroU32},
    sync::Arc,
};

use content::{
    CompiledContent, ContentChunk, DefinitionBody, DefinitionChange, Manifest, PackSource,
    SOURCE_FORMAT_VERSION, SurfaceParameters, TexturePeriod, TextureSource, compile,
};
use mesh::{CubeMesh, CubeNeighborhood};
use space::ChunkKey;
use voxel::{BlockId, ChunkData, ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::super::fixtures::run;

pub(super) const NORMALS: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

pub(super) type UnitFace = ([u8; 3], [i32; 3], usize, u32, u16);

fn period(cells: u32, repeats: u16) -> TexturePeriod {
    TexturePeriod {
        cells: NonZeroU32::new(cells).unwrap(),
        repeats: NonZeroU16::new(repeats).unwrap(),
    }
}

pub(super) fn content() -> Arc<CompiledContent> {
    let define = |id: String, definition| DefinitionChange::Define { id, definition };
    let defaults = SurfaceParameters::default();
    let mut definitions = vec![
        define(
            "test:paint".into(),
            DefinitionBody::Texture {
                source: TextureSource::Solid {
                    size: [1, 1],
                    color: [128, 64, 32, 255],
                },
            },
        ),
        define(
            "test:natural".into(),
            DefinitionBody::Natural { appearance: None },
        ),
    ];
    for face in 0..6 {
        definitions.push(define(
            format!("test:surface_{face}"),
            DefinitionBody::Surface {
                albedo: "test:paint".into(),
                tint: defaults.tint(),
                roughness: defaults.roughness(),
                metallic: defaults.metallic(),
            },
        ));
    }
    for (name, faces, period) in [
        ("a", ["test:surface_0"; 6].map(str::to_owned), period(8, 3)),
        ("b", ["test:surface_0"; 6].map(str::to_owned), period(8, 3)),
        ("c", ["test:surface_1"; 6].map(str::to_owned), period(8, 3)),
        ("d", ["test:surface_0"; 6].map(str::to_owned), period(8, 2)),
        (
            "e",
            std::array::from_fn(|face| format!("test:surface_{face}")),
            period(8, 3),
        ),
        ("f", ["test:surface_0"; 6].map(str::to_owned), period(16, 6)),
    ] {
        definitions.push(define(
            format!("test:{name}"),
            DefinitionBody::Cube { faces, period },
        ));
    }
    Arc::new(
        compile(&[PackSource {
            manifest: Manifest {
                format_version: SOURCE_FORMAT_VERSION,
                id: "test".into(),
                dependencies: vec![],
            },
            definitions,
        }])
        .unwrap(),
    )
}

pub(super) fn id(content: &CompiledContent, name: &str) -> BlockId {
    content.block_id(&format!("test:{name}")).unwrap()
}

pub(super) fn snapshot(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    data: ChunkData,
) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key,
        GenerationId::from_hash(blake3::hash(b"cube-test")),
        ContentChunk::new(Arc::clone(content), data).unwrap(),
    )
}

pub(super) fn cells(cells: &[([u8; 3], BlockId)]) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    for &(position, block) in cells {
        data.set_block(ChunkIndex::from_coords(position).unwrap(), block);
    }
    data.finish()
}

pub(super) fn uniform(block: BlockId) -> ChunkData {
    ChunkData::uniform(VoxelSample {
        block,
        ..VoxelSample::AIR
    })
}

pub(super) fn neighborhood(
    key: ChunkKey,
    content: &Arc<CompiledContent>,
    chunks: &HashMap<ChunkKey, ChunkData>,
) -> CubeNeighborhood {
    CubeNeighborhood::gather(key, |key| {
        Lookup::Known(snapshot(
            key,
            content,
            chunks
                .get(&key)
                .cloned()
                .unwrap_or_else(|| uniform(BlockId(0))),
        ))
    })
    .unwrap()
}

// 朴素对象是根块占据单位盒并集的有向边界，完全不使用位行或贪心划分。
pub(super) fn oracle(input: &CubeNeighborhood) -> BTreeSet<UnitFace> {
    let mut expected = BTreeSet::new();
    for index in ChunkIndex::all() {
        let cell = index.coords();
        let block = input
            .block(cell.map(i32::from), &mut input.new_sources())
            .unwrap()
            .unwrap();
        if block.0 == 0 {
            continue;
        }
        let cube = input.content().cube(block).unwrap();
        for (slot, normal) in NORMALS.into_iter().enumerate() {
            let neighbor = std::array::from_fn(|axis| i32::from(cell[axis]) + normal[axis]);
            if input
                .block(neighbor, &mut input.new_sources())
                .unwrap()
                .is_none_or(|block| block.0 == 0)
            {
                expected.insert((
                    cell,
                    normal,
                    cube.faces()[slot].index(),
                    cube.period().cells.get(),
                    cube.period().repeats.get(),
                ));
            }
        }
    }
    expected
}

fn cross(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn expand(mesh: &CubeMesh) -> BTreeSet<UnitFace> {
    let mut actual = BTreeSet::new();
    for quad in mesh.quads() {
        let origin = quad.origin();
        let normal = quad.face().normal();
        let [u_axis, v_axis] = quad.axes();
        let [width, height] = quad.size();
        assert!(origin.into_iter().all(|coord| coord <= 32));
        assert!((1..=32).contains(&width) && (1..=32).contains(&height));
        assert_ne!(u_axis, v_axis);
        assert_eq!(normal[u_axis], 0);
        assert_eq!(normal[v_axis], 0);
        let mut u = [0; 3];
        let mut v = [0; 3];
        u[u_axis] = i32::from(width);
        v[v_axis] = i32::from(height);
        let diagonal = std::array::from_fn(|axis| u[axis] + v[axis]);
        let expected = normal.map(|value| value * i32::from(width) * i32::from(height));
        // 两个三角形分别检查，不能只证明枚举名或一个面的法线。
        assert_eq!(cross(u, diagonal), expected);
        assert_eq!(cross(diagonal, v), expected);
        assert!(origin[u_axis] + width <= 32);
        assert!(origin[v_axis] + height <= 32);
        for dv in 0..height {
            for du in 0..width {
                let mut cell = origin.map(i32::from);
                cell[u_axis] += i32::from(du);
                cell[v_axis] += i32::from(dv);
                for axis in 0..3 {
                    cell[axis] -= i32::from(normal[axis] > 0);
                }
                assert!(cell.into_iter().all(|coord| (0..32).contains(&coord)));
                let cell = cell.map(|coord| u8::try_from(coord).unwrap());
                assert!(
                    actual.insert((
                        cell,
                        normal,
                        quad.surface().index(),
                        quad.period().cells.get(),
                        quad.period().repeats.get(),
                    )),
                    "同一个有向单位面被重复输出"
                );
            }
        }
    }
    actual
}
