//! 冻结自然场连续采样的跨区块、参考系与世界边界合同。

use density_sampling::{DensityResult, DensitySamplingError, sample_density};
use space::{ChunkKey, Frame, SpaceError, SpaceId, WorldPos};
use voxel::{Lookup, MissingSample, NaturalId, NaturalSample};

const SPACE: SpaceId = SpaceId(1);

fn frame_at(coords: [i64; 3]) -> Frame {
    Frame::from(ChunkKey::containing(WorldPos::new(SPACE, coords)))
}

fn density(value: u8) -> NaturalSample {
    NaturalSample::new(NaturalId(u16::from(value < NaturalSample::SURFACE)), value).unwrap()
}

fn assert_density(result: DensityResult, value: f64, gradient: [f64; 3]) {
    let DensityResult::Sampled {
        density: sampled,
        gradient: direction,
    } = result
    else {
        panic!("需要完整自然场样本：{result:?}");
    };
    assert_eq!(sampled.to_bits(), value.to_bits());
    for (actual, expected) in direction.into_iter().zip(gradient) {
        assert!((actual - expected).abs() < f64::EPSILON);
    }
}

// 三轴 Chunk 交界处需要八个不同区块的格心；换参考系时标量与梯度保持一致。
#[test]
fn seam_density_and_gradient_use_eight_chunks_in_either_frame() {
    let mut read = std::collections::HashSet::new();
    for (frame, point) in [(frame_at([0; 3]), [32.0; 3]), (frame_at([32; 3]), [0.0; 3])] {
        read.clear();
        let result = sample_density(frame, point, |pos| {
            read.insert(ChunkKey::containing(pos));
            let [x, y, z] = pos.coords.map(|axis| u8::try_from(axis - 31).unwrap());
            Lookup::Known(density(104 + 48 * x + 16 * y + 8 * z))
        })
        .unwrap();
        assert_eq!(read.len(), 8);
        assert_density(result, 140.0, [48.0, 16.0, 8.0]);
    }
}

// 合法邻格缺失返回该实际依赖，不能被边界延拓或已有格的值掩盖。
#[test]
fn missing_cross_chunk_sample_reports_its_world_position() {
    let missing = WorldPos::new(SPACE, [32, 31, 31]);
    let result = sample_density(frame_at([0; 3]), [32.0; 3], |pos| {
        if pos == missing {
            Lookup::NotResident
        } else {
            Lookup::Known(density(120))
        }
    })
    .unwrap();
    assert_eq!(
        result,
        DensityResult::NotReady(MissingSample { source: missing })
    );
}

// 极远世界端点仍用局部分数；恒定延拓令边界法向梯度为零，切向梯度保留。
#[test]
fn world_edge_extension_flattens_only_the_normal_derivative() {
    let frame = frame_at([i64::MIN, 0, 0]);
    let result = sample_density(frame, [0.25, 0.75, 0.75], |pos| {
        assert_eq!(pos.coords[0], i64::MIN);
        Lookup::Known(density(if pos.coords[1] == 0 { 96 } else { 160 }))
    })
    .unwrap();
    assert_density(result, 112.0, [0.0, 64.0, 0.0]);
    assert_eq!(
        sample_density(frame, [-0.25, 0.75, 0.75], |_| panic!(
            "非法位置不得读取自然场"
        )),
        Err(DensitySamplingError::Space(SpaceError::CoordinateOverflow))
    );
}

// 格心处由正轴一侧求导，非有限坐标在调用世界读取前被拒绝。
#[test]
fn exact_lattice_plane_uses_the_positive_side_derivative() {
    let frame = frame_at([0; 3]);
    let result = sample_density(frame, [0.5; 3], |pos| {
        let value = match pos.coords[0] {
            0 => 96,
            1 => 160,
            _ => panic!("正轴一侧单元以当前格心为低端"),
        };
        Lookup::Known(density(value))
    })
    .unwrap();
    assert_density(result, 96.0, [64.0, 0.0, 0.0]);
    assert_eq!(
        sample_density(frame, [0.0, f64::NAN, 0.0], |_| panic!("无效输入不得采样")),
        Err(DensitySamplingError::Space(SpaceError::LocalOutOfRange))
    );
    assert_eq!(
        sample_density(frame, [f64::from(i32::MAX) + 1.0, 0.0, 0.0], |_| panic!(
            "超出局部格范围不得采样"
        )),
        Err(DensitySamplingError::Space(SpaceError::LocalOutOfRange))
    );
}
